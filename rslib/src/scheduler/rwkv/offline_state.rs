// Copyright: Ankitects Pty Ltd and contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

use std::fs;
use std::hash::Hasher;
use std::io;
use std::io::BufReader;
use std::io::BufWriter;
use std::io::Read;
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::sync::Mutex;

use super::offline::SelectedOfflineModel;
use super::offline_engine::Engine;
use super::offline_engine::Snapshot;
use crate::rwkv::StatePrecision;

const MAGIC: &[u8] = b"KUMA3RWKVOFFLINE3\n";
const BUFFER: usize = 1 << 20;

const STATE_VERSION: u32 = 4;

pub(super) fn header(model: &SelectedOfflineModel) -> io::Result<String> {
    let mut hashed = hash_model(&model.model.path)?;
    if let Some(instant) = &model.instant_path {
        hashed = format!("{hashed} + {}", hash_model(instant)?);
    }
    let precision = match model.model.precision {
        StatePrecision::Int4CardsInt8Notes => "Int4Int8Notes".to_string(),
        other => format!("{other:?}"),
    };
    let input_rule = if model.leak_free_inputs { " sm72" } else { "" };
    Ok(format!(
        "state{STATE_VERSION} {precision} {hashed}{input_rule}"
    ))
}

fn hash_model(path: &Path) -> io::Result<String> {
    static HASHED: Mutex<Vec<(PathBuf, String)>> = Mutex::new(Vec::new());
    let mut cached = HASHED.lock().unwrap();
    if let Some((_, hashed)) = cached.iter().find(|(known, _)| known == path) {
        return Ok(hashed.clone());
    }
    let bytes = fs::read(path)?;
    let mut hash = fnv::FnvHasher::default();
    hash.write(&bytes);
    let hashed = format!("{} {:016x}", bytes.len(), hash.finish());
    cached.push((path.to_path_buf(), hashed.clone()));
    Ok(hashed)
}

#[cfg(test)]
#[test]
fn sm72_input_rule_changes_the_saved_state_header() -> io::Result<()> {
    let mut model = SelectedOfflineModel {
        model: super::offline::OfflineModel {
            path: PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../qt/aqt/rwkv_inference/sm72/weights.f32.bin"),
            precision: StatePrecision::Int8,
        },
        leak_free_inputs: false,
        instant_path: None,
        instant_only: false,
    };
    let ordinary = header(&model)?;
    model.leak_free_inputs = true;
    assert_eq!(header(&model)?, format!("{ordinary} sm72"));
    Ok(())
}

pub(super) fn write(
    path: &Path,
    header: &str,
    identity: &[u8],
    state: &Snapshot,
) -> io::Result<()> {
    let mut temporary = tempfile::Builder::new()
        .suffix(".rwkv-offline.tmp")
        .tempfile_in(path.parent().unwrap_or(Path::new(".")))?;
    let mut out = BufWriter::with_capacity(BUFFER, temporary.as_file_mut());
    out.write_all(MAGIC)?;
    put_bytes(&mut out, header.as_bytes())?;
    put_bytes(&mut out, identity)?;
    state.write_warm_up_states(&mut out)?;
    put_bytes(&mut out, state.cache_state())?;
    out.into_inner()
        .map_err(|err| err.into_error())?
        .sync_all()?;
    temporary.persist(path).map(drop).map_err(|err| err.error)
}

pub(super) fn read(path: &Path, header: &str, inference: &mut Engine) -> io::Result<Vec<u8>> {
    let mut input = BufReader::with_capacity(BUFFER, fs::File::open(path)?);
    let identity = read_head(&mut input, header)?;
    inference.read_warm_up_states(&mut input)?;
    inference.restore_cache_state(&get_bytes(&mut input, 1 << 30)?)?;
    if input.read(&mut [0])? != 0 {
        return Err(invalid("trailing data"));
    }
    Ok(identity)
}

pub(super) fn read_identity(path: &Path, header: &str) -> io::Result<Vec<u8>> {
    read_head(&mut BufReader::new(fs::File::open(path)?), header)
}

fn read_head(input: &mut impl Read, header: &str) -> io::Result<Vec<u8>> {
    let mut magic = [0_u8; MAGIC.len()];
    input.read_exact(&mut magic)?;
    if magic != MAGIC {
        return Err(invalid("not an offline RWKV state file"));
    }
    if get_bytes(input, 4096)? != header.as_bytes() {
        return Err(invalid(
            "written by another state version or for another model",
        ));
    }
    get_bytes(input, 1 << 20)
}

const CALIBRATION_MAGIC: &[u8] = b"KUMA3RWKVCALIBRATION1\n";

pub(super) fn write_calibration(
    path: &Path,
    header: &str,
    identity: &[u8],
    from: u64,
    predictions: &[(i64, f32)],
) -> io::Result<()> {
    let mut temporary = tempfile::Builder::new()
        .suffix(".rwkv-calibration.tmp")
        .tempfile_in(path.parent().unwrap_or(Path::new(".")))?;
    let mut out = BufWriter::with_capacity(BUFFER, temporary.as_file_mut());
    out.write_all(CALIBRATION_MAGIC)?;
    put_bytes(&mut out, header.as_bytes())?;
    put_bytes(&mut out, identity)?;
    out.write_all(&from.to_le_bytes())?;
    out.write_all(&(predictions.len() as u64).to_le_bytes())?;
    for (review_id, prediction) in predictions {
        out.write_all(&review_id.to_le_bytes())?;
        out.write_all(&prediction.to_le_bytes())?;
    }
    out.into_inner()
        .map_err(|err| err.into_error())?
        .sync_all()?;
    temporary.persist(path).map(drop).map_err(|err| err.error)
}

pub(super) fn read_calibration(
    path: &Path,
    header: &str,
    identity: &[u8],
) -> io::Result<(u64, Vec<(i64, f32)>)> {
    let mut input = BufReader::with_capacity(BUFFER, fs::File::open(path)?);
    let mut magic = [0_u8; CALIBRATION_MAGIC.len()];
    input.read_exact(&mut magic)?;
    if magic != CALIBRATION_MAGIC
        || get_bytes(&mut input, 4096)? != header.as_bytes()
        || get_bytes(&mut input, 1 << 20)? != identity
    {
        return Err(invalid("calibration of another state"));
    }
    let mut word = [0_u8; 8];
    input.read_exact(&mut word)?;
    let from = u64::from_le_bytes(word);
    input.read_exact(&mut word)?;
    let count = u64::from_le_bytes(word);
    let mut predictions = Vec::new();
    let mut pair = [0_u8; 12];
    for _ in 0..count {
        input.read_exact(&mut pair)?;
        predictions.push((
            i64::from_le_bytes(pair[..8].try_into().unwrap()),
            f32::from_le_bytes(pair[8..].try_into().unwrap()),
        ));
    }
    Ok((from, predictions))
}

fn put_bytes(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    out.write_all(&(bytes.len() as u64).to_le_bytes())?;
    out.write_all(bytes)
}

fn get_bytes(input: &mut impl Read, max: u64) -> io::Result<Vec<u8>> {
    let mut len = [0_u8; 8];
    input.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    if len > max {
        return Err(invalid("length"));
    }
    let mut bytes = Vec::new();
    input.take(len).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != len {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(bytes)
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::path::PathBuf;
    use std::time::Instant;

    use super::*;

    #[test]
    #[ignore]
    fn offline_state_file_round_trip() {
        let (Ok(file), Ok(model)) = (
            env::var("KUMA3_RWKV_OFFLINE_FILE"),
            env::var("KUMA3_RWKV_OFFLINE_MODEL"),
        ) else {
            eprintln!("set KUMA3_RWKV_OFFLINE_FILE and KUMA3_RWKV_OFFLINE_MODEL");
            return;
        };
        let file = PathBuf::from(file);
        let mut input = BufReader::new(fs::File::open(&file).unwrap());
        input.read_exact(&mut [0; MAGIC.len()]).unwrap();
        let header = String::from_utf8(get_bytes(&mut input, 4096).unwrap()).unwrap();
        drop(input);

        let mut inference = Engine::load_with_precision(
            PathBuf::from(model),
            0.9,
            36_500,
            StatePrecision::F32,
            false,
        )
        .unwrap();
        let started = Instant::now();
        let identity = read(&file, &header, &mut inference).unwrap();
        eprintln!("read {} ms", started.elapsed().as_millis());
        let copy = file.with_extension("roundtrip");
        let started = Instant::now();
        write(&copy, &header, &identity, &inference.state_snapshot()).unwrap();
        eprintln!("write {} ms", started.elapsed().as_millis());
        let same = fs::read(&copy).unwrap() == fs::read(&file).unwrap();
        fs::remove_file(&copy).unwrap();
        assert!(same, "the written file differs from the one read");
    }

    #[test]
    fn get_bytes_checks_the_length() {
        let mut data = (1_u64 << 30).to_le_bytes().to_vec();
        data.extend_from_slice(b"abc");
        let err = get_bytes(&mut data.as_slice(), 1 << 30).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        let mut data = 3_u64.to_le_bytes().to_vec();
        data.extend_from_slice(b"abc");
        assert_eq!(get_bytes(&mut data.as_slice(), 1 << 30).unwrap(), b"abc");
    }
}
