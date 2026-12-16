// Copyright: Ankitects Pty Ltd and contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

use std::path::Path;
use std::path::PathBuf;

use anki_proto::scheduler::RwkvHistoricalReviewIdentity;
use prost::Message;

use super::offline_state;
use super::RwkvOfflineRuntime;
use crate::rwkv::ReviewInput;

pub(super) const CHECKPOINT_MAX_AGE_MILLIS: i64 = 8 * 86_400_000;

pub(super) fn checkpoint_path(state_path: &Path) -> PathBuf {
    state_path.with_extension("rwkv-checkpoint")
}

pub(super) fn read_checkpoint_identity(
    state_path: &Path,
    header: &str,
) -> Option<RwkvHistoricalReviewIdentity> {
    let bytes = offline_state::read_identity(&checkpoint_path(state_path), header).ok()?;
    RwkvHistoricalReviewIdentity::decode(bytes.as_slice())
        .ok()
        .filter(|identity| identity.review_count > 0)
}

pub(super) fn end_chunk_at(reviews: &mut Vec<Vec<ReviewInput>>, mut at: usize) {
    for index in 0..reviews.len() {
        let len = reviews[index].len();
        if at < len {
            if at > 0 {
                let tail = reviews[index].split_off(at);
                reviews.insert(index + 1, tail);
            }
            return;
        }
        at -= len;
    }
}

impl RwkvOfflineRuntime {
    pub(super) fn restore_checkpoint(
        &mut self,
        state_path: &Path,
        expected: &RwkvHistoricalReviewIdentity,
    ) -> std::io::Result<()> {
        let header = offline_state::header(&self.model)?;
        self.inference.reset_warm_up_state();
        let path = checkpoint_path(state_path);
        let identity = offline_state::read(&path, &header, &mut self.inference)?;
        if identity != expected.encode_to_vec() {
            return Err(std::io::Error::other("RWKV checkpoint changed while building"));
        }
        if let Some(calibration) = &mut self.calibration {
            calibration
                .predictions
                .retain(|(review_id, _)| *review_id <= expected.last_review_id);
        }
        self.identity = Some(expected.clone());
        self.saved_review_count = None;
        self.checked_at_mod = None;
        self.state_changed();
        Ok(())
    }

    pub(super) fn save_checkpoint(
        &mut self,
        state_path: &Path,
        identity: RwkvHistoricalReviewIdentity,
    ) {
        let header = match offline_state::header(&self.model) {
            Ok(header) => header,
            Err(err) => return tracing::warn!(?err, "RWKV checkpoint not saved"),
        };
        let state = self.inference.state_snapshot();
        let path = checkpoint_path(state_path);
        self.finish_saving();
        self.saving = Some(std::thread::spawn(move || {
            match offline_state::write(&path, &header, &identity.encode_to_vec(), &state) {
                Ok(()) => {
                    tracing::info!(review_count = identity.review_count, "RWKV checkpoint saved")
                }
                Err(err) => tracing::warn!(?err, "RWKV checkpoint not saved"),
            }
        }));
    }
}
