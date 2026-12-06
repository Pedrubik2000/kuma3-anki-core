// Copyright: Ankitects Pty Ltd and contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

use std::fs;
use std::io;
use std::path::PathBuf;

use crate::rwkv;
use crate::rwkv::alternate as rwkv_small;
use crate::rwkv::ReviewInput;
use crate::rwkv::StatePrecision;

pub(super) enum Engine {
    Big(rwkv::RwkvInference),
    Small(rwkv_small::RwkvInference),
    Pair {
        curve: Box<Engine>,
        instant: Box<Engine>,
    },
}

pub(super) enum Snapshot {
    Big(rwkv::RwkvStateSnapshot),
    Small(rwkv_small::RwkvStateSnapshot),
    Pair(Box<Snapshot>, Box<Snapshot>, Vec<u8>),
}

fn is_small_model(weights: &[u8]) -> bool {
    weights.windows(12).any(|name| name == b"gru_w_weight")
}

fn small_precision(precision: StatePrecision) -> rwkv_small::StatePrecision {
    match precision {
        StatePrecision::F32 => rwkv_small::StatePrecision::F32,
        StatePrecision::Int8 => rwkv_small::StatePrecision::Int8,
        StatePrecision::Int4 => rwkv_small::StatePrecision::Int4,
        StatePrecision::Int4CardsInt8Notes => rwkv_small::StatePrecision::Int4CardsInt8Notes,
        StatePrecision::Int8Compact => rwkv_small::StatePrecision::Int8Compact,
        StatePrecision::Int4Compact => rwkv_small::StatePrecision::Int4Compact,
        StatePrecision::CompactCardsInt8 => rwkv_small::StatePrecision::CompactCardsInt8,
        StatePrecision::CompactCardsInt4 => rwkv_small::StatePrecision::CompactCardsInt4,
        StatePrecision::LowRankInt8(ranks) => {
            rwkv_small::StatePrecision::LowRankInt8(small_ranks(ranks))
        }
        StatePrecision::LowRankInt6(ranks) => {
            rwkv_small::StatePrecision::LowRankInt6(small_ranks(ranks))
        }
        StatePrecision::CompactLowRank(ranks) => {
            rwkv_small::StatePrecision::CompactLowRank(small_ranks(ranks))
        }
        StatePrecision::CompactLowRankInt6(ranks) => {
            rwkv_small::StatePrecision::CompactLowRankInt6(small_ranks(ranks))
        }
        StatePrecision::CompactLowRankBySize(ranks) => {
            rwkv_small::StatePrecision::CompactLowRankBySize(small_ranks(ranks))
        }
    }
}

fn small_ranks(ranks: crate::rwkv::RankSchedule) -> rwkv_small::RankSchedule {
    rwkv_small::RankSchedule {
        low: ranks.low,
        switch: ranks.switch,
        high: ranks.high,
    }
}

fn small_inputs(inputs: Vec<ReviewInput>) -> Vec<rwkv_small::ReviewInput> {
    inputs
        .into_iter()
        .map(|input| {
            let ReviewInput {
                card_id,
                note_id,
                deck_id,
                preset_id,
                is_query,
                ease,
                duration_millis,
                card_type,
                day_offset,
                current_elapsed_days,
                current_elapsed_seconds,
                target_retentions,
                enforce_grade_order,
                show_millis,
            } = input;
            rwkv_small::ReviewInput {
                card_id,
                note_id,
                deck_id,
                preset_id,
                is_query,
                ease,
                duration_millis,
                card_type,
                day_offset,
                current_elapsed_days,
                current_elapsed_seconds,
                target_retentions,
                enforce_grade_order,
                show_millis,
            }
        })
        .collect()
}

fn instant_ensemble_weight(curve: &Engine, instant: &Engine) -> Option<f64> {
    let six_layer = |engine: &Engine| matches!(engine, Engine::Small(engine) if engine.module_layers() == [1, 2, 1, 1, 1]);
    (six_layer(curve) && six_layer(instant)).then_some(rwkv::TINY_INSTANT_ENSEMBLE_WEIGHT)
}

fn mismatched_pair() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        "RWKV paired models returned different predictions",
    )
}

impl Engine {
    pub(super) fn load_with_precision(
        path: PathBuf,
        target_retention: f32,
        max_interval_days: u32,
        precision: StatePrecision,
        leak_free_inputs: bool,
    ) -> io::Result<Self> {
        Ok(if is_small_model(&fs::read(&path)?) {
            let engine = rwkv_small::RwkvInference::load_with_precision(
                path,
                target_retention,
                max_interval_days,
                small_precision(precision),
            )?;
            let engine = if leak_free_inputs {
                engine.with_leak_free_inputs()?
            } else {
                engine
            };
            Self::Small(engine)
        } else {
            let engine = rwkv::RwkvInference::load_with_precision(
                path,
                target_retention,
                max_interval_days,
                precision,
            )?;
            Self::Big(if leak_free_inputs {
                engine.with_leak_free_inputs()?
            } else {
                engine
            })
        })
    }

    pub(super) fn load_pair(
        curve: PathBuf,
        instant: PathBuf,
        target_retention: f32,
        max_interval_days: u32,
        precision: StatePrecision,
        leak_free_inputs: bool,
    ) -> io::Result<Self> {
        let load = |path| {
            Self::load_with_precision(
                path,
                target_retention,
                max_interval_days,
                precision,
                leak_free_inputs,
            )
            .map(Box::new)
        };
        Ok(Self::Pair {
            curve: load(curve)?,
            instant: load(instant)?,
        })
    }

    pub(super) fn cache_state(&self) -> Vec<u8> {
        match self {
            Self::Big(engine) => engine.cache_state(),
            Self::Small(engine) => engine.cache_state(),
            Self::Pair { curve, instant } => {
                rwkv::paired::join_cache(&curve.cache_state(), &instant.cache_state())
            }
        }
    }

    pub(super) fn restore_cache_state(&mut self, bytes: &[u8]) -> io::Result<()> {
        match self {
            Self::Big(engine) => engine.restore_cache_state(bytes),
            Self::Small(engine) => engine.restore_cache_state(bytes),
            Self::Pair { curve, instant } => {
                let (curve_bytes, instant_bytes) = rwkv::paired::split_cache(bytes)?;
                curve.restore_cache_state(curve_bytes)?;
                instant.restore_cache_state(instant_bytes)
            }
        }
    }

    pub(super) fn reset_warm_up_state(&mut self) {
        match self {
            Self::Big(engine) => engine.reset_warm_up_state(),
            Self::Small(engine) => engine.reset_warm_up_state(),
            Self::Pair { curve, instant } => {
                curve.reset_warm_up_state();
                instant.reset_warm_up_state();
            }
        }
    }

    pub(super) fn read_warm_up_states(&mut self, input: &mut impl io::Read) -> io::Result<()> {
        match self {
            Self::Big(engine) => engine.read_warm_up_states(input),
            Self::Small(engine) => engine.read_warm_up_states(input),
            Self::Pair { curve, instant } => {
                curve.read_warm_up_states(input)?;
                instant.read_warm_up_states(input)
            }
        }
    }

    pub(super) fn state_snapshot(&self) -> Snapshot {
        match self {
            Self::Big(engine) => Snapshot::Big(engine.state_snapshot()),
            Self::Small(engine) => Snapshot::Small(engine.state_snapshot()),
            Self::Pair { curve, instant } => {
                let (curve, instant) = (curve.state_snapshot(), instant.state_snapshot());
                let cache = rwkv::paired::join_cache(curve.cache_state(), instant.cache_state());
                Snapshot::Pair(Box::new(curve), Box::new(instant), cache)
            }
        }
    }

    pub(super) fn warm_up_reviews(
        &mut self,
        reviews: Vec<ReviewInput>,
        record_predictions: bool,
    ) -> io::Result<Vec<(usize, f32)>> {
        match self {
            Self::Big(engine) => engine.warm_up_reviews(reviews, record_predictions),
            Self::Small(engine) => {
                engine.warm_up_reviews(small_inputs(reviews), record_predictions)
            }
            Self::Pair { curve, instant } => {
                let weight = instant_ensemble_weight(curve, instant).filter(|_| record_predictions);
                let curve_reviews = reviews.clone();
                let (curve_result, instant_result) = rayon::join(
                    || curve.warm_up_reviews(curve_reviews, weight.is_some()),
                    || instant.warm_up_reviews(reviews, record_predictions),
                );
                let (release, recorded) = (curve_result?, instant_result?);
                let Some(weight) = weight else {
                    return Ok(recorded);
                };
                if recorded.len() != release.len() {
                    return Err(mismatched_pair());
                }
                recorded
                    .into_iter()
                    .zip(release)
                    .map(|((index, instant), (release_index, release))| {
                        if index != release_index {
                            return Err(mismatched_pair());
                        }
                        Ok((index, rwkv::ensemble_instant(weight, instant, release)))
                    })
                    .collect()
            }
        }
    }

    pub(super) fn curve_from_warm_up(
        &mut self,
        input: ReviewInput,
    ) -> io::Result<([Option<f32>; 4], [Option<f32>; 4])> {
        Ok(match self {
            Self::Big(engine) => {
                let state = engine.warm_up_state(&input);
                let out =
                    engine.predict_many(vec![rwkv::ReviewPredictionRequest { input, state }])?;
                out.first().map(|o| (o.intervals, o.s90s))
            }
            Self::Small(engine) => {
                let input = small_inputs(vec![input]).remove(0);
                let state = engine.warm_up_state(&input);
                let out = engine
                    .predict_many(vec![rwkv_small::ReviewPredictionRequest { input, state }])?;
                out.first().map(|o| (o.intervals, o.s90s))
            }
            Self::Pair { curve, .. } => return curve.curve_from_warm_up(input),
        }
        .unwrap_or_default())
    }

    pub(super) fn curve_current_many(
        &mut self,
        inputs: Vec<ReviewInput>,
    ) -> io::Result<Vec<(Option<u32>, Option<f32>)>> {
        Ok(match self {
            Self::Big(engine) => {
                let requests = inputs
                    .into_iter()
                    .map(|input| {
                        let state = engine.warm_up_state(&input);
                        rwkv::ReviewPredictionRequest { input, state }
                    })
                    .collect();
                engine
                    .predict_many(requests)?
                    .into_iter()
                    .map(|o| (o.current_interval, o.current_s90))
                    .collect()
            }
            Self::Small(engine) => {
                let requests = small_inputs(inputs)
                    .into_iter()
                    .map(|input| {
                        let state = engine.warm_up_state(&input);
                        rwkv_small::ReviewPredictionRequest { input, state }
                    })
                    .collect();
                engine
                    .predict_many(requests)?
                    .into_iter()
                    .map(|o| (o.current_interval, o.current_s90))
                    .collect()
            }
            Self::Pair { curve, .. } => curve.curve_current_many(inputs)?,
        })
    }

    pub(super) fn predict_retrievability_many_from_warm_up(
        &mut self,
        inputs: Vec<ReviewInput>,
    ) -> io::Result<Vec<f32>> {
        match self {
            Self::Big(engine) => engine.predict_retrievability_many_from_warm_up(inputs),
            Self::Small(engine) => {
                engine.predict_retrievability_many_from_warm_up(small_inputs(inputs))
            }
            Self::Pair { curve, instant } => {
                let Some(weight) = instant_ensemble_weight(curve, instant) else {
                    return instant.predict_retrievability_many_from_warm_up(inputs);
                };
                let curve_inputs = inputs.clone();
                let (release, recall) = rayon::join(
                    || curve.predict_retrievability_many_from_warm_up(curve_inputs),
                    || instant.predict_retrievability_many_from_warm_up(inputs),
                );
                let (release, recall) = (release?, recall?);
                if recall.len() != release.len() {
                    return Err(mismatched_pair());
                }
                Ok(recall
                    .into_iter()
                    .zip(release)
                    .map(|(instant, release)| rwkv::ensemble_instant(weight, instant, release))
                    .collect())
            }
        }
    }

    pub(super) fn simulate_workload_from_warm_up(
        &self,
        inputs: Vec<rwkv::RwkvWorkloadSimulationInput>,
        config: rwkv::RwkvWorkloadSimulationConfig,
        progress: &mut dyn FnMut(u32, u32) -> io::Result<()>,
    ) -> io::Result<rwkv::RwkvWorkloadSimulationOutput> {
        match self {
            Self::Big(engine) => engine.simulate_workload_from_warm_up(inputs, config, progress),
            Self::Small(engine) => engine.simulate_workload_from_warm_up(inputs, config, progress),
            Self::Pair { curve, .. } => {
                curve.simulate_workload_from_warm_up(inputs, config, progress)
            }
        }
    }

    pub(super) fn compare_workloads_from_warm_up(
        &self,
        inputs: Vec<rwkv::RwkvComparisonCard>,
        config: rwkv::RwkvComparisonConfig,
        progress: &mut dyn FnMut(u32, u32) -> io::Result<()>,
    ) -> io::Result<rwkv::RwkvComparisonOutput> {
        match self {
            Self::Big(engine) => engine.compare_workloads_from_warm_up(inputs, config, progress),
            Self::Small(engine) => engine.compare_workloads_from_warm_up(inputs, config, progress),
            Self::Pair { curve, .. } => {
                curve.compare_workloads_from_warm_up(inputs, config, progress)
            }
        }
    }
}

impl Snapshot {
    pub(super) fn write_warm_up_states(&self, out: &mut impl io::Write) -> io::Result<()> {
        match self {
            Self::Big(state) => state.write_warm_up_states(out),
            Self::Small(state) => state.write_warm_up_states(out),
            Self::Pair(curve, instant, _) => {
                curve.write_warm_up_states(out)?;
                instant.write_warm_up_states(out)
            }
        }
    }

    pub(super) fn cache_state(&self) -> &[u8] {
        match self {
            Self::Big(state) => state.cache_state(),
            Self::Small(state) => state.cache_state(),
            Self::Pair(_, _, cache) => cache,
        }
    }
}

#[cfg(test)]
mod tests {
    use anki_proto::scheduler::RwkvPrepareOfflineRequest;

    use super::*;
    use crate::collection::Collection;

    #[test]
    fn unsupported_offline_model_kind_is_rejected() {
        let mut col = Collection::new();
        let result = col.rwkv_prepare_offline(RwkvPrepareOfflineRequest {
            model_path: "not-opened".into(),
            model_kind: "unknown".into(),
            ..Default::default()
        });
        assert!(result.is_err());
        assert!(col.state.rwkv_offline.is_none());
    }

    fn model_file(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../qt/aqt/rwkv_inference")
            .join(name)
    }

    #[test]
    fn sm72_offline_engine_enables_the_leak_free_rule() {
        let weights = model_file("sm72/weights.f32.bin");
        let predict = |precision, leak_free| {
            let mut engine =
                Engine::load_with_precision(weights.clone(), 0.9, 36_500, precision, leak_free)
                    .unwrap();
            let mut reviews: Vec<_> = (0..14)
                .map(|index| ReviewInput {
                    card_id: 100 + index % 7,
                    note_id: None,
                    deck_id: None,
                    preset_id: None,
                    is_query: false,
                    ease: Some((index % 4 + 1) as u8),
                    duration_millis: Some(1234 + index * 7),
                    card_type: Some(if index < 7 { 0 } else { 2 }),
                    day_offset: Some(1000 + index / 7),
                    current_elapsed_days: Some(index / 7),
                    current_elapsed_seconds: Some(index / 7 * 86_400),
                    target_retentions: [Some(0.9); 4],
                    enforce_grade_order: true,
                    show_millis: None,
                })
                .collect();
            let mut query = reviews[0].clone();
            query.is_query = true;
            query.ease = None;
            query.duration_millis = None;
            engine
                .warm_up_reviews(std::mem::take(&mut reviews), false)
                .unwrap();
            engine
                .predict_retrievability_many_from_warm_up(vec![query])
                .unwrap()[0]
        };
        for precision in [
            StatePrecision::F32,
            StatePrecision::Int8,
            StatePrecision::Int4CardsInt8Notes,
        ] {
            assert_ne!(predict(precision, true), predict(precision, false));
        }
        assert!(Engine::load_with_precision(
            model_file("RWKV_trained_on_5000_10000.bin"),
            0.9,
            36_500,
            StatePrecision::F32,
            true,
        )
        .is_ok());
    }

    fn history() -> (Vec<ReviewInput>, ReviewInput) {
        let reviews: Vec<_> = (0..21)
            .map(|index| ReviewInput {
                card_id: 100 + index % 7,
                note_id: Some(50 + index % 3),
                deck_id: Some(1),
                preset_id: Some(1),
                is_query: false,
                ease: Some((index % 4 + 1) as u8),
                duration_millis: Some(1234 + index * 7),
                card_type: Some(if index < 7 { 0 } else { 2 }),
                day_offset: Some(1000 + index / 7),
                current_elapsed_days: Some(index / 7),
                current_elapsed_seconds: Some(index / 7 * 86_400),
                target_retentions: [Some(0.9); 4],
                enforce_grade_order: true,
                show_millis: None,
            })
            .collect();
        let mut query = reviews[3].clone();
        query.is_query = true;
        query.ease = None;
        query.duration_millis = None;
        query.day_offset = Some(1005);
        query.current_elapsed_days = Some(3);
        query.current_elapsed_seconds = Some(3 * 86_400);
        (reviews, query)
    }

    #[test]
    fn a_pair_is_its_two_models_side_by_side() {
        let load = |file: &str| {
            Engine::load_with_precision(model_file(file), 0.9, 36_500, StatePrecision::Int8, true)
                .unwrap()
        };
        for (two_head, instant_model) in [
            ("sm92/weights.f32.bin", "sm98/weights.f32.bin"),
            ("sm106/weights.f32.bin", "sm101/weights.f32.bin"),
            ("sm118/weights.f32.bin", "sm113/weights.f32.bin"),
            ("sm130th/weights.f32.bin", "sm130io/weights.f32.bin"),
            ("RWKV_trained_on_5000_10000.bin", "sm99/weights.f32.bin"),
        ] {
            let (reviews, query) = history();
            let mut pair = Engine::load_pair(
                model_file(two_head),
                model_file(instant_model),
                0.9,
                36_500,
                StatePrecision::Int8,
                true,
            )
            .unwrap();
            let (mut curve, mut instant) = (load(two_head), load(instant_model));
            let weight = two_head.starts_with("sm130").then_some(0.69);
            assert_eq!(
                instant_ensemble_weight(&curve, &instant),
                weight,
                "{two_head}"
            );
            let blend = |instant: f32, release: f32| match weight {
                Some(weight) => rwkv::ensemble_instant(weight, instant, release),
                None => instant,
            };
            let blended = |instant: Vec<f32>, release: Vec<f32>| -> Vec<f32> {
                assert_eq!(instant.len(), release.len());
                instant
                    .into_iter()
                    .zip(release)
                    .map(|(instant, release)| blend(instant, release))
                    .collect()
            };
            let recorded = pair.warm_up_reviews(reviews.clone(), true).unwrap();
            let release = curve.warm_up_reviews(reviews.clone(), true).unwrap();
            let expected: Vec<_> = instant
                .warm_up_reviews(reviews, true)
                .unwrap()
                .into_iter()
                .zip(release)
                .map(|((index, instant), (_, release))| (index, blend(instant, release)))
                .collect();
            assert!(!recorded.is_empty());
            assert_eq!(recorded, expected, "{two_head}");

            let recall = |engine: &mut Engine| {
                engine
                    .predict_retrievability_many_from_warm_up(vec![query.clone()])
                    .unwrap()
            };
            let intervals = |engine: &mut Engine| engine.curve_from_warm_up(query.clone()).unwrap();
            let (alone, release) = (recall(&mut instant), recall(&mut curve));
            assert_eq!(
                recall(&mut pair),
                blended(alone.clone(), release.clone()),
                "{two_head}"
            );
            assert_ne!(recall(&mut pair), release, "{two_head}");
            if weight.is_some() {
                assert_ne!(recall(&mut pair), alone, "{two_head}");
            }
            assert_eq!(intervals(&mut pair), intervals(&mut curve), "{two_head}");

            let snapshot = pair.state_snapshot();
            let mut bytes = Vec::new();
            snapshot.write_warm_up_states(&mut bytes).unwrap();
            let mut restored = Engine::load_pair(
                model_file(two_head),
                model_file(instant_model),
                0.9,
                36_500,
                StatePrecision::Int8,
                true,
            )
            .unwrap();
            let mut input = bytes.as_slice();
            restored.read_warm_up_states(&mut input).unwrap();
            assert!(input.is_empty());
            restored
                .restore_cache_state(snapshot.cache_state())
                .unwrap();
            let round_trip = |engine: &Engine, file: &str| {
                let snapshot = engine.state_snapshot();
                let mut bytes = Vec::new();
                snapshot.write_warm_up_states(&mut bytes).unwrap();
                let mut restored = load(file);
                restored.read_warm_up_states(&mut bytes.as_slice()).unwrap();
                restored
                    .restore_cache_state(snapshot.cache_state())
                    .unwrap();
                restored
            };
            let mut instant = round_trip(&instant, instant_model);
            let mut curve = round_trip(&curve, two_head);
            let (alone, release) = (recall(&mut instant), recall(&mut curve));
            assert_eq!(recall(&mut restored), blended(alone, release), "{two_head}");
            assert_eq!(
                intervals(&mut restored),
                intervals(&mut curve),
                "{two_head}"
            );
        }
    }
}
