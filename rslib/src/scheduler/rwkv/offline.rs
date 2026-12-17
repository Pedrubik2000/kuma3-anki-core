// Copyright: Ankitects Pty Ltd and contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

use std::fmt;
use std::hash::Hasher;
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::Instant;

use anki_proto::deck_config::deck_config::config::NewCardGatherPriority;
use anki_proto::deck_config::deck_config::config::ReviewCardOrder;
use anki_proto::scheduler::rwkv_historical_review_inputs_response::Review;
use anki_proto::scheduler::rwkv_offline_forecast_response::Card as ForecastCard;
use anki_proto::scheduler::rwkv_review_input_rows_for_cards_response::Row;
use anki_proto::scheduler::RwkvHistoricalReviewIdentity;
use anki_proto::scheduler::RwkvOfflineCalibrationResponse;
use anki_proto::scheduler::RwkvOfflineForecastRequest;
use anki_proto::scheduler::RwkvOfflineForecastResponse;
use anki_proto::scheduler::RwkvOfflineInstantPassProgress;
use anki_proto::scheduler::RwkvOfflineInstantPassStepRequest;
use anki_proto::scheduler::RwkvPrepareOfflineRequest;
use anki_proto::scheduler::RwkvPrepareOfflineResponse;
use anki_proto::scheduler::RwkvReviewInputRowsForCardsRequest;
use prost::Message;
use rusqlite::OptionalExtension;

use super::history::RWKV_COUNTED_REVIEW;
use super::offline_engine::Engine;
use super::offline_state;
use super::*;
use crate::collection::RwkvReviewQueueScoreEntry;
use crate::decks::limits::LimitTreeMap;
use crate::rwkv::ReviewInput;
use crate::rwkv::StatePrecision;
use crate::scheduler::answering::CardAnswer;
use crate::scheduler::fsrs::preset::FsrsPresetOverlay;
use crate::scheduler::fsrs::preset::FSRS_PRESET_OVERLAY_CONFIG_KEY;
use crate::scheduler::states::CardState;
use crate::scheduler::states::FilteredState;
use crate::scheduler::states::NormalState;
use crate::storage::RWKV_HISTORY_RESET_AFTER_SQL;

#[path = "offline_checkpoint.rs"]
mod checkpoint;
#[cfg(test)]
#[path = "offline_checkpoint_tests.rs"]
mod checkpoint_tests;
#[path = "offline_curve_targets.rs"]
mod curve_targets;
#[path = "offline_deck_counts.rs"]
mod deck_counts;
#[cfg(test)]
#[path = "offline_review_kind_tests.rs"]
mod review_kind_tests;
#[path = "offline_workload.rs"]
mod workload;

const MODEL_TARGET_RETENTION: f32 = 0.9;
const MODEL_MAX_INTERVAL_DAYS: u32 = 36_500;
const DEFAULT_TARGET_RETENTION: f32 = 0.9;
const QUEUE_SCORE_MAX_AGE_SECS: i64 = 30;
const NEAR_TARGET: f32 = 0.02;
const RECENT_ANSWER_SECS: u32 = 24 * 60 * 60;
const FULL_SCORE_MAX_AGE_SECS: i64 = 30 * 60;
const DECK_COUNT_SCORE_MAX_AGE_SECS: i64 = 120;
const DEFAULT_REVIEW_BATCH_SIZE: u32 = 512;
const MIN_REVIEW_BATCH_SIZE: u32 = 64;
const MAX_REVIEW_BATCH_SIZE: u32 = 8192;
const SAVE_STATE_AFTER_REVIEWS: u64 = 200;
const REPLAY_CHUNK_REVIEWS: usize = 65_536;
const FORECAST_SEARCH: &str = "is:review -is:learn -is:suspended -is:buried";

#[derive(Clone, Debug, PartialEq)]
pub(super) struct OfflineModel {
    pub(super) path: PathBuf,
    pub(super) precision: StatePrecision,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct SelectedOfflineModel {
    pub(super) model: OfflineModel,
    pub(super) leak_free_inputs: bool,
    pub(super) instant_path: Option<PathBuf>,
    pub(super) instant_only: bool,
}

impl From<OfflineModel> for SelectedOfflineModel {
    fn from(model: OfflineModel) -> Self {
        Self {
            model,
            leak_free_inputs: false,
            instant_path: None,
            instant_only: false,
        }
    }
}

static REGISTERED_MODEL: Mutex<Option<SelectedOfflineModel>> = Mutex::new(None);

fn registered_model() -> Option<SelectedOfflineModel> {
    REGISTERED_MODEL.lock().unwrap().clone()
}

#[derive(Default)]
struct BuildFailure {
    error: String,
    retried: bool,
    calibration_error: String,
}

impl BuildFailure {
    fn failed(&mut self, error: String, calibration: bool) -> bool {
        if calibration {
            self.calibration_error = error.clone();
        }
        if self.retried {
            self.error = error;
            false
        } else {
            self.retried = true;
            true
        }
    }

    fn succeeded(&mut self) {
        *self = BuildFailure {
            calibration_error: std::mem::take(&mut self.calibration_error),
            ..Default::default()
        };
    }
}

static BUILD_FAILURE: Mutex<BuildFailure> = Mutex::new(BuildFailure {
    error: String::new(),
    retried: false,
    calibration_error: String::new(),
});

fn build_error() -> String {
    BUILD_FAILURE.lock().unwrap().error.clone()
}

fn error_detail(err: &AnkiError) -> String {
    format!("{err:?}").chars().take(200).collect()
}

fn calibration_error() -> String {
    BUILD_FAILURE.lock().unwrap().calibration_error.clone()
}

fn register_model(model: SelectedOfflineModel) {
    *REGISTERED_MODEL.lock().unwrap() = Some(model);
    *BUILD_FAILURE.lock().unwrap() = BuildFailure::default();
}

static REPLAY_DONE: AtomicU64 = AtomicU64::new(0);
static REPLAY_TOTAL: AtomicU64 = AtomicU64::new(0);

#[allow(clippy::type_complexity)]
static BUILDING: Mutex<Option<(PathBuf, bool, JoinHandle<Result<Box<RwkvOfflineRuntime>>>)>> =
    Mutex::new(None);

struct HistoryPlan {
    reset: bool,
    reviews: Vec<Vec<ReviewInput>>,
    review_ids: Vec<i64>,
    identity: RwkvHistoricalReviewIdentity,
    collection_mod: TimestampMillis,
    stamp: Option<ReplayStamp>,
    restore: Option<RwkvHistoricalReviewIdentity>,
    checkpoint: Option<RwkvHistoricalReviewIdentity>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct ReplayStamp {
    revlog_rows: u64,
    last_review_id: i64,
    rest: u64,
}

impl ReplayStamp {
    fn appended(self, review_id: i64) -> Self {
        Self {
            revlog_rows: self.revlog_rows + 1,
            last_review_id: self.last_review_id.max(review_id),
            ..self
        }
    }
}

pub(crate) struct RwkvOfflineRuntime {
    model: SelectedOfflineModel,
    inference: Engine,
    initial_cache_state: Vec<u8>,
    identity: Option<RwkvHistoricalReviewIdentity>,
    checked_at_mod: Option<TimestampMillis>,
    checked_stamp: Option<ReplayStamp>,
    generation: u64,
    scopes: HashMap<DeckId, ScopeScores>,
    saved_review_count: Option<u64>,
    saving: Option<std::thread::JoinHandle<()>>,
    curve_predictions: HashMap<CardId, curve_targets::CurvePrediction>,
    calibration: Option<Calibration>,
}

#[derive(Default)]
struct Calibration {
    all: bool,
    from: u64,
    predictions: Vec<(i64, f32)>,
}

impl Drop for RwkvOfflineRuntime {
    fn drop(&mut self) {
        self.finish_saving();
    }
}

impl fmt::Debug for RwkvOfflineRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RwkvOfflineRuntime")
            .field("model", &self.model)
            .field("identity", &self.identity)
            .field("generation", &self.generation)
            .finish_non_exhaustive()
    }
}

struct ScopeScores {
    generation: u64,
    days_elapsed: u32,
    computed_at: TimestampSecs,
    fully_computed_at: TimestampSecs,
    fully_computed_generation: u64,
    cards: Vec<ScoredCard>,
    answered: Vec<CardId>,
    force_refresh: bool,
}

#[cfg(test)]
#[path = "offline_preview_s90_tests.rs"]
mod preview_s90_tests;

#[derive(Clone, Copy)]
struct ScoredCard {
    card_id: CardId,
    deck_id: DeckId,
    retrievability: f32,
    target_retention: Option<f32>,
}

impl RwkvOfflineRuntime {
    fn load(model: impl Into<SelectedOfflineModel>) -> Result<Self> {
        let model = model.into();
        let inference = match &model.instant_path {
            Some(instant) => Engine::load_pair(
                model.model.path.clone(),
                instant.clone(),
                MODEL_TARGET_RETENTION,
                MODEL_MAX_INTERVAL_DAYS,
                model.model.precision,
                model.leak_free_inputs,
            )?,
            None => Engine::load_with_precision(
                model.model.path.clone(),
                MODEL_TARGET_RETENTION,
                MODEL_MAX_INTERVAL_DAYS,
                model.model.precision,
                model.leak_free_inputs,
            )?,
        };
        let initial_cache_state = inference.cache_state();
        Ok(Self {
            model,
            inference,
            initial_cache_state,
            identity: None,
            checked_at_mod: None,
            checked_stamp: None,
            generation: 0,
            scopes: HashMap::new(),
            saved_review_count: None,
            saving: None,
            curve_predictions: HashMap::new(),
            calibration: None,
        })
    }

    fn load_with_saved_state(model: SelectedOfflineModel, path: &Path) -> Result<Self> {
        let mut runtime = Self::load(model)?;
        if path.exists() {
            if let Err(err) = runtime.restore_saved_state(path) {
                tracing::warn!(?err, "saved RWKV offline state not used");
                runtime.reset()?;
            }
        }
        Ok(runtime)
    }

    fn restore_saved_state(&mut self, path: &Path) -> std::io::Result<()> {
        let header = offline_state::header(&self.model)?;
        let identity = offline_state::read(path, &header, &mut self.inference)?;
        let identity = RwkvHistoricalReviewIdentity::decode(identity.as_slice())
            .map_err(std::io::Error::other)?;
        self.saved_review_count = Some(identity.review_count);
        self.calibration = offline_state::read_calibration(
            &calibration_path(path),
            &header,
            &identity.encode_to_vec(),
        )
        .ok()
        .map(|(from, predictions)| Calibration {
            all: from == 0,
            from,
            predictions,
        });
        self.identity = Some(identity);
        self.checked_at_mod = None;
        self.state_changed();
        Ok(())
    }

    fn save_state(&mut self, path: &Path) {
        let Some(identity) = self.identity.clone() else {
            return;
        };
        let header = match offline_state::header(&self.model) {
            Ok(header) => header,
            Err(err) => return tracing::warn!(?err, "RWKV offline state not saved"),
        };
        let state = self.inference.state_snapshot();
        let calibration = self
            .calibration
            .as_ref()
            .map(|calibration| (calibration.from, calibration.predictions.clone()));
        let path = path.to_owned();
        self.saved_review_count = Some(identity.review_count);
        self.finish_saving();
        self.saving = Some(std::thread::spawn(move || {
            let identity = identity.encode_to_vec();
            if let Err(err) = offline_state::write(&path, &header, &identity, &state) {
                tracing::warn!(?err, "RWKV offline state not saved");
            }
            if let Some((from, predictions)) = calibration {
                if let Err(err) = offline_state::write_calibration(
                    &calibration_path(&path),
                    &header,
                    &identity,
                    from,
                    &predictions,
                ) {
                    tracing::warn!(?err, "RWKV calibration not saved");
                }
            }
        }));
    }

    fn finish_saving(&mut self) {
        if let Some(saving) = self.saving.take() {
            let _ = saving.join();
        }
    }

    fn apply_history_plan(&mut self, plan: HistoryPlan, state_path: &Path) -> Result<u64> {
        let replayed = plan.reviews.iter().map(Vec::len).sum::<usize>() as u64;
        if plan.reset {
            self.reset()?;
            if let Some(calibration) = &mut self.calibration {
                let all = calibration.all;
                *calibration = Calibration {
                    all,
                    from: if all { 0 } else { replayed * 7 / 10 },
                    predictions: Vec::new(),
                };
            }
        }
        let mut position = self.identity.as_ref().map_or(0, |id| id.review_count);
        let mut review_ids = plan.review_ids.into_iter();
        let mut checkpoint = plan.checkpoint;
        let mut checkpointed = false;
        let answered: Vec<_> = if plan.reset {
            Vec::new()
        } else {
            plan.reviews
                .iter()
                .flatten()
                .map(|r| CardId(r.card_id))
                .collect()
        };
        self.identity = None;
        REPLAY_DONE.store(0, Ordering::Relaxed);
        REPLAY_TOTAL.store(replayed, Ordering::Relaxed);
        let result = (|| {
            for chunk in plan.reviews.into_iter().filter(|chunk| !chunk.is_empty()) {
                let len = chunk.len() as u64;
                let ids: Vec<i64> = review_ids.by_ref().take(chunk.len()).collect();
                let record = self
                    .calibration
                    .as_ref()
                    .is_some_and(|calibration| position + len > calibration.from);
                let predictions = self.inference.warm_up_reviews(chunk, record)?;
                if let Some(calibration) = &mut self.calibration {
                    for (index, prediction) in predictions {
                        if position + index as u64 >= calibration.from {
                            if let Some(prediction) = valid_probability(prediction) {
                                calibration.predictions.push((ids[index], prediction));
                            }
                        }
                    }
                }
                position += len;
                if checkpoint.as_ref().is_some_and(|c| c.review_count == position) {
                    self.save_checkpoint(state_path, checkpoint.take().unwrap());
                    checkpointed = true;
                }
                REPLAY_DONE.fetch_add(len, Ordering::Relaxed);
                if len == REPLAY_CHUNK_REVIEWS as u64 {
                    release_freed_memory();
                }
            }
            Ok::<_, AnkiError>(())
        })();
        REPLAY_TOTAL.store(0, Ordering::Relaxed);
        result?;
        if let Some(calibration) = self.calibration.as_mut().filter(|_| plan.reset) {
            calibration.predictions.sort_unstable_by_key(|(id, _)| *id);
        }
        if replayed >= REPLAY_CHUNK_REVIEWS as u64 {
            release_freed_memory();
        }
        let review_count = plan.identity.review_count;
        self.identity = Some(plan.identity);
        self.checked_at_mod = Some(plan.collection_mod);
        self.checked_stamp = plan.stamp;
        if plan.reset {
            self.state_changed();
        } else {
            self.generation += 1;
            for scope in self.scopes.values_mut() {
                scope.answered.extend(&answered);
            }
        }
        let unsaved = match self.saved_review_count {
            Some(saved) if !plan.reset && !checkpointed => review_count.saturating_sub(saved),
            _ => u64::MAX,
        };
        if unsaved >= SAVE_STATE_AFTER_REVIEWS {
            self.save_state(state_path);
        }
        Ok(replayed)
    }

    fn reset(&mut self) -> Result<()> {
        self.inference.reset_warm_up_state();
        self.inference
            .restore_cache_state(&self.initial_cache_state)?;
        self.identity = None;
        self.saved_review_count = None;
        self.state_changed();
        Ok(())
    }

    fn state_changed(&mut self) {
        self.generation += 1;
        self.scopes.clear();
    }
}

fn is_below(name: &str, scope: &Deck) -> bool {
    name.strip_prefix(scope.name.as_native_str())
        .is_some_and(|rest| rest.starts_with('\x1f'))
}

fn release_freed_memory() {
    #[cfg(target_os = "android")]
    {
        use std::ffi::c_char;
        use std::ffi::c_void;
        extern "C" {
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }
        const M_PURGE: i32 = -101;
        unsafe {
            let mallopt = dlsym(std::ptr::null_mut(), c"mallopt".as_ptr());
            if !mallopt.is_null() {
                let mallopt: extern "C" fn(i32, i32) -> i32 = std::mem::transmute(mallopt);
                mallopt(M_PURGE, 0);
            }
        }
    }
    crate::rwkv::release_free_memory_to_os();
}

fn history_plan(
    history: RwkvHistoricalReviews,
    collection_mod: TimestampMillis,
    stamp: Option<ReplayStamp>,
    saved_checkpoint: Option<RwkvHistoricalReviewIdentity>,
) -> Result<Option<HistoryPlan>> {
    let expected = history.input.expected_identity.clone();
    let mut reviews: Vec<Vec<ReviewInput>> = Vec::new();
    let mut review_ids = Vec::new();
    let mut total = 0;
    let mut checkpoint = None;
    let mut saved_checkpoint_matches = false;
    let fingerprint = history.walk(|review, hash, is_checkpoint| {
        if total % REPLAY_CHUNK_REVIEWS == 0 {
            reviews.push(Vec::with_capacity(REPLAY_CHUNK_REVIEWS));
        }
        total += 1;
        let review = super::history::historical_review(&review);
        let saved_count = saved_checkpoint.as_ref().map(|c| c.review_count);
        if is_checkpoint || saved_count == Some(total as u64) {
            let identity = RwkvHistoricalReviewIdentity {
                last_review_id: review.review_id,
                review_count: total as u64,
                history_hash: rwkv_history_hash_hex(hash),
            };
            if saved_checkpoint.as_ref() == Some(&identity) {
                saved_checkpoint_matches = true;
            }
            if is_checkpoint {
                checkpoint = Some(identity);
            }
        }
        review_ids.push(review.review_id);
        reviews.last_mut().unwrap().push(answered_input(&review))
    })?;
    if fingerprint.history_is_valid {
        return Ok(None);
    }
    let mut kept = match expected {
        Some(identity) if fingerprint.history_prefix_is_valid => identity.review_count as usize,
        _ => 0,
    };
    let restore = saved_checkpoint.filter(|_| kept == 0 && saved_checkpoint_matches);
    if let Some(restore) = &restore {
        kept = restore.review_count as usize;
    }
    if kept > total {
        kept = 0;
    }
    reviews.drain(..kept / REPLAY_CHUNK_REVIEWS);
    if let Some(first) = reviews.first_mut() {
        first.drain(..kept % REPLAY_CHUNK_REVIEWS);
    }
    review_ids.drain(..kept);
    let checkpoint = checkpoint.filter(|c| c.review_count as usize > kept);
    if let Some(checkpoint) = &checkpoint {
        checkpoint::end_chunk_at(&mut reviews, checkpoint.review_count as usize - kept);
    }
    Ok(Some(HistoryPlan {
        reset: kept == 0,
        restore,
        checkpoint,
        reviews,
        review_ids,
        identity: RwkvHistoricalReviewIdentity {
            last_review_id: fingerprint.last_review_id,
            review_count: fingerprint.review_count,
            history_hash: fingerprint.history_hash,
        },
        collection_mod,
        stamp,
    }))
}

fn answered_input(review: &Review) -> ReviewInput {
    ReviewInput {
        card_id: review.card_id,
        note_id: Some(review.note_id),
        deck_id: Some(review.deck_id),
        preset_id: Some(review.preset_id),
        is_query: false,
        ease: Some(review.ease as u8),
        duration_millis: Some(review.duration_millis),
        card_type: Some(review.card_type),
        day_offset: Some(review.day_offset),
        current_elapsed_days: Some(review.elapsed_days),
        current_elapsed_seconds: Some(review.elapsed_seconds),
        target_retentions: [None; 4],
        enforce_grade_order: true,
        show_millis: None,
    }
}

fn forecast_input(mut query: ReviewInput, secs: i64, days: i64) -> ReviewInput {
    if secs != 0 {
        query.current_elapsed_seconds = query.current_elapsed_seconds.map(|s| s + secs);
        query.current_elapsed_days = query.current_elapsed_days.map(|d| d + days);
        query.day_offset = query.day_offset.map(|d| d + days);
    }
    query
}

fn valid_probability(value: f32) -> Option<f32> {
    (value.is_finite() && (0.0..=1.0).contains(&value)).then_some(value)
}

fn score_rows(runtime: &mut RwkvOfflineRuntime, rows: &[Row]) -> Result<Vec<ScoredCard>> {
    let inputs: Vec<_> = rows.iter().map(query_input).collect();
    let retrievabilities = runtime
        .inference
        .predict_retrievability_many_from_warm_up(inputs)?;
    Ok(rows
        .iter()
        .zip(retrievabilities)
        .filter_map(|(row, retrievability)| {
            Some(ScoredCard {
                card_id: CardId(row.card_id),
                deck_id: DeckId(row.deck_id),
                retrievability: valid_probability(retrievability)?,
                target_retention: valid_probability(row.target_retention),
            })
        })
        .collect())
}

fn split_near_target(
    previous: &[ScoredCard],
    answered: &[CardId],
    rows: Vec<Row>,
) -> (Vec<ScoredCard>, Vec<Row>) {
    let previous: HashMap<_, _> = previous.iter().map(|card| (card.card_id, *card)).collect();
    let answered: HashSet<_> = answered.iter().copied().collect();
    let mut keep = Vec::with_capacity(rows.len());
    let mut rescore = Vec::new();
    for row in rows {
        match previous.get(&CardId(row.card_id)) {
            Some(card)
                if !answered.contains(&card.card_id)
                    && row
                        .current_elapsed_seconds
                        .is_none_or(|secs| secs >= RECENT_ANSWER_SECS)
                    && (card.retrievability
                        - card.target_retention.unwrap_or(DEFAULT_TARGET_RETENTION))
                    .abs()
                        >= NEAR_TARGET =>
            {
                keep.push(*card)
            }
            _ => rescore.push(row),
        }
    }
    (keep, rescore)
}

fn query_input(row: &Row) -> ReviewInput {
    let target = valid_probability(row.target_retention).unwrap_or(DEFAULT_TARGET_RETENTION);
    let card_type = if row.current_state_kind == "filtered" {
        4
    } else {
        match row.current_normal_state_kind.as_str() {
            "new" => 0,
            "learning" => 1,
            "review" => 2,
            "relearning" => 3,
            _ => row.card_type as i64,
        }
    };
    ReviewInput {
        card_id: row.card_id,
        note_id: Some(row.note_id),
        deck_id: Some(row.deck_id),
        preset_id: super::rwkv_stable_preset_id_from_string(&row.preset_id),
        is_query: true,
        ease: None,
        duration_millis: None,
        card_type: Some(card_type),
        day_offset: Some(row.day_offset as i64),
        current_elapsed_days: row.current_elapsed_days.map(i64::from),
        current_elapsed_seconds: row.current_elapsed_seconds.map(i64::from),
        target_retentions: [Some(target); 4],
        enforce_grade_order: row.enforce_grade_order.unwrap_or(true),
        show_millis: None,
    }
}

impl Collection {
    pub(crate) fn invalidate_rwkv_offline_targets(&mut self) {
        if let Some(runtime) = self.state.rwkv_offline.as_mut() {
            runtime.scopes.clear();
            runtime.curve_predictions.clear();
        }
        self.state.rwkv_retrievability_scores = None;
        self.state.rwkv_count_cards.clear();
        self.state.addon_retention_populations.clear();
        self.invalidate_rwkv_review_queue();
    }

    pub(crate) fn rwkv_prepare_offline(
        &mut self,
        input: RwkvPrepareOfflineRequest,
    ) -> Result<RwkvPrepareOfflineResponse> {
        require!(!input.model_path.is_empty(), "missing RWKV model path");
        require!(
            input.model_kind.is_empty() || input.model_kind == "sm72",
            "unsupported RWKV offline model kind"
        );
        let (mut path, mut instant_path) = (PathBuf::from(input.model_path), None);
        let mut instant_only = false;
        if !input.instant_model_path.is_empty() {
            let configs = self.storage.all_deck_config()?;
            let curve = configs.iter().any(|c| c.inner.rwkv_review_enabled);
            let instant = configs
                .iter()
                .any(|c| c.inner.rwkv_review_instant_order_enabled);
            match (curve, instant) {
                (true, true) if !input.single_model => {
                    instant_path = Some(PathBuf::from(input.instant_model_path))
                }
                (false, true) => {
                    path = PathBuf::from(input.instant_model_path);
                    instant_only = true;
                }
                _ => {}
            }
            tracing::info!(curve, instant, single = input.single_model, model = ?path, instant_model = ?instant_path, "RWKV offline models");
        }
        let model = SelectedOfflineModel {
            leak_free_inputs: input.model_kind == "sm72",
            instant_path,
            instant_only,
            model: OfflineModel {
                path,
                precision: match input.state_precision.as_str() {
                    "" => StatePrecision::Int8,
                    "int4" => StatePrecision::Int4CardsInt8Notes,
                    other => StatePrecision::parse(other)?,
                },
            },
        };
        let mut runtime = match self.state.rwkv_offline.take() {
            Some(runtime) if runtime.model == model => runtime,
            _ => {
                register_model(model.clone());
                let reviews_replayed = self.rwkv_offline_start_build(model, None)?;
                return Ok(RwkvPrepareOfflineResponse { reviews_replayed });
            }
        };
        let reviews_replayed = self.rwkv_offline_sync_history(&mut runtime)?;
        if reviews_replayed > 0 {
            self.invalidate_rwkv_review_queue();
        }
        register_model(runtime.model.clone());
        self.state.rwkv_offline = Some(runtime);
        Ok(RwkvPrepareOfflineResponse { reviews_replayed })
    }

    pub(crate) fn rwkv_offline_instant_pass_step(
        &mut self,
        input: RwkvOfflineInstantPassStepRequest,
    ) -> Result<RwkvOfflineInstantPassProgress> {
        if self.state.rwkv_offline.is_none() {
            self.state.rwkv_offline = self.rwkv_offline_take_built();
        }
        let Some(mut runtime) = self.state.rwkv_offline.take() else {
            self.rwkv_offline_ensure_build();
            return Ok(RwkvOfflineInstantPassProgress {
                replay_done: REPLAY_DONE.load(Ordering::Relaxed),
                replay_total: REPLAY_TOTAL.load(Ordering::Relaxed),
                build_error: build_error(),
                ..Default::default()
            });
        };
        let started = Instant::now();
        let rebuild = input.restart && !input.status_only;
        let mut reviews_replayed = 0;
        let result = (|| {
            if rebuild {
                runtime.reset()?;
                runtime.checked_at_mod = None;
            }
            reviews_replayed = self.rwkv_offline_sync_history(&mut runtime)?;
            if input.status_only {
                let scopes = self.rwkv_offline_instant_scopes()?;
                return Ok(scopes
                    .iter()
                    .filter_map(|scope| runtime.scopes.get(&scope.id))
                    .map(|scores| scores.cards.len())
                    .sum());
            }
            self.rwkv_offline_install_deck_count_scores_inner(&mut runtime, 0)
        })();
        let reviews_absorbed = runtime
            .identity
            .as_ref()
            .map_or(0, |identity| identity.review_count);
        if runtime.identity.is_some() {
            self.state.rwkv_offline = Some(runtime);
        }
        if rebuild {
            self.invalidate_rwkv_review_queue();
        }
        if self.state.rwkv_offline.is_none() {
            if let Err(err) = &result {
                tracing::info!(?err, "RWKV runtime dropped; rebuilding");
            }
            return Ok(RwkvOfflineInstantPassProgress {
                replay_done: REPLAY_DONE.load(Ordering::Relaxed),
                replay_total: REPLAY_TOTAL.load(Ordering::Relaxed),
                build_error: build_error(),
                ..Default::default()
            });
        }
        let scored = result? as u32;
        Ok(RwkvOfflineInstantPassProgress {
            available: true,
            scored,
            step_micros: started.elapsed().as_micros() as u64,
            reviews_absorbed,
            reviews_replayed,
            ..Default::default()
        })
    }

    pub(crate) fn rwkv_offline_calibration(
        &mut self,
        review_ids: Vec<i64>,
        all: bool,
        check_only: bool,
    ) -> Result<RwkvOfflineCalibrationResponse> {
        let mut out = RwkvOfflineCalibrationResponse::default();
        if self.state.rwkv_offline.is_none() {
            self.state.rwkv_offline = self.rwkv_offline_take_built();
        }
        let Some(mut runtime) = self.state.rwkv_offline.take() else {
            out.replay_done = REPLAY_DONE.load(Ordering::Relaxed);
            out.replay_total = REPLAY_TOTAL.load(Ordering::Relaxed);
            let calibration_error = calibration_error();
            out.computing = registered_model().is_some()
                && build_error().is_empty()
                && calibration_error.is_empty();
            out.build_error = if calibration_error.is_empty() {
                build_error()
            } else {
                calibration_error
            };
            return Ok(out);
        };
        if runtime
            .calibration
            .as_ref()
            .is_none_or(|calibration| all && !calibration.all)
        {
            out.build_error = calibration_error();
            if check_only || !out.build_error.is_empty() {
                self.state.rwkv_offline = Some(runtime);
                return Ok(out);
            }
            let model = runtime.model.clone();
            drop(runtime);
            release_freed_memory();
            self.invalidate_rwkv_review_queue();
            out.replay_total = self.rwkv_offline_start_build(model, Some(all))?;
            out.computing = true;
            out.started = true;
            return Ok(out);
        }
        if let Err(err) = self.rwkv_offline_sync_history(&mut runtime) {
            tracing::warn!(?err, "RWKV calibration not read");
            out.computing = true;
        } else if let Some(calibration) = &runtime.calibration {
            out.available = true;
            for review_id in review_ids {
                if let Ok(index) = calibration
                    .predictions
                    .binary_search_by_key(&review_id, |(id, _)| *id)
                {
                    out.review_ids.push(review_id);
                    out.predictions.push(calibration.predictions[index].1);
                }
            }
        }
        if runtime.identity.is_some() {
            self.state.rwkv_offline = Some(runtime);
        }
        Ok(out)
    }

    pub(crate) fn rwkv_offline_forecast(
        &mut self,
        input: RwkvOfflineForecastRequest,
    ) -> Result<RwkvOfflineForecastResponse> {
        let mut out = RwkvOfflineForecastResponse::default();
        if !self.rwkv_offline_enabled() {
            return Ok(out);
        }
        let ok = self.with_rwkv_offline_runtime("forecast", |col, runtime| {
            col.rwkv_offline_forecast_inner(runtime, &input, &mut out)
        });
        require!(ok, "RWKV forecast failed");
        out.available = self.state.rwkv_offline.is_some();
        out.build_error = build_error();
        self.rwkv_offline_forecast_minimums(&input, &mut out)?;
        Ok(out)
    }

    fn rwkv_offline_forecast_minimums(
        &mut self,
        input: &RwkvOfflineForecastRequest,
        out: &mut RwkvOfflineForecastResponse,
    ) -> Result<()> {
        let mut decks = Vec::new();
        for scope in self.rwkv_offline_instant_scopes()? {
            decks.extend(self.storage.deck_with_children(scope.id)?);
        }
        self.state.rwkv_count_cards.clear();
        let _ = self.deck_tree(Some(TimestampSecs::now()))?;
        let counted = std::mem::take(&mut self.state.rwkv_count_cards);
        for card in &mut out.cards {
            if let Some(own) = counted.get(&DeckId(card.deck_id)) {
                card.minimum_today = own.minimum.contains(&CardId(card.card_id));
                card.waiting = own.waiting.contains(&CardId(card.card_id));
            }
        }

        let Some(at) = input.offsets_secs.iter().position(|&secs| secs < 0) else {
            return Ok(());
        };
        let configs = self.storage.get_deck_config_map()?;
        let tomorrow = self.timing_today()?.days_elapsed + 1;
        let mut total = out
            .cards
            .iter()
            .filter(|card| card.recall[at] < card.target_retention)
            .count() as u32;
        for deck in decks {
            let own = deck.id;
            let mut tree = self.storage.child_decks(&deck)?;
            tree.insert(0, deck);
            let mut minimums = LimitTreeMap::build(&tree, &configs, tomorrow, false, own);
            let ids: HashSet<_> = tree.iter().map(|deck| deck.id.0).collect();
            let mut not_due = Vec::new();
            for card in out.cards.iter().filter(|card| ids.contains(&card.deck_id)) {
                if card.recall[at] < card.target_retention {
                    minimums.reserve_rwkv_reviews_if_present(DeckId(card.deck_id), 1);
                } else {
                    not_due.push((card.recall[at], card.card_id, DeckId(card.deck_id)));
                }
            }
            not_due.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut selected = HashSet::new();
            for depth in minimums.rwkv_review_minimum_depths() {
                for &(_, card_id, deck_id) in &not_due {
                    if selected.contains(&card_id)
                        || !minimums
                            .rwkv_review_minimum_remaining_at_depth(deck_id, depth)
                            .unwrap_or(false)
                        || minimums.reserve_counted_rwkv_reviews(deck_id, 1)? == 0
                    {
                        continue;
                    }
                    selected.insert(card_id);
                    total += u32::from(deck_id == own);
                }
            }
        }
        out.rollover_with_minimum = Some(total);
        Ok(())
    }

    fn rwkv_offline_forecast_inner(
        &mut self,
        runtime: &mut RwkvOfflineRuntime,
        input: &RwkvOfflineForecastRequest,
        out: &mut RwkvOfflineForecastResponse,
    ) -> Result<()> {
        self.rwkv_offline_sync_history(runtime)?;
        let search = if input.search.is_empty() {
            FORECAST_SEARCH.to_string()
        } else {
            input.search.clone()
        };
        let rows = self
            .rwkv_review_input_rows_for_search(RwkvReviewInputRowsForSearchRequest {
                search,
                ..Default::default()
            })?
            .rows;
        let now = TimestampSecs::now().0;
        let cutoff = self.timing_today()?.next_day_at.0;
        let offsets: Vec<i64> = input
            .offsets_secs
            .iter()
            .map(|&secs| {
                if secs < 0 {
                    (cutoff - now).max(1)
                } else {
                    secs
                }
            })
            .collect();
        let base: Vec<_> = rows.iter().map(query_input).collect();
        let mut recall = vec![Vec::with_capacity(offsets.len()); rows.len()];
        for &secs in &offsets {
            let at = now + secs;
            let days = if at < cutoff - 1 {
                0
            } else {
                1 + (at - cutoff).max(0) / 86_400
            };
            let shifted = base
                .iter()
                .cloned()
                .map(|query| forecast_input(query, secs, days))
                .collect();
            let scores = runtime
                .inference
                .predict_retrievability_many_from_warm_up(shifted)?;
            for (card, score) in recall.iter_mut().zip(scores) {
                card.push(score);
            }
        }
        out.cards = rows
            .iter()
            .zip(recall)
            .filter_map(|(row, recall)| {
                if recall.iter().any(|r| valid_probability(*r).is_none()) {
                    return None;
                }
                Some(ForecastCard {
                    card_id: row.card_id,
                    deck_id: row.deck_id,
                    target_retention: valid_probability(row.target_retention)?,
                    recall,
                    minimum_today: false,
                    waiting: false,
                })
            })
            .collect();
        Ok(())
    }

    pub(crate) fn rwkv_offline_before_queue_build(&mut self, deck_id: DeckId) {
        let scored = self.with_rwkv_offline_runtime("queue build", |col, runtime| {
            let deck = col.storage.get_deck(deck_id)?;
            let Some(deck) =
                deck.filter(|_| matches!(col.rwkv_offline_deck_uses_instant(deck_id), Ok(true)))
            else {
                return col.set_rwkv_review_queue_score_entries(deck_id, HashMap::new());
            };
            let started = Instant::now();
            col.rwkv_offline_sync_history(runtime)?;
            let synced = started.elapsed().as_millis() as u64;
            let scope = col
                .rwkv_offline_shared_scope(&deck)?
                .unwrap_or_else(|| deck.clone());
            let max_age = col.rwkv_offline_queue_score_max_age()?;
            let mut cards = col.rwkv_offline_scope_scores(runtime, &scope, max_age, true)?;
            if scope.id != deck.id {
                let tree = col.rwkv_offline_deck_tree_ids(&deck)?;
                cards.retain(|card| tree.contains(&card.deck_id));
            }
            let scored = started.elapsed().as_millis() as u64;
            let entries = col.rwkv_offline_score_entries(&deck, &cards)?;
            tracing::info!(
                synced,
                scored,
                ms = started.elapsed().as_millis() as u64,
                cards = cards.len(),
                "RWKV queue scores"
            );
            col.set_rwkv_review_queue_score_entries(deck_id, entries)
        });
        if !scored && !self.rwkv_offline_build_running() {
            let _ = self.set_rwkv_review_queue_score_entries(deck_id, HashMap::new());
        }
    }

    fn rwkv_offline_build_running(&self) -> bool {
        BUILDING
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|(path, ..)| *path == self.col_path)
    }

    pub(crate) fn rwkv_offline_after_answer(
        &mut self,
        card_id: CardId,
        mod_before: TimestampMillis,
        queue_exhausted: bool,
    ) {
        if !self.rwkv_offline_enabled() {
            return;
        }
        if let Some(mut runtime) = self.state.rwkv_offline.take() {
            let started = Instant::now();
            match self.rwkv_offline_absorb_answer(&mut runtime, card_id, mod_before) {
                Ok(absorbed) => tracing::info!(
                    absorbed,
                    ms = started.elapsed().as_millis() as u64,
                    "RWKV answer"
                ),
                Err(err) => tracing::warn!(?err, "RWKV answer not absorbed"),
            }
            self.state.rwkv_offline = Some(runtime);
        }
        let deck_id = self.get_current_deck_id();
        if matches!(self.rwkv_offline_deck_uses_instant(deck_id), Ok(true)) {
            let started = Instant::now();
            let mut refresh_due = false;
            let mut scored_answer = false;
            let patched = self.with_rwkv_offline_runtime("answer score", |col, runtime| {
                let Some(deck) = col.storage.get_deck(deck_id)? else {
                    return Ok(());
                };
                col.rwkv_offline_sync_history(runtime)?;
                let rows = col
                    .rwkv_review_input_rows_for_cards(RwkvReviewInputRowsForCardsRequest {
                        card_ids: vec![card_id.0],
                        include_new_cards: true,
                        ..Default::default()
                    })?
                    .rows;
                let scored = score_rows(runtime, &rows)?;
                let entry = col
                    .rwkv_offline_score_entries(&deck, &scored)?
                    .remove(&card_id);
                let intervening = col.rwkv_offline_intervening_reviews(&deck)?;
                col.patch_answered_card_rwkv_review_queue_score_entry(deck_id, card_id, entry)?;
                scored_answer = true;
                col.update_rwkv_review_queue_intervening_reviews(deck_id, intervening)?;
                let scope = col.rwkv_offline_shared_scope(&deck)?.unwrap_or(deck);
                let interval = col
                    .rwkv_offline_deck_config(scope.id)?
                    .map_or(1, |c| c.inner.rwkv_review_refresh_interval.max(1));
                if let Some(scores) = runtime.scopes.get_mut(&scope.id) {
                    if queue_exhausted && !scores.answered.is_empty() {
                        scores.force_refresh = true;
                    }
                    refresh_due =
                        scores.force_refresh || scores.answered.len() >= interval as usize;
                }
                Ok(())
            });
            if !scored_answer {
                if let Err(err) =
                    self.patch_answered_card_rwkv_review_queue_score_entry(deck_id, card_id, None)
                {
                    tracing::warn!(?err, "RWKV answered card's old score not dropped");
                }
            }
            tracing::info!(
                patched,
                scored_answer,
                refresh_due,
                ms = started.elapsed().as_millis() as u64,
                "RWKV answer score"
            );
            if !patched || refresh_due {
                self.invalidate_rwkv_review_queue();
            }
        }
    }

    pub(crate) fn rwkv_offline_answer_review_kind(
        &mut self,
        card_id: CardId,
        current_state: &CardState,
        next_state: &CardState,
        config_active: bool,
        answered_at: TimestampMillis,
        timing: &SchedTimingToday,
    ) -> Result<Option<u32>> {
        if !self.rwkv_offline_enabled() || !config_active {
            return Ok(None);
        }
        let kind = match current_state {
            CardState::Normal(NormalState::New(_) | NormalState::Learning(_)) => 0,
            CardState::Normal(NormalState::Review(_)) => self
                .rwkv_offline_same_day_review_kind(
                    card_id,
                    current_state,
                    config_active,
                    answered_at,
                    timing,
                )?
                .unwrap_or(1),
            CardState::Normal(NormalState::Relearning(_)) => 2,
            CardState::Filtered(FilteredState::Rescheduling(current))
                if matches!(
                    current.original_state,
                    NormalState::New(_) | NormalState::Learning(_)
                ) && matches!(next_state, CardState::Filtered(FilteredState::Rescheduling(next))
                        if matches!(next.original_state, NormalState::Learning(learning) if learning.memory_state.is_none())) =>
            {
                0
            }
            CardState::Filtered(_) => 3,
        };
        Ok(Some(kind))
    }

    pub(crate) fn rwkv_offline_record_answer_kind(
        &mut self,
        answer: &CardAnswer,
        id: RevlogId,
        config_active: bool,
    ) {
        self.state
            .rwkv_synthetic_filtered_answers
            .remove(&answer.card_id);
        if self.rwkv_offline_enabled()
            && config_active
            && answer.from_queue
            && matches!(
                answer.current_state,
                CardState::Normal(NormalState::Review(_))
            )
            && answer.rwkv_review_kind == Some(3)
        {
            self.state
                .rwkv_synthetic_filtered_answers
                .insert(answer.card_id, id);
        }
    }

    pub(crate) fn rwkv_offline_same_day_review_kind(
        &mut self,
        card_id: CardId,
        current_state: &CardState,
        config_active: bool,
        answered_at: TimestampMillis,
        timing: &SchedTimingToday,
    ) -> Result<Option<u32>> {
        if !self.rwkv_offline_enabled()
            || !config_active
            || !matches!(current_state, CardState::Normal(NormalState::Review(_)))
        {
            return Ok(None);
        }
        let previous = self
            .storage
            .db
            .query_row(
                &format!(
                    "select r.id, r.ease, r.type from revlog r
                     join cards c on c.id = r.cid where r.cid = ? and {}
                     and r.id > coalesce((select max(id) from revlog
                       where cid = r.cid and type = 4 and ease = 0 and factor = 0), 0)
                     and r.id > ({RWKV_HISTORY_RESET_AFTER_SQL})
                     order by r.id desc limit 1",
                    RWKV_COUNTED_REVIEW
                ),
                [card_id.0],
                |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, i64>(1)?,
                        row.get::<_, i64>(2)?,
                    ))
                },
            )
            .optional()?;
        let Some((previous_id, previous_ease, previous_kind)) = previous else {
            return Ok(None);
        };
        if rwkv_historical_day_offset(previous_id, timing)
            != rwkv_historical_day_offset(answered_at.0, timing)
        {
            return Ok(None);
        }
        const RELEARNING: u32 = 2;
        const FILTERED: u32 = 3;
        Ok(match (previous_kind, previous_ease) {
            (1, 1) | (2, 1 | 2) => Some(RELEARNING),
            (0 | 1 | 2, _) => Some(FILTERED),
            (3, _)
                if self.state.rwkv_synthetic_filtered_answers.get(&card_id)
                    == Some(&RevlogId(previous_id)) =>
            {
                Some(FILTERED)
            }
            _ => None,
        })
    }

    pub(crate) fn rwkv_offline_curve(
        &mut self,
        card_id: CardId,
        current_state: &CardState,
        targets: [f32; 4],
        enforce_grade_order: bool,
        timing: &SchedTimingToday,
    ) -> Option<[Option<f32>; 4]> {
        self.rwkv_offline_forget_curve(card_id);
        if !self.rwkv_offline_enabled() {
            return None;
        }
        let mut curve = None;
        self.with_rwkv_offline_runtime("curve", |col, runtime| {
            col.rwkv_offline_sync_history(runtime)?;
            let Some(row) = col
                .rwkv_review_input_rows_for_cards(RwkvReviewInputRowsForCardsRequest {
                    card_ids: vec![card_id.0],
                    include_new_cards: true,
                    ..Default::default()
                })?
                .rows
                .pop()
            else {
                return Ok(());
            };
            let mut input = query_input(&row);
            if matches!(current_state, CardState::Filtered(_)) {
                input.card_type = Some(4);
                let Some(mut card) = col.storage.get_card(card_id)? else {
                    return Ok(());
                };
                col.populate_rwkv_last_review_times(std::slice::from_mut(&mut card))?;
                input.current_elapsed_days = card
                    .last_review_time
                    .map(|last| i64::from(timing.next_day_at.elapsed_days_since_clamped(last)));
                input.current_elapsed_seconds = card
                    .last_review_time
                    .map(|last| i64::from(TimestampSecs::now().elapsed_secs_since_clamped(last)));
            } else if let CardState::Normal(NormalState::Learning(learning)) = current_state {
                input.current_elapsed_days = None;
                input.current_elapsed_seconds = Some(i64::from(learning.elapsed_secs));
            }
            match col.rwkv_offline_same_day_review_kind(
                card_id,
                current_state,
                true,
                TimestampMillis::now(),
                timing,
            )? {
                Some(2) => input.card_type = Some(3),
                Some(3) => input.card_type = Some(4),
                _ => {}
            }
            input.target_retentions = targets.map(Some);
            input.enforce_grade_order = enforce_grade_order;
            let debug = std::env::var_os("KUMA3_CURVE_DEBUG")
                .is_some()
                .then(|| format!("{input:?}"));
            let (intervals, s90s) = runtime.inference.curve_from_warm_up(input)?;
            if let Some(input) = debug {
                eprintln!("CURVEDEBUG {input} intervals {intervals:?} s90s {s90s:?}");
            }
            if runtime.curve_predictions.len() >= 64 {
                runtime.curve_predictions.clear();
            }
            runtime
                .curve_predictions
                .insert(card_id, curve_targets::CurvePrediction::new(s90s));
            curve = Some(intervals);
            Ok(())
        });
        curve
    }

    pub(crate) fn rwkv_offline_curve_reschedule(
        &mut self,
        deck_id: DeckId,
    ) -> Result<OpOutput<usize>> {
        let mut items = None;
        self.with_rwkv_offline_runtime("curve reschedule", |col, runtime| {
            col.rwkv_offline_sync_history(runtime)?;
            let decks = col.storage.get_decks_map()?;
            let configs = col.storage.get_deck_config_map()?;
            let uses_curve = |deck: i64| {
                decks
                    .get(&DeckId(deck))
                    .and_then(|deck| deck.config_id())
                    .and_then(|id| configs.get(&id))
                    .is_some_and(|config| config.inner.rwkv_review_enabled)
            };
            let rows: Vec<_> = col
                .rwkv_review_input_rows_for_deck_review_queue(
                    RwkvReviewInputRowsForDeckReviewQueueRequest {
                        deck_id: deck_id.0,
                        include_new_cards: false,
                        ..Default::default()
                    },
                )?
                .rows
                .into_iter()
                .filter(|row| uses_curve(row.deck_id))
                .collect();
            let mut found = Vec::with_capacity(rows.len());
            for rows in rows.chunks(DEFAULT_REVIEW_BATCH_SIZE as usize) {
                let current = runtime
                    .inference
                    .curve_current_many(rows.iter().map(query_input).collect())?;
                for (row, (interval, s90)) in rows.iter().zip(current) {
                    if let (Some(interval_days @ 1..), Some(s90), Some(elapsed_days)) = (
                        interval,
                        s90.filter(|s90| s90.is_finite() && *s90 > 0.0),
                        row.current_elapsed_days,
                    ) {
                        found.push(RwkvReviewRescheduleItem {
                            card_id: CardId(row.card_id),
                            interval_days,
                            elapsed_days,
                            s90,
                            target_retention: valid_probability(row.target_retention),
                        });
                    }
                }
            }
            items = Some(found);
            Ok(())
        });
        let Some(items) = items else {
            invalid_input!("RWKV is still getting ready: try again in a moment")
        };
        self.apply_rwkv_review_reschedule(items)
    }

    fn rwkv_offline_enabled(&self) -> bool {
        self.state.rwkv_offline.is_some() || registered_model().is_some()
    }

    fn with_rwkv_offline_runtime(
        &mut self,
        stage: &str,
        func: impl FnOnce(&mut Collection, &mut RwkvOfflineRuntime) -> Result<()>,
    ) -> bool {
        let mut runtime = match self.state.rwkv_offline.take() {
            Some(runtime) => runtime,
            None => {
                if registered_model().is_none() {
                    return true;
                }
                match self.rwkv_offline_take_built() {
                    Some(runtime) => runtime,
                    None => {
                        self.rwkv_offline_ensure_build();
                        return true;
                    }
                }
            }
        };
        let result = func(self, &mut runtime);
        if runtime.identity.is_some() {
            self.state.rwkv_offline = Some(runtime);
        }
        if let Err(err) = &result {
            tracing::warn!(
                ?err,
                stage,
                "RWKV offline scoring failed; no review is queued"
            );
        }
        result.is_ok()
    }

    fn rwkv_offline_deck_uses_instant(&mut self, deck_id: DeckId) -> Result<bool> {
        Ok(self
            .rwkv_offline_deck_config(deck_id)?
            .is_some_and(|config| config.inner.rwkv_review_instant_order_enabled))
    }

    fn rwkv_offline_deck_config(&mut self, deck_id: DeckId) -> Result<Option<DeckConfig>> {
        let Some(config_id) = self
            .storage
            .get_deck(deck_id)?
            .and_then(|deck| deck.config_id())
        else {
            return Ok(None);
        };
        self.storage.get_deck_config(config_id)
    }

    fn rwkv_offline_sync_history(&mut self, runtime: &mut RwkvOfflineRuntime) -> Result<u64> {
        let collection_mod = self.storage.get_collection_timestamps()?.collection_change;
        if runtime.identity.is_some() && runtime.checked_at_mod == Some(collection_mod) {
            return Ok(0);
        }
        if runtime.identity.is_some()
            && crate::scheduler::addon_desired_retention::AddonRetentionRules::from_collection(self)
                .is_some()
        {
            runtime.scopes.clear();
            runtime.curve_predictions.clear();
            self.state.rwkv_retrievability_scores = None;
            self.state.addon_retention_populations.clear();
            self.invalidate_rwkv_review_queue();
        }
        let stamp = self.rwkv_offline_replay_stamp()?;
        if runtime.identity.is_some() && stamp.is_some() && stamp == runtime.checked_stamp {
            runtime.checked_at_mod = Some(collection_mod);
            return Ok(0);
        }
        match self.rwkv_offline_history_plan(runtime.identity.as_ref(), collection_mod, stamp)? {
            Some(plan) if plan.reset && runtime.identity.is_some() => {
                runtime.identity = None;
                self.rwkv_offline_start_build(runtime.model.clone(), None)?;
                invalid_input!("RWKV history changed; rebuilding in the background")
            }
            Some(plan) => runtime.apply_history_plan(plan, &self.rwkv_offline_state_path()),
            None => {
                runtime.checked_at_mod = Some(collection_mod);
                runtime.checked_stamp = stamp;
                Ok(0)
            }
        }
    }

    fn rwkv_offline_history_request(&mut self) -> Result<RwkvHistoricalReviewFingerprintRequest> {
        let dynamic_preset_replay = match self.get_config_optional("rwkvDynamicPresetReplay") {
            Some(setting) => setting,
            None => self.storage.all_deck_config()?.iter().any(|config| {
                (config.inner.rwkv_review_enabled || config.inner.rwkv_review_instant_order_enabled)
                    && config.inner.rwkv_review_dynamic_preset_replay
            }),
        };
        Ok(RwkvHistoricalReviewFingerprintRequest {
            dynamic_preset_replay,
            ..Default::default()
        })
    }

    fn rwkv_offline_replay_stamp(&mut self) -> Result<Option<ReplayStamp>> {
        let (revlog_rows, last_review_id) = self.storage.db.query_row(
            "select count(), coalesce(max(id), 0) from revlog",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        self.rwkv_offline_replay_stamp_with(revlog_rows, last_review_id)
    }

    fn rwkv_offline_replay_stamp_with(
        &mut self,
        revlog_rows: u64,
        last_review_id: i64,
    ) -> Result<Option<ReplayStamp>> {
        if self
            .get_config_optional::<FsrsPresetOverlay, _>(FSRS_PRESET_OVERLAY_CONFIG_KEY)
            .is_some_and(|overlay| !overlay.rules.is_empty() || !overlay.simulator_rules.is_empty())
        {
            return Ok(None);
        }
        let mut hash = fnv::FnvHasher::default();
        {
            let mut cards = self.storage.db.prepare(&format!(
                "select c.id, c.nid, case when c.odid != 0 then c.odid else c.did end,
                        c.type = 0, ({RWKV_HISTORY_RESET_AFTER_SQL}) from cards c order by c.id"
            ))?;
            let mut rows = cards.query([])?;
            while let Some(row) = rows.next()? {
                for column in 0..5 {
                    hash.write_i64(row.get(column)?);
                }
            }
        }
        let mut decks: Vec<_> = self
            .storage
            .get_decks_map()?
            .into_values()
            .map(|deck| (deck.id.0, deck.config_id().map_or(-1, |id| id.0)))
            .collect();
        decks.sort_unstable();
        let mut configs: Vec<_> = self
            .storage
            .all_deck_config()?
            .into_iter()
            .map(|config| config.id.0)
            .collect();
        configs.sort_unstable();
        hash.write_usize(decks.len());
        for (deck, config) in decks {
            hash.write_i64(deck);
            hash.write_i64(config);
        }
        hash.write_usize(configs.len());
        for config in configs {
            hash.write_i64(config);
        }
        let timing = self.timing_today()?;
        hash.write_i64(timing.next_day_at.0.rem_euclid(86_400));
        hash.write_i64(timing.days_elapsed as i64 - timing.next_day_at.0.div_euclid(86_400));
        hash.write_u8(self.rwkv_offline_history_request()?.dynamic_preset_replay as u8);
        Ok(Some(ReplayStamp {
            revlog_rows,
            last_review_id,
            rest: hash.finish(),
        }))
    }

    fn rwkv_offline_absorb_answer(
        &mut self,
        runtime: &mut RwkvOfflineRuntime,
        card_id: CardId,
        mod_before: TimestampMillis,
    ) -> Result<bool> {
        let Some(identity) = runtime.identity.clone() else {
            return Ok(false);
        };
        if runtime.checked_at_mod != Some(mod_before) {
            return Ok(false);
        }
        let history = self.rwkv_offline_history_request()?;
        let Some((review, identity)) =
            self.rwkv_historical_review_appended(card_id, &identity, history)?
        else {
            return Ok(false);
        };
        let collection_mod = self.storage.get_collection_timestamps()?.collection_change;
        runtime.apply_history_plan(
            HistoryPlan {
                reset: false,
                reviews: vec![vec![answered_input(&review)]],
                review_ids: vec![review.review_id],
                identity,
                collection_mod,
                stamp: runtime
                    .checked_stamp
                    .map(|stamp| stamp.appended(review.review_id)),
                restore: None,
                checkpoint: None,
            },
            &self.rwkv_offline_state_path(),
        )?;
        Ok(true)
    }

    fn rwkv_offline_history_plan(
        &mut self,
        absorbed: Option<&RwkvHistoricalReviewIdentity>,
        collection_mod: TimestampMillis,
        stamp: Option<ReplayStamp>,
    ) -> Result<Option<HistoryPlan>> {
        let mut request = self.rwkv_offline_history_request()?;
        request.expected_identity = absorbed.filter(|id| id.review_count > 0).cloned();
        let history = self.read_rwkv_historical_reviews(request, Default::default())?;
        history_plan(history, collection_mod, stamp, None)
    }

    fn rwkv_offline_start_build(
        &mut self,
        model: SelectedOfflineModel,
        calibrate: Option<bool>,
    ) -> Result<u64> {
        let mut building = BUILDING.lock().unwrap();
        if building
            .as_ref()
            .is_some_and(|(path, ..)| *path == self.col_path)
        {
            return Ok(0);
        }
        let state_path = self.rwkv_offline_state_path();
        let header = offline_state::header(&model).ok();
        let planned_for = header
            .as_ref()
            .and_then(|header| offline_state::read_identity(&state_path, header).ok())
            .and_then(|bytes| RwkvHistoricalReviewIdentity::decode(bytes.as_slice()).ok())
            .filter(|_| calibrate.is_none());
        let saved_checkpoint = header
            .as_ref()
            .and_then(|header| checkpoint::read_checkpoint_identity(&state_path, header))
            .filter(|_| calibrate.is_none());
        let collection_mod = self.storage.get_collection_timestamps()?.collection_change;
        let read_started = Instant::now();
        let mut request = self.rwkv_offline_history_request()?;
        request.expected_identity = planned_for.clone().filter(|id| id.review_count > 0);
        let history = self.read_rwkv_historical_reviews(
            request,
            RwkvHistoricalReplayOptions {
                recovery_checkpoint_max_age_millis: Some(checkpoint::CHECKPOINT_MAX_AGE_MILLIS),
                ..Default::default()
            },
        )?;
        let (revlog_rows, last_review_id) = history.revlog_scan;
        let stamp = self.rwkv_offline_replay_stamp_with(revlog_rows, last_review_id)?;
        tracing::info!(
            ms = read_started.elapsed().as_millis() as u64,
            reviews = history.rows.len(),
            "RWKV offline history read under the collection"
        );
        let replaying = (history.rows.len() as u64)
            .saturating_sub(planned_for.as_ref().map_or(0, |id| id.review_count));
        let handle = std::thread::spawn(move || -> Result<Box<RwkvOfflineRuntime>> {
            let started = Instant::now();
            let plan = history_plan(history, collection_mod, stamp, saved_checkpoint)?;
            let mut runtime = if let Some(all) = calibrate {
                let mut runtime = RwkvOfflineRuntime::load(model)?;
                runtime.calibration = Some(Calibration {
                    all,
                    ..Default::default()
                });
                runtime
            } else {
                RwkvOfflineRuntime::load_with_saved_state(model, &state_path)?
            };
            let restored = match plan.as_ref().and_then(|plan| plan.restore.as_ref()) {
                Some(restore) => match runtime.restore_checkpoint(&state_path, restore) {
                    Ok(()) => true,
                    Err(err) => {
                        tracing::warn!(?err, "RWKV checkpoint not used");
                        let _ = std::fs::remove_file(checkpoint::checkpoint_path(&state_path));
                        invalid_input!("RWKV checkpoint not usable");
                    }
                },
                None => false,
            };
            if restored || runtime.identity == planned_for {
                match plan {
                    Some(plan) => {
                        runtime.apply_history_plan(plan, &state_path)?;
                    }
                    None => {
                        runtime.checked_at_mod = Some(collection_mod);
                        runtime.checked_stamp = stamp;
                    }
                }
            }
            tracing::info!(
                replaying,
                restored,
                ms = started.elapsed().as_millis() as u64,
                "RWKV offline runtime built"
            );
            Ok(Box::new(runtime))
        });
        *building = Some((self.col_path.clone(), calibrate.is_some(), handle));
        Ok(replaying)
    }

    fn rwkv_offline_take_built(&mut self) -> Option<Box<RwkvOfflineRuntime>> {
        let mut building = BUILDING.lock().unwrap();
        if !building
            .as_ref()
            .is_some_and(|(path, _, handle)| *path == self.col_path && handle.is_finished())
        {
            return None;
        }
        let (_, calibration, handle) = building.take()?;
        drop(building);
        match handle.join() {
            Ok(Ok(runtime)) => {
                BUILD_FAILURE.lock().unwrap().succeeded();
                if let Some(model) = registered_model().filter(|model| *model != runtime.model) {
                    if let Err(err) = self.rwkv_offline_start_build(model, None) {
                        tracing::warn!(?err, "RWKV offline build not started");
                        self.rwkv_offline_build_failed(error_detail(&err), false);
                    }
                    return None;
                }
                self.invalidate_rwkv_review_queue();
                Some(runtime)
            }
            Ok(Err(err)) => {
                tracing::warn!(?err, "RWKV offline build failed");
                self.rwkv_offline_build_failed(error_detail(&err), calibration);
                None
            }
            Err(_) => {
                tracing::warn!("RWKV offline build panicked");
                self.rwkv_offline_build_failed(
                    "the build crashed (low memory?)".into(),
                    calibration,
                );
                None
            }
        }
    }

    fn rwkv_offline_build_failed(&mut self, error: String, calibration: bool) {
        let retry = BUILD_FAILURE.lock().unwrap().failed(error, calibration);
        if retry {
            self.rwkv_offline_ensure_build();
        }
    }

    fn rwkv_offline_ensure_build(&mut self) {
        let Some(model) = registered_model() else {
            return;
        };
        if !build_error().is_empty() {
            return;
        }
        if let Err(err) = self.rwkv_offline_start_build(model, None) {
            tracing::warn!(?err, "RWKV offline build not started");
            self.rwkv_offline_build_failed(error_detail(&err), false);
        }
    }

    fn rwkv_offline_state_path(&self) -> PathBuf {
        self.col_path.with_extension("rwkv-offline")
    }
}

fn calibration_path(state_path: &Path) -> PathBuf {
    state_path.with_extension("rwkv-calibration")
}

impl Collection {
    fn rwkv_offline_scope_scores(
        &mut self,
        runtime: &mut RwkvOfflineRuntime,
        deck: &Deck,
        max_age_secs: i64,
        partial: bool,
    ) -> Result<Vec<ScoredCard>> {
        let days_elapsed = self.timing_today()?.days_elapsed;
        let now = TimestampSecs::now();
        let config = self.rwkv_offline_deck_config(deck.id)?;
        let include_new_cards = config.as_ref().is_some_and(|config| {
            matches!(
                config.inner.new_card_gather_priority(),
                NewCardGatherPriority::DescendingRetrievability
                    | NewCardGatherPriority::AscendingRetrievability
            )
        });
        if let Some(scope) = runtime
            .scopes
            .get_mut(&deck.id)
            .filter(|scope| scope.days_elapsed == days_elapsed)
        {
            let expired = now.0 - scope.computed_at.0 >= max_age_secs;
            if scope.generation == runtime.generation
                && (partial || scope.fully_computed_generation == runtime.generation)
                && !expired
                && !scope.force_refresh
            {
                return Ok(scope.cards.clone());
            }
            let interval = config
                .as_ref()
                .map_or(1, |c| c.inner.rwkv_review_refresh_interval.max(1));
            let update_due =
                scope.force_refresh || expired || scope.answered.len() >= interval as usize;
            let approximate = config
                .as_ref()
                .is_some_and(|c| c.inner.rwkv_review_candidate_refresh_enabled);
            if partial && (!update_due || approximate) {
                let mut card_ids = scope.answered.clone();
                if update_due {
                    let batch = config.as_ref().map_or(DEFAULT_REVIEW_BATCH_SIZE, |c| {
                        match c.inner.rwkv_review_batch_size {
                            0 => DEFAULT_REVIEW_BATCH_SIZE,
                            n => n.clamp(MIN_REVIEW_BATCH_SIZE, MAX_REVIEW_BATCH_SIZE),
                        }
                    }) as usize;
                    let descending = config.as_ref().is_some_and(|c| {
                        c.inner.review_order() == ReviewCardOrder::RetrievabilityDescending
                    });
                    let rank = |card: &ScoredCard| {
                        let r = card.retrievability / card.target_retention.unwrap_or(1.0);
                        if descending {
                            -r
                        } else {
                            r
                        }
                    };
                    let mut ranked: Vec<_> = scope.cards.iter().collect();
                    let batch = batch.min(ranked.len());
                    if batch > 0 && batch < ranked.len() {
                        ranked.select_nth_unstable_by(batch, |a, b| rank(a).total_cmp(&rank(b)));
                    }
                    card_ids.extend(ranked[..batch].iter().map(|card| card.card_id));
                }
                let rows = self
                    .rwkv_review_input_rows_for_cards(RwkvReviewInputRowsForCardsRequest {
                        card_ids: card_ids.iter().map(|id| id.0).collect(),
                        include_new_cards,
                        ..Default::default()
                    })?
                    .rows;
                let tree = self.rwkv_offline_deck_tree_ids(deck)?;
                let rescored = score_rows(runtime, &rows)?;
                let scope = runtime.scopes.get_mut(&deck.id).unwrap();
                let rechecked: HashSet<_> = card_ids.into_iter().collect();
                scope
                    .cards
                    .retain(|card| !rechecked.contains(&card.card_id));
                scope.cards.extend(
                    rescored
                        .into_iter()
                        .filter(|card| tree.contains(&card.deck_id)),
                );
                if update_due {
                    scope.answered.clear();
                    scope.force_refresh = false;
                    scope.computed_at = now;
                }
                scope.generation = runtime.generation;
                return Ok(scope.cards.clone());
            }
        }

        let rows = self
            .rwkv_review_input_rows_for_deck_review_queue(
                RwkvReviewInputRowsForDeckReviewQueueRequest {
                    deck_id: deck.id.0,
                    include_disabled_decks: false,
                    include_new_cards,
                },
            )?
            .rows;
        if let Some(scope) = runtime.scopes.get(&deck.id).filter(|scope| {
            !partial
                && scope.days_elapsed == days_elapsed
                && scope.fully_computed_generation == runtime.generation
                && now.0 - scope.fully_computed_at.0 < FULL_SCORE_MAX_AGE_SECS
        }) {
            let (mut cards, rescore) = split_near_target(&scope.cards, &scope.answered, rows);
            cards.extend(score_rows(runtime, &rescore)?);
            let scope = runtime.scopes.get_mut(&deck.id).unwrap();
            scope.cards = cards.clone();
            scope.computed_at = now;
            scope.answered.clear();
            return Ok(cards);
        }
        let cards = score_rows(runtime, &rows)?;
        runtime.scopes.insert(
            deck.id,
            ScopeScores {
                generation: runtime.generation,
                days_elapsed,
                computed_at: now,
                fully_computed_at: now,
                fully_computed_generation: runtime.generation,
                cards: cards.clone(),
                answered: Vec::new(),
                force_refresh: false,
            },
        );
        Ok(cards)
    }

    fn rwkv_offline_score_entries(
        &mut self,
        deck: &Deck,
        cards: &[ScoredCard],
    ) -> Result<HashMap<CardId, RwkvReviewQueueScoreEntry>> {
        if cards.is_empty() {
            return Ok(HashMap::new());
        }
        let intervening = self.rwkv_offline_intervening_reviews(deck)?;
        Ok(cards
            .iter()
            .map(|card| {
                (
                    card.card_id,
                    RwkvReviewQueueScoreEntry {
                        retrievability: card.retrievability,
                        intervening_reviews: intervening.get(&card.card_id).copied(),
                        target_retention: card.target_retention,
                    },
                )
            })
            .collect())
    }

    fn rwkv_offline_intervening_reviews(&mut self, deck: &Deck) -> Result<HashMap<CardId, u32>> {
        let limit = self
            .rwkv_offline_deck_config(deck.id)?
            .map(|config| config.inner.rwkv_review_min_intervening_reviews)
            .unwrap_or_default();
        let mut out = HashMap::new();
        if limit == 0 {
            return Ok(out);
        }
        let deck_ids = self.rwkv_offline_deck_tree_ids(deck)?;
        let deck_ids: Vec<_> = deck_ids.iter().map(|id| id.0.to_string()).collect();
        let sql = format!(
            "select r.cid from revlog r join cards c on c.id = r.cid \
             where {RWKV_COUNTED_REVIEW} \
             and (case when c.odid != 0 then c.odid else c.did end) in ({}) \
             order by r.id desc, r.cid desc limit ?",
            deck_ids.join(",")
        );
        let mut stmt = self.storage.db.prepare(&sql)?;
        let rows = stmt.query_map([limit], |row| row.get::<_, i64>(0))?;
        for (index, card_id) in rows.enumerate() {
            out.entry(CardId(card_id?)).or_insert(index as u32);
        }
        Ok(out)
    }

    fn rwkv_offline_deck_tree_ids(&mut self, deck: &Deck) -> Result<HashSet<DeckId>> {
        Ok(self
            .storage
            .deck_id_with_children(deck)?
            .into_iter()
            .collect())
    }

    fn rwkv_offline_shared_scope(&mut self, deck: &Deck) -> Result<Option<Deck>> {
        let name = deck.name.as_native_str();
        Ok(self
            .rwkv_offline_instant_scopes()?
            .into_iter()
            .find(|scope| scope.config_id() == deck.config_id() && is_below(name, scope)))
    }

    fn rwkv_offline_instant_scopes(&mut self) -> Result<Vec<Deck>> {
        let configs = self.storage.get_deck_config_map()?;
        let mut decks = self.storage.get_all_decks()?;
        decks.sort_by(|a, b| a.name.as_native_str().cmp(b.name.as_native_str()));
        let mut scopes: Vec<Deck> = Vec::new();
        for deck in decks {
            let enabled = deck
                .config_id()
                .and_then(|config_id| configs.get(&config_id))
                .is_some_and(|config| config.inner.rwkv_review_instant_order_enabled);
            let covered = scopes
                .iter()
                .any(|scope| is_below(deck.name.as_native_str(), scope));
            if enabled && !covered {
                scopes.push(deck);
            }
        }
        Ok(scopes)
    }
}

#[cfg(test)]
#[path = "offline_refresh_elapsed_tests.rs"]
mod refresh_elapsed_tests;
#[cfg(test)]
#[path = "offline_refresh_tests.rs"]
mod refresh_tests;

#[cfg(test)]
#[path = "offline_tests.rs"]
mod test;

#[cfg(test)]
mod build_failure_tests {
    use super::*;

    #[test]
    fn retried_once_then_failed_until_registered_again() {
        let mut state = BuildFailure::default();
        assert!(state.failed("a".into(), true));
        assert_eq!(state.calibration_error, "a");
        state.succeeded();
        assert_eq!(state.calibration_error, "a");
        assert!(!state.retried);
        assert!(state.failed("a".into(), false));
        assert!(state.error.is_empty());
        assert!(!state.failed("b".into(), false));
        assert_eq!(state.error, "b");
        *BUILD_FAILURE.lock().unwrap() = state;
        assert_eq!(build_error(), "b");
        *BUILD_FAILURE.lock().unwrap() = BuildFailure::default();
        assert!(build_error().is_empty());
        assert!(BUILD_FAILURE.lock().unwrap().failed("c".into(), false));
        *BUILD_FAILURE.lock().unwrap() = BuildFailure::default();
    }
}
