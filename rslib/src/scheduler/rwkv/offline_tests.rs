// Copyright: Ankitects Pty Ltd and contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

use anki_proto::scheduler::card_answer::Rating;
use anki_proto::scheduler::CardAnswer;
use anki_proto::scheduler::GetQueuedCardsRequest;

use super::*;
use crate::revlog::RevlogEntry;
use crate::revlog::RevlogReviewKind;
use crate::scheduler::fsrs::preset::AddonFsrsPreset;
use crate::scheduler::fsrs::preset::AddonFsrsVersion;
use crate::scheduler::fsrs::preset::FsrsPresetRule;
use crate::scheduler::states::ReviewState;
use crate::services::SchedulerService;
use crate::tests::open_fs_test_collection;
use crate::tests::CardAdder;
use crate::tests::DeckAdder;

#[test]
fn query_uses_the_same_stable_preset_as_history() {
    let row = Row {
        preset_id: "addon:test:moved".into(),
        ..Default::default()
    };
    assert_eq!(query_input(&row).preset_id, Some(334_249_656_965_035_719));
    let numeric = Row {
        preset_id: "123".into(),
        ..Default::default()
    };
    assert_eq!(query_input(&numeric).preset_id, Some(123));
}

fn add_review(col: &mut Collection, card_id: CardId, id: i64) {
    col.transact_no_undo(|col| {
        let _ = col.add_revlog_entry_undoable(RevlogEntry {
            id: RevlogId(id),
            cid: card_id,
            button_chosen: 3,
            review_kind: RevlogReviewKind::Learning,
            ..Default::default()
        })?;
        Ok(())
    })
    .unwrap();
}

#[test]
fn synced_reset_mirror_invalidates_the_replay_stamp() -> Result<()> {
    let mut col = Collection::new();
    let card = CardAdder::new().add(&mut col)[0].id;
    let stamp = col.rwkv_offline_replay_stamp()?.unwrap();
    col.set_config_json(
        &format!("rwkvHistoryReset_{}", card.0),
        &serde_json::json!({"after": 1000, "updated": 1}),
        false,
    )?;
    assert_ne!(col.rwkv_offline_replay_stamp()?, Some(stamp));
    Ok(())
}

fn answer_next(col: &mut Collection) -> Result<CardId> {
    let queue = SchedulerService::get_queued_cards(
        col,
        GetQueuedCardsRequest {
            fetch_limit: 1,
            ..Default::default()
        },
    )?;
    let card = &queue.cards[0];
    let card_id = CardId(card.card.as_ref().unwrap().id);
    let states = card.states.clone().unwrap();
    let _ = SchedulerService::answer_card(
        col,
        CardAnswer {
            card_id: card_id.0,
            current_state: states.current,
            new_state: states.good,
            rating: Rating::Good as i32,
            answered_at_millis: TimestampMillis::now().0,
            ..Default::default()
        },
    )?;
    Ok(card_id)
}

fn test_model() -> OfflineModel {
    OfflineModel {
        path: Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../qt/aqt/rwkv_inference/sm56/weights.f32.bin"),
        precision: StatePrecision::Int8,
    }
}

#[test]
fn same_day_review_kind_ignores_reviews_before_reset() -> Result<()> {
    let (mut col, _dir) = open_fs_test_collection("rwkv-same-day-reset");
    let card_id = CardAdder::new().add(&mut col)[0].id;
    col.set_due_date(&[card_id], "0", None)?;
    assert_eq!(answer_next(&mut col)?, card_id);
    let history = col.rwkv_historical_review_inputs(Default::default())?;
    let previous = history.reviews[0].review_id;
    col.state.rwkv_offline = Some(Box::new(RwkvOfflineRuntime::load(test_model())?));
    let review = CardState::Normal(NormalState::Review(ReviewState::default()));
    let timing = col.timing_today()?;
    assert_eq!(
        col.rwkv_offline_same_day_review_kind(
            card_id,
            &review,
            true,
            TimestampMillis::now(),
            &timing
        )?,
        Some(3)
    );
    col.set_config_json(
        &format!("rwkvHistoryReset_{}", card_id.0),
        &serde_json::json!({"after": previous, "updated": 1}),
        false,
    )?;
    assert_eq!(
        col.rwkv_offline_same_day_review_kind(
            card_id,
            &review,
            true,
            TimestampMillis::now(),
            &timing
        )?,
        None
    );
    Ok(())
}

#[test]
fn synced_reset_mirror_invalidates_cached_last_review_time() -> Result<()> {
    let (mut col, _dir) = open_fs_test_collection("rwkv-last-review-reset");
    let card_id = CardAdder::new().add(&mut col)[0].id;
    col.set_due_date(&[card_id], "0", None)?;
    assert_eq!(answer_next(&mut col)?, card_id);
    let previous = col
        .rwkv_historical_review_inputs(Default::default())?
        .reviews[0]
        .review_id;
    let mut card = col.all_cards_for_ids(&[card_id], false)?.remove(0);
    card.last_review_time = None;
    let _ = col.update_cards_maybe_undoable(vec![card], true)?;
    let mut cards = col.all_cards_for_ids(&[card_id], false)?;
    col.populate_rwkv_last_review_times(&mut cards)?;
    assert!(cards[0].last_review_time.is_some());

    let key = format!("rwkvHistoryReset_{}", card_id.0);
    col.set_config_json(
        &key,
        &serde_json::json!({"after": previous, "updated": 1}),
        false,
    )?;
    col.populate_rwkv_last_review_times(&mut cards)?;
    assert_eq!(cards[0].last_review_time, None);
    col.set_config_json(&key, &serde_json::json!({"after": 0, "updated": 2}), false)?;
    col.populate_rwkv_last_review_times(&mut cards)?;
    assert!(cards[0].last_review_time.is_some());
    Ok(())
}

#[test]
fn first_answer_after_unlogged_reset_updates_the_resident_model() -> Result<()> {
    let (mut col, _dir) = open_fs_test_collection("rwkv-new-reset-model");
    let first = CardAdder::new().add(&mut col)[0].id;
    let second = CardAdder::new().add(&mut col)[0].id;
    col.set_due_date(&[first, second], "0", None)?;
    let kept = answer_next(&mut col)?;
    let reset = answer_next(&mut col)?;
    assert_ne!(kept, reset);
    let mut card = col.all_cards_for_ids(&[reset], false)?.remove(0);
    card.ctype = CardType::New;
    card.queue = CardQueue::New;
    let _ = col.update_cards_maybe_undoable(vec![card], true)?;
    col.update_default_deck_config(|config| {
        config.rwkv_review_enabled = true;
        config.rwkv_review_instant_order_enabled = true;
    });
    let mut runtime = RwkvOfflineRuntime::load(test_model())?;
    col.rwkv_offline_sync_history(&mut runtime)?;
    assert_eq!(runtime.identity.as_ref().unwrap().review_count, 1);
    col.state.rwkv_offline = Some(Box::new(runtime));
    assert_eq!(answer_next(&mut col)?, reset);
    let history = col.rwkv_historical_review_inputs(Default::default())?;
    let runtime = col.state.rwkv_offline.as_ref().unwrap();
    assert_eq!(runtime.identity.as_ref().unwrap().review_count, 2);
    assert_eq!(
        runtime.identity.as_ref().unwrap(),
        history
            .metadata
            .as_ref()
            .unwrap()
            .identity
            .as_ref()
            .unwrap()
    );
    Ok(())
}

#[test]
fn subdeck_queues_share_their_instant_parent_scores() -> Result<()> {
    let mut col = Collection::new();
    let parent = DeckAdder::new("parent")
        .with_config(|config| config.inner.rwkv_review_instant_order_enabled = true)
        .add(&mut col);
    let mut child = DeckAdder::new("parent::child").add(&mut col);
    child.normal_mut()?.config_id = parent.config_id().unwrap().0;
    col.add_or_update_deck(&mut child)?;
    let other = DeckAdder::new("parent::other")
        .with_config(|config| config.inner.rwkv_review_instant_order_enabled = true)
        .add(&mut col);
    let shared = |col: &mut Collection, deck: &Deck| {
        col.rwkv_offline_shared_scope(deck)
            .unwrap()
            .map(|scope| scope.id)
    };
    assert_eq!(shared(&mut col, &child), Some(parent.id));
    assert_eq!(shared(&mut col, &parent), None);
    assert_eq!(shared(&mut col, &other), None);
    Ok(())
}

#[test]
fn expired_deck_counts_rescore_only_cards_near_their_target() {
    let scored = |id, retrievability| ScoredCard {
        card_id: CardId(id),
        deck_id: DeckId(1),
        retrievability,
        target_retention: Some(0.9),
    };
    let row = |id| Row {
        card_id: id,
        current_elapsed_seconds: Some(3 * 86_400),
        ..Default::default()
    };
    let previous = [
        scored(1, 0.5),
        scored(2, 0.89),
        scored(3, 0.98),
        scored(4, 0.5),
        scored(5, 0.5),
        scored(7, 0.5),
    ];
    let mut recent = row(7);
    recent.current_elapsed_seconds = Some(3600);
    let rows = vec![row(1), row(2), row(3), row(4), row(6), recent];
    let (keep, rescore) = split_near_target(&previous, &[CardId(4)], rows);
    let kept: Vec<_> = keep.iter().map(|card| card.card_id.0).collect();
    assert_eq!(kept, vec![1, 3]);
    let rescored: Vec<_> = rescore.iter().map(|row| row.card_id).collect();
    assert_eq!(rescored, vec![2, 4, 6, 7]);
}

#[test]
fn replay_stamp_changes_only_with_what_the_replay_reads() -> Result<()> {
    let mut col = Collection::new();
    let deck = DeckAdder::new("deck").add(&mut col);
    let other = DeckAdder::new("other").with_config(|_| {}).add(&mut col);
    let card = CardAdder::new().deck(deck.id).add(&mut col)[0].id;
    add_review(&mut col, card, 1_000_000);
    let stamp = col.rwkv_offline_replay_stamp()?.unwrap();

    let mut config = col.get_deck_config(DeckConfigId(1), false)?.unwrap();
    config.inner.learn_steps = vec![2.0, 20.0];
    col.add_or_update_deck_config(&mut config)?;
    assert_eq!(col.rwkv_offline_replay_stamp()?, Some(stamp));

    add_review(&mut col, card, 2_000_000);
    let stamp = stamp.appended(2_000_000);
    assert_eq!(col.rwkv_offline_replay_stamp()?, Some(stamp));

    col.set_deck(&[card], other.id)?;
    let moved = col.rwkv_offline_replay_stamp()?.unwrap();
    assert_ne!(moved, stamp);

    let mut deck = col.storage.get_deck(deck.id)?.unwrap();
    deck.normal_mut()?.config_id = other.config_id().unwrap().0;
    col.add_or_update_deck(&mut deck)?;
    let switched = col.rwkv_offline_replay_stamp()?.unwrap();
    assert_ne!(switched, moved);

    col.set_v2_rollover(9)?;
    assert_ne!(col.rwkv_offline_replay_stamp()?.unwrap(), switched);

    let before_answer = col.rwkv_offline_replay_stamp()?;
    col.transact(Op::AnswerCard, |col| {
        let _ = col.add_revlog_entry_undoable(RevlogEntry {
            id: RevlogId(3_000_000),
            cid: card,
            button_chosen: 3,
            review_kind: RevlogReviewKind::Learning,
            ..Default::default()
        })?;
        Ok(())
    })?;
    assert_ne!(col.rwkv_offline_replay_stamp()?, before_answer);
    let _ = col.undo()?;
    assert_eq!(col.rwkv_offline_replay_stamp()?, before_answer);

    col.set_config(
        FSRS_PRESET_OVERLAY_CONFIG_KEY,
        &FsrsPresetOverlay {
            presets: vec![AddonFsrsPreset {
                id: "addon:x".into(),
                name: "x".into(),
                fsrs_version: AddonFsrsVersion::Six,
                params: vec![1.0; 21],
                desired_retention: 0.9,
                historical_retention: 0.9,
                ..Default::default()
            }],
            rules: vec![FsrsPresetRule {
                search: "deck:other".into(),
                preset_id: "addon:x".into(),
            }],
            ..Default::default()
        },
    )?;
    assert_eq!(col.rwkv_offline_replay_stamp()?, None);
    Ok(())
}

#[test]
fn undo_keeps_instant_queue_scores_while_history_rebuilds() -> Result<()> {
    let (mut col, _dir) = open_fs_test_collection("rwkv-undo-keeps-scores");
    let first = CardAdder::new().add(&mut col)[0].id;
    let second = CardAdder::new().add(&mut col)[0].id;
    col.set_due_date(&[first, second], "0", None)?;
    answer_next(&mut col)?;
    let mut config = col.storage.get_deck_config(DeckConfigId(1))?.unwrap();
    config.inner.rwkv_review_enabled = true;
    config.inner.rwkv_review_instant_order_enabled = true;
    col.storage.update_deck_conf(&config)?;
    col.clear_study_queues();
    let mut runtime = RwkvOfflineRuntime::load(test_model())?;
    col.rwkv_offline_sync_history(&mut runtime)?;
    assert_eq!(runtime.identity.as_ref().unwrap().review_count, 1);
    col.state.rwkv_offline = Some(Box::new(runtime));
    col.set_rwkv_review_queue_scores(DeckId(1), [(first, 0.5), (second, 0.5)].into())?;

    col.undo()?;
    col.clear_study_queues();
    col.rwkv_offline_before_queue_build(DeckId(1));
    let days_elapsed = col.timing_today()?.days_elapsed;
    let scores = col.rwkv_review_queue_scores(DeckId(1), days_elapsed);

    let started = Instant::now();
    while col.rwkv_offline_build_running() && started.elapsed().as_secs() < 120 {
        let _ = col.rwkv_offline_take_built();
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(scores.map(|scores| scores.len()), Some(2));
    Ok(())
}
