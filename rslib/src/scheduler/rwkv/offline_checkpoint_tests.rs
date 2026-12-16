// Copyright: Ankitects Pty Ltd and contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

use super::*;
use crate::revlog::RevlogEntry;
use crate::revlog::RevlogReviewKind;
use crate::tests::open_fs_test_collection;
use crate::tests::CardAdder;

const DAY: i64 = 86_400_000;

fn test_model() -> OfflineModel {
    OfflineModel {
        path: Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../qt/aqt/rwkv_inference/sm56/weights.f32.bin"),
        precision: StatePrecision::Int8,
    }
}

fn add_review(col: &mut Collection, card_id: CardId, id: i64) {
    col.transact_no_undo(|col| {
        let _ = col.add_revlog_entry_undoable(RevlogEntry {
            id: RevlogId(id),
            cid: card_id,
            button_chosen: 3,
            interval: 5,
            last_interval: 3,
            ease_factor: 2500,
            review_kind: RevlogReviewKind::Review,
            ..Default::default()
        })?;
        Ok(())
    })
    .unwrap();
}

fn make_review_cards(col: &mut Collection, card_ids: &[CardId]) -> Result<()> {
    let mut cards = col.all_cards_for_ids(card_ids, false)?;
    for card in &mut cards {
        card.ctype = CardType::Review;
        card.queue = CardQueue::Review;
    }
    let _ = col.update_cards_maybe_undoable(cards, true)?;
    Ok(())
}

fn plan(
    col: &mut Collection,
    expected: Option<RwkvHistoricalReviewIdentity>,
    saved_checkpoint: Option<RwkvHistoricalReviewIdentity>,
) -> Result<HistoryPlan> {
    let mut request = col.rwkv_offline_history_request()?;
    request.expected_identity = expected;
    let history = col.read_rwkv_historical_reviews(
        request,
        RwkvHistoricalReplayOptions {
            recovery_checkpoint_max_age_millis: Some(checkpoint::CHECKPOINT_MAX_AGE_MILLIS),
            ..Default::default()
        },
    )?;
    Ok(history_plan(history, TimestampMillis(0), None, saved_checkpoint)?.unwrap())
}

#[test]
fn a_change_after_the_checkpoint_replays_only_from_it() -> Result<()> {
    let (mut col, _dir) = open_fs_test_collection("rwkv-checkpoint");
    let first = CardAdder::new().add(&mut col)[0].id;
    let second = CardAdder::new().add(&mut col)[0].id;
    make_review_cards(&mut col, &[first, second])?;
    let now = TimestampMillis::now().0;
    for (card, days) in [(first, 20), (second, 19), (first, 12), (second, 2)] {
        add_review(&mut col, card, now - days * DAY);
    }
    add_review(&mut col, first, now - 3 * DAY);
    add_review(&mut col, first, now - DAY);
    let state_path = col.col_path.with_extension("rwkv-offline");
    let header = offline_state::header(&test_model().into())?;

    let full = plan(&mut col, None, None)?;
    assert!(full.reset);
    assert_eq!(full.checkpoint.as_ref().unwrap().review_count, 3);
    let mut runtime = RwkvOfflineRuntime::load(test_model())?;
    runtime.apply_history_plan(full, &state_path)?;
    runtime.finish_saving();
    let saved = checkpoint::read_checkpoint_identity(&state_path, &header).unwrap();
    assert_eq!(saved.review_count, 3);

    col.storage
        .db
        .execute("delete from revlog where id = ?", [now - 3 * DAY])?;
    let changed = plan(&mut col, runtime.identity.clone(), Some(saved.clone()))?;
    assert!(!changed.reset);
    assert_eq!(changed.restore.as_ref(), Some(&saved));
    assert_eq!(changed.review_ids.len(), 2);
    let identity = changed.identity.clone();
    let mut restored = RwkvOfflineRuntime::load(test_model())?;
    restored.restore_checkpoint(&state_path, &saved)?;
    restored.apply_history_plan(changed, &state_path)?;
    assert_eq!(restored.identity.as_ref(), Some(&identity));

    let mut fresh = RwkvOfflineRuntime::load(test_model())?;
    fresh.apply_history_plan(plan(&mut col, None, None)?, &state_path)?;
    assert_eq!(fresh.identity.as_ref(), Some(&identity));
    let rows = col
        .rwkv_review_input_rows_for_cards(RwkvReviewInputRowsForCardsRequest {
            card_ids: vec![first.0, second.0],
            include_new_cards: true,
            ..Default::default()
        })?
        .rows;
    let restored = score_rows(&mut restored, &rows)?;
    let fresh = score_rows(&mut fresh, &rows)?;
    assert_eq!(restored.len(), 2);
    for (restored, fresh) in restored.iter().zip(&fresh) {
        assert!((restored.retrievability - fresh.retrievability).abs() < 1e-3);
    }
    Ok(())
}

#[test]
fn a_change_before_the_checkpoint_replays_everything() -> Result<()> {
    let (mut col, _dir) = open_fs_test_collection("rwkv-checkpoint-old");
    let card = CardAdder::new().add(&mut col)[0].id;
    make_review_cards(&mut col, &[card])?;
    let now = TimestampMillis::now().0;
    for days in [20, 15, 12, 2, 1] {
        add_review(&mut col, card, now - days * DAY);
    }
    let state_path = col.col_path.with_extension("rwkv-offline");
    let header = offline_state::header(&test_model().into())?;
    let mut runtime = RwkvOfflineRuntime::load(test_model())?;
    runtime.apply_history_plan(plan(&mut col, None, None)?, &state_path)?;
    runtime.finish_saving();
    let saved = checkpoint::read_checkpoint_identity(&state_path, &header).unwrap();

    col.storage
        .db
        .execute("delete from revlog where id = ?", [now - 15 * DAY])?;
    let changed = plan(&mut col, runtime.identity.clone(), Some(saved))?;
    assert!(changed.reset);
    assert!(changed.restore.is_none());
    Ok(())
}
