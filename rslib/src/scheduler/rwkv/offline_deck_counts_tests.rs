// Copyright: Ankitects Pty Ltd and contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

use super::super::refresh_tests::offline_review_collection;
use super::*;

fn scored_at(col: &Collection) -> TimestampSecs {
    col.state.rwkv_offline.as_ref().unwrap().scopes[&DeckId(1)].computed_at
}

fn age_scores(col: &mut Collection, secs: i64) -> TimestampSecs {
    let at = TimestampSecs::now().adding_secs(-secs);
    col.state
        .rwkv_offline
        .as_mut()
        .unwrap()
        .scopes
        .get_mut(&DeckId(1))
        .unwrap()
        .computed_at = at;
    at
}

#[test]
fn deck_list_and_queue_count_from_the_same_scores() -> Result<()> {
    let (_dir, mut col) = offline_review_collection(
        "../qt/aqt/rwkv_inference/sm56/weights.f32.bin",
        1,
        false,
        3,
        0,
        false,
    )?;
    col.get_queued_cards(1, false, false)?;
    col.rwkv_offline_before_deck_counts();
    assert!(col.state.card_queues.is_some());

    age_scores(&mut col, DECK_COUNT_SCORE_MAX_AGE_SECS + 80);
    col.rwkv_offline_before_deck_counts();
    assert!(col.state.card_queues.is_none());

    let listed = age_scores(&mut col, QUEUE_SCORE_MAX_AGE_SECS + 30);
    col.rwkv_offline_before_deck_counts();
    col.get_queued_cards(1, false, false)?;
    assert_eq!(scored_at(&col), listed);

    let reviewing = age_scores(&mut col, QUEUE_SCORE_MAX_AGE_SECS + 30);
    col.invalidate_rwkv_review_queue();
    col.get_queued_cards(1, false, false)?;
    assert_ne!(scored_at(&col), reviewing);
    Ok(())
}
