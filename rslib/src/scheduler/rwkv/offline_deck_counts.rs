// Copyright: Ankitects Pty Ltd and contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

use super::*;

#[cfg(test)]
#[path = "offline_deck_counts_tests.rs"]
mod tests;

impl Collection {
    pub(crate) fn rwkv_offline_before_deck_counts(&mut self) {
        let scored = self.with_rwkv_offline_runtime("deck counts", |col, runtime| {
            col.rwkv_offline_sync_history(runtime)?;
            col.rwkv_offline_install_deck_count_scores_inner(
                runtime,
                DECK_COUNT_SCORE_MAX_AGE_SECS,
            )?;
            Ok(())
        });
        if !scored {
            self.clear_rwkv_deck_count_scores();
        }
    }

    pub(super) fn rwkv_offline_queue_score_max_age(&mut self) -> Result<i64> {
        let day = self.timing_today()?.days_elapsed;
        let listed = self.take_rwkv_deck_count_scores_for_day(day);
        let max_age = if listed.is_empty() {
            QUEUE_SCORE_MAX_AGE_SECS
        } else {
            DECK_COUNT_SCORE_MAX_AGE_SECS
        };
        self.restore_rwkv_deck_count_scores(day, listed);
        Ok(max_age)
    }

    pub(super) fn rwkv_offline_install_deck_count_scores_inner(
        &mut self,
        runtime: &mut RwkvOfflineRuntime,
        max_age_secs: i64,
    ) -> Result<usize> {
        let scopes = self.rwkv_offline_instant_scopes()?;
        self.clear_rwkv_deck_count_scores();
        let mut scored = 0;
        let mut rescored = false;
        for scope in scopes {
            let version = |runtime: &RwkvOfflineRuntime| {
                runtime
                    .scopes
                    .get(&scope.id)
                    .map(|scores| (scores.computed_at, scores.generation))
            };
            let before = version(runtime);
            let cards = self.rwkv_offline_scope_scores(runtime, &scope, max_age_secs, false)?;
            rescored |= version(runtime) != before;
            scored += cards.len();
            let entries = self.rwkv_offline_score_entries(&scope, &cards)?;
            self.set_rwkv_deck_count_score_entries(scope.id, entries)?;
            for child in self.storage.child_decks(&scope)? {
                let tree = self.rwkv_offline_deck_tree_ids(&child)?;
                let child_cards: Vec<_> = cards
                    .iter()
                    .filter(|card| tree.contains(&card.deck_id))
                    .copied()
                    .collect();
                let entries = self.rwkv_offline_score_entries(&child, &child_cards)?;
                self.set_rwkv_deck_count_score_entries(child.id, entries)?;
            }
        }
        if rescored {
            self.invalidate_rwkv_review_queue();
        }
        Ok(scored)
    }
}
