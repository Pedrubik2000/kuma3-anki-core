// Copyright: Ankitects Pty Ltd and contributors
// License: GNU AGPL, version 3 or later; http://www.gnu.org/licenses/agpl.html

use super::*;

#[cfg(test)]
#[path = "offline_grade_curve_tests.rs"]
mod grade_curve_tests;

pub(super) struct CurvePrediction {
    s90s: [Option<f32>; 4],
    grade_targets: Option<CurveGradeTargets>,
}

struct CurveGradeTargets {
    current: CardState,
    next: [CardState; 4],
    targets: [Option<f32>; 4],
    requested_override: Option<f32>,
}

impl CurvePrediction {
    pub(super) fn new(s90s: [Option<f32>; 4]) -> Self {
        Self {
            s90s,
            grade_targets: None,
        }
    }
}

impl Collection {
    pub(crate) fn rwkv_offline_curve_s90(
        &self,
        card_id: CardId,
        rating_index: usize,
    ) -> Option<f32> {
        self.state
            .rwkv_offline
            .as_ref()?
            .curve_predictions
            .get(&card_id)?
            .s90s[rating_index]
    }

    pub(crate) fn rwkv_offline_forget_curve(&mut self, card_id: CardId) {
        if let Some(runtime) = self.state.rwkv_offline.as_mut() {
            runtime.curve_predictions.remove(&card_id);
        }
    }

    pub(crate) fn rwkv_offline_record_curve_grade_targets(
        &mut self,
        card_id: CardId,
        current: CardState,
        next: [CardState; 4],
        targets: [Option<f32>; 4],
        requested_override: Option<f32>,
    ) {
        if let Some(prediction) = self
            .state
            .rwkv_offline
            .as_mut()
            .and_then(|runtime| runtime.curve_predictions.get_mut(&card_id))
        {
            prediction.grade_targets = Some(CurveGradeTargets {
                current,
                next,
                targets,
                requested_override,
            });
        }
    }

    pub(crate) fn rwkv_offline_curve_grade_target(
        &self,
        answer: &CardAnswer,
        index: usize,
    ) -> Option<f32> {
        let prediction = self
            .state
            .rwkv_offline
            .as_ref()?
            .curve_predictions
            .get(&answer.card_id)?;
        let grades = prediction.grade_targets.as_ref()?;
        (grades.current == answer.current_state
            && grades.next[index] == answer.new_state
            && grades.requested_override == answer.desired_retention_override)
            .then_some(grades.targets[index])
            .flatten()
    }
}
