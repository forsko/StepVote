"""GPU-free unit tests verifying StepVote mathematical formulas (Eqs. 4-9)."""

from __future__ import annotations

import math
import unittest

from stepvote.confidence import (
    first_nll_jump,
    local_rollback,
    lowest_window,
    step_confidences,
    token_confidence_from_top_logprobs,
)
from stepvote.steps import prefix_from_steps, split_steps, step_char_bounds
from stepvote.voting import (
    Candidate,
    answer_from,
    build_dual_track_candidates,
    equivalent,
    pairwise_high_vote,
    weighted_vote,
)
from eval.evaluate_results import match_equal_budget_sc
import numpy as np


class TestStepVoteCore(unittest.TestCase):
    def test_token_confidence_eq4(self) -> None:
        logps = [-0.1] * 5 + [-1.5] * 15
        score = token_confidence_from_top_logprobs(logps, top_k=20)
        self.assertAlmostEqual(score, (0.5 + 22.5) / 20.0, places=6)

    def test_sliding_window_preserves_localized_drop_eq5_eq6(self) -> None:
        # Step 1 has steady high confidence ~16.0
        step1 = [16.0] * 12
        # Step 2 is long (24 tokens) with a localized 4-token drop to 12.0:
        # Full-step mean only drops from 16.0 to 15.33, whereas w=4 window drops to 12.0!
        step2 = [16.0] * 10 + [12.0] * 4 + [16.0] * 10
        step3 = [15.8] * 8

        self.assertAlmostEqual(lowest_window(step2, window_width=4), 12.0, places=6)
        keep, triggered, scores = local_rollback([step1, step2, step3], window_width=8, threshold=0.3)
        self.assertTrue(triggered)
        self.assertEqual(keep, 1)  # Retain step 1, resample from step 2
        self.assertAlmostEqual(scores[1], 14.0, places=6)

    def test_local_rollback_fallback_rule(self) -> None:
        # Monotonically increasing confidence -> no drop > delta -> fallback to max(L_i - 1, 0)
        keep, triggered, _ = local_rollback([[14.0, 14.2], [15.0, 15.1], [15.5, 15.6]], window_width=8, threshold=0.3)
        self.assertFalse(triggered)
        self.assertEqual(keep, 2)

        # Single-step trajectory falls back to 0 retained steps
        keep_single, trig_single, _ = local_rollback([[15.0, 15.0]], window_width=8, threshold=0.3)
        self.assertFalse(trig_single)
        self.assertEqual(keep_single, 0)

    def test_prefix_and_dual_track_weights_eq7_eq8(self) -> None:
        init_text = "Step 1: Let x = 3.\n\nStep 2: Then 2x = 8.\n\nFinal Answer: \\boxed{8}"
        steps = split_steps(init_text)
        self.assertEqual(len(steps), 3)
        prefix = prefix_from_steps(steps, keep_steps=1)
        self.assertEqual(prefix, "Step 1: Let x = 3.\n\n")

        bounds = step_char_bounds(init_text, steps)
        # Assign 1 byte per ASCII char for test positions
        init_starts = [0, 8, bounds[1][0], bounds[2][0]]
        init_conf = [18.0, 18.0, 10.0, 10.0]
        suf_text = "Step 2: Then 2x = 6.\n\nFinal Answer: \\boxed{6}"
        suf_starts = [0, 10]
        suf_conf = [17.0, 19.0]

        z0, z1 = build_dual_track_candidates(
            init_text, init_starts, init_conf, 20,
            boundary_char_idx=bounds[1][0], keep_steps=1,
            suffix_text=suf_text, suffix_starts=suf_starts, suffix_conf=suf_conf, suffix_tokens=12,
        )
        self.assertEqual(z0.answer, "8")
        self.assertEqual(z1.answer, "6")
        self.assertAlmostEqual(z0.global_conf, 14.0, places=6)
        # z1 concatenates cached prefix scores [18.0, 18.0] with suffix scores [17.0, 19.0] -> mean 18.0
        self.assertAlmostEqual(z1.global_conf, 18.0, places=6)

    def test_adaptive_voting_overturns_low_confidence_plurality_eq9(self) -> None:
        # 3 noisy wrong answers "12" (mean conf 11.0 -> total 33.0) vs 2 high-conf right answers "12.5" / "25/2" (mean 18.5 -> total 37.0)
        pool = [
            Candidate("...", "12", global_conf=11.0, suffix_conf=11.0, generated_tokens=100),
            Candidate("...", "12", global_conf=11.0, suffix_conf=11.0, generated_tokens=100),
            Candidate("...", "12", global_conf=11.0, suffix_conf=11.0, generated_tokens=100),
            Candidate("...", "12.5", global_conf=18.5, suffix_conf=18.5, generated_tokens=90),
            Candidate("...", "12.50", global_conf=18.5, suffix_conf=18.5, generated_tokens=90),
        ]
        self.assertEqual(weighted_vote(pool, mode="uniform"), "12")
        self.assertTrue(equivalent(weighted_vote(pool, mode="global"), "12.5"))

    def test_answer_extraction_and_nll_baseline(self) -> None:
        self.assertEqual(answer_from("Work...\nFinal Answer: \\boxed{\\frac{3}{4}}"), "\\frac{3}{4}")
        self.assertTrue(equivalent("1,250.00", "1250"))
        keep, trig = first_nll_jump([0.25, 0.28, 0.45, 0.30], threshold=0.1)
        self.assertTrue(trig)
        self.assertEqual(keep, 2)

    def test_pairwise_high_and_equal_budget_matching(self) -> None:
        pool = [
            Candidate("...", "10", global_conf=12.0, suffix_conf=11.0, generated_tokens=100),
            Candidate("...", "15", global_conf=17.0, suffix_conf=18.0, generated_tokens=60),
            Candidate("...", "10", global_conf=16.0, suffix_conf=17.5, generated_tokens=100),
            Candidate("...", "15", global_conf=18.0, suffix_conf=19.0, generated_tokens=70),
        ]
        self.assertEqual(pairwise_high_vote(pool), "15")

        acc_mat = {
            "SC@1": np.array([[1.0], [0.0], [0.0], [1.0]]),
            "SC@2": np.array([[1.0], [1.0], [0.0], [1.0]]),
            "SC@3": np.array([[1.0], [1.0], [0.0], [1.0]]),
            "StepVote": np.array([[1.0], [1.0], [1.0], [1.0]]),
        }
        tok_mat = {
            "SC@1": np.array([[200.0]] * 4),
            "SC@2": np.array([[410.0]] * 4),
            "SC@3": np.array([[620.0]] * 4),
            "StepVote": np.array([[430.0]] * 4),
        }
        matched = match_equal_budget_sc("StepVote", acc_mat, tok_mat)
        self.assertEqual(matched["closest_mean_budget"]["matched_baseline"], "SC@2")
        self.assertEqual(matched["max_under_budget"]["matched_baseline"], "SC@2")
        self.assertAlmostEqual(matched["closest_mean_budget"]["delta_accuracy_pp"], 25.0, places=2)


if __name__ == "__main__":
    unittest.main()
