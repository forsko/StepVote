"""StepVote: Confidence-Guided Step-Level Resampling and Adaptive Voting."""

from .config import StepVoteConfig
from .confidence import (
    compute_step_mean_nll,
    first_nll_jump,
    local_rollback,
    lowest_window,
    step_confidences,
    token_confidence_from_top_logprobs,
)
from .steps import decode_positions, prefix_from_steps, split_steps, step_char_bounds
from .voting import Candidate, answer_from, build_dual_track_candidates, equivalent, weighted_vote

__all__ = [
    "StepVoteConfig",
    "Candidate",
    "answer_from",
    "equivalent",
    "weighted_vote",
    "build_dual_track_candidates",
    "token_confidence_from_top_logprobs",
    "lowest_window",
    "local_rollback",
    "compute_step_mean_nll",
    "first_nll_jump",
    "step_confidences",
    "split_steps",
    "prefix_from_steps",
    "step_char_bounds",
    "decode_positions",
]
