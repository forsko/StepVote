"""Decoding-time distributional confidence (Eq. 4) and sliding-window rollback (Eqs. 5-6)."""

from __future__ import annotations

from math import isfinite
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .steps import step_char_bounds


def token_confidence_from_top_logprobs(logprobs: Sequence[float], top_k: int = 20) -> float:
    """Compute position confidence c_{it} = -(1/k) * sum_{v in V_{it,k}} log p(v | h_{it}) (Eq. 4)."""
    if len(logprobs) < top_k or not all(isfinite(v) for v in logprobs[:top_k]):
        raise ValueError(f"Expected at least {top_k} finite raw top-k log probabilities.")
    return -sum(logprobs[:top_k]) / top_k


def token_confidence_from_vllm_dict(entries: Dict[int, Any], top_k: int = 20) -> float:
    """Extract top-k raw logprobs sorted by rank from a vLLM logprob dictionary."""
    top = sorted(entries.values(), key=lambda item: item.rank)[:top_k]
    return token_confidence_from_top_logprobs([ float(item.logprob) for item in top ], top_k=top_k)


def step_confidences(text: str, byte_starts: Sequence[int], confidences: Sequence[float], steps: Sequence[str]) -> List[List[float]]:
    """Slice position-level confidences into steps using UTF-8 byte boundaries."""
    char_to_byte = [0]
    for ch in text:
        char_to_byte.append(char_to_byte[-1] + len(ch.encode("utf-8")))
    aligned = list(zip(byte_starts, confidences))
    return [
        [val for b_start, val in aligned if char_to_byte[left] <= b_start < char_to_byte[right]]
        for left, right in step_char_bounds(text, steps)
    ]


def lowest_window(values: Sequence[float], window_width: int) -> Optional[float]:
    """Compute intra-step minimum sliding-window mean q_{ij} (Eq. 5).

    For steps shorter than `window_width`, w_{ij} = min(w, n_{ij}) reduces to the step mean.
    """
    if not values:
        return None
    w_eff = min(window_width, len(values))
    prefix_sums = [0.0]
    for v in values:
        prefix_sums.append(prefix_sums[-1] + v)
    return min(
        (prefix_sums[a + w_eff] - prefix_sums[a]) / w_eff
        for a in range(len(values) - w_eff + 1)
    )


def local_rollback(
    step_token_scores: Sequence[Sequence[float]],
    window_width: int = 8,
    threshold: float = 0.3,
) -> Tuple[int, bool, List[Optional[float]]]:
    """Determine retained prefix step count r_i under local sliding-window rollback (Eq. 6).

    Returns `(r_i, triggered, step_local_scores)`:
    - Searches for the smallest step index j >= 2 (1-indexed) where q_{i,j-1} - q_{ij} > delta,
      retaining r_i = j - 1 steps.
    - Falls back to r_i = max(L_i - 1, 0) if no drop exceeds `threshold` or any step lacks scores.
    """
    n_steps = len(step_token_scores)
    local_scores = [lowest_window(group, window_width) for group in step_token_scores]
    if n_steps == 0:
        return 0, False, []
    if any(s is None for s in local_scores):
        return max(n_steps - 1, 0), False, local_scores
    for idx in range(1, n_steps):
        if float(local_scores[idx - 1]) - float(local_scores[idx]) > threshold:
            return idx, True, local_scores
    return max(n_steps - 1, 0), False, local_scores


def compute_step_mean_nll(
    token_logprobs: Sequence[float],
    token_offsets: Sequence[int],
    bounds: Sequence[Tuple[int, int]],
) -> List[float]:
    """StepBack-NLL baseline: mean negative log-likelihood per step (Eq. 12)."""
    nlls: List[float] = []
    ti = 0
    for start, end in bounds:
        while ti < len(token_offsets) and token_offsets[ti] < start:
            ti += 1
        vals: List[float] = []
        scan = ti
        while scan < len(token_offsets) and token_offsets[scan] < end:
            vals.append(token_logprobs[scan])
            scan += 1
        nlls.append(-sum(vals) / len(vals) if vals else 0.0)
    return nlls


def first_nll_jump(step_nlls: Sequence[float], threshold: float = 0.1) -> Tuple[int, bool]:
    """StepBack-NLL baseline: retain steps before first N_{ij} - N_{i,j-1} > threshold."""
    n_steps = len(step_nlls)
    for idx in range(1, n_steps):
        if step_nlls[idx] - step_nlls[idx - 1] > threshold:
            return idx, True
    return max(n_steps - 1, 0), False
