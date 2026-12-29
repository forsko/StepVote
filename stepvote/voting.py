"""Dual-track candidate assembly (Eqs. 7-8), answer equivalence, and adaptive voting (Eq. 9)."""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Optional, Sequence, Tuple


@dataclass
class Candidate:
    """Single reasoning trajectory (initial or resampled) in the 2m voting pool."""

    text: str
    answer: str
    global_conf: Optional[float]
    suffix_conf: Optional[float]
    generated_tokens: int


def extract_boxed_answer(text: str) -> str:
    """Extract the last balanced `\\boxed{...}` expression from `text`."""
    idx = (text or "").rfind("\\boxed")
    if idx < 0:
        return ""
    depth = 0
    start = None
    for i in range(idx, len(text)):
        if text[i] == "{":
            if depth == 0:
                start = i
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0 and start is not None:
                return text[start + 1 : i].strip()
    return ""


def parse_decimal(answer: str) -> Optional[Decimal]:
    """Parse finite integer or decimal strings (supporting thousands commas)."""
    cleaned = (answer or "").strip()
    if not cleaned:
        return None
    if "," in cleaned and not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", cleaned):
        return None
    try:
        val = Decimal(cleaned.replace(",", ""))
        return val.normalize() if val.is_finite() else None
    except InvalidOperation:
        return None


@functools.lru_cache(maxsize=16384)
def answer_from(text: str) -> str:
    """Unified answer extractor: last \\boxed{...} -> Final Answer: -> numeric last line."""
    boxed = extract_boxed_answer(text)
    if boxed:
        return boxed
    marker = re.findall(r"Final\s+Answer\s*:\s*([^\n]+)", text or "", re.I)
    if marker:
        return marker[-1].strip(" *$").rstrip(".").rstrip("$")
    lines = (text or "").rstrip().splitlines()
    last = lines[-1].strip(" *").rstrip(".") if lines else ""
    return last if parse_decimal(last) is not None else ""


@functools.lru_cache(maxsize=16384)
def _math_verify_parse(expr: str):
    from math_verify import parse

    if not expr or len(expr) > 500:
        return []
    return parse(
        r"$\boxed{" + expr + r"}$",
        fallback_mode="no_fallback",
        extraction_mode="first_match",
        parsing_timeout=1,
    )


@functools.lru_cache(maxsize=32768)
def equivalent(left: str, right: str) -> bool:
    """Check mathematical equivalence via exact match, decimal normalization, and Math-Verify."""
    if not left or not right:
        return False
    if re.sub(r"\s+", "", left) == re.sub(r"\s+", "", right):
        return True
    dec_l, dec_r = parse_decimal(left), parse_decimal(right)
    if dec_l is not None and dec_r is not None:
        return dec_l == dec_r
    try:
        from math_verify import verify

        parsed_l, parsed_r = _math_verify_parse(left), _math_verify_parse(right)
        return bool(parsed_l and parsed_r and verify(parsed_l, parsed_r, timeout_seconds=1))
    except ImportError:
        return False


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def build_dual_track_candidates(
    initial_text: str,
    initial_starts: Sequence[int],
    initial_conf: Sequence[float],
    initial_tokens: int,
    boundary_char_idx: int,
    keep_steps: int,
    suffix_text: str,
    suffix_starts: Sequence[int],
    suffix_conf: Sequence[float],
    suffix_tokens: int,
) -> Tuple[Candidate, Candidate]:
    """Construct paired candidates (z_i^0, z_i^1) and their full-trajectory weights (Eqs. 7-8)."""
    if keep_steps > 0:
        boundary_byte = len(initial_text[:boundary_char_idx].encode("utf-8"))
    else:
        lead_ws = len(initial_text) - len(initial_text.lstrip())
        boundary_byte = len(initial_text[:lead_ws].encode("utf-8"))

    prefix_conf = [v for b, v in zip(initial_starts, initial_conf) if keep_steps > 0 and b < boundary_byte]
    orig_suffix_conf = [v for b, v in zip(initial_starts, initial_conf) if b >= boundary_byte]

    suf_ws = len(suffix_text) - len(suffix_text.lstrip())
    suf_cut = len(suffix_text[:suf_ws].encode("utf-8"))
    new_suffix_conf = [v for b, v in zip(suffix_starts, suffix_conf) if b >= suf_cut]

    z0 = Candidate(
        text=initial_text,
        answer=answer_from(initial_text),
        global_conf=_mean(initial_conf),
        suffix_conf=_mean(orig_suffix_conf),
        generated_tokens=initial_tokens,
    )
    z1 = Candidate(
        text=suffix_text,
        answer=answer_from(suffix_text),
        global_conf=_mean(list(prefix_conf) + list(suffix_conf)),
        suffix_conf=_mean(new_suffix_conf),
        generated_tokens=suffix_tokens,
    )
    return z0, z1


def weighted_vote(
    candidates: Sequence[Candidate],
    mode: str = "global",
    temperature: Optional[float] = None,
) -> str:
    """Aggregate equivalent answers with adaptive trajectory confidence weights (Eq. 9).

    - `mode="global"`: StepVote full-trajectory linear mean confidence G(z).
    - `mode="uniform"`: Equal-weight majority voting (SC / StepBack-NLL).
    - `mode="suffix"`: Suffix-only mean confidence ablation.
    - Ties are broken deterministically by the earliest group receiving a valid vote.
    """
    raw_weights = []
    for c in candidates:
        if mode == "uniform":
            raw_weights.append(1.0)
        elif mode == "global":
            raw_weights.append(c.global_conf)
        elif mode == "suffix":
            raw_weights.append(c.suffix_conf)
        else:
            raise ValueError(f"Unsupported vote mode: {mode}")

    if temperature is not None:
        valid_vals = [w for w, c in zip(raw_weights, candidates) if w is not None and c.answer]
        max_w = max(valid_vals, default=0.0)
        eff_weights = [
            math.exp((w - max_w) / temperature) if (w is not None and c.answer) else 0.0
            for w, c in zip(raw_weights, candidates)
        ]
    else:
        eff_weights = [w if w is not None else 0.0 for w in raw_weights]

    group_leaders: list[str] = []
    group_totals: list[float] = []
    for cand, w in zip(candidates, eff_weights):
        if not cand.answer or w <= 0:
            continue
        for g_idx, leader in enumerate(group_leaders):
            if equivalent(leader, cand.answer):
                group_totals[g_idx] += w
                break
        else:
            group_leaders.append(cand.answer)
            group_totals.append(w)

    if not group_leaders:
        return ""
    best_idx = max(range(len(group_leaders)), key=group_totals.__getitem__)
    return group_leaders[best_idx]


def pairwise_high_vote(candidates: Sequence[Candidate]) -> str:
    """Pairwise single-choice diagnostic (Sec. 6.2 Table 6): keep higher suffix-confidence branch per pair."""
    selected: list[Candidate] = []
    for idx in range(0, len(candidates), 2):
        z0, z1 = candidates[idx], candidates[idx + 1]
        s0 = z0.suffix_conf if z0.suffix_conf is not None else float("-inf")
        s1 = z1.suffix_conf if z1.suffix_conf is not None else float("-inf")
        selected.append(z1 if s1 > s0 else z0)
    return weighted_vote(selected, mode="uniform")
