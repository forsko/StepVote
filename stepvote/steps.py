"""Step segmentation, prefix assembly, and UTF-8 token-to-text alignment."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

STEP_SEPARATOR = "\n\n"


def split_steps(text: str) -> List[str]:
    """Split a reasoning trajectory into non-empty blank-line-separated steps."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    blocks = [part.strip() for part in cleaned.split(STEP_SEPARATOR) if part.strip()]
    return blocks if blocks else [cleaned]


def prefix_from_steps(steps: Sequence[str], keep_steps: int) -> str:
    """Concatenate the first `keep_steps` complete steps as the shared prefix P_i."""
    keep = max(0, min(keep_steps, len(steps)))
    if keep == 0:
        return ""
    return STEP_SEPARATOR.join(steps[:keep]) + STEP_SEPARATOR


def step_char_bounds(response: str, steps: Sequence[str]) -> List[Tuple[int, int]]:
    """Locate character [start, end) intervals for each step inside `response`."""
    bounds: List[Tuple[int, int]] = []
    pos = 0
    for step in steps:
        idx = response.find(step, pos)
        if idx < 0:
            idx = pos
        bounds.append((idx, idx + len(step)))
        pos = idx + len(step)
    return bounds


def _byte_decoder() -> Dict[str, int]:
    """Reversible GPT-2 / Qwen2 byte-level BPE alphabet mapping."""
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    remaining = [b for b in range(256) if b not in visible]
    encoded = visible + list(range(256, 256 + len(remaining)))
    return dict(zip(map(chr, encoded), visible + remaining))


BYTE_DECODER = _byte_decoder()


def decode_positions(tokenizer: Any, token_ids: Sequence[int], text: str) -> List[Tuple[int, int]]:
    """Map visible emitted tokens to their starting UTF-8 byte offsets in `text`."""
    expected = text.encode("utf-8")
    spans: List[Tuple[int, int]] = []
    decoded = bytearray()
    pieces = tokenizer.convert_ids_to_tokens(list(token_ids))
    special = set(getattr(tokenizer, "all_special_ids", []))
    for index, (token_id, piece) in enumerate(zip(token_ids, pieces)):
        if len(decoded) >= len(expected):
            break
        if token_id in special:
            continue
        spans.append((index, len(decoded)))
        decoded.extend(BYTE_DECODER[ch] for ch in piece)
    if bytes(decoded[: len(expected)]) != expected:
        decoded = bytearray()
        spans = []
        for index, (token_id, piece) in enumerate(zip(token_ids, pieces)):
            if token_id in special:
                continue
            visible = decoded.decode("utf-8", errors="ignore").encode("utf-8")
            if len(visible) >= len(expected):
                break
            spans.append((index, len(visible)))
            decoded.extend(BYTE_DECODER[ch] for ch in piece)
        if bytes(decoded).decode("utf-8", errors="replace").encode("utf-8")[: len(expected)] != expected:
            raise ValueError(f"Token-to-UTF8 alignment failed for prefix: {text[:80]!r}")
    return spans
