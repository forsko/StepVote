"""Benchmark loaders for GSM8K and MATH-500 (local JSONL or HuggingFace datasets)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from random import Random
from typing import List, Optional, Tuple

ProblemRecord = Tuple[int, str, str]


def _read_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_benchmark(
    split: str,
    data_path: Optional[str | Path] = None,
    dev_seed: int = 20261126,
) -> List[ProblemRecord]:
    """Load `(qid, question, gold_answer)` tuples for `gsm8k`, `math500`, or `dev` (100 GSM8K train)."""
    env_override = os.environ.get(f"STEPVOTE_{split.upper()}_PATH")
    resolved = Path(data_path or env_override) if (data_path or env_override) else None

    if split == "gsm8k":
        if resolved and resolved.exists():
            rows = _read_jsonl(resolved)
        else:
            from datasets import load_dataset

            rows = list(load_dataset("openai/gsm8k", "main", split="test"))
        return [
            (i, row["question"], row["answer"].rsplit("####", 1)[1].strip())
            for i, row in enumerate(rows)
        ]

    if split == "dev":
        if resolved and resolved.exists():
            rows = _read_jsonl(resolved)
        else:
            from datasets import load_dataset

            rows = list(load_dataset("openai/gsm8k", "main", split="train"))
        chosen = Random(dev_seed).sample(range(len(rows)), 120)[20:]
        return [
            (i, rows[i]["question"], rows[i]["answer"].rsplit("####", 1)[1].strip())
            for i in chosen
        ]

    if split == "math500":
        if resolved and resolved.exists():
            rows = _read_jsonl(resolved)
        else:
            from datasets import load_dataset

            rows = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
        return [(i, row["problem"], str(row["answer"]).strip()) for i, row in enumerate(rows)]

    raise ValueError(f"Unknown benchmark split: {split!r}. Expected 'gsm8k', 'math500', or 'dev'.")
