"""Configuration dataclass for StepVote and baseline methods."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class StepVoteConfig:
    """Hyperparameters matching Table 1 of the StepVote paper."""

    model: str = "Qwen/Qwen2.5-3B-Instruct"
    dtype: str = "half"
    max_model_len: int = 8192
    max_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.95

    # Sampling budget: m initial paths + m resampled suffixes = 2m candidates.
    m_initial_paths: int = 16
    suffixes_per_path: int = 1

    # Decoding-time confidence & local sliding-window rollback (Eqs. 4-6).
    top_k_confidence: int = 20
    window_width: int = 8
    rollback_threshold: float = 0.3

    # StepBack-NLL baseline jump threshold.
    nll_jump_threshold: float = 0.1

    # Aggregation mode: "global" (StepVote Eq. 8-9), "uniform" (equal weight), or "suffix".
    vote_mode: str = "global"

    # Reproducibility & vLLM engine settings.
    seed: int = 20261126
    gpu_memory_utilization: float = 0.70
    bootstrap_resamples: int = 10000

    @classmethod
    def from_json(cls, path: str | Path) -> "StepVoteConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)
