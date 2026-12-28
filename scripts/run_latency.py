"""Controlled single-question wall-clock latency benchmark (30 questions x 3 repeats)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from stepvote.config import StepVoteConfig
from stepvote.data import load_benchmark
from stepvote.prompts import build_prompt
from stepvote.runner import FIRST_SEED, StepVoteRunner, stream_seed
from stepvote.voting import Candidate, answer_from, weighted_vote


def benchmark_split(runner: StepVoteRunner, split: str, n_questions: int = 30, repeats: int = 3) -> dict:
    pool = Random(FIRST_SEED + 91).sample(load_benchmark(split), n_questions + 1)
    warmup, eval_set = pool[0], pool[1:]
    methods = ("SC@16", "SC@32", "StepBack-NLL", "StepVote")

    # Engine warmup
    runner.run_question_batch([warmup], run_seed=FIRST_SEED, include_baselines=True)

    timings = {m: [] for m in methods}
    for rep in range(repeats):
        questions = eval_set.copy()
        Random(FIRST_SEED + rep).shuffle(questions)
        for qid, q_text, gold in questions:
            order = list(methods)
            Random(FIRST_SEED + 7 * qid + rep).shuffle(order)
            for method in order:
                runner.llm.reset_prefix_cache()
                answer_from.cache_clear()
                t0 = perf_counter()
                if method in ("SC@16", "SC@32"):
                    k = 32 if method == "SC@32" else 16
                    prompt = build_prompt(runner.config.model, q_text)
                    traces = runner.sample_batch(
                        [(prompt, stream_seed(FIRST_SEED, qid, 0))],
                        n_samples=k,
                        record_confidence=False,
                    )[0]
                    cands = [Candidate(t["text"], answer_from(t["text"]), None, None, t["token_count"]) for t in traces]
                    weighted_vote(cands, mode="uniform")
                elif method == "StepVote":
                    runner.run_question_batch([(qid, q_text, gold)], run_seed=FIRST_SEED, include_baselines=False)
                else:
                    runner.run_question_batch([(qid, q_text, gold)], run_seed=FIRST_SEED, include_baselines=True)
                timings[method].append(perf_counter() - t0)

    return {
        m: {
            "mean_s": round(float(np.mean(vals)), 2),
            "median_s": round(float(np.median(vals)), 2),
            "p95_s": round(float(np.percentile(vals, 95)), 2),
            "n_runs": len(vals),
        }
        for m, vals in timings.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Controlled single-question latency benchmark.")
    parser.add_argument("--split", choices=("gsm8k", "math500"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--model", type=str)
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cfg = StepVoteConfig.from_json(args.config) if args.config.exists() else StepVoteConfig()
    if args.model:
        cfg.model = args.model
    cfg.gpu_memory_utilization = 0.50

    runner = StepVoteRunner(cfg)
    summary = benchmark_split(runner, args.split, n_questions=args.n, repeats=args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
