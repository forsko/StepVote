"""Paired question-level bootstrap evaluation, equal-budget SC matching, and DiD interaction analysis."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


def load_runs(paths: Sequence[Path]) -> Dict[int, List[dict]]:
    """Group multi-seed prediction records by question ID `qid`."""
    by_qid: Dict[int, List[dict]] = defaultdict(list)
    for p in paths:
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    by_qid[int(row["qid"])].append(row)
    return dict(sorted(by_qid.items()))


def paired_bootstrap_ci(
    question_diffs: np.ndarray,
    n_resamples: int = 10000,
    rng_seed: int = 20261126,
) -> Tuple[float, float]:
    """Question-clustered percentile 95% bootstrap confidence interval (in percentage points)."""
    rng = np.random.default_rng(rng_seed)
    n = len(question_diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = question_diffs[idx].mean(axis=1) * 100.0
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def match_equal_budget_sc(
    target_method: str,
    acc_mat: Dict[str, np.ndarray],
    tok_mat: Dict[str, np.ndarray],
) -> Dict[str, dict]:
    """Match `target_method` against SC@1..SC@K under closest-mean and max-under-target rules."""
    sc_keys = sorted(
        (k for k in tok_mat if k.startswith("SC@") and k[3:].isdigit()),
        key=lambda name: int(name[3:]),
    )
    if not sc_keys or target_method not in tok_mat:
        return {}

    target_tok = float(tok_mat[target_method].mean())
    target_q = acc_mat[target_method].mean(axis=1)

    closest_sc = min(sc_keys, key=lambda k: abs(float(tok_mat[k].mean()) - target_tok))
    under_candidates = [k for k in sc_keys if float(tok_mat[k].mean()) <= target_tok]
    under_sc = max(under_candidates, key=lambda k: float(tok_mat[k].mean())) if under_candidates else sc_keys[0]

    out: Dict[str, dict] = {}
    for rule_name, sc_name in [("closest_mean_budget", closest_sc), ("max_under_budget", under_sc)]:
        sc_tok = float(tok_mat[sc_name].mean())
        q_diff = target_q - acc_mat[sc_name].mean(axis=1)
        ci_l, ci_h = paired_bootstrap_ci(q_diff)
        out[rule_name] = {
            "matched_baseline": sc_name,
            "delta_tokens": round(target_tok - sc_tok, 1),
            "delta_accuracy_pp": round(float(q_diff.mean() * 100.0), 2),
            "paired_95_ci_pp": [round(ci_l, 2), round(ci_h, 2)],
        }
    return out


def summarize_runs(paths: Sequence[Path], baseline: str = "StepBack-NLL") -> Dict[str, dict]:
    by_qid = load_runs(paths)
    qids = list(by_qid.keys())
    seeds = sorted({r["seed"] for rows in by_qid.values() for r in rows})
    sample_methods = list(by_qid[qids[0]][0]["methods"].keys())

    # Build (n_questions, n_seeds) matrices
    acc_mat: Dict[str, np.ndarray] = {}
    tok_mat: Dict[str, np.ndarray] = {}
    for m_name in sample_methods:
        a_rows, t_rows = [], []
        for qid in qids:
            seed_map = {r["seed"]: r["methods"][m_name] for r in by_qid[qid]}
            a_rows.append([seed_map[s]["correct"] for s in seeds])
            t_rows.append([seed_map[s]["output_tokens"] for s in seeds])
        acc_mat[m_name] = np.array(a_rows, dtype=float)
        tok_mat[m_name] = np.array(t_rows, dtype=float)

    sc32_mean_tokens = float(tok_mat["SC@32"].mean()) if "SC@32" in tok_mat else None
    base_q_means = acc_mat[baseline].mean(axis=1) if baseline in acc_mat else None

    headline_methods = [
        m for m in sample_methods
        if not (m.startswith("SC@") and m not in {"SC@16", "SC@32"})
    ]

    report: Dict[str, dict] = {}
    for m_name in headline_methods:
        per_seed_acc = acc_mat[m_name].mean(axis=0) * 100.0
        mean_acc = float(per_seed_acc.mean())
        std_acc = float(per_seed_acc.std(ddof=1)) if len(seeds) > 1 else 0.0
        mean_tok = float(tok_mat[m_name].mean())
        saving = (1.0 - mean_tok / sc32_mean_tokens) * 100.0 if sc32_mean_tokens else None

        entry = {
            "accuracy_mean_pct": round(mean_acc, 2),
            "accuracy_std_pct": round(std_acc, 2),
            "output_tokens_mean": round(mean_tok, 1),
            "saving_vs_sc32_pct": round(saving, 2) if saving is not None else None,
        }
        if base_q_means is not None:
            q_diff = acc_mat[m_name].mean(axis=1) - base_q_means
            ci_low, ci_high = paired_bootstrap_ci(q_diff)
            entry[f"delta_vs_{baseline}_pp"] = round(float(q_diff.mean() * 100.0), 2)
            entry["paired_95_ci_pp"] = [round(ci_low, 2), round(ci_high, 2)]
        report[m_name] = entry

    # Equal-output-budget SC matching (Table 3 & Appendix Table 12)
    matched = match_equal_budget_sc("StepVote", acc_mat, tok_mat)
    if matched:
        report["StepVote_EqualBudget_SC"] = matched

    # Difference-in-differences interaction between Local Rollback and Adaptive Voting (Eq. 13)
    req = {"StepVote", "Local-Only", "Weight-Only", "StepBack-NLL"}
    if req.issubset(acc_mat.keys()):
        did_q = (
            (acc_mat["StepVote"] - acc_mat["Local-Only"])
            - (acc_mat["Weight-Only"] - acc_mat["StepBack-NLL"])
        ).mean(axis=1)
        ci_l, ci_h = paired_bootstrap_ci(did_q)
        report["Interaction_DiD"] = {
            "effect_pp": round(float(did_q.mean() * 100.0), 2),
            "paired_95_ci_pp": [round(ci_l, 2), round(ci_h, 2)],
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate StepVote JSONL(.gz) outputs.")
    parser.add_argument("inputs", nargs="+", type=Path, help="One or more seed output .jsonl.gz files.")
    parser.add_argument("--baseline", type=str, default="StepBack-NLL")
    parser.add_argument("--out", type=Path, help="Optional JSON summary output path.")
    args = parser.parse_args()

    summary = summarize_runs(args.inputs, baseline=args.baseline)
    formatted = json.dumps(summary, indent=2, ensure_ascii=False)
    print(formatted)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(formatted + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
