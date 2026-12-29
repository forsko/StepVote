"""Two-stage vLLM inference runner for StepVote, StepBack-NLL, and Self-Consistency."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .confidence import (
    compute_step_mean_nll,
    first_nll_jump,
    local_rollback,
    step_confidences,
    token_confidence_from_vllm_dict,
)
from .config import StepVoteConfig
from .data import load_benchmark
from .prompts import build_prompt, stop_tokens_for
from .steps import decode_positions, prefix_from_steps, split_steps, step_char_bounds
from .voting import (
    Candidate,
    answer_from,
    build_dual_track_candidates,
    equivalent,
    pairwise_high_vote,
    weighted_vote,
)

FIRST_SEED = 20261126


def stream_seed(run_seed: int, qid: int, role_group: int, index: int = 0) -> int:
    """Non-overlapping deterministic per-request RNG seed across multi-seed runs."""
    namespace = (run_seed - FIRST_SEED) * 100_000_000
    return (run_seed + namespace) + (qid * 97 + role_group) * 64 + index


class StepVoteRunner:
    """vLLM inference engine recording raw top-k distributional confidence in-flight."""

    def __init__(self, config: StepVoteConfig):
        from vllm import LLM, SamplingParams

        self.config = config
        self.SamplingParams = SamplingParams
        self.llm = LLM(
            model=config.model,
            dtype=config.dtype,
            logprobs_mode="raw_logprobs",
            max_model_len=config.max_model_len,
            gpu_memory_utilization=config.gpu_memory_utilization,
            seed=config.seed,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.stop = stop_tokens_for(config.model)

    def _encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def _extract_trace(self, output: Any, prompt_tokens: int) -> Dict[str, Any]:
        ids = list(output.token_ids)
        positions = decode_positions(self.tokenizer, ids, output.text)
        starts: List[int] = []
        confidences: List[float] = []
        raw = output.logprobs
        k = self.config.top_k_confidence
        for pos_idx, byte_start in positions:
            starts.append(byte_start)
            if hasattr(raw, "start_indices"):
                begin, end = raw.start_indices[pos_idx], raw.end_indices[pos_idx]
                vals = raw.logprobs[begin + 1 : end]
                if len(vals) != k or not all(map(math.isfinite, vals)):
                    raise ValueError("Incomplete flat raw top-k logprobs from vLLM.")
                confidences.append(round(-sum(vals) / k, 6))
            else:
                confidences.append(round(token_confidence_from_vllm_dict(raw[pos_idx], top_k=k), 6))
        return {
            "text": output.text,
            "token_count": len(ids),
            "prompt_tokens": prompt_tokens,
            "starts": starts,
            "confidence": confidences,
        }

    def sample_batch(
        self,
        requests: Sequence[Tuple[str, int]],
        n_samples: int,
        record_confidence: bool = True,
    ) -> List[List[Dict[str, Any]]]:
        token_batches = [self._encode(prompt) for prompt, _ in requests]
        params = [
            self.SamplingParams(
                n=n_samples,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.max_tokens,
                stop=self.stop,
                logprobs=self.config.top_k_confidence if record_confidence else None,
                seed=req_seed,
                flat_logprobs=record_confidence,
            )
            for _, req_seed in requests
        ]
        outputs = self.llm.generate(
            [{"prompt_token_ids": ids} for ids in token_batches],
            sampling_params=params,
            use_tqdm=False,
        )
        results: List[List[Dict[str, Any]]] = []
        for req_out, ids in zip(outputs, token_batches):
            group = []
            for sample_out in req_out.outputs:
                if record_confidence:
                    group.append(self._extract_trace(sample_out, len(ids)))
                else:
                    group.append(
                        {
                            "text": sample_out.text,
                            "token_count": len(sample_out.token_ids),
                            "prompt_tokens": len(ids),
                            "starts": [],
                            "confidence": [],
                        }
                    )
            results.append(group)
        return results

    def score_teacher_forcing_nll(
        self,
        prompts: Sequence[str],
        initial_traces: Sequence[Dict[str, Any]],
        steps_list: Sequence[Sequence[str]],
    ) -> Tuple[List[List[float]], List[int]]:
        """Teacher-forcing forward pass required by StepBack-NLL baseline (Eq. 12)."""
        encodings = [
            self.tokenizer(p + tr["text"], add_special_tokens=False, return_offsets_mapping=True)
            for p, tr in zip(prompts, initial_traces)
        ]
        params = self.SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
        outputs = self.llm.generate(
            [{"prompt_token_ids": enc["input_ids"]} for enc in encodings],
            sampling_params=params,
            use_tqdm=False,
        )
        step_nlls: List[List[float]] = []
        input_counts: List[int] = []
        for prompt, tr, steps, enc, out in zip(prompts, initial_traces, steps_list, encodings, outputs):
            vals, offsets = [], []
            p_len = len(prompt)
            for idx, ((start, end), tok_id) in enumerate(zip(enc["offset_mapping"], enc["input_ids"])):
                if idx > 0 and end > p_len:
                    vals.append(float(out.prompt_logprobs[idx][tok_id].logprob))
                    offsets.append(max(0, start - p_len))
            step_nlls.append(compute_step_mean_nll(vals, offsets, step_char_bounds(tr["text"], steps)))
            input_counts.append(len(enc["input_ids"]))
        return step_nlls, input_counts

    def run_question_batch(
        self,
        questions: Sequence[Tuple[int, str, str]],
        run_seed: int,
        include_baselines: bool = True,
    ) -> List[Dict[str, Any]]:
        """Run StepVote (and optionally SC@16, SC@32, StepBack-NLL, ablations) on a batch."""
        m = self.config.m_initial_paths
        prompts = [build_prompt(self.config.model, q) for _, q, _ in questions]

        # Stage 1: Sample m initial trajectories (1 + (m-1) deterministic streams matching paper).
        first_draw = self.sample_batch(
            [(p, stream_seed(run_seed, qid, 0)) for p, (qid, _, _) in zip(prompts, questions)],
            n_samples=1,
            record_confidence=True,
        )
        rest_draws = self.sample_batch(
            [(p, stream_seed(run_seed, qid, 1)) for p, (qid, _, _) in zip(prompts, questions)],
            n_samples=m - 1,
            record_confidence=True,
        )
        initial_groups = [a + b for a, b in zip(first_draw, rest_draws)]

        extra_sc_groups: List[List[Dict[str, Any]]] = [[] for _ in questions]
        if include_baselines:
            extra_sc_groups = self.sample_batch(
                [(p, stream_seed(run_seed, qid, 2)) for p, (qid, _, _) in zip(prompts, questions)],
                n_samples=m,
                record_confidence=False,
            )

        # Locate local sliding-window rollback boundaries (Eqs. 5-6).
        local_keeps: List[List[int]] = []
        steps_per_q: List[List[List[str]]] = []
        bounds_per_q: List[List[List[Tuple[int, int]]]] = []
        for traces in initial_groups:
            q_steps, q_bounds, q_keeps = [], [], []
            for tr in traces:
                st = split_steps(tr["text"])
                bd = step_char_bounds(tr["text"], st)
                sc_list = step_confidences(tr["text"], tr["starts"], tr["confidence"], st)
                keep, _, _ = local_rollback(
                    sc_list,
                    window_width=self.config.window_width,
                    threshold=self.config.rollback_threshold,
                )
                q_steps.append(st)
                q_bounds.append(bd)
                q_keeps.append(keep)
            steps_per_q.append(q_steps)
            bounds_per_q.append(q_bounds)
            local_keeps.append(q_keeps)

        nll_keeps: List[List[int]] = [[] for _ in questions]
        nll_extra_inputs: List[int] = [0 for _ in questions]
        if include_baselines:
            flat_p = [p for p, traces in zip(prompts, initial_groups) for _ in traces]
            flat_t = [tr for traces in initial_groups for tr in traces]
            flat_s = [st for q_steps in steps_per_q for st in q_steps]
            flat_nlls, flat_in = self.score_teacher_forcing_nll(flat_p, flat_t, flat_s)
            cursor = 0
            for q_idx in range(len(questions)):
                nll_keeps[q_idx] = [
                    first_nll_jump(flat_nlls[cursor + j], self.config.nll_jump_threshold)[0]
                    for j in range(m)
                ]
                nll_extra_inputs[q_idx] = sum(flat_in[cursor : cursor + m])
                cursor += m

        # Stage 2: Sample resampled suffixes U_i conditioned on (x, P_i), reusing identical cuts.
        pending_keys: List[Tuple[int, int, int]] = []
        pending_reqs: List[Tuple[str, int]] = []
        seen_cuts = set()
        for q_idx, (qid, _, _) in enumerate(questions):
            for d_idx in range(m):
                cuts = {local_keeps[q_idx][d_idx]}
                if include_baselines:
                    cuts.add(nll_keeps[q_idx][d_idx])
                for keep in sorted(cuts):
                    key = (q_idx, d_idx, keep)
                    if key not in seen_cuts:
                        seen_cuts.add(key)
                        prefix = prefix_from_steps(steps_per_q[q_idx][d_idx], keep)
                        pending_keys.append(key)
                        pending_reqs.append((prompts[q_idx] + prefix, stream_seed(run_seed, qid, 3, d_idx)))

        sampled_suffixes = self.sample_batch(pending_reqs, n_samples=1, record_confidence=True) if pending_reqs else []
        suffix_map = {key: out[0] for key, out in zip(pending_keys, sampled_suffixes)}

        # Stage 3: Assemble dual-track pools and aggregate predictions (Eqs. 7-9).
        batch_records: List[Dict[str, Any]] = []
        for q_idx, (qid, question_text, gold) in enumerate(questions):
            local_pool: List[Candidate] = []
            for d_idx, tr in enumerate(initial_groups[q_idx]):
                keep = local_keeps[q_idx][d_idx]
                suf = suffix_map[(q_idx, d_idx, keep)]
                b_char = bounds_per_q[q_idx][d_idx][keep][0] if keep > 0 else 0
                z0, z1 = build_dual_track_candidates(
                    tr["text"], tr["starts"], tr["confidence"], tr["token_count"],
                    b_char, keep, suf["text"], suf["starts"], suf["confidence"], suf["token_count"],
                )
                local_pool.extend([z0, z1])

            stepvote_pred = weighted_vote(local_pool, mode=self.config.vote_mode)
            local_uniform_pred = weighted_vote(local_pool, mode="uniform")
            pairwise_pred = pairwise_high_vote(local_pool)
            local_tokens = sum(c.generated_tokens for c in local_pool)
            local_covered = int(any(equivalent(gold, c.answer) for c in local_pool if c.answer))
            local_err_to_ok = sum(
                1
                for i in range(0, len(local_pool), 2)
                if not equivalent(gold, local_pool[i].answer) and equivalent(gold, local_pool[i + 1].answer)
            )
            local_ok_to_err = sum(
                1
                for i in range(0, len(local_pool), 2)
                if equivalent(gold, local_pool[i].answer) and not equivalent(gold, local_pool[i + 1].answer)
            )
            methods_out: Dict[str, Any] = {
                "StepVote": {
                    "prediction": stepvote_pred,
                    "correct": int(equivalent(gold, stepvote_pred)),
                    "covered": local_covered,
                    "output_tokens": local_tokens,
                    "err_to_ok": local_err_to_ok,
                    "ok_to_err": local_ok_to_err,
                },
                "Local-Only": {
                    "prediction": local_uniform_pred,
                    "correct": int(equivalent(gold, local_uniform_pred)),
                    "covered": local_covered,
                    "output_tokens": local_tokens,
                },
                "Pairwise-High": {
                    "prediction": pairwise_pred,
                    "correct": int(equivalent(gold, pairwise_pred)),
                    "output_tokens": local_tokens,
                },
            }

            if include_baselines:
                sc_cands = [
                    Candidate(t["text"], answer_from(t["text"]), None, None, t["token_count"])
                    for t in (initial_groups[q_idx] + extra_sc_groups[q_idx])
                ]
                for k_sc in range(1, len(sc_cands) + 1):
                    sub = sc_cands[:k_sc]
                    pred = weighted_vote(sub, mode="uniform")
                    rec = {
                        "prediction": pred,
                        "correct": int(equivalent(gold, pred)),
                        "output_tokens": sum(c.generated_tokens for c in sub),
                    }
                    methods_out[f"SC@{k_sc}"] = rec
                    if k_sc == 1:
                        methods_out["Single"] = dict(rec)

                nll_pool: List[Candidate] = []
                for d_idx, tr in enumerate(initial_groups[q_idx]):
                    keep = nll_keeps[q_idx][d_idx]
                    suf = suffix_map[(q_idx, d_idx, keep)]
                    b_char = bounds_per_q[q_idx][d_idx][keep][0] if keep > 0 else 0
                    z0, z1 = build_dual_track_candidates(
                        tr["text"], tr["starts"], tr["confidence"], tr["token_count"],
                        b_char, keep, suf["text"], suf["starts"], suf["confidence"], suf["token_count"],
                    )
                    nll_pool.extend([z0, z1])
                nll_tokens = sum(c.generated_tokens for c in nll_pool)
                nll_pred = weighted_vote(nll_pool, mode="uniform")
                w_only_pred = weighted_vote(nll_pool, mode="global")
                methods_out["StepBack-NLL"] = {
                    "prediction": nll_pred,
                    "correct": int(equivalent(gold, nll_pred)),
                    "output_tokens": nll_tokens,
                    "extra_scoring_input_tokens": nll_extra_inputs[q_idx],
                }
                methods_out["Weight-Only"] = {
                    "prediction": w_only_pred,
                    "correct": int(equivalent(gold, w_only_pred)),
                    "output_tokens": nll_tokens,
                    "extra_scoring_input_tokens": nll_extra_inputs[q_idx],
                }

            batch_records.append({"qid": qid, "seed": run_seed, "gold": gold, "methods": methods_out})
        return batch_records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run StepVote and baselines with vLLM.")
    parser.add_argument("--split", choices=("gsm8k", "math500", "dev"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output .jsonl.gz path.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.json"))
    parser.add_argument("--model", type=str, help="Override model ID or local path.")
    parser.add_argument("--data-path", type=Path, help="Optional local benchmark JSONL path.")
    parser.add_argument("--seed", type=int, default=FIRST_SEED)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--stepvote-only", action="store_true", help="Skip SC@32 and StepBack-NLL baselines.")
    args = parser.parse_args()

    cfg = StepVoteConfig.from_json(args.config) if args.config.exists() else StepVoteConfig()
    if args.model:
        cfg.model = args.model
    cfg.seed = args.seed

    problems = load_benchmark(args.split, data_path=args.data_path)
    runner = StepVoteRunner(cfg)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with gzip.open(args.output, "wt", encoding="utf-8") as handle:
        for start in range(0, len(problems), args.batch_size):
            chunk = problems[start : start + args.batch_size]
            rows = runner.run_question_batch(chunk, run_seed=args.seed, include_baselines=not args.stepvote_only)
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{args.split} seed={args.seed}] {min(start + args.batch_size, len(problems))}/{len(problems)}", flush=True)


if __name__ == "__main__":
    main()
