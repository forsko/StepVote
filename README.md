# StepVote: Confidence-Guided Resampling and Adaptive Voting for Mathematical Reasoning

Official open-source implementation and evaluation suite for **StepVote** (*StepVote：面向数学推理的置信度引导重采样与自适应投票*).

## Overview

Multi-path test-time scaling methods such as Self-Consistency (SC) improve mathematical reasoning accuracy by aggregating multiple independent trajectories, but repeatedly decoding nearly identical early setup steps wastes substantial output tokens. Existing step-level resampling (StepBack-NLL) reuses prefixes yet suffers from two bottlenecks:
1. **Whole-step NLL dilution & secondary scoring overhead**: Averaging selected-token NLL across an entire verbose step dilutes localized arithmetic anomalies and requires an extra teacher-forcing forward pass over initial trajectories.
2. **Equal-weight aggregation blindness**: Treating initial trajectories and resampled revisions with uniform unit votes allows low-confidence mis-edits to dilute valid corrections.

**StepVote** unifies prefix-reusing resampling and adaptive voting in a single closed loop using **raw decoding-time top-$k$ distributional confidence**—requiring **zero external verifiers** and **zero secondary forward passes**:
- **Intra-Step Sliding-Window Local Rollback**: Computes position confidence $c_{it} = -\frac{1}{k}\sum_{v\in\mathcal{V}_{it,k}}\log p_\theta(v\mid h_{it})$ during standard autoregressive decoding, summarizes each step by its minimum $w$-token sliding-window mean $q_{ij}$, and triggers suffix resampling at the first adjacent-step drop $q_{i,j-1} - q_{ij} > \delta$.
- **Full-Trajectory Adaptive Voting**: Retains both the initial trajectory $z_i^0$ and the resampled trajectory $z_i^1 = P_i \Vert U_i$ in a $2m$ dual-track pool, concatenating cached shared-prefix scores $S_{P_i}$ with resampled suffix scores $S_{U_i}$ to weight mathematically equivalent answer groups via $G(z_i^1) = \mu(S_{P_i}\Vert S_{U_i})$.

---

## Main Results

Evaluated on full **GSM8K** (1,319 problems) and **MATH-500** (500 problems) test sets (`m = 16` initial paths + `16` resampled suffixes = `32` total candidates; `w = 8`, `delta = 0.3`, `k = 20`).

### Qwen2.5-3B-Instruct (3 seeds: `20261126`, `20261127`, `20261128`)

| Method | GSM8K Acc (%) | GSM8K Output Tokens | Saving vs. SC@32 | MATH-500 Acc (%) | MATH-500 Output Tokens | Saving vs. SC@32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Single Sampling | 84.99 ± 0.59 | 295.0 | 96.90% | 63.33 ± 1.33 | 574.5 | 96.86% |
| SC@16 | 90.52 ± 0.27 | 4,756.1 | 49.97% | 76.13 ± 0.42 | 9,156.8 | 49.98% |
| SC@32 | **90.93** ± 0.18 | 9,506.2 | 0.00% | 76.80 ± 0.53 | 18,307.6 | 0.00% |
| StepBack-NLL | 90.62 ± 0.12 | 6,196.0 | 34.82% | 76.80 ± 0.40 | 13,670.1 | 25.33% |
| **StepVote** | 90.88 ± 0.16 | 8,030.3 | **15.53%** | **77.60** ± 0.40 | 16,098.4 | **12.07%** |

### Qwen2.5-7B-Instruct (Zero-Tuning Cross-Scale Transfer, seed `20261126`)

| Method | GSM8K Acc (%) | GSM8K Output Tokens | Saving vs. SC@32 | MATH-500 Acc (%) | MATH-500 Output Tokens | Saving vs. SC@32 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| SC@16 | 93.78 | 4,117.6 | 50.04% | 82.60 | 8,617.3 | 50.08% |
| SC@32 | **94.39** | 8,241.0 | 0.00% | 83.00 | 17,263.8 | 0.00% |
| StepBack-NLL | 93.86 | 5,058.6 | 38.62% | 83.20 | 11,995.4 | 30.52% |
| **StepVote** | 93.93 | 6,556.9 | **20.44%** | **83.80** | 14,900.4 | **13.69%** |

---

## Repository Structure

```text
StepVote/
├── configs/
│   └── default.json          # Default hyperparameters (w=8, delta=0.3, k=20, m=16)
├── stepvote/
│   ├── config.py             # StepVoteConfig dataclass
│   ├── prompts.py            # Standardized chat prompts & stop tokens
│   ├── steps.py              # Blank-line step segmentation & UTF-8 byte alignment
│   ├── confidence.py         # Top-k distributional confidence & sliding-window rollback
│   ├── voting.py             # Dual-track trajectory weighting & Math-Verify voting
│   ├── data.py               # GSM8K & MATH-500 loaders (HF Hub or local JSONL)
│   └── runner.py             # Two-stage vLLM inference engine
├── eval/
│   └── evaluate_results.py   # Question-level paired bootstrap CI & DiD interaction
├── scripts/
│   ├── run_gsm8k.sh          # Reproduce 3B (3 seeds) & 7B GSM8K experiments
│   ├── run_math500.sh        # Reproduce 3B (3 seeds) & 7B MATH-500 experiments
│   └── run_latency.py        # Controlled single-question latency benchmark
└── tests/
    └── test_core.py          # GPU-free unit tests for Eqs. (4)-(9)
```

---

## Installation

```bash
git clone https://github.com/forsko/StepVote.git
cd StepVote
pip install -r requirements.txt
```

Verify core mathematical modules without a GPU:

```bash
python -m unittest discover -s tests -v
```

---

## Quick Start & Reproduction

### 1. Run StepVote and Baselines on MATH-500 / GSM8K

```bash
# Single seed run on MATH-500 with Qwen2.5-3B-Instruct
python -m stepvote.runner \
  --split math500 \
  --config configs/default.json \
  --seed 20261126 \
  --output outputs/math500/3b_seed_20261126.jsonl.gz

# Full 3-seed 3B + 7B transfer reproduction scripts
bash scripts/run_math500.sh
bash scripts/run_gsm8k.sh
```

To use local dataset JSONL files instead of downloading from HuggingFace Hub, pass `--data-path /path/to/test.jsonl` or export `STEPVOTE_GSM8K_PATH` / `STEPVOTE_MATH500_PATH`.

### 2. Paired Bootstrap Evaluation & Interaction Analysis

```bash
python eval/evaluate_results.py \
  outputs/math500/3b_seed_20261126.jsonl.gz \
  outputs/math500/3b_seed_20261127.jsonl.gz \
  outputs/math500/3b_seed_20261128.jsonl.gz \
  --out outputs/math500/summary_3b.json
```

### 3. Controlled Single-Question Latency Benchmark

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/run_latency.py \
  --split math500 \
  --n 30 \
  --repeats 3 \
  --out outputs/latency/math500_latency.json
```

---

## Acknowledgments

This project builds upon the step-level prefix-reuse framework of [**StepBack**](https://arxiv.org/abs/2611.08403) (Ouyang & Kim, 2026) and the decoding-time distributional confidence formulation of [**DeepConf**](https://arxiv.org/abs/2508.15260) (Fu et al., ICLR 2026), with symbolic answer equivalence powered by [**Math-Verify**](https://github.com/huggingface/Math-Verify) and inference served via [**vLLM**](https://github.com/vllm-project/vllm).

## License

Released under the [MIT License](LICENSE).
