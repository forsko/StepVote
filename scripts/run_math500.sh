#!/usr/bin/env bash
set -euo pipefail

MODEL_3B="${MODEL_3B:-Qwen/Qwen2.5-3B-Instruct}"
MODEL_7B="${MODEL_7B:-Qwen/Qwen2.5-7B-Instruct}"
OUT_DIR="${OUT_DIR:-outputs/math500}"

for SEED in 20261126 20261127 20261128; do
  python -m stepvote.runner \
    --split math500 \
    --model "${MODEL_3B}" \
    --seed "${SEED}" \
    --output "${OUT_DIR}/3b_seed_${SEED}.jsonl.gz"
done

python eval/evaluate_results.py \
  "${OUT_DIR}"/3b_seed_*.jsonl.gz \
  --out "${OUT_DIR}/summary_3b.json"

# Zero-tuning 7B cross-scale transfer (seed 20261126)
python -m stepvote.runner \
  --split math500 \
  --model "${MODEL_7B}" \
  --seed 20261126 \
  --output "${OUT_DIR}/7b_seed_20261126.jsonl.gz"

python eval/evaluate_results.py \
  "${OUT_DIR}/7b_seed_20261126.jsonl.gz" \
  --out "${OUT_DIR}/summary_7b.json"
