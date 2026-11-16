#!/usr/bin/env bash
# §4.5 memory test: try the precision options in order and stop at the first that passes.
# Each option runs in its own process, so an out-of-memory error cannot leak into the next one.
#   bash training/memory_test.sh [train_file] [config]
# Provisional (before the pool): data/smoke/longest240.jsonl
# Official (gate 1a):            the 240 longest reserve-pool examples, from Yihan's prep
# Record the passing option and its numbers (results/week1/memory-*.json) in docs/decisions.md.
set -uo pipefail
FILE="${1:-data/smoke/longest240.jsonl}"
CFG="${2:-configs/runs/smoke-s0.yaml}"
for p in bf16_adamw bf16_adamw8bit qlora_adamw; do
  echo "=== memory test: $p on $FILE"
  python training/train_lora.py --config "$CFG" --mode memory --precision "$p" --train-file "$FILE"
  rc=$?
  if (( rc == 0 )); then echo "=== FIRST PASSING OPTION: $p"; exit 0; fi
  echo "=== $p did not pass (exit $rc)"
done
echo "=== no option passed: protocol §9.3 fallback is Qwen3-1.7B-Base as the main student (logged deviation)"
exit 1
