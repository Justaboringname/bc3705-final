#!/usr/bin/env bash
# §4.9 resume test on smoke data. Run A goes 30 steps without stopping. Run B saves at
# step 20, stops, then resumes to 30. Pass: steps 21-30 have identical uuids and losses
# within 1% (relative).
#   bash training/resume_test.sh <precision> [train_file] [config]
set -euo pipefail
PREC="${1:?usage: resume_test.sh <bf16_adamw|bf16_adamw8bit|qlora_adamw> [train_file] [config]}"
FILE="${2:-data/reserve/smoke300.jsonl}"
CFG="${3:-configs/runs/smoke-s0.yaml}"
A=checkpoints/resume-test-a
B=checkpoints/resume-test-b
rm -rf "$A" "$B"
common=(--config "$CFG" --precision "$PREC" --train-file "$FILE" --max-steps 30 --save-steps 20 --no-wandb)
python training/train_lora.py "${common[@]}" --output-dir "$A"
python training/train_lora.py "${common[@]}" --output-dir "$B" --stop-after-step 20
python training/train_lora.py "${common[@]}" --output-dir "$B" --resume
python training/compare_step_logs.py "$A/step_log.jsonl" "$B/step_log.jsonl" --steps 21-30 --loss-tol 0.01
