# Task fine-tuning smoke test: SmolLM2-360M, 20 minutes, Mac (MPS)

_2026-11-05, 16:16–16:48 ET. Run on Yihan's Mac Studio (M5 Max). Follow-up to [gate 1](2026-11-05-gate1.md), option 1._

**In one line:** 20 minutes of task fine-tuning takes two-hop from about 0.4 to about 0.99 in both orders, so the 80% gate passes. But both orders hit the ceiling, and order ① is never easier than order ②, before or after.

## Setup

- Command: `python training/task_finetune_test.py --model HuggingFaceTB/SmolLM2-360M --max-minutes 20 --log-every 10 --tag 360m-mps-ft20m-seed0`
- Code at commit `e586327`. Summary: [`360m-mps-ft20m-seed0-summary.json`](360m-mps-ft20m-seed0-summary.json). Per-item records are in `results/raw/` (gitignored).
- Items come from [`eval/vartrack.py`](../eval/vartrack.py):
  - 4 chains per item.
  - Candidate values have distinct first digits.
  - Order ① and order ② items are paired.
  - Eval lengths 256 / 512 / 1024 / 2048 (actual test-portion lengths 245–2056 tokens).
  - 200 pairs per two-hop cell, 50 per one-hop cell.
- Training:
  - Zero-shot items, lengths drawn from 256–2048.
  - 70% two-hop, orders 50/50.
  - Loss on the answer only.
  - AdamW, lr 5e-5 with 30 warmup steps, 8 sequences per step.
  - Gradient checkpointing + bf16 autocast on MPS, fp32 master weights.
  - 294 steps, 2.28M tokens in 20.0 min, about 1.9k tokens/s.
- Evaluation in fp32.
- fp16 check: a pure-fp16 copy matched fp32 on all 40 items at 2048 tokens. Max log-prob gap 0.035, no non-finite logits. This ran on MPS, not a T4.

## Before fine-tuning (1 in-context example)

| Length | two-hop ① | two-hop ② | ① − ②, paired 95% CI | one-hop ① | one-hop ② |
|---|---|---|---|---|---|
| 256 | 0.38 [0.31, 0.44] | 0.44 [0.37, 0.51] | −0.07 [−0.15, +0.02] | 0.84 [0.71, 0.92] | 0.88 [0.76, 0.94] |
| 512 | 0.40 [0.33, 0.46] | 0.54 [0.47, 0.61] | −0.14 [−0.24, −0.05] | 0.88 [0.76, 0.94] | 0.98 [0.90, 1.00] |
| 1024 | 0.38 [0.31, 0.44] | 0.45 [0.38, 0.51] | −0.07 [−0.17, +0.03] | 0.84 [0.71, 0.92] | 0.98 [0.90, 1.00] |
| 2048 | 0.32 [0.25, 0.38] | 0.38 [0.32, 0.45] | −0.07 [−0.15, +0.02] | 0.70 [0.56, 0.81] | 0.92 [0.81, 0.97] |

This reproduces the gate-1 pattern with the rewritten harness at 200 pairs per cell. Two-hop is 0.32–0.54, well below one-hop, and order ① is lower than order ② at every length (significantly at 512).

## After fine-tuning, 0-shot (same format as training; the gate uses this)

| Length | two-hop ① | two-hop ② | ① − ②, paired 95% CI | one-hop ① | one-hop ② |
|---|---|---|---|---|---|
| 256 | 1.00 [0.98, 1.00] | 0.99 [0.97, 1.00] | +0.01 [−0.00, +0.01] | 1.00 [0.93, 1.00] | 0.98 [0.90, 1.00] |
| 512 | 0.99 [0.97, 1.00] | 0.99 [0.97, 1.00] | +0.00 [−0.01, +0.01] | 0.98 [0.90, 1.00] | 1.00 [0.93, 1.00] |
| 1024 | 0.99 [0.96, 1.00] | 0.99 [0.96, 1.00] | +0.00 [−0.01, +0.01] | 0.98 [0.90, 1.00] | 1.00 [0.93, 1.00] |
| 2048 | 0.98 [0.96, 0.99] | 0.99 [0.96, 1.00] | −0.01 [−0.03, +0.02] | 1.00 [0.93, 1.00] | 1.00 [0.93, 1.00] |

**Gate (order-① two-hop ≥ 0.80 at every length): PASS.**

## After fine-tuning, 1 in-context example (same prompts as the before table)

| Length | two-hop ① | two-hop ② | ① − ②, paired 95% CI | one-hop ① | one-hop ② |
|---|---|---|---|---|---|
| 256 | 0.99 [0.96, 1.00] | 0.99 [0.97, 1.00] | −0.01 [−0.02, +0.01] | 1.00 [0.93, 1.00] | 0.98 [0.90, 1.00] |
| 512 | 0.98 [0.96, 0.99] | 0.99 [0.96, 1.00] | −0.01 [−0.02, +0.01] | 0.94 [0.84, 0.98] | 1.00 [0.93, 1.00] |
| 1024 | 0.97 [0.94, 0.99] | 0.98 [0.96, 0.99] | −0.01 [−0.04, +0.01] | 0.98 [0.90, 1.00] | 1.00 [0.93, 1.00] |
| 2048 | 0.91 [0.86, 0.94] | 0.98 [0.95, 0.99] | −0.07 [−0.11, −0.03] | 0.90 [0.79, 0.96] | 1.00 [0.93, 1.00] |

These prompts are about 170 tokens longer than any training item and have a shape the model never trained on. Treat this table as a comparison with the before table, not as the main result.

## What this shows

1. **The task is learnable fast.** The training loss dropped from 0.62 to about 0.002 within 50 steps (about 3 minutes, ~0.4M tokens). It then stayed mostly below 0.01, with occasional spikes up to 0.04.
2. **Ceiling effect.** After fine-tuning, both orders are at 0.98–1.00 in the 0-shot eval, so on A0/A1 there's no room left to see an order ① vs order ② difference. The same will apply to any converted model that also learns the task.
3. **The order-① premise is still unsupported.** Order ① is never easier than order ②. The clean evidence is the before table, where ① is lower than ② at every length (n = 200 per cell). After fine-tuning the two orders tie in the 0-shot eval. The 1-shot cell at 2048 (① lower by 0.07, CI [−0.11, −0.03]) is not evidence either way: those prompts are about 170 tokens longer than anything the model trained on, so the gap is confounded with length extrapolation.

## Caveats

- One seed, one run, one learning rate. The Mac trained with bf16 autocast; Colab would use fp16 autocast. The CUDA path of the script has still not been run.
- 20 minutes on the Mac is about 2.3M training tokens. Tokens/s on a T4 hasn't been measured.
- The harness differs from the gate-1 Colab harness: distinct first digits, divergence-token scoring, and lengths that exclude the examples. Absolute numbers aren't directly comparable with gate 1.

## Open for the direction decision (due 11/7)

The data doesn't pick option 1 or option 2 by itself. If option 1 continues, it needs a version of the task with headroom left after fine-tuning. Candidate changes (not tested):
- Harder items: more chains, longer contexts, more hops.
- Less training.
- Comparing how fast each architecture learns, not its final accuracy.
