# Training line

Suggested owner: Emily (roles can swap).

## Now: task fine-tuning smoke test (gate-1 follow-up)

Gate 1 failed ([results](../results/2026-11-05-gate1.md)), so before the 11/7 direction decision we test option 1: can ~20 minutes of task fine-tuning get the original SmolLM2-360M to 80%+ on two-hop order ①? And after fine-tuning, is order ① easier than order ②?

Script: [`task_finetune_test.py`](task_finetune_test.py) (uses the generator in [`../eval/vartrack.py`](../eval/vartrack.py)).

It runs, in order:
1. An fp16-vs-fp32 check on a few items. Gate-1 v2 used fp16 on a T4.
2. Before-fine-tuning eval. Watch the printed **Sanity** line: one-hop at the shortest length should be about 0.85–0.95. If it's near 0.25, stop and check the harness.
3. Task fine-tuning, stopped at `--max-minutes`, with tokens/s logged. The loss is on the answer only. This is the task fine-tuning stage, not the conversion stage.
4. After-fine-tuning eval on the same items, then a gate line (order ① two-hop ≥ 0.80 at every length) and the paired ① − ② difference per length.

Outputs: `results/<tag>-summary.json` (small, OK to commit) and `results/raw/<tag>-items.jsonl` (per-item records, gitignored).

### Run on Colab (T4)

Runtime → Change runtime type → T4 GPU. The repo is private, so store a GitHub fine-grained token with read access to this repo as a Colab secret named `GH_TOKEN` (key icon in the left sidebar). Don't paste the token into a cell.

```python
from google.colab import userdata
token = userdata.get("GH_TOKEN")
!git clone -q https://{token}@github.com/Justaboringname/bc3705-final.git
%cd bc3705-final
!pip install -q -r training/requirements.txt
!python training/task_finetune_test.py --model HuggingFaceTB/SmolLM2-360M --max-minutes 20
```

Expect roughly 35–45 minutes in total: two evals plus 20 minutes of training. This is an estimate and hasn't been measured on a T4. To save time, add `--n-eval 100`. That widens each two-hop interval to about ±0.09.

Useful flags: `--eval-only` (harness check, no training), `--eval-dtype fp16` (faster eval), `--save-dir ckpt/` (keep the fine-tuned model), `--model <path>` (run the same test on an A2/A3 checkpoint later).

### Run locally (code check only)

```bash
python training/task_finetune_test.py --model HuggingFaceTB/SmolLM2-135M --train-lengths 128,256 --eval-lengths 128,256 --max-steps 3 --grad-accum 2 --n-eval 6 --n-eval-onehop 4 --tag smoke
```

## Later: architecture conversion (on hold until the direction is decided)

- Set up WSL2 / Linux with flash-attn and nvcc, and get [whyNLP/LCKV](https://github.com/whyNLP/LCKV) running.
- Smoke-test on SmolLM2-135M and measure tokens/s, then set the per-group training budget.
- Convert and continue-train A1 (original), A2 (YOCO style, split at layer 16) and A3 (CLA) from the same SmolLM2-360M checkpoint.

Rules (from [docs/plan.md](../docs/plan.md#experimental-groups)):
- Same data, steps and seed for every group.
- Plain LM loss on a fixed corpus; no distillation to A0.
- Training sequence length covers the test lengths.
- New KV projections start from LCKV's weight-copy init, with averaging in `convert_pretrained.py` as the fallback.
- Record each group's `layer_types` string in the run config.

Deliverables: checkpoints for each group (stored outside git, paths shared with the eval line) and training curves on wandb.
