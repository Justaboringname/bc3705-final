# Training line

Suggested owner: Emily (roles can swap).

- Set up WSL2 / Linux with flash-attn and nvcc, and get [whyNLP/LCKV](https://github.com/whyNLP/LCKV) running.
- Smoke-test on SmolLM2-135M and measure tokens/s, then set the per-group training budget.
- Convert and continue-train A1 (original), A2 (YOCO style, split at layer 16) and A3 (CLA) from the same SmolLM2-360M checkpoint.

Rules (from [docs/plan.md](../docs/plan.md#experimental-groups)): same data, steps and seed for every group; plain LM loss on a fixed corpus, no distillation to A0; training sequence length covers the test lengths; new KV projections start from LCKV's weight-copy init (averaging in `convert_pretrained.py` as fallback); record each group's `layer_types` string in the run config.

Deliverables: checkpoints for each group (stored outside git, paths shared with the eval line) and training curves on wandb.

## Code

_Not written yet._
