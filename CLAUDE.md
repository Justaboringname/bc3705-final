# CLAUDE.md — bc3705-final

_Last updated: 2026-11-05_

Project rules for anyone working in this repo with Claude Code. Read [README.md](README.md) for the overview and [docs/plan.md](docs/plan.md) for the full design.

**Current status (2026-11-05):** gate 1 failed (A0 two-hop 0.3–0.4, order ① not better than ②; see `results/2026-11-05-gate1.md`). The direction is being re-decided by 11/7. Don't build A1–A3 training until it is.

## What the project is

BC3705 NLP final project, two people: Yihan and Emily. We convert SmolLM2-360M into cross-layer KV-sharing variants (A2: YOCO style, the top 16 layers see only layer 16's KV; A3: CLA, adjacent layers share KV), continue-train all of them identically, and measure what they lose on long-context retrieval and two-hop reasoning compared with the original (A0) and the original plus the same training (A1). Interpretability explains why. Anchor paper: Wu, Wu & Tu, NAACL 2025 (arXiv 2410.14442), code whyNLP/LCKV.

## Hard rules

1. **One variable.** A1–A3 start from the same SmolLM2-360M checkpoint, with the same data, steps and seed. The only difference between groups is how KV is shared.
2. **Continued training uses the plain LM loss on a fixed corpus.** Never distill to A0: A1 would then just equal A0 and the control would be empty.
3. **Training sequence length covers the test lengths.** Otherwise a long-context drop can't be told apart from "the new projections never saw long inputs."
4. **Initialization.** New KV projections start with LCKV's built-in weight copy. The averaging method in `convert_pretrained.py` is the fallback. Confirm each group's `layer_types` string against the code in week 1, and record it in the run config.
5. **No conclusions from undertrained models.** Gate 2: A2 and A3 perplexity must be close to A1's. If not, add a step of training before evaluating.
6. **Predictions before results.** Pre-registered predictions go in `predictions/` with a date and are committed before the conversions run. Never edit a committed prediction; add a new dated file.
7. **Predictions are not conclusions.** Write "we predict" until the results are in. If a prediction fails, report it as failed.
8. **DeepSeek is motivation only.** DeepSeek-V4.1-Flash appears only in the introduction. The claim that its decoder takes KV directly from the encoder output comes only from secondhand blogs and is not in the paper's abstract, so never state it as fact.
9. **Out of scope.** No top / middle configurations from the paper (they need iterative multi-pass training and slow prefill; the 3060 can't handle them). No sliding-window attention in the bottom half.
10. **Cut order when short on time:** 8K length → copy task → second seed → split points 8 / 24 → activation patching. A0–A3, both two-hop orders and the pre-registered probing are never cut.
11. **All local.** No model APIs. Logging goes to wandb; keys only in `.env`, never committed or printed.
12. **Large files.** No checkpoints, datasets or raw outputs in git.
13. **AI-use policy.** The course's AI-use and disclosure policy is not confirmed yet. Follow it once known.

## Conventions

- Python, Llama-architecture code (LCKV supports Llama only). Pin versions of transformers, flash-attn and lm-eval in requirements files.
- Every run writes its config (group, `layer_types`, data, steps, seed, sequence length) and logs to wandb, so any number in the report traces back to a run.
- Variable-tracking items come from `eval/vartrack.py`: candidates must have distinct first digits, scoring reads the first token where candidates diverge (SmolLM2 splits " 12345" into " " + digits), and `target_len` excludes in-context examples.
- Branch per change, PR into `main`.
