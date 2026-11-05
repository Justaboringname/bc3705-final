# Track C — nanoGPT ablation (CED × FP4 QAT) and interpretability

Owner: Emily. Exploratory.

- Rewrite CED (shared KV) on nanoGPT, ~17M parameters, length ≤2K, trained on BABILong qa1–qa5.
- Ablation: KV structure `per-layer / CED shared` × precision `none / FP4 QAT` × 6 seeds = 24 runs, on an RTX 3060 12 GB.
- Interpretability: memory heatmaps, memory surgery, attention trajectories to the evidence.
- Report false-presence errors, misattribution and copy errors. Do not call them "hallucination rate".
- Checkpoints stay out of git (`checkpoints/`, `*.pt` are ignored).

Deliverables: small-model ablation results and an interpretability demo.

Full settings: [docs/plan.md](../docs/plan.md#track-c--small-model-ablation-and-interpretability-exploratory-default-course-direction).

## Code

_Not written yet._ First step: measure 3060 throughput and build the baseline.
