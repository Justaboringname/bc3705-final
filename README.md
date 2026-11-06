# What does cross-layer KV sharing lose?

BC3705 NLP final project. Two-person team.

We take one base model, SmolLM2-360M, and convert it into several cross-layer KV-sharing architectures. Every variant gets the same continued training (same data, same steps, same seed). Then we compare what each one loses on long-context retrieval and two-hop reasoning, and use interpretability tools to explain why.

**Course category:** a scaled-down replication of a NAACL 2025 paper, extended to retrieval and interpretability. The anchor paper is Wu, Wu & Tu, [A Systematic Study of Cross-Layer KV Sharing for Efficient LLM Inference](https://arxiv.org/abs/2410.14442), with code at [whyNLP/LCKV](https://github.com/whyNLP/LCKV).

> **Status (2026-11-05): gate 1 did not pass.** The original SmolLM2-360M gets only 0.3–0.4 on two-hop (chance 0.25), and order ① is not better than order ② ([results](results/2026-11-05-gate1.md)). The direction must be decided by 11/7 for the 11/9 proposal: fine-tune every group on the task first ([smoke test script](training/task_finetune_test.py)), or fall back to the default project with a cross-lingual extension. A 20-minute task fine-tune of A0 passed the 80% gate, but both orders hit ceiling (~0.99) and order ① was never easier than order ② ([results](results/2026-11-05-finetune-test-360m-mps.md)). **Alternative direction drafted, not yet agreed:** distilling DeepSeek-V4-Pro math reasoning into Qwen3-4B-Base and measuring score vs amount of distillation ([proposal draft](docs/proposal-distillation.md), [experiment protocol](docs/protocol-distillation.md)). Roles are still only suggested. The original plan is in [docs/plan.md](docs/plan.md).

## The idea in one picture

Think of a 32-floor office building processing one long document:

- **Original (decoder-only):** every floor reads the document itself and keeps its own notes (each layer has its own KV).
- **YOCO / CED style:** only the bottom 16 floors read the document. The top 16 floors never see it; they can only look up the notes floor 16 hands up.
- **What goes missing:** the top floors used to do a "second pass" over every line of the document. After the conversion that pass is gone. The question position at the end can still look things up in the top floors.

**Research question:** what is missing from floor 16's notes, and which kinds of reasoning fail because of it?

## Experimental groups

All four required groups start from the same SmolLM2-360M checkpoint, with the same data, steps and seed.

| Group | What it is | Rules out |
|---|---|---|
| A0 | Original, no training | Reference |
| A1 | Original + the same continued training | "It just trained a bit longer" |
| A2 | YOCO style: the top half sees only layer 16's KV | (main subject) |
| A3 | CLA: adjacent layer pairs share one KV; cache is also halved | "It just has less cache" |

If A3 holds up and A2 drops, the problem is "upper layers can only see the middle layer," not "less cache."

## Roles (suggested; can swap)

| Line | Suggested owner | Folder |
|---|---|---|
| Training | Emily | [`training/`](training/) |
| Evaluation | Yihan | [`eval/`](eval/) |
| Interpretability | Yihan, with Emily | [`interp/`](interp/), [`predictions/`](predictions/) |
| Report | Both | — |

The training and evaluation lines hand off only through checkpoint paths, so they run in parallel.

## Layout

```
docs/plan.md     full plan: groups, training rules, tasks, predictions, interpretability, timeline and gates, compute, risks, open questions
training/        LCKV conversion of A1–A3 and continued training
eval/            synthetic task generators, evaluation of all groups, perplexity and LM-harness
interp/          probing, logit lens, activation patching, attention analysis
predictions/     dated, pre-registered predictions, committed before the conversions run
results/         small summary tables and figures (raw outputs stay out of git)
```

## Setup

1. Clone the repo and copy the environment template:
   ```bash
   cp .env.example .env
   ```
2. Put your own keys (wandb) in `.env`. It is gitignored. Never commit keys.
3. LCKV needs flash-attn and nvcc, so training runs on Linux or WSL2, not native Windows. Each folder's README gets setup notes as code lands.

## How we work

- Work on a branch per change (`training/...`, `eval/...`, `interp/...`) and open a pull request into `main`.
- Sync at least once a week and check the gate in [docs/plan.md](docs/plan.md#timeline-and-gates) before moving to the next stage.
- No checkpoints, datasets or raw outputs in git. GitHub rejects files over 100 MB. Commit the script that produces them and log runs to wandb.
- Predictions in `predictions/` are committed before the runs they predict and never edited afterwards. Add a new dated file instead.
- Claude Code users: [`CLAUDE.md`](CLAUDE.md) holds the rules every session should follow, and `.claude/settings.json` holds shared settings. Put personal overrides in `.claude/settings.local.json`, which is gitignored.
