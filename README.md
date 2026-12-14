# How much can a 4B model learn from DeepSeek-V4-Pro?

BC3705 NLP final project. Two-person team: Yihan and Emily.

> **Status (2026-12-14): all experiments are done; the final report is due today.**
> - All ten trained runs and the three base-model baselines (B0, B0z, B0m) are generated on MATH-500 and scored in one blind pass (2026-12-02). The exploratory budget-forcing follow-up and the §5.9 re-run are scored too.
> - Ref (the official Qwen3-4B) and the blinded grader audit were cut, and so were the bonus runs: deviation rows 19, 21 and 22 in [docs/deviations.md](docs/deviations.md). Every change after the pre-registration is a row there.
> - The report is written by the two of us in a shared Google Doc. It is not in this repo.
> - Every number in the report traces back to a file in this repo. See [Where the report's numbers come from](#where-the-reports-numbers-come-from).

## The idea

We teach Qwen3-4B-Base with math solutions written by DeepSeek-V4-Pro, from NVIDIA's Nemotron-SFT-Math-v4 dataset (COT subset, at most 4,096 tokens), using QLoRA on one RTX 3060. Between runs we change one thing at a time: how many problems the student sees (N = 100, 300, 1,000, extended to 3,000), how many epochs (1 or 3), the training seed, or the training data (random, numbers corrupted, or problems the base model fails). Every model is scored on MATH-500 the same way.

- **RQ1, amount of data:** how does accuracy change with N? (predictions P1, P2)
- **RQ2, repetition:** do 3 epochs beat 1? (P4)
- **RQ3, ability or style:** does a run trained on solutions with half the numbers corrupted keep the gain (P5)? Do style markers reach the teacher's level before accuracy does (P3)?
- **Rigor:** the protocol, predictions and data manifests were committed before the first MATH-500 generation. All MATH-500 answers were graded in one pass at the end. Decisions use paired tests with a Holm correction.

## Results at a glance

MATH-500 accuracy, one sample per problem (n = 500, k = 1), from [results/summary/stats.md](results/summary/stats.md):

| Run | Training data | Acc (%) | SE |
|---|---|---:|---:|
| B0 | none, 4-shot | 70.0 | 2.1 |
| B0z | none, zero-shot (student prompt) | 62.2 | 2.2 |
| B0m | none, Minerva 4-shot (sanity check only) | 47.2 | 2.2 |
| N100-s0 / s1 / d1 | 100 random problems, 3 epochs | 73.0 / 73.6 / 73.2 | 2.0 |
| N300-s0 / s1 | 300 random problems, 3 epochs | 75.4 / 75.2 | 1.9 |
| N1k-s0 | 1,000 random problems, 3 epochs | 72.8 | 2.0 |
| N3k-s0 | 3,000 random problems, 3 epochs (descriptive) | 66.4 | 2.1 |
| E1-s0 | same 1,000 problems, 1 epoch | 74.4 | 2.0 |
| C1k-s0 | same 1,000 problems, half the numbers corrupted | 46.6 | 2.2 |
| H1k-s0 | 1,000 problems the base model fails twice (descriptive) | 70.8 | 2.0 |

Verdicts: P1, P2 and P4 are inconclusive (no difference detected; the detectable difference is about 5–6 points at n = 500). P3 and P5 are "not read", because P2 is not supported. C1k is 26.2 points below N1k, 95% CI [21.6, 31.0].

## Where the report's numbers come from

| In the report | File | Made by |
|---|---|---|
| Accuracy table, paired contrasts, verdicts, style markers, by level | [results/summary/stats.md](results/summary/stats.md) (`stats.json`) | `analysis/stats.py` |
| Figure: accuracy against N | [results/figures/accuracy_vs_n.pdf](results/figures/accuracy_vs_n.pdf) | `analysis/figures.py` |
| Figure: training-loss curves (ten runs) | [results/figures/loss_curves_10runs.pdf](results/figures/loss_curves_10runs.pdf) | `analysis/plot_loss_curves.py` (on the 3060) |
| Table A3: training loss, first and last 50 steps | [results/summary/train_loss.md](results/summary/train_loss.md) | `step_log.jsonl` on the 3060 |
| Budget forcing and the cascade (exploratory) | [results/summary/budget_forcing.md](results/summary/budget_forcing.md) | `analysis/budget_forcing.py` |
| Data statistics, filtering funnel | [manifests/pool_counts.json](manifests/pool_counts.json), [manifests/hard_stats.json](manifests/hard_stats.json) (H1k) | `prep/`, `eval/select_hard.py` |
| Memory test, NF4 vs 16-bit check, the `</think>` fix, the §5.9 re-run | [docs/decisions.md](docs/decisions.md) (newest first) | `training/`, `eval/` |
| Run configurations | [configs/runs/](configs/runs/) and [results/runs/](results/runs/) | `training/train_lora.py` |

## Layout

```
docs/proposal-distillation.md    what and why
docs/protocol-distillation.md    exactly how: data, training, eval, statistics, decision rules (wins over the proposal)
docs/deviations.md               every change after the pre-registration commit 2a81e0e
docs/decisions.md                dated log of decisions and results, newest first
docs/followup-budget-forcing.md  the exploratory budget-forcing follow-up (deviation row 20)
docs/proposal-one-pager.md/.pdf  the one-page course proposal (submitted 11/9)
docs/research/                   research notes and scripts behind the protocol's numbers
docs/plan.md                     earlier direction (KV sharing), kept for the record
predictions/                     dated predictions, committed before the runs they predict
prep/                            data pipeline: download, filtering, decontamination, subsets, C1k corruption
manifests/                       IDs and hashes of every subset (no dataset text)
configs/runs/                    one config per training run
training/                        QLoRA training on the RTX 3060 (WSL2) and the week-1 checks
eval/                            generation (Kaggle T4, vLLM), scoring, H1k selection, budget forcing
analysis/                        statistics and figures
results/                         small summaries, per-run records, session records, figures; raw outputs are gitignored
results-bfrep/                   the two budget-forcing replicates
interp/                          earlier direction, not used
```

## How we work

- Work directly on `main`: no feature branches or pull requests. Run `git pull --rebase` before you start and before you push.
- No datasets, checkpoints or raw outputs in git. Dataset text is never committed; manifests hold IDs and hashes only.
- Predictions are committed before the runs they predict and never edited. Add a new dated file instead.
- MATH-500 is never used to make choices. Debug on the DEV set only (protocol §5.10).
- `score.py` refuses a second scoring pass.
- Do not open `results/raw/grader_audit_key.json`.
- Claude Code users: [`CLAUDE.md`](CLAUDE.md) holds the rules every session should follow.

## Key dates

| Date | What |
|---|---|
| 11/9 | One-page proposal submitted |
| 11/19 | Pre-registered predictions committed |
| 11/25 | Mid-project report |
| 11/20 | All ten runs trained on the RTX 3060 |
| 11/23–11/30 | MATH-500 generation on Kaggle |
| 12/2 | Single blind scoring pass |
| 12/4 | Budget-forcing follow-up scored (exploratory) |
| 12/9, 12/14 | Presentations |
| 12/10 | §5.9 re-run scored |
| 12/14 | Final report due |

## Earlier direction: cross-layer KV sharing

The first plan converted SmolLM2-360M into YOCO- and CLA-style KV-sharing variants. It tested what they lose on two-hop variable tracking ([plan](docs/plan.md)).

The gate-1 test failed: the original model got only 0.3–0.4 on two-hop (chance 0.25), and the predicted order effect was absent ([gate 1](results/2026-11-05-gate1.md)).

A 20-minute task fine-tune reached about 0.99 in both orders, so there was nothing left to compare ([fine-tuning test](results/2026-11-05-finetune-test-360m-mps.md)).

The code for that work is in `eval/vartrack.py` and `training/task_finetune_test.py`.
