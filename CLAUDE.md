# CLAUDE.md — bc3705-final

_Last updated: 2026-12-14_

Project rules for anyone working in this repo with Claude Code. Read [README.md](README.md) first. Then read [docs/proposal-distillation.md](docs/proposal-distillation.md) (what and why) and [docs/protocol-distillation.md](docs/protocol-distillation.md) (exactly how). If the proposal and the protocol differ, the protocol wins.

**Current status (2026-11-09):** both of us agreed on the distillation direction, and the one-page course proposal ([docs/proposal-one-pager.md](docs/proposal-one-pager.md)) was submitted on 11/9. The protocol still needs both of us to agree (target 11/12). The earlier KV-sharing direction ([docs/plan.md](docs/plan.md)) was dropped after gate 1 failed. Don't build its A1–A3 training.

**2026-11-16:** the data line ([prep/](prep/README.md), `manifests/`) and the training line ([training/](training/README.md), `configs/`) are on `main`. The paraphrase audit finished on 2026-11-18 (pass 1, 50 pairs, both raters found no leak), so the training subsets are no longer provisional (see prep/README.md).

**2026-11-18 (later):** protocol change 25 adds H1k, a control run on the N3k problems that the base model fails twice. The rule is in protocol §3.2 step 15 and the code is `eval/select_hard.py`. The selection pass has not run. Emily proposed the run; the written rule still needs her agreement.

**2026-11-18:** the evaluation line ([eval/](eval/README.md), `analysis/stats.py`) is on `main`, tested with a fake engine only; nothing has run on Kaggle or on MATH-500 yet. Where the protocol leaves a choice open, the reading the code takes is listed in [eval/INTERFACES.md](eval/INTERFACES.md) §13–15; both of us should read that list before the pre-registration commit.

**2026-12-02:** the status paragraphs above are history. All ten trained runs, B0, B0z and B0m are generated on MATH-500, and the single blind scoring pass (protocol §8) ran on 2026-12-02: scores are in `results/scores/`, the statistics in `results/summary/stats.md`, and the record in [docs/decisions.md](docs/decisions.md) (newest first). `score.py` refuses a second pass. Changes after the pre-registration are rows 1–19 of [docs/deviations.md](docs/deviations.md); row 19 cuts the bonus runs and still needs Emily's confirmation. Still owed: the blinded grader audit (both of us, by hand; do not open `results/raw/grader_audit_key.json`), Ref, the §5.9 re-run, and the report.

**2026-12-04:** two rows were added to `docs/deviations.md`: row 20, an exploratory follow-up with a maximum thinking budget for the students ([docs/followup-budget-forcing.md](docs/followup-budget-forcing.md)), and row 21, which cuts the blinded grader audit. Both are confirmed by both of us (Emily on 2026-12-04 at 19:57Z). Row 19 still waits for Emily's confirmation. All 16 derived runs of row 20 are generated, composed and checked (`results/summary/bf/`), and so are the two replicates (`results-bfrep/`). The bonus pass ran on 2026-12-04: their scores are in `results/scores/` and `results-bfrep/scores/`, and the exploratory statistics in `results/summary/budget_forcing.md`. The grader audit is no longer owed. Its sheet and key stay on disk, and the key stays unopened (still do not open `results/raw/grader_audit_key.json`). The report gives no grader error rate. Still owed: Ref, the §5.9 re-run, and the report.

**2026-12-05:** row 22 of `docs/deviations.md` cuts Ref and Ref@8k: the official Qwen3-4B is not generated on MATH-500. It is logged by Yihan, and Emily's confirmation is open, as for row 19. For orientation the report has only the Qwen3 report's 97.0 on MATH-500, which is not our measurement. We do not evaluate the teacher either, and DeepSeek publishes no MATH-500 score for it ([docs/decisions.md](docs/decisions.md), 2026-12-05). Ref is no longer owed. Still owed: the §5.9 re-run and the report.

**2026-12-10:** Emily confirmed rows 19 and 22 of `docs/deviations.md`: the step-1 bonus runs and Ref are cut, as written. No deviation row waits for a confirmation now. Still owed: the §5.9 re-run and the report (due 12/14).

**2026-12-10 (later):** the §5.9 byte-identity re-run ran on Yihan's account (session `k1210-n1k-s0-rerun-v1`) and is scored: 52 of the 100 outputs are byte-identical to N1k-s0's, and the accuracy difference on those 100 problems is +1.0 point, 95% CI [−2.0, 5.0] ([docs/decisions.md](docs/decisions.md); `results/summary/stats.md`, "Session anchors"). No verdict changed. The report's accuracy-against-N figure is `results/figures/accuracy_vs_n.pdf`, drawn by `analysis/figures.py` from `stats.json` (its intervals are per run and not paired). Still owed: the report (due 12/14).

**2026-12-14:** the report's Table A3 (training loss over the first and last 50 steps, all ten runs) is recorded in `results/summary/train_loss.md`, read from the 3060's `step_log.jsonl` files. The README now describes the final state and where each report number comes from. The ten-run loss-curve figure (report Figure 1, `results/figures/loss_curves_10runs.{png,pdf}`) was made on the 3060 by `analysis/plot_loss_curves.py` and is committed. Still owed: the report itself (due today).

## What the project is

BC3705 NLP final project, two people: Yihan and Emily.
- We distill DeepSeek-V4-Pro math reasoning (nvidia/Nemotron-SFT-Math-v4, COT subset, ≤ 4,096 tokens) into Qwen3-4B-Base with LoRA or QLoRA.
- We measure MATH-500 accuracy against the number of distilled problems (100 / 300 / 1,000, plus 3,000 as a descriptive extension, plus a descriptive run on 1,000 problems that the base model fails) and the number of epochs (1 vs 3).
- A content-corrupted control and style markers separate ability from style.

## Hard rules

1. **MATH-500 is never used to make choices.** Debug, tune prompts and check mechanics on the DEV set only (protocol §5.10).
2. **Blind scoring.** MATH-500 outputs are graded once, after every core and control run has been generated or cut. Only B0m and Ref may be scored earlier (protocol §8).
3. **Pre-registration.** The protocol, the predictions and the data manifests are committed before the first MATH-500 generation and before any N-sweep training. Never edit a committed prediction; add a new dated file. Every later change is a row in `docs/deviations.md`.
4. **One variable at a time.** Trained runs differ only in their training data (N, corruption), epochs or training seed. Everything in protocol §4.11 stays identical.
5. **Decontamination before sampling.** The dataset contains real MATH-500 rewordings. Run the 13-gram, 8-gram, fuzzy and audit checks (protocol §3.3) before building any subset.
6. **Pinned everything.** Dataset, model and tokenizer revisions and library versions are as in protocol §3.1 and §4.1. Load the base model with the exact loader call in protocol §4.2. Unsloth's name mapper otherwise drops the pinned revision silently.
7. **No Claude-generated training data.** The teacher is DeepSeek-V4-Pro only.
8. **Predictions are not conclusions.** Write "we predict" until the results are in. A refuted or inconclusive prediction is reported as such, using the wording rules in protocol §7.8.
9. **Large files.** No datasets, checkpoints or raw outputs in git. Dataset text is never committed; manifests hold IDs and hashes only.
10. **Secrets.** Keys only in `.env`, never committed or printed.
11. **AI-use policy** (the instructor's rules, as relayed by Yihan on 2026-11-16 and 2026-11-18).
    - AI may help design the experiments, write and check code, and review our work, so commits may carry a Claude co-author line.
    - **We write the reports ourselves** (the mid-project review and the final report). Do not draft report text with AI.
    - After one of us has written a section, AI may refine it.

## Conventions

- Every run has a config in `configs/runs/<run_id>.yaml` and logs to wandb, so any number in the report traces back to a run (protocol §4.10, §11).
- Results use the per-sample JSONL schema in protocol §11.
- Work directly on `main` (decided 2026-11-16): no feature branches or PRs. Run `git pull --rebase` before you start and before you push, so the two of us don't diverge.
- The earlier direction's code (`eval/vartrack.py`, `training/task_finetune_test.py`) stays as it is.
