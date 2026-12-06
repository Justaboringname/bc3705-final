# How much can a 4B model learn from DeepSeek-V4-Pro?

BC3705 NLP final project. Two-person team: Yihan and Emily.

> **Status (2026-11-09): both of us agreed on the direction, and the one-page proposal is submitted.**
> - **Course proposal (submitted 11/9):** the [one-pager](docs/proposal-one-pager.md) ([PDF](docs/proposal-one-pager.pdf)) is what we submitted on Gradescope. Rebuild the PDF with `docs/build-one-pager.sh`.
> - **Start here:** the [proposal](docs/proposal-distillation.md) says what we test and why; the [experiment protocol](docs/protocol-distillation.md) says exactly how.
> - The protocol is long (~1,350 lines). Read these first: its three-sentence summary at the top, the "Changes from proposal v2" list, and §12 (who does what in week 1).
> - The earlier direction (cross-layer KV sharing) was dropped after its first gate failed. See [below](#earlier-direction-cross-layer-kv-sharing).
>
> **Course feedback on the one-pager (2026-11-18).** Description, related work and plan were praised. Things to act on:
> - **"In the final, be sure to cite LIMO and s1 directly."** Ye et al. (2025), *LIMO: Less is More for Reasoning*, arXiv:2502.03387 (COLM 2025 per arXiv). Muennighoff et al. (2025), *s1: Simple test-time scaling*, EMNLP 2025 ([ACL Anthology 2025.emnlp-main.1025](https://aclanthology.org/2025.emnlp-main.1025/)). Both showed that about 1,000 examples suffice for 32B instruct models; our N1k is s1K-sized. In the report, write the seed replicates as "seed 1" and the step-shuffled control as "Shuf-1k", so readers don't confuse them with s1 / s1K.
> - **"100 examples may be too few; use a larger data set."** N100 stays (it is the P1 point), and N3k (3,000 problems) moves from bonus to control ([protocol change 23](docs/protocol-distillation.md#changes-from-proposal-v2)). Answer this in the 11/25 mid-project report.
> - **A second reading: "train on the problems the small model does badly on".** s1 and LIMO both drop problems that smaller models already solve. The main experiment stays random, and one control run is added: H1k, the first 1,000 N3k problems that the base model gets wrong twice, compared with N1k (protocol change 25, proposed by Emily; the wording waits for her agreement).

## The idea

We teach Qwen3-4B-Base with short math solutions written by DeepSeek-V4-Pro, from NVIDIA's Nemotron-SFT-Math-v4 dataset. Between runs we change only two things: how many problems the student sees (N = 100, 300, 1,000, extended to 3,000) and how many times (1 or 3 epochs). Then we score every model on MATH-500 the same way.

- **Main question:** how does accuracy change with the amount of distillation? Small models trained on a little long reasoning sometimes get *worse* first.
- **Ability or style?** We track style markers, such as output length and "wait, let me check" words, next to accuracy.
- **Content-corrupted control:** a run trained on solutions with half the numbers randomised but the structure kept. It tells us how much of the gain comes from the teacher's actual content.
- **Rigor:** predictions and the protocol are committed before any MATH-500 run (pre-registration). All MATH-500 answers are graded in one pass at the end. Decisions use paired tests with a Holm correction.

## Runs (core and controls)

| Run | Training data | Purpose |
|---|---|---|
| B0, B0z, B0m | none (base model, 4-shot / zero-shot / Minerva 4-shot) | floor and sanity checks |
| N100, N300, N1k | 100 / 300 / 1,000 clean problems, 3 epochs (N100 and N300 with 2 seeds) | the amount curve |
| N3k | 3,000 clean problems, 3 epochs | extends the curve past about 1,000 (added after the course feedback; descriptive) |
| H1k | 1,000 problems that the base model fails, 3 epochs | failed problems vs random problems of the same size (added after the course feedback; descriptive) |
| E1 | 1,000 problems, 1 epoch | does repetition help? |
| C1k | 1,000 problems, numbers corrupted | ability vs style |
| Ref | none (official Qwen3-4B, thinking mode) | what full post-training reaches (cut on 2026-12-05 and not run: [deviation row 22](docs/deviations.md)) |

The full registry, including the bonus runs, is in [protocol §2](docs/protocol-distillation.md#2-design-overview-run-registry).

## Who does what (suggested; can swap)

| Line | Owner | Where it runs |
|---|---|---|
| Data pipeline, decontamination, evaluation, statistics | Yihan | Mac (data, scoring) + Kaggle T4 ×2 (vLLM generation) |
| Training (LoRA / QLoRA with Unsloth) | Emily | lab RTX 3060, WSL2 |

## Key dates

| Date | What |
|---|---|
| 11/7 | Agree on the direction (agreed 11/9) |
| 11/9 | **Course:** one-page proposal due on Gradescope, 11:59 pm (5%) |
| 11/12 | Both agree on the protocol |
| 11/13 | Pre-registration commit + gate 1a (data frozen, training may start) |
| 11/17 | Gate 1b (eval stack fixed; base and reference runs generated) |
| 11/25 | **Course:** mid-project review due (3–4 page progress report, 10%); moved from 11/23 (Emily, 2026-11-17) |
| 11/29 | Gate 3, then the single scoring pass |
| 12/9 | First draft. **Course:** presentations on 12/9 and 12/14 (5%) |
| 12/14 | **Course:** final report due (25%) |

## Layout

```
docs/proposal-distillation.md   what and why (current direction)
docs/protocol-distillation.md   exactly how: data, training, eval, statistics, decision rules
docs/research/                  research notes and scripts behind the protocol's numbers
docs/plan.md                    earlier direction (KV sharing), kept for the record
predictions/                    dated predictions, committed before the runs they predict
results/                        small result files; raw outputs stay out of git
training/, eval/, interp/       code from the earlier direction (to be reorganised per protocol §11)
```

The protocol's §11 plans these new folders: `prep/`, `manifests/`, `configs/` and `analysis/`. They will be added once the direction is agreed.

## How we work

- Work directly on `main` (decided 2026-11-16): no feature branches or pull requests. Run `git pull --rebase` before you start and before you push.
- No datasets, checkpoints or raw outputs in git. GitHub rejects files over 100 MB. Commit the script that produces them instead.
- Predictions are committed before the runs they predict and never edited. Add a new dated file instead.
- MATH-500 is never used to make choices. Debug on the DEV set only (protocol §5.10).
- Claude Code users: [`CLAUDE.md`](CLAUDE.md) holds the rules every session should follow.

## Earlier direction: cross-layer KV sharing

The first plan converted SmolLM2-360M into YOCO- and CLA-style KV-sharing variants. It tested what they lose on two-hop variable tracking ([plan](docs/plan.md)).

The gate-1 test failed: the original model got only 0.3–0.4 on two-hop (chance 0.25), and the predicted order effect was absent ([gate 1](results/2026-11-05-gate1.md)).

A 20-minute task fine-tune reached about 0.99 in both orders, so there was nothing left to compare ([fine-tuning test](results/2026-11-05-finetune-test-360m-mps.md)).

The code for that work is in `eval/vartrack.py` and `training/task_finetune_test.py`.
