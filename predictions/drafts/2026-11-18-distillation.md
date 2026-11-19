> **DRAFT — not yet a registered prediction.** Emily has reviewed and agreed to it (2026-11-18). It waits for Yihan's review, and may still change until then. The pre-registration commit (protocol §8) moves it to `predictions/<date>-distillation.md`, fills in the B0/DEV line and the date, and removes this note. From that commit on it is never edited.

# Pre-registered predictions: distilling DeepSeek-V4-Pro math reasoning into Qwen3-4B-Base

_Date: 2026-11-18. Written by Emily and Yihan. Committed in the pre-registration commit (protocol §8), before any MATH-500 generation of any model (B0 included) and before any N-sweep training run._

This file is never edited after it is committed. If a prediction or rule changes, a new dated file says what changed and why, and the change gets a row in `docs/deviations.md`. Everything here comes from `docs/protocol-distillation.md` as committed in the same commit. If this file and the protocol differ, the protocol wins.

## What was measured before the runs

No model has been generated or scored on MATH-500. These numbers came before this commit and use no MATH-500 output:

- **Data pipeline** (`manifests/pool_counts.json`): 285,516 COT rows → 119,358 within 4,096 tokens → 34,645 pass the answer filter → 14,393 eligible problems after decontamination. The blocklist holds 732 COT problems. Against MATH-500: 13-gram 30, 8-gram 654, fuzzy 102. Against GSM8K: 8-gram 2. The checks overlap, so these counts do not add up to 732. 105 of the blocked problems were in the eligible pool.
- **Training setup** (`docs/decisions.md`, `results/week1/`): the §4.5 memory test chose `qlora_adamw` (NF4 base, AdamW). Speed is 762 tokens/s on the lab RTX 3060. The label, loss-normalisation and resume tests pass. These were smoke tests on reserve-pool data, which were never scored on MATH-500.
- **B0 on DEV**: _fill in if it exists at commit time; otherwise "none"._

## Setup the predictions refer to

- **Student:** Qwen3-4B-Base at revision `906bfd4b4dc7f14ee4320094d8b41684abff8539`. LoRA r = α = 64 on all seven linear layers, with every §4.3 setting fixed across runs. Precision is `qlora_adamw` (§4.5 rule output).
- **Teacher data:** DeepSeek-V4-Pro solutions from nvidia/Nemotron-SFT-Math-v4 (COT subset, ≤ 4,096 tokens), revision `84d42ad0cb960f07f951b9baa9ed2b46a5a18c66`. Each problem contributes one solution, ranked in a fixed order (§3.2).
- **Runs** (§2): B0 (4-shot base), N100-s0/s1, N300-s0/s1, N1k-s0 (3 epochs), E1-s0 (N1k problems, 1 epoch), and C1k-s0 (N1k with 50% of numbers corrupted, final `\boxed{}` intact). Seed 0 is confirmatory.
- **N3k-s0** (3,000 problems, 3 epochs) is a control run under protocol change 23, which followed the course feedback. It uses the same k and is graded in the same single pass. It is **descriptive only**: no prediction is made for it, it is not in the Holm family and it is not on the P3 grid. P1–P5 are unchanged.
- **Benchmark:** MATH-500, pass@1 averaged over k samples per problem. k is set by the §5.7 rule and recorded in `docs/decisions.md`.
- **Contrast:** D(A, B) is the mean over the 500 problems of s(A, i) − s(B, i), where s is per-problem accuracy (§7.1).

## Predictions

| ID | Prediction | Contrast | Expected | Deciding statistic | Read only if |
|---|---|---|---|---|---|
| **P2** (primary) | **Recovery:** 1,000 distilled problems beat the base model | D(N1k-s0, B0) | > 0 | Paired sign-flip p, Holm (m = 4) | always |
| **P1** | **Early dip:** 100 distilled problems make the model worse than the base | D(N100-s0, B0) | < 0 | Paired sign-flip p, Holm (m = 4), plus the replicate-sign rule | always |
| **P4** | **Repetition:** 3 epochs beat 1 epoch at N = 1,000 | D(N1k-s0, E1-s0) | > 0 | Paired sign-flip p, Holm (m = 4) | always |
| **P5** | **Structure over content:** corrupting half the numbers keeps most of the gain | D(N1k-s0, C1k-s0) within ±G/3, where G = D(N1k-s0, B0) | ≈ 0 | TOST on ū and l̄, Holm (m = 4); refuted by the 95% bootstrap interval of ū | P2 supported |
| **P3** | **Style first:** style markers (length, reflection rate) reach the teacher at a smaller N than accuracy does | Smallest N at which each rescaled score crosses (§6.4) | markers before accuracy | Crossing-order rule with bootstrap, seed and anchor stability | P2 supported |

## Decision rules

These are copied from protocol §7.8. Only these rules decide. Bootstrap intervals, CLT standard errors, McNemar tests and unadjusted p-values are descriptive and never change a verdict. If an interval and its p-value disagree about zero, both are reported and the p-value verdict stands.

**Tests (§7.3–7.4).**
- P1, P2 and P4 use a paired sign-flip test: 10,000 flips, seed 3706, two-sided p = (1 + #{|mean d\*| ≥ |D|}) / 10,001.
- P5 uses u(i) = (2/3)s(N1k, i) − s(C1k, i) + (1/3)s(B0, i) and l(i) = (4/3)s(N1k, i) − s(C1k, i) − (1/3)s(B0, i). Its p is p_TOST = max(p_u, p_l), computed on the shared bootstrap index matrix: 10,000 resamples, `default_rng(3705)`.
- One Holm family covers {P1, P2, P4, P5} at a family-wise α of 0.05, with m = 4 fixed. A contrast that is not tested enters with p = 1.

| Prediction | Supported | Refuted | Inconclusive |
|---|---|---|---|
| P2: N1k > B0 | Holm p̃ < 0.05 and D > 0 | Holm p̃ < 0.05 and D < 0 | otherwise |
| P1: N100 < B0 | Holm p̃ < 0.05, D < 0, and N100-s1 (and N100-d1, if run) also has D < 0 | Holm p̃ < 0.05, D > 0, and N100-s1 (and N100-d1, if run) also has D > 0 | otherwise, including any sign disagreement between s0 and a replicate ("seed-sensitive" or "data-sensitive") |
| P1 reading "format before skill" | P1 supported **and** both P3 markers have m′(N100) in [0.5, 1.2] | – | P1 supported but the markers did not move or overshot. The dip is then reported without this reading. |
| P4: N1k > E1 | Holm p̃ < 0.05 and D > 0 | Holm p̃ < 0.05 and D < 0 | otherwise |
| P5: N1k ≈ C1k | Holm-adjusted p_TOST < 0.05 | the 95% bootstrap interval of ū lies entirely above 0 (C1k keeps less than 2/3 of the gain) | otherwise. If the 95% interval of l̄ lies entirely below 0, report "C1k better than N1k by more than G/3 (unexpected)". |
| P3: style first | Every P3 marker in use crosses at a strictly smaller N than accuracy in ≥ 80% of bootstrap replicates; the point-estimate ordering also holds with N100-s1 and N300-s1 in place of their s0 runs; and the verdict is the same with B0z as the anchor | Accuracy crosses at a strictly smaller N than every P3 marker in use (a marker that never crosses counts as "> 1,000"), under the same three stability conditions | otherwise: ties on the grid, mixed ordering, failed stability, or "anchor-dependent" |

**P3 crossing points (§6.4).**
- Accuracy is rescaled as a′(N) = (Acc(N) − Acc(B0)) / (Acc(N1k) − Acc(B0)) and crosses at the smallest N ∈ {100, 300, 1,000} with a′ ≥ 0.8.
- A marker is rescaled as m′(N) = (m(N) − m(B0)) / (m_teacher − m(B0)). It crosses at the smallest N with m′ in [0.8, 1.2]. A value above 1.2 is "overshoot" and does not count as crossed.
- A marker whose teacher value lies inside the 95% bootstrap interval of B0 is dropped. If one marker is dropped, P3 is labelled "one marker". If both are dropped, P3 is not tested.
- If a′(N100) ≥ 0.8, report "accuracy saturates at the first grid point".

**Downgrades and labels (§7.6, §7.10).** These can only downgrade a verdict, label it or change its wording. They never create support.
- Seed-inflated SEs for P2, P4 and P5 ("seed-sensitive").
- The strict extraction variant, for all predictions ("extraction-sensitive").
- B0z as the anchor for P1, P2 and P3 (P3 "anchor-dependent"; prompt-relative wording for P1 and P2).
- Session drift ("session-confounded").

## How results will be worded (§7.8)

- A refuted prediction is reported as refuted.
- An inconclusive result is written as "not detected; detectable difference ≈ X points at this n", with the measured minimum detectable difference. It is never written as "no difference", "no dip" or "epochs don't matter". A no-difference statement needs the 90% bootstrap interval of D inside ±3 points and is labelled exploratory.
- N300 is not a P1 point. D(N300, B0) is exploratory.

## Expected power (ILLUSTRATIVE, from protocol §7.5–7.5b)

With a paired SE of about 2 points at k = 4:
- P2 needs about 4.9 points to be significant at Holm's strictest level.
- **P4 is expected to be inconclusive.** Published epoch effects are about 2 points or less.
- **P5 is expected to be inconclusive** unless N1k − B0 is at least about 10–13 points.

We register these expectations so that an inconclusive P4 or P5 is not read as a surprise or as evidence of no effect.

## Blind scoring (§8)

- MATH-500 outputs are generated as runs finish and graded once, after every core and control run has been generated or cut. Only B0m and Ref may be scored earlier.
- Before that single pass, only score-free health numbers may be inspected.
