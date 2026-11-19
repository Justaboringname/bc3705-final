# Experiment protocol: distilling DeepSeek-V4-Pro math reasoning into Qwen3-4B-Base

_Draft protocol v1.1, 2026-11-05. This is v1 revised after an internal review (statistics, feasibility and accuracy). Emily agreed to it, including every item in "Changes from proposal v2", on 2026-11-18. Items 23 (N3k becomes a control run, after the course feedback) and 24 (one paraphrase-audit rater is an AI model) were added later the same day, and Emily agreed to both on 2026-11-18. Item 25 (H1k, a control run on the problems the base model fails) follows Emily's proposal of 2026-11-18; the wording here was written on Yihan's side, and Emily agreed to it on 2026-11-19. It becomes the agreed protocol once Yihan confirms it in the pre-registration commit (§8)._

Last updated: 2026-11-18

> **In three sentences.** We train Qwen3-4B-Base with LoRA on 100, 300, 1,000 and 3,000 short DeepSeek-V4-Pro math solutions, plus a 1-epoch run, a numbers-corrupted copy and a set of 1,000 problems that the base model fails, and score every model on MATH-500 the same way. Before any MATH-500 run we freeze this plan and our predictions in one commit, and all MATH-500 answers, except those of the two reference runs (B0m, Ref), are graded in a single pass at the end, so no choice can be steered by early scores (§8). Emily's first jobs are the 3060 environment, the memory test and the label test (§12).

**How this relates to the proposal.** [`proposal-distillation.md`](proposal-distillation.md) (v2) says *what* we test and *why*. This protocol says exactly *how*: data, training, evaluation, statistics and the decision rules. Once both of us agree it, we commit it before any MATH-500 evaluation. From then on the protocol wins over the proposal. Any later change goes into the deviations log (§8).

**Source tags.** Every number carries a tag, an inline link, or the label "to be measured in week 1".
- **[P]**: the proposal, v2.
- **[D]**: data research notes.
- **[T]**: tooling research notes.
- **[M]**: methods research notes.
- **[W]**: checks run while writing this protocol (2026-11-05). Token, corruption and shuffle statistics use [D]'s 5,000-row sample. N-gram overlap covers all 89,406 COT problems. Also the tokenizer check and the ICML venue page.
- **[R]**: checks run while reviewing this protocol (2026-11-05). Re-runs of sample measurements (scripts in Appendix D), and reads of the source code of the pinned packages (unsloth 2026.11.2, unsloth_zoo 2026.11.2, transformers 5.17.0, TRL 1.15.0, vLLM 0.33.0), cited by file and line.

All research notes and scripts are listed in Appendix D, to be committed under `docs/research/` with this file.

Labels used throughout:
- **INFERRED**: our own arithmetic or reasoning from sourced facts.
- **GUESS**: an order-of-magnitude guess.
- **UNVERIFIED**: we could not confirm it.
- **ILLUSTRATIVE**: computed under stated toy assumptions; replaced by measured values in the report.
- **Protocol choice**: a design decision. Its precedent is cited where one exists.

## Changes from proposal v2

The research and the review forced these changes. Each needs Emily's agreement.

**Data**

1. **Sample problems, not rows.** The COT subset has 89,406 unique problems with about 3.19 solutions each [D]. We take one seeded solution per problem, and N counts problems (§3.2).
2. **Stronger decontamination.**
   - Punctuation is replaced by spaces, not deleted. The deletion variant misses all three confirmed leaks, two of which would pass the length cap [D].
   - We drop every problem that shares a word 8-gram or 13-gram with MATH-500, plus every fuzzy match. That is 654 problems by 8-gram [W] (§3.3).
3. **C1k pinned down.**
   - Li et al. found a cliff. At 50% digit corruption, their 32B student kept about 64% of its MATH500 gain (78% of its four-benchmark average gain). At 70% it kept about 18% (55%). At 100%, accuracy collapsed below the untrained model [M] (shares INFERRED from Table 2).
   - We corrupt 50% of the numbers in the reasoning **and in the short write-up**, never the final `\boxed{}`. The proposal said "inside the reasoning" only. But the write-up is itself a correct worked solution with a median of 33 numbers [D], and leaving it intact would still teach correct content.
   - Measured on the sample: median 45.9% of digit characters change, and token length is unchanged on every row [W] (§3.4).
4. **The reasoning's own answer is corrupted too.** Only the last `\boxed{}` of `content` is protected. Answer statements and `\boxed{}` inside `reasoning_content` (present in 81.1% of traces [D]) are corrupted like any number. [P] said to keep the final answer line.
5. **Answer filter.** Math-Verify must confirm each training answer against the reference. On the sample this keeps about 30% of the length-eligible rows [R], a second selection step that [P] did not foresee (§3.2 step 6, §10).
6. **No cap raise.** [P]'s gate-1 fallback "raise the cap to 6,144" is dropped: the ≤ 4,096 pool is far larger than N3k (§3.2 step 5).
7. **No difficulty split of the pool.** The dataset has no difficulty, level or topic column [D]. [P]'s "share kept by difficulty" becomes share by source (AoPS/MSE) and length. Difficulty is reported only on MATH-500 levels.

**Runs**

8. **Cheap extra controls**, each listed in the run registry (§2):
   - a zero-shot base run on the training template (B0z), which is also the second anchor of the robustness checks (§7.10);
   - a Minerva 4-shot base run (B0m), the only gate-1 sanity check against Qwen's 54.10 (§9.3);
   - a second training seed for N100 (N100-s1), next to the proposal's second N300 seed. It is never cut, because P1 depends on it;
   - an optional second draw of 100 problems (N100-d1), for data-draw noise at the P1 point.
9. **B0 averages over 4 exemplar sets.** We pick 16 exemplars in 4 sets of 4, and B0 sample j uses set j mod 4 (§3.2.1). [P] had one 4-shot prompt.
10. **Sampling.** We add top_k = 20 and min_p = 0 (Qwen3-4B card, thinking mode [T]) to [P]'s T = 0.6 and top_p = 0.95, for every group. B0 also gets the 8,192-token cap.
11. **Samples per problem follow a rule, not a fixed number.** We pick the largest k in {8, 4, 2, 1} that fits the measured compute budget (§5.7). The proposal fixed k = 1.

**Statistics**

12. **Decision criterion.** [P] read "above/below" as "the whole bootstrap 95% interval lies on that side of zero". P1, P2 and P4 now use a paired sign-flip p-value (§7.3), with Holm across P1, P2, P4 and P5. Decisions use the pre-registered p-values, not whether a bootstrap interval excludes zero. The intervals are still reported.
13. **Multiplicity is controlled.** Holm runs over {P1, P2, P4, P5} with m = 4 fixed (§7.4). P2 (N1k − B0) stays the primary outcome. P5 and P3 are read only if P2 is supported, as in [P]. P1 and P4 are always confirmatory, as in [P].
14. **P5 gets an equivalence margin.**
    - The proposal counted "the interval includes zero" as support. At 500 problems, noise alone would often produce that.
    - P5 now needs N1k − C1k to sit inside ±⅓ of the N1k − B0 gain. It is tested with two per-problem contrasts that carry the uncertainty of the gain itself (§7.3), and it has an explicit "inconclusive" outcome (§7.5).
15. **P1 needs its replicates.** P1 is supported only if N100-s1, and N100-d1 if it is run, have the same sign (§7.6, §7.8).
16. **P3 uses two markers.** Only length and reflection rate enter P3. A marker counts as having reached the teacher only inside a band, [0.8, 1.2], so overshoot does not count. The ordering must hold in ≥ 80% of bootstrap replicates, with the s1 replicates, and with B0z as the anchor. The other three markers are descriptive (§6.2, §6.4, §7.8).
17. **Robustness labels.** Every verdict is re-checked against training-seed noise, the strict extraction rule, B0z as the floor and session drift. A verdict that changes is labelled in every table and in the abstract (§7.10).

**Procedure and schedule**

18. **No setup decision is made on MATH-500.**
    - A 200-problem DEV set, held out from the training pool, is used for harness debugging, the dtype check and the gate-2 check.
    - The proposal's gate 2 ("N1k beats B0 on MATH-500") becomes a mechanics check on DEV. N1k vs B0 on DEV is reported, never used as a trigger.
19. **Blind scoring.** MATH-500 outputs are generated as runs finish, but graded once, after every core and control run has been generated or cut (§8). Only B0m and Ref, which are in no contrast, are graded earlier. [P] had B0 scored at gate 1; "B0 within ±10 of 54" becomes a descriptive comparison after grading.
20. **Smoke training before the commit.** Smoke runs on DEV, the reserve pool or toy data may run before the predictions commit, and are never scored on MATH-500 (§8). [P] said predictions come before any training run.
21. **Gates and order.**
    - Gate 1 splits into 1a (11/13: data frozen, training may start) and 1b (11/17: eval stack and k fixed).
    - Training follows a fixed order, starting with N1k-s0 (§9.5).
    - Gate 2 passes when N1k-s0's DEV check passes (target 11/22), not on a fixed date.
    - [P] had a single gate 1 on 11/15.
22. **Smaller training budget, larger evaluation budget.**
    - The final template keeps 42.16% of COT rows within 4,096 tokens [W]. [D] measured 42.36% without the instruction line and EOS.
    - The eligible examples average 2,166 tokens before the answer filter [W], so the training budget is about 20M tokens, not 25M (§9.1).
    - [P]'s 500–1,500 tokens/s is an aggregate rate, so evaluation takes about 5–16 h, and up to about 64 h if outputs run to the cap (§9.1). [P] guessed 2–9 h.

**After the course feedback on the one-pager (2026-11-18)**

23. **N3k becomes a control run.** The feedback said that 100 examples may be too few and suggested a larger data set.
    - N100 stays, because it is the P1 point.
    - N3k-s0 (ranks 1–3,000) moves from bonus to control. Its data, manifest and paraphrase audit already exist (§3.2 steps 11–12). It is generated with the same k as the other students and graded in the single scoring pass (§8).
    - It extends the amount curve past the scale of s1K and LIMO (about 1,000 examples). It is reported descriptively: it is in no Holm family and not on the P3 grid, so P1–P5 are unchanged (§6.4, §7.9).
    - It is cut after N300-s1 and before E1 (§9.4), and trained after E1-s0 (§9.5).
    - Cost at the measured speed: about 20.5M tokens, about 7.5 h on the 3060, plus one more student checkpoint to evaluate (§9.1).

**Paraphrase-audit rater (2026-11-18)**

24. **One audit rater is an AI model.** In the paraphrase audit (§3.3 step 5), the verdicts in Yihan's rater file were made by Claude Mythos 5.2, run in Claude Code at Yihan's request. Yihan then reviewed the model's pass-1 verdicts, with its reasons shown, and agreed with all of them (2026-11-18). His review is not independent of the model, so the two raters are the model (with Yihan's review) and Emily.
    - The model read every pass-1 pair and applied the same rule as a human rater: a pair is the same problem if solving one gives the other's answer.
    - Emily still rates by hand, without looking at the model's verdicts. A pair is still blocked if either rater judges it the same problem.
    - The file keeps its name, `manifests/audit_pass1_yihan.jsonl`, because `prep/audit.py` reads it under that name. `prep/` is unchanged.
    - The report describes the audit as one human rater and one AI rater whose verdicts a human reviewed.

**A second reading of the course feedback (2026-11-18)**

25. **H1k: a control run on the problems the base model fails.** The feedback can also be read as "train on the problems the small model does badly on". Emily proposed this run.
    - **Precedent.** [s1](https://arxiv.org/html/2501.19393v3) (Section 2) removes questions that Qwen2.5-7B-Instruct or Qwen2.5-32B-Instruct can solve. [LIMO](https://arxiv.org/html/2502.03387v3) filters first with Qwen2.5-Math-7B-Instruct and then with DeepSeek-R1-Distill-Qwen-32B (both read on 2026-11-18). Both fine-tune a 32B instruct model [M], so their result does not carry over to a 4B base student by itself. s1 also reports that selecting by difficulty alone gives a worse set than difficulty, diversity and quality together.
    - **The main experiment stays random.** N100, N300, N1k, N3k and P1–P5 are unchanged.
    - **Selection pass (B0-sel).** The base model answers each of the 3,000 N3k problems twice with the B0 prompt, and is scored as on DEV. A problem counts as failed if both answers are wrong. The exact rule is §3.2 step 15.
    - **H1k-s0** trains on the first 1,000 failed problems in rank order, for 3 epochs with seed 0 and the §4.3 settings. It is compared with N1k-s0: the same size and settings, and only the choice of problems differs.
    - **Fallback.** If fewer than 1,000 problems fail but at least 300 do, the run is H300-s0 on the first 300, compared with N300-s0. If fewer than 300 fail, there is no run and the count is reported.
    - **The rule is fixed here, before the selection pass runs.** The list it gives is a rule output (§8), not a choice.
    - **No MATH-500.** The selection pass uses training-pool problems only, so blind scoring (§8) is untouched. H1k is a subset of N3k, so decontamination and the paraphrase audit already cover it (§3.2 step 12).
    - **Descriptive only**, like N3k. H1k-s0 is generated with the same k and graded in the single scoring pass. It is in no Holm family and not on the P3 grid, and no prediction is made for it, so P1–P5 are unchanged (§7.9).
    - **What it cannot show.** H1k differs from N1k in more than difficulty: the failed problems probably have longer solutions and a different mix of sources. The report gives the length and source mix of both sets next to the comparison, and words the result as "problems the base model failed vs random problems" (§7.9, §10).
    - It is cut after N3k and before E1 (§9.4), and trained after E1-s0 and before N3k-s0 (§9.5).
    - Cost: 6,000 base-model outputs for the selection pass, about 2.5 h of training on the 3060, and one more student checkpoint to evaluate (§9.1).
    - A second point at 100 failed problems (H100) is not added. It would cost another checkpoint of evaluation for a second descriptive number.

The course framing is unchanged. The learnability-gap paper is a poster in the 2nd AI for Math Workshop at ICML 2025, which we confirmed on [its ICML page](https://icml.cc/virtual/2025/52467) [W]. [M] had marked this UNVERIFIED because the arXiv record names no venue. Whether a workshop-paper replication counts for the course is still an open question [P].

---

## 1. Objectives, hypotheses and outcomes

### 1.1 Questions [P]

1. **Amount:** how does MATH-500 accuracy change with the number of distilled problems N ∈ {0, 100, 300, 1,000}? N = 3,000 extends the curve descriptively (change 23). At N = 1,000, a set of problems that the base model fails (H1k) is compared with the random set, also descriptively (change 25).
2. **Repetition:** at N = 1,000, do 3 epochs beat 1 epoch?
3. **Ability vs style:**
   - Do style markers reach the teacher's level at a smaller N than accuracy does?
   - How much of the gain survives when the numbers in the solutions are corrupted but the structure is kept?

### 1.2 Primary outcome

- **MATH-500 pass@1**: per-problem accuracy averaged over k samples, then averaged over all 500 problems (§6.1).
- **Primary contrast:** the paired difference N1k − B0 (P2) on the same 500 problems, tested inside the Holm family of §7.4.

### 1.3 Secondary outcomes

- The paired differences for P1, P4 and P5.
- The style markers (§6.2).
- The rescaled crossing points for P3 (§6.4).
- Per-level and per-subject accuracy. These are exploratory.

### 1.4 Predictions as testable contrasts

D(A, B) is the paired accuracy difference A − B (§7.1). The full decision rules are in §7.8. The "Test" column names the statistic that decides.

| ID | Prediction [P] | Contrast | Expected sign | Test (deciding statistic) | Read only if |
|---|---|---|---|---|---|
| P2 | Recovery | D(N1k, B0) | > 0 | Sign-flip p, Holm (m = 4) | always |
| P1 | Early dip | D(N100-s0, B0) | < 0 | Sign-flip p, Holm (m = 4), plus the replicate-sign rule (§7.6) | always |
| P4 | Repetition | D(N1k, E1) | > 0 | Sign-flip p, Holm (m = 4) | always |
| P5 | Structure over content | D(N1k, C1k) within ±G/3, where G = D(N1k, B0) | ≈ 0 | TOST on ū and l̄ (bootstrap tails), Holm (m = 4); refuted by the 95% bootstrap interval of ū (§7.3) | P2 supported |
| P3 | Style first | Smallest N at which each rescaled score crosses (§6.4) | markers before accuracy | Crossing-order rule with bootstrap, seed and anchor stability (§7.8) | P2 supported |

The proposal makes P3 and P5 conditional on P2 [P]. That is a logical precondition: P5's margin is G/3, so it needs a gain to split. P1 and P4 do not depend on P2 and are always read (§7.4).

---

## 2. Design overview: run registry

- **Steps** = ⌈N / 8⌉ × epochs, for an effective batch of 8 sequences (§4.3).
- **k** = samples per MATH-500 problem, set by the rule in §5.7.
- All runs share one fixed problem ranking (§3.2), which decides which problems and solutions are used. The per-epoch shuffle comes from the training seed (§4.7). Seed 0 is the confirmatory seed.

| Run ID | Model / training data | N (problems) | Epochs | Train seed | Steps | Eval k | Purpose | Priority |
|---|---|---|---|---|---|---|---|---|
| B0 | Qwen3-4B-Base, 4-shot; sample j uses exemplar set E(j mod 4) (§3.2.1) | 0 | – | – | – | k | Floor for P1, P2, P3, P5 | core |
| B0z | Qwen3-4B-Base, zero-shot, training template | 0 | – | – | – | k | Template-matched floor; second anchor (§7.10) | control |
| B0m | Qwen3-4B-Base, Minerva 4-shot (lm-eval prompt) | 0 | – | – | – | 1 | The only run scored at gate 1: a sanity note against Qwen's 54.10, not a gate or trigger. In no contrast (§9.3). | control |
| N100-s0 | clean, ranks 1–100 | 100 | 3 | 0 | 39 | k | P1, P3 | core |
| N100-s1 | clean, same 100 problems | 100 | 3 | 1 | 39 | k | Training-seed noise at the P1 point; P1 replicate rule | control, never cut |
| N100-d1 | clean, ranks 3,001–3,100 | 100 | 3 | 0 | 39 | k | Data-draw noise at the P1 point (optional) | control |
| N300-s0 | clean, ranks 1–300 | 300 | 3 | 0 | 114 | k | P3 curve point | core |
| N300-s1 | clean, same 300 problems | 300 | 3 | 1 | 114 | k | Training-seed noise [P] | control |
| N1k-s0 | clean, ranks 1–1,000 | 1,000 | 3 | 0 | 375 | k | P2, P4, P5; 1.0 point of the P3 scale | core |
| E1-s0 | clean, same 1,000 problems | 1,000 | 1 | 0 | 125 | k | P4 | control |
| C1k-s0 | content-corrupted copy of N1k | 1,000 | 3 | 0 | 375 | k | P5 | core |
| Ref | Qwen3-4B (official post-trained), thinking mode | – | – | – | – | 1 | What a full post-training pipeline reaches | reference |
| S1k-s0 | step-shuffled copy of N1k | 1,000 | 3 | 0 | 375 | 1 | Structure control (optional) [P] | bonus |
| N3k-s0 | clean, ranks 1–3,000 | 3,000 | 3 | 0 | 1,125 | k | Extends the amount curve past about 1,000 examples (course feedback, change 23); descriptive, in no Holm family | control |
| B0-sel | Qwen3-4B-Base with the B0 prompt on the 3,000 N3k problems, never on MATH-500; samples 0 and 1 (exemplar sets E0 and E1) | 0 | – | – | – | 2 (fixed) | Selection pass for H1k (§3.2 step 15, change 25). It decides a training set and enters no accuracy contrast. | selection |
| H1k-s0 | clean, the first 1,000 N3k problems that the base model failed in the selection pass. If fewer than 1,000 failed: H300-s0, the first 300. | 1,000 (300) | 3 | 0 | 375 (114) | k | Problems chosen by base-model failure against random problems of the same size: N1k-s0 (N300-s0 for H300). Course feedback, change 25; descriptive, in no Holm family | control |
| N1k-ep1, N1k-ep2 | N1k-s0 checkpoints at the end of epochs 1 and 2 | 1,000 | (1), (2) | 0 | 125, 250 | 1 | Training dynamics only, not P4 (§4.8) | bonus |
| Q17-N300, Q17-N1k | Qwen3-1.7B-Base, clean | 300, 1,000 | 3 | 0 | 114, 375 | 1 | Size axis across the 3B line [P] | bonus |
| GSM8K-* | B0, N1k-s0 and Ref on GSM8K test | – | – | – | – | 1 | Secondary benchmark [P] | bonus |

Notes:
- **Nesting.** N100 ⊂ N300 ⊂ N1k ⊂ N3k. E1, C1k and S1k use exactly the N1k problems and solutions. N100-d1 uses ranks 3,001–3,100, outside N3k. H1k is a subset of N3k with the same solutions. It shares with N1k every failed problem of rank ≤ 1,000, and this overlap is reported.
- **Replicate seeds.** The s1 runs change only the training seed, which sets the LoRA initialisation and the per-epoch shuffle. The problems and solutions stay the same.
- **Data-draw replicate.** N100-d1 changes only which 100 problems (and therefore which solutions) are used. It has seed 0 and the same hyperparameters.
- **Free step-matched contrast (exploratory).** E1 makes 1,000 example passes in 125 steps. N300 makes 900 passes in 114 steps. So E1 − N300 roughly compares coverage with repetition at a matched budget.
- **Bonus k.** Bonus runs use k = 1 unless the budget leaves room.

---

## 3. Data pipeline

### 3.1 Pinned inputs

| Artifact | Pin | Source |
|---|---|---|
| nvidia/Nemotron-SFT-Math-v4 | revision `84d42ad0cb960f07f951b9baa9ed2b46a5a18c66`. 12 parquet shards, 5,537,896,707 bytes | [D], HF API |
| Qwen/Qwen3-4B-Base (tokenizer and weights) | `906bfd4b4dc7f14ee4320094d8b41684abff8539` | [T] |
| HuggingFaceH4/MATH-500 | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`. `test.jsonl` sha256 `35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132` | [T] |
| openai/gsm8k (bonus) | `740312add88f781978c0658806c59bc2815b9866`, config `main`, test split, 1,319 rows | [D] |
| Qwen/Qwen3-4B (Ref) | `1cfa9a7208912126459214e8b04321603b3df60c` | [T] |
| Qwen/Qwen3-1.7B-Base (bonus) | pin in week 1 (both of us, §12) | not researched |

### 3.2 Build steps

Each step logs its input and output counts to `manifests/pool_counts.json`.

1. **Download** shards 0–7 at the pinned revision. COT rows live only in shards 0–7; shards 8–11 are TIR only [D]. Check each file's sha256 against the LFS oid from the HF tree API [D].
2. **Keep COT only.** `subset == "cot"`, in lower case [D]. Expect 285,516 rows: 51,961 AoPS and 233,555 Math StackExchange (MSE) [D]. Assert three things for every row:
   - `messages` is exactly [user, assistant];
   - there are no tool calls;
   - the user content equals `problem` + `"\nPlease reason step by step, and put your final answer within \boxed{}."` [D].
3. **Tokenizer check.** Load the tokenizer with `transformers.AutoTokenizer` from the pinned revision. Then assert, using `tok(s, add_special_tokens=False)["input_ids"]`:
   - `"<think>\n"` gives `[151667, 198]`;
   - `"\n</think>\n\n"` gives `[198, 151668, 271]`;
   - the EOS id is 151643 [R].

   Prompt and target are tokenized separately, as in `corrupt_ref.py`, and then concatenated.

   This guards a trap. At this revision, `tokenizer.json` lists only 22 added tokens (ids 151643–151664), so raw `tokenizers.Tokenizer.from_file("tokenizer.json")` encodes `"<think>\n"` as `<th`, `ink`, `>\n` (ids 13708, 766, 397). `AutoTokenizer` also reads the 26 added tokens in `tokenizer_config.json` and gives [151667, 198] [R: `docs/research/tokcheck.py`].

   Training and eval both run these assertions at startup. In eval, run the same assertions on `llm.get_tokenizer()`, and on the tokenized A.1 prompt of one DEV problem.
4. **Build the training string** with the template in Appendix A.1. The prompt is the problem plus the instruction line and `Solution:\n<think>\n`. The target is the reasoning, `</think>`, the write-up and EOS. The data has no literal `<think>` tags anywhere, so the template inserts them [D].
5. **Length filter.** Keep a row if prompt + target + EOS ≤ 4,096 tokens.
   - **Memory.** Stream shards by parquet row group. Keep only `uuid`, `problem_id`, `n_tokens`, `n_boxed` and `verify_ok` in memory. Tokenize in batches with `add_special_tokens=False`. The COT reasoning text alone is about 11.3 GB (INFERRED: 39,572 mean chars × 285,516 rows [D]).
   - **Expected share:** 42.16% of rows (2,108 of 5,000 sampled) [W]. [D] measured 42.36% [41.00, 43.73] without the instruction line and EOS.
   - **Expected pool:** at 42.16%, about 120,374 rows (INFERRED: 0.4216 × 285,516). [D]'s estimates at 42.36% are 120,945 rows [117,052, 124,870] and about 41,833 unique problems. The problem count is char-calibrated on the template without the instruction line, so it slightly overstates the pool.
   - These counts are before the answer filter and decontamination. Step 6 keeps about 30% of rows.
   - The exact counts are recorded in week 1.
6. **Answer filter.** Keep a row only if both hold:
   - `content` has exactly one brace-balanced `\boxed{}`. This holds for 99.33% of all COT rows [D].
   - Math-Verify confirms the boxed answer equals `expected_answer`: `verify(parse(g), parse("\boxed{X}"))`, called as in §5.6 step 3. Here `g = expected_answer` if it starts with `\(`, `\[` or `$`, else `"$" + expected_answer + "$"`. A Math-Verify timeout counts as a fail.

   Measured on the 2,108 length-eligible sample rows [R: `docs/research/mvfilter2.py`]:
   - with wrapping this keeps 643 rows (30.5%, Wilson 95% [28.6, 32.5]); without wrapping it keeps 542 (25.7%);
   - by source, with wrapping: AoPS 37.1%, MSE 29.8%;
   - most failures are equivalent answers that Math-Verify cannot match: multi-part answers, equations and set expressions. A few are true mismatches.

   The filter keeps only answers our grader can check, which DEV scoring needs (§5.10). It is a selection step, reported in §10. Exact row and problem counts, by source, are recorded in week 1. The number of problems that survive is UNVERIFIED; INFERRED rows: about 0.305 × 120.4k ≈ 36.7k.
7. **Problem identity.** `problem_id` = sha256 of the exact `problem` string. A problem is eligible if at least one of its rows survives steps 5 and 6.
8. **Decontamination** at problem level, before any sampling. See §3.3. Blocked problems leave the pool entirely.
9. **Fixed order.**
   - Sort the eligible problems by `sha256("3705:" + problem_id)`, ascending. This is the order for every later step. It needs no RNG library, so it is reproducible anywhere.
   - For each problem, the chosen solution is its eligible row with the smallest `sha256("3705:" + uuid)`. This is a seeded uniform choice among eligible rows.
   - Never choose the shortest solution. That would add a second verbosity filter. The length cap is already partly one: in 35.6% of length-eligible problems only some solutions pass ([D]: 64.4% have all solutions eligible; before the answer filter).
10. **Reserve the tail of the order.**
    - **DEV** = the last 200 problems. The size is a protocol choice.
    - **B0 exemplars** = scanning backwards from just before DEV, the first 16 problems that meet the exemplar rules (§3.2.1), split in order into exemplar sets E0–E3 of four each.
    - **Reserve pool** = eligible problems not in ranks 1–3,100 (N3k and N100-d1), DEV or the exemplars. It is used for smoke tests and the memory test, never for a reported run.
11. **Training subsets** are prefixes of the order: N100 = ranks 1–100, N300 = 1–300, N1k = 1–1,000, N3k = 1–3,000. N100-d1 = ranks 3,001–3,100.
12. **Paraphrase audit** of the problems actually used (N3k ∪ N100-d1 ∪ DEV ∪ exemplars). See §3.3, step 5.
13. **Derived copies.** C1k (§3.4) and S1k (§3.5) are made from N1k.
14. **Manifests and hashes** are written (§3.6). After the pre-registration commit (§8) they are frozen, except for the rule outputs of step 15.
15. **H1k (change 25).** This step follows a fixed rule. It may run as soon as change 25 is agreed and committed, before or after the pre-registration commit, because it uses no MATH-500 problem. H1k-s0 itself trains only after that commit, like every N-sweep run (§8).
    - **Selection pass (B0-sel).** The base model answers each of the 3,000 N3k problems twice with the B0 prompt of §5.2: sample 0 with exemplar set E0 and seed 0, and sample 1 with set E1 and seed 1. The engine, sampling, token cap and stop rules are those of §5.3–5.5, on vLLM only. The §5.12 checklist runs at the start of the session.
    - **Machine.** The whole pass runs on one kind of machine: Kaggle T4 ×2, or the lab 3060 with the same vLLM pin. Every row then has the same engine version, dtype, GPU model and code commit, and the rule refuses a pass where they differ. That commit must already hold the rule's script (`eval/select_hard.py`), which shows that the rule was written before the pass ran.
    - **Scoring.** As for B0 on DEV (§5.6, §5.10): the whole output, the last `\boxed{}`, and the gold answer built from `expected_answer` as in step 6. A sample with no parsable answer scores 0 like any other wrong answer. A sample cut at the token cap is scored like any other sample, on its last `\boxed{}` if it has one (§5.6).
    - **Failed.** A problem is failed if both samples score 0. W is the number of failed problems among the 3,000.
    - **Size.** If W ≥ 1,000, H1k is the first 1,000 failed problems in the order of step 9. If 300 ≤ W < 1,000, H300 is the first 300. If W < 300, there is no run.
    - **Solutions.** Each problem keeps the solution it has in N3k. The training file is those lines of `N3k.jsonl`, unchanged and in rank order.
    - **Once.** The list is made once and committed (§3.6) before the run trains. W, the size, the run id and the machine go into `docs/decisions.md` in the same commit (§8). If the eval harness changes later (§5.12), the list is kept, and the report names the commit that made it.
    - **One name.** The single scoring pass and the statistics read `manifests/hard_stats.json`. They accept only the H run that the rule gave. If the rule gave no run (W < 300), or was never applied because the selection pass did not finish, there is no H run and they expect none. Neither case is a cut under §9.4, and neither affects any other run. The report says which case applied.
    - **Not a test of the harness.** The pass is not used to debug or tune anything. A defect is fixed only through the §5.12 checklist or a failing DEV test, as for every other run.

#### 3.2.1 B0 exemplar rules (protocol choice)

- The problem is ≤ 150 tokens, and `content` is ≤ 400 tokens with exactly one `\boxed{}`.
- The exemplar shows the problem and the short write-up (`content`) only, never the reasoning trace. Full traces would turn B0 into in-context distillation. The write-up has a median of 557 tokens on [D]'s 5,000-row sample, so the length cap keeps the 4-shot prompt short.
- Exemplars are never in any training subset or in DEV.
- They are chosen by the fixed order alone, never by trying them on MATH-500.
- **Four sets.** The 16 exemplars form sets E0–E3 in the order found. B0 sample j uses exemplar set E(j mod 4) and sampling seed j, so with k ≥ 4 the choice of exemplars is averaged out at no extra compute. Per-set B0 accuracies are reported descriptively. With k = 1, only E0 is used and B0 is labelled "single exemplar set".

### 3.3 Decontamination

**Normalisation** (as in [D]'s "space" variant):
- lower-case the text;
- replace every ASCII punctuation character (Python `string.punctuation`) with a space;
- split on whitespace into word tokens.

Steps:

1. **13-gram check.** Flag a training problem if it shares any word 13-gram with any MATH-500 problem.
   - Measured on all 89,406 COT problems: 10 MATH-500 items hit, involving 30 COT problems (AoPS 22, MSE 8) and 98 rows [D], reproduced by [W].
   - 51 MATH-500 items are too short to ever match [D].
2. **8-gram check**, following the convention used by s1 and open-r1 [M].
   - Measured [W]: 102 MATH-500 items hit, involving **654 COT problems** (AoPS 330, MSE 324) and 2,110 rows.
   - About 204 of those problems have a solution under the estimated 4,096-token cutoff, so about 0.5% of the length-eligible pool is dropped (INFERRED: 204 / ~41.8k; before the answer filter).
   - 13 MATH-500 items are too short for 8-grams [W].
   - Every 13-gram hit is also an 8-gram hit, by construction.
3. **Fuzzy check.** Compute the normalised Indel similarity between each training problem and each MATH-500 problem with `rapidfuzz.process.cdist(train, math500, scorer=rapidfuzz.distance.Indel.normalized_similarity, workers=-1)` on the normalised text. Flag pairs with a ratio ≥ 0.75, the OpenThoughts threshold [M]. At about 41.8k × 500 pairs this is cheap. Hit counts are to be measured in week 1.
4. **Drop** every flagged problem, with all its rows, from the pool. The three hand-confirmed leaks [D] are covered by the 13-gram check:
   - `test/precalculus/1201` (4 COT rows, about 1.4k–2.4k tokens; they would pass the length cap);
   - `test/intermediate_algebra/362` (2 rows, about 3.2k–3.9k tokens);
   - `test/intermediate_algebra/1300` (3 rows, about 23k–30k tokens [D]; already removed by the cap).
5. **Paraphrase audit**, for problems that are actually used.
   - Fit scikit-learn `TfidfVectorizer(analyzer='char', ngram_range=(5,5))` once on the whole eligible pool plus MATH-500. For every problem in N3k ∪ N100-d1 ∪ DEV ∪ exemplars, find its nearest MATH-500 problem by cosine similarity.
   - Check the 50 highest-scoring pairs. Two raters check independently: Emily by hand, and Claude Mythos 5.2 (an AI model), whose verdicts Yihan reviews (change 24). The model's verdicts are recorded in Yihan's rater file. A pair is the same problem if solving one gives the other's answer, as in the three [D] leaks. A pair is blocked if either rater judges it the same problem.
   - Confirmed pairs go on the blocklist, and steps 9–11 of §3.2 are regenerated. After each regeneration, the same two raters check every newly entered problem whose score exceeds the 50th audited pair's score. Stop when a pass confirms no new leak.
   - The method, the 50 and the stopping rule are protocol choices.
   - This targets reworded leaks that n-grams miss, as Yang et al. 2023 warn [M]. All three known leaks were rewordings [D].
6. **GSM8K** (bonus only): run steps 1–4 against the GSM8K test set too. The 13-gram check finds 0 hits [D]. The 8-gram check finds 2 items and 2 problems (7 rows) [W].
7. **Report:**
   - hit counts for each check;
   - the number of benchmark items each method cannot see: 51 too short for 13-grams, 13 too short for 8-grams;
   - the final blocklist size, and the audit passes.

The dataset card claims decontamination only under its MSE subset, and names no method and no benchmark list [D][M]. All known leaks are AoPS [D].

### 3.4 C1k: the content-corruption algorithm

| Item | Rule |
|---|---|
| What counts as a number | A match of the regex `(?<![A-Za-z_\\\d])\d+(?:\.\d+)?`: a run of ASCII digits with an optional decimal part, not directly preceded by a letter, underscore, backslash or digit. This is [D]'s regex with `\d` added to the lookbehind, so the tail of `x12` is not matched. Counts below use this version [W]. |
| Spans touched | `reasoning_content` and `content`. This includes answer statements and any `\boxed{}` inside `reasoning_content`. |
| Never touched | the last brace-balanced `\boxed{…}` in `content` (the final answer); the problem statement and prompt; the `<think>`/`</think>` tags; all non-digit characters (words, reflection phrases, LaTeX commands, punctuation, whitespace, line breaks); the order of everything. |
| Rate | Let m be the number of matches across both spans. Exactly ⌈m/2⌉ of them are chosen uniformly without replacement. |
| Replacement | Every digit of a chosen number is redrawn uniformly from 0–9. The first digit of an integer part with two or more digits is drawn from 1–9, so there is no leading zero. The decimal point stays. Redraw until the new string differs from the old. The length in characters is unchanged. |
| Consistency | Each occurrence is corrupted on its own, so a repeated number may become different numbers. |
| Randomness | One generator per example: `numpy.random.default_rng(int(sha256("3705:c1k:" + uuid)[:16], 16))`. |
| Pairing with N1k | The same 1,000 problems, the same solutions, the same ranks and the same training seed. Only digits differ. |

Measured on the 2,108 sample rows that pass the length cap [W] (before the answer filter; recomputed on the actual C1k set in week 1):
- **Numbers per example** (both spans, excluding the final box): p10 / p50 / p90 = 31 / 138 / 379.
- **Few numbers:** 10 rows have no numbers, so their C1k copy is unchanged; 51 rows have fewer than 10. The protocol reports the same counts for the actual C1k set.
- **Share of digit characters changed:** p10 / p50 / p90 = 30.9% / 45.9% / 49.6%. Some redrawn digits match the original by chance.
- **Final answer:** the final `\boxed{}` is identical after corruption on 2,108 of 2,108 rows.
- **Token length:** the target length is unchanged on all 2,108 rows. Qwen3 tokenizes every digit as its own token [W], so C1k and N1k use the same compute.

**Why 50% and not 100%.**
- In Li et al. (arXiv 2502.07374, Table 2; Qwen2.5-32B-Instruct student), the untrained model scores 84.8 on MATH500 and correct traces 89.2, a gain of 4.4. Digit corruption at 20/50/70% gives 88.4/87.6/85.6, keeping about 82%/64%/18% of that gain (INFERRED). On the four-benchmark average the 50% condition keeps about 78% and the 70% condition about 55%.
- At 100% it collapses to 5.4, far below the untrained 84.8 [M].
- Note for P5: on MATH500 alone, their 50% condition loses about 36% of the gain, just outside our ±⅓ margin. So the precedent does not clearly predict "equivalent" under our rule.
- A 100% control would test a collapse, not structure without content.
- Our median of 45.9% of digits changed is close to their 50% condition. Their unit is the digit, ours the whole number [M].
- Whether Li et al. also corrupted the solution block is UNVERIFIED [M].

A worked toy example, produced by the reference script, is in Appendix B.

### 3.5 S1k: the step-shuffle algorithm (optional)

- **Split.** Split `reasoning_content` on blank lines (`"\n\n"`) into paragraphs.
- **Shuffle.** With four or more paragraphs:
  - keep the first and the last paragraph in place;
  - apply a uniform random permutation to the middle ones;
  - redraw if the permutation leaves them unchanged.
- **Randomness:** a per-example generator seeded with `sha256("3705:s1k:" + uuid)`.
- `content` and the problem are not touched. Li et al. likewise edited only the thoughts [M].
- Li et al. split steps with Llama-3.3-70B [M]. Paragraph splitting is our local substitute, because we use no model APIs.
- Measured on the 2,108 eligible sample rows [W] (before the answer filter): paragraphs per trace p10 / p50 / p90 = 7 / 17 / 35. 46 rows have fewer than four paragraphs and stay unchanged; the protocol reports this count for the actual S1k set.

### 3.6 Manifests and hashes (committed)

| File | Content |
|---|---|
| `manifests/pool_counts.json` | Row and problem counts after every step of §3.2, by source |
| `manifests/blocklist.jsonl` | One line per blocked problem: `problem_id`, check that flagged it (13g / 8g / fuzzy / audit), matched benchmark id |
| `manifests/train_order.jsonl` | Ranks 1–3,100: `rank`, `problem_id`, `uuid`, `source`, `n_tokens`. N100, N300, N1k and N3k are rank prefixes; N100-d1 is ranks 3,001–3,100 |
| `manifests/dev.jsonl`, `manifests/exemplars.jsonl` | Same fields, for DEV and the 16 exemplars (plus `exemplar_set` E0–E3) |
| `manifests/hashes.json` | sha256 of every built file (each training set, C1k, S1k, the 4 B0 prompt prefixes, the 500 rendered B0m prompts, MATH-500 `test.jsonl`), plus the git commit of `prep/`. For the selection pass it also holds the B0 prompt hashes on the N3k problems, and later the H1k (or H300) training file. |
| `manifests/c1k_stats.json`, `manifests/s1k_stats.json` | Per-example m, ⌈m/2⌉, digits changed, token-length change, paragraphs |
| `manifests/hard_select.jsonl` | Change 25, written after the selection pass (§3.2 step 15). One row per rank 1–3,000: the two B0-sel scores, their `parse_status` and `finish_reason`, `failed` and `selected`. No dataset text. |
| `manifests/hard_stats.json` | Change 25: W, the size and run id that the rule gives, the sha256 of the H1k (or H300) training file, and the training-sequence length (`n_tokens`) and source mix of the selected set and of the random set of the same size |

- Dataset text is never committed; it is rebuilt from the pinned shards and the manifests (§3.7, §11).
- **Prep environment.** `prep/requirements-prep.lock` pins numpy and tokenizers. Any machine that rebuilds the data uses this lock. NumPy guarantees `Generator` streams only on the same build of numpy on the same machine, and allows stream changes in X.Y releases (numpy `doc/source/reference/random/compatibility.rst`) [R]. C1k, S1k and the bootstrap matrix depend on it. A sha256 mismatch against `hashes.json` blocks training.

### 3.7 Licensing

- AoPS rows are CC BY 4.0. MSE rows are CC BY-SA 4.0, with per-row `url`, `user_url` and `username` for attribution [D].
- Any derived text we release, including C1k, keeps ShareAlike for MSE-derived rows [D].
- Dataset text is not committed. `data/` is gitignored, and the manifests hold ids only.

---

## 4. Training procedure

### 4.1 Software

We use separate frozen environments for data preparation, training and evaluation. Unsloth caps transformers, trl, datasets and torch below their latest releases, so `pip install -U` breaks it [T].

| Env | Packages | Status |
|---|---|---|
| prep (Mac) | numpy, tokenizers, transformers, pyarrow, rapidfuzz, scikit-learn; `lm-eval[math]==0.4.13` only to render the B0m prompts | Lock as `prep/requirements-prep.lock` (§3.6) |
| train (RTX 3060, WSL2 Ubuntu) | `unsloth==2026.11.2`, `unsloth_zoo==2026.11.2` (candidate pair), within Unsloth's caps (below) | Candidates [T]. Unsloth 2026.11.2 on WSL2 + RTX 3060 is UNVERIFIED [T]. |
| eval (Kaggle T4 ×2) | `vllm==0.33.0`, `math-verify[antlr4_11_0]==0.9.0` | [T]. Kaggle's default Python version is UNVERIFIED; vLLM 0.33.0 needs 3.11–3.14 [T]. Checked on day 1 (§12). |

- **Train env caps** [T]: torch < 2.15, transformers ≤ 5.17.0, trl ≤ 1.15.0, datasets < 5.0, peft ≥ 0.18.0, bitsandbytes. Pin the exact pair that passes the week-1 smoke test, and commit `pip freeze` as `training/requirements-train.lock`.
- **Eval env.** Commit `pip freeze` as `eval/requirements-eval.lock`. Kaggle updates its images about every two weeks [T], so log the freeze for every eval session.
- **vLLM fallback pin.** If `vllm==0.33.0` does not install and generate on Kaggle T4 on day 1, pin the newest vLLM release that does. It must be ≥ 0.8.5 for Qwen3 [T]. Record that pin here before the pre-registration commit.
- **lm-eval is not installed on Kaggle.** The 500 B0m prompts are rendered once on the Mac with `lm-eval[math]==0.4.13` (task `minerva_math500`, version 3.1), as [T] did for doc 0, stored in gitignored `data/`, and their sha256 goes into `hashes.json`. This keeps the vLLM env free of lm-eval's pins.

### 4.2 Base model

- **Loader call.** Load with
  ```python
  FastLanguageModel.from_pretrained(
      "Qwen/Qwen3-4B-Base",
      revision="906bfd4b4dc7f14ee4320094d8b41684abff8539",
      use_exact_model_name=True,
      fast_inference=False,
      max_seq_length=4096,
      load_in_4bit=<§4.5 choice>,
  )
  ```
- **Why this exact call.** In unsloth 2026.11.2, `from_pretrained` defaults to `use_exact_model_name=False` (`unsloth/models/loader.py` L1288) [R]. The name then goes through Unsloth's mapper:
  - a 4-bit load becomes `unsloth/Qwen3-4B-Base-unsloth-bnb-4bit`, Unsloth's dynamic quant, which leaves lm_head and several layers unquantized [T];
  - a 16-bit load becomes `unsloth/Qwen3-4B-Base`;
  - `revision=` is then dropped with only a warning ("Ignoring revision …", `loader.py` L265–283) [R].

  `fast_inference=True` also drops `revision=`, because vLLM loads the default branch (`loader.py` L1583–1589) [R].
- **Abort checks.** The training script aborts if the load log contains "Ignoring revision". It also aborts unless both `model.config._name_or_path` and the saved `adapter_config.json["base_model_name_or_path"]` equal `Qwen/Qwen3-4B-Base`.
- **If QLoRA is chosen**, the base is plain bitsandbytes NF4, quantised on the fly from the pinned official weights. Record `bnb_4bit_quant_type`, `bnb_4bit_use_double_quant` and the compute dtype (bf16). Never use Unsloth's dynamic `-unsloth-bnb-4bit` mirror.
- **The 16-bit mirror.** A review check found the same 398 tensor names, dtypes and shapes as the official repo, and byte-identical sampled slices of 9 tensors. But the sharding and `tokenizer.json` differ (7.0 MB vs 11.4 MB) [R: `docs/research/st_compare.py`], and the mirror uses a different pad token (151654) [T]. So it probably holds the same weights, but the pin and the identity would be lost.
- **Architecture** from the pinned `config.json` [T]: 36 layers, hidden size 2,560, 32 query heads and 8 KV heads of dimension 128, intermediate size 9,728, tied embeddings, and 4,022,468,096 parameters.

### 4.3 Hyperparameters (identical for every trained run)

| Setting | Value | Source |
|---|---|---|
| Method | LoRA on all linear layers (q, k, v, o, gate, up, down). Embeddings and lm_head are frozen. | [P]. LoRA on all matrices beats attention-only (Thinking Machines blog) [M]. |
| Rank r / alpha / dropout | 64 / 64 / 0 | r = 64 is from [P], and was within about 1 point of full SFT in Li et al. [M]. alpha = r and dropout 0 follow Unsloth's guide [T]. Protocol choice. |
| LoRA parameters | about 132.1M (3.3% of the base) | INFERRED from config: 36 × 64 × 57,344 |
| Peak learning rate | 1e-4 | [P]. This is the LoRA learning rate in both Li et al. papers [M]. |
| Schedule | linear warmup for max(1, round(0.03 × steps)) steps (integers in §4.4), then cosine decay to 0 | [P] (3% warmup). The rounding rule is a protocol choice. |
| Optimiser | AdamW, weight decay 0.01, gradient clipping 1.0. The 8-bit AdamW variant only if §4.5 requires it. | Weight decay from Unsloth's guide [T]. The rest is a protocol choice. |
| Effective batch | 8 sequences per optimiser step (per-device batch 1 × gradient accumulation 8) | Protocol choice. LoRA is less tolerant of large batches [M], and small N needs enough steps. |
| Loss normalisation | Mean cross-entropy over all target tokens in the effective batch, across accumulation steps | Protocol requirement. Verified with the installed versions in week 1 (Emily, §12). |
| Max length | 4,096 tokens. Set both Unsloth `max_seq_length=4096` and TRL `max_length=4096`. Assert that nothing is truncated. | [P]. TRL's default of 1,024 would silently cut examples (pitfall P5 [T]). |
| Packing | off | [P]. TRL's default is off [T]. |
| Gradient checkpointing | `use_gradient_checkpointing="unsloth"`, with `UNSLOTH_DISABLE_PINNED_MEMORY=1` (§12) | [T]; env var [R] |
| Compute dtype | bf16 (the RTX 3060 is CC 8.6) | [T] |
| Epochs | 3; 1 for E1 | [P] |

### 4.4 Steps per run (INFERRED from §4.3)

| Run | N | Epochs | Steps per epoch ⌈N/8⌉ | Total steps | Warmup steps | Example passes |
|---|---|---|---|---|---|---|
| N100, N100-d1 | 100 | 3 | 13 | 39 | 1 | 300 |
| N300 | 300 | 3 | 38 | 114 | 3 | 900 |
| N1k, C1k, S1k | 1,000 | 3 | 125 | 375 | 11 | 3,000 |
| E1 | 1,000 | 1 | 125 | 125 | 4 | 1,000 |
| N3k | 3,000 | 3 | 375 | 1,125 | 34 | 9,000 |
| H1k (change 25) | 1,000 | 3 | 125 | 375 | 11 | 3,000 |
| H300 (only if H1k's fallback applies) | 300 | 3 | 38 | 114 | 3 | 900 |

- The last batch of an epoch may be short (no drop_last). The trainer rounds steps per epoch up, which matches this table [R: transformers 5.17.0 `trainer.py` L2439–2442].
- **Set integers, not ratios.** Each run config sets `warmup_steps` to the integer in this table (1, 3, 11, 4, 34) and `max_steps` to the table's total, never a ratio. transformers 5.17.0 has no `warmup_ratio`, and a float `warmup_steps` below 1 becomes `ceil(total × value)`, which would give 2/4/12/4/34 instead (`training_args.py` L2122–2129) [R].
- At startup, assert `trainer.state.max_steps == <total>`. Log the learning rate at step 1, at the last warmup step and at the last step.
- N100 gets only 39 optimiser steps. A dip at N100 could therefore mean under-training rather than "format before skill". §7.8 makes that reading depend on the style markers.
- At N ≤ 1k the literature often trains for 5–15 epochs [M]. So E1 tests whether one pass is enough, not a tuned recipe.

### 4.5 Precision: bf16 LoRA or QLoRA (decided in week 1, then fixed)

**INFERRED memory arithmetic.**
- bf16 weights: 4.02B × 2 bytes ≈ 8.04 GB.
- LoRA weights, gradients and fp32 Adam moments: about 132.1M × 16 bytes ≈ 2.11 GB.
- Static total ≈ 10.1 GB = 9.45 GiB before activations and logits. With about 0.5–1 GiB of recompute activations, the peak is about 10.0–10.5 GiB (10.7–11.3 GB) on a 12 GB card [R]. So the units matter.
- The fp32 logits for 4,096 × 151,936 would be about 2.5 GB if materialised in full; chunked cross-entropy avoids that [T]. Its chunk size is chosen at runtime from the free VRAM [T], so reserved memory partly reflects what is free, not what is needed.

**Decision rule (protocol choice).** For each option in order 1–3, run 30 optimiser steps (240 sequences, batch 1 × GA 8) on the 240 longest reserve-pool examples (≤ 4,096 tokens), longest first, under the exact training config:
1. bf16 LoRA with AdamW;
2. bf16 LoRA with 8-bit AdamW;
3. QLoRA (plain bitsandbytes NF4 base, §4.2) with AdamW.

An option passes if no micro-step runs out of memory and the minimum of `torch.cuda.mem_get_info()[0]`, sampled after every micro-step, stays ≥ 0.75 GiB (1 GiB = 2^30 bytes). Choose the first passing option, and use it for every trained run, including the bonus runs. Record `max_memory_allocated`, `max_memory_reserved` and the free-memory minimum, all in GiB, in `docs/decisions.md`.

**If QLoRA is chosen:**
- Evaluate the adapter on the pinned 16-bit base (§5).
- On 20 DEV examples, report the mean target-token loss under the training stack (NF4 base) and under the eval stack (16-bit base).
- List the gap between the two as a limitation.

### 4.6 Labels and masking

- **Build labels yourself.** Use `input_ids = prompt_ids + target_ids + [151643]` and `labels = [-100] × len(prompt_ids) + target_ids + [151643]`.
- **Don't use `train_on_responses_only`.** Our plain template has no chat markers for it to detect [T].
- **Pad token.** The official tokenizer uses the EOS token as its pad token [T]. Set a distinct pad id (`<|vision_pad|>`, 151654), and give padding the label -100.
- **Unit test (must pass before any run).** Take `batch = next(iter(trainer.get_train_dataloader()))`, i.e. after Unsloth/TRL dataset preparation and the collator, not the dataset rows. Then assert:
  - `batch["labels"]` equals the hand-built labels of those examples;
  - the last non-masked label of each sequence is 151643;
  - the first non-masked label is the first reasoning token, immediately after `<think>\n`;
  - no sequence exceeds 4,096 tokens.

  TRL 1.15.0 leaves a supplied `labels` column as it is (`trl/trainer/sft_trainer.py` L1405–1431; collator L172) [R]. But Unsloth patches the trainer and its data preparation, so the test must run on the trainer's own batch.

### 4.7 Seeds and data order

- **The training seed** (0, or 1 for replicates) sets the LoRA initialisation and the per-epoch shuffle of the training set.
  - Pass it explicitly as `random_state` to `FastLanguageModel.get_peft_model`. Its default is 3407 (`unsloth/models/llama.py` L4699) [R], which would give s0 and s1 the same initialisation.
  - Pass it as `seed` to the trainer config.
  - Log a hash of the initial LoRA A matrices. Assert that it differs between s0 and s1, and is identical across N1k-s0, C1k-s0, E1-s0 and S1k-s0.
- **The data seed** (3705) is fixed for every run and only defines which problems and solutions are used (§3.2).
- **Paired orders.** C1k-s0 and S1k-s0 have the same ids at the same positions as N1k-s0, so with the same training seed they see examples in the same order. E1-s0 sees N1k-s0's epoch-1 order.
- **Check.** Every run logs the uuid of every example at every step. In week 2 we confirm the shared orders by comparing the logs.

### 4.8 Why E1 is a separate run

Under N1k's 3-epoch cosine schedule, the end of epoch 1 is step 125 of 375. The learning rate there is still about 78% of the peak (INFERRED: 0.5 · (1 + cos(π · 114/364))). That checkpoint is a model in mid-training, not a finished 1-epoch run.

So E1 gets its own full warmup-and-decay schedule over 125 steps. The epoch-1 and epoch-2 checkpoints of N1k are saved and evaluated only as exploratory training-dynamics points (N1k-ep1 and N1k-ep2).

### 4.9 Checkpointing and resume

- **Save** every 50 steps and at each epoch end.
  - Step checkpoints hold the full state: adapter, optimiser, scheduler, RNG states and step counter. Keep only the last two. A full resumable checkpoint is about 1.6 GB (INFERRED: fp32 adapter 0.53 GB + Adam moments 1.06 GB).
  - Epoch-end checkpoints hold the adapter only, since they are needed for evaluation, not for resuming.
  - Adapters are saved with `model.save_pretrained(dir)` in safetensors, never with `save_pretrained_merged` (§5.3).
- **Resume test (week 1).** For this test only, save at step 20. Stop the smoke run right after that checkpoint and resume it. Pass if the logged uuids for steps 21–30 match an uninterrupted run, and the per-step losses for steps 21–30 are within 1% (relative) of the uninterrupted run's.
- **Robustness.** Training runs inside tmux in WSL2. Automatic Windows restarts are paused for weeks 2–3 if the lab allows it; otherwise every interruption is resumed from the last checkpoint and logged in the run's config.

### 4.10 Logging (every run)

- **wandb:** loss per step, learning rate, gradient norm, tokens per second, peak memory.
- **`configs/runs/<run_id>.yaml`:** every value in §4.3, plus the training seed, the manifest hash, the base sha, the loader call and its log check (§4.2), the initial LoRA-A hash (§4.7), `UNSLOTH_DISABLE_PINNED_MEMORY`, the git commit, the GPU name, the driver/CUDA version and the `pip freeze` hash.

### 4.11 What is held identical across trained runs

The following are identical for every trained run:
- the base model and revision, and the exact loader call of §4.2;
- the precision option (§4.5);
- the template;
- the tokenizer;
- every hyperparameter in §4.3;
- the GPU type (RTX 3060), dtype and offload path.

Only three things change between runs:
- the training data (N, the draw for N100-d1, corruption or shuffling);
- the epochs (E1);
- the training seed (the s1 replicates).

Never mix devices within the core runs. Never mix in adapters trained on the Mac through MLX either, since that is a different numerical backend [T].

**If the 3060 is unusable** (logged as a deviation):
1. Rent one GPU with compute capability ≥ 8.0 and ≥ 24 GB, under a dollar cap both of us agree before the pre-registration commit (§8). Train all core runs there in bf16 with the same lock file and config, re-training any run already finished on the 3060.
2. Only if (1) is impossible, train on Kaggle T4 in fp16 autocast with the same hyperparameters. A T4 has no bf16, so the compute dtype changes ([T] pitfall P6). Log the dtype change, measure tokens/s in a 20-step T4 test, retrain all core runs together, and set k = 1 for every checkpoint (§9.4), because training then uses the evaluation quota and its 12 h sessions [T].

---

## 5. Evaluation procedure

### 5.1 Benchmark

MATH-500 at the pinned revision, all 500 problems [T].
- Fields: `problem`, `solution`, `answer`, `subject`, `level`, `unique_id`.
- Level counts: L1 43, L2 90, L3 105, L4 128, L5 134 [T][M].
- The gold answer is the `answer` field, wrapped as `"$" + answer + "$"` for Math-Verify [T].

### 5.2 Prompts per group (exact text in Appendix A)

| Group | Prompt | Shots |
|---|---|---|
| B0 | Plain `Problem:` / `Solution:` format with the instruction line. Exemplars show the problem and `content` only. The prompt ends in `Solution:\n`. | 4 per sample; sample j uses set E(j mod 4) (§3.2.1) |
| B0z, all trained runs | Training prompt (Appendix A.1), ending in `Solution:\n<think>\n` | 0 |
| B0m | lm-eval `minerva_math500` v3.1 4-shot prompt, rendered once on the Mac with lm-eval 0.4.13 (§4.1). For the first MATH-500 problem it is 690 tokens [T]. | 4 (Minerva's fixed examples) |
| Ref | Qwen3 chat template via `apply_chat_template(..., add_generation_prompt=True, enable_thinking=True)`. The user message is the problem plus the instruction line, as the Qwen3-4B card recommends for math [T]. | 0 |

Rules:
- The prompt for trained runs is byte-identical to the training prompt, including the trailing `<think>\n` (pitfall P3 [T]).
- **Token ids, not strings.** Prompts are passed to vLLM as `TokensPrompt(prompt_token_ids=ids)`. For B0, B0z, B0m and the students, the ids come from the pinned `AutoTokenizer` (revision `906bfd4b…`), using the same code that builds the training prompt ids; for Ref, from the pinned Qwen3-4B tokenizer. `prompt_sha256` hashes the id list. This matters because vLLM would otherwise tokenize with whatever tokenizer is in the served directory, and the Unsloth mirror's differs [R].
- B0's prompt is never revised after looking at MATH-500. Format problems are fixed on DEV only [P].

### 5.3 Generation settings (all groups, protocol choice)

| Setting | Value | Source |
|---|---|---|
| Engine | vLLM 0.33.0, offline `LLM.generate`, `generation_config="vllm"` | [T]. Output-cap assertion below. |
| Sampling | temperature 0.6, top_p 0.95, top_k 20, min_p 0, no presence penalty | Qwen3-4B card, thinking mode [T]. T = 0.6 and top_p = 0.95 are from [P]. |
| Same for every run | Yes. Nothing is tuned per model. | Miller's advice not to change temperature [M]. Sober Look recommends per-model tuning [M], but here it would create forking paths. |
| Seeds | One request per sample j, with `SamplingParams(n=1, seed=j, …)` | Per-request seeds exist in vLLM 0.33.0 (`vllm/sampling_params.py` L325) [R]. Protocol choice. |
| Determinism | `VLLM_ENABLE_V1_MULTIPROCESSING=0` | [T]. Batch invariance needs CC ≥ 8.0, so it is unavailable on T4. |
| Parallelism | Two independent processes, one per T4, each taking half the problems (by index parity) | [T] |
| Engine memory | See "Engine memory" below | Protocol choice |
| LoRA | See "LoRA saving, hand-off and serving" below | [T] |

**Output-cap assertion.** The base `generation_config.json` has `max_new_tokens: 2048` ([T] pitfall P1). After loading, assert the cap is gone: one request with `SamplingParams(max_tokens=4096, ignore_eos=True)` and no stop strings must return exactly 4,096 tokens. With `generation_config="vllm"`, the log line [T] quotes ("Default … sampling parameters have been overridden …") should **not** appear; if it does, stop and fix. Run this assertion at the start of every eval session.

**Seeds.** Never use one request with `n=k`: it would draw all k samples from one generator, and the first k′ samples of a k-sample run would no longer be exactly a k′-sample run.

**Engine memory.**
- `max_model_len=12288` for B0, B0z, B0m and every student. At startup, assert that the longest rendered prompt + 8,192 ≤ 12,288.
- Ref uses `max_model_len` = the longest rendered Ref prompt + 32,768, asserted ≤ 40,960 (Qwen3-4B's `max_position_embeddings` [T]), and `gpu_memory_utilization=0.95`.
- If Ref still fails vLLM's KV-capacity check at startup, retry with `enforce_eager=True`, then with `tensor_parallel_size=2` across both T4s (UNVERIFIED on Kaggle; tested in week 1).
- Every eval session logs vLLM's "KV cache size: N tokens" and "Maximum concurrency" lines.
- Why: by default `max_model_len` comes from `max_position_embeddings` (32,768 for the base, 40,960 for Qwen3-4B [T]), and the offline `LLM` default `gpu_memory_utilization` is 0.92 (`vllm/entrypoints/llm.py` L196) [R]. vLLM raises an error at engine start if the KV cache cannot hold one request at `max_model_len` (`vllm/v1/core/kv_cache_planning.py` L50–86) [R]. An r = 64 LoRA slot takes about 0.25 GiB more in fp16 (INFERRED: 132.1M params).

**LoRA saving, hand-off and serving.**
- **Saving.** Training saves the adapter only, with `model.save_pretrained(dir)` in safetensors; never `save_pretrained_merged`. Unsloth's merge re-downloads 16-bit weights through the same name mapper as §4.2, so the pinned official base is not guaranteed (INFERRED from `unsloth_zoo/saving_utils.py` L5011–5026 [R]).
- **Hand-off.** Each checkpoint's adapter directory is uploaded as one version of a private Kaggle Dataset (about 0.26 GB in bf16, 0.53 GB in fp32, INFERRED). Its sha256 goes into `configs/runs/<id>.yaml`, and `eval/generate.py` checks it before loading.
- **Serving.** `LLM(model="Qwen/Qwen3-4B-Base", revision="906bfd4b4dc7f14ee4320094d8b41684abff8539", dtype="half", enable_lora=True, max_lora_rank=64, max_loras=1)`, with a `LoRARequest`. The default `max_lora_rank` of 16 is too small (pitfall P7 [T]).
- **Merging (alternative).** If merging is chosen in week 1, merge on Kaggle with `PeftModel.from_pretrained(<pinned official base, fp32>, dir).merge_and_unload()`, and save in fp16. One path is chosen in week 1 and used for every checkpoint.
- **Parity test** (week 1, repeated with the N1k-s0 adapter, the first trained checkpoint, before any student is generated on MATH-500):
  - teacher-force 20 DEV targets through the chosen serving path with `prompt_logprobs=0`;
  - compute the same with transformers + PEFT in fp32 on the Mac;
  - pass if the mean |Δ log-prob| is ≤ 2× the base model's fp16-vs-fp32 value from §5.8, **and** the adapter moves the mean log-prob away from the bare base by more than that tolerance;
  - for the week-1 run, use a randomly initialised r = 64 PEFT adapter built on the Mac (B ~ N(0, 0.02)), so the eval line does not wait for a trained adapter. vLLM LoRA on SM75 is UNVERIFIED, which is why this test exists.

### 5.4 Maximum new tokens

- **Students, B0, B0z, B0m:** 8,192 [P] ([P] states the cap for students only; for B0, B0z and B0m it is a protocol choice, Changes item 10). lm-eval's default of 256 is never used (pitfall P4 [T]).
- **Ref:** 32,768 [P]. The Qwen3-4B card recommends 32,768 for most queries and 38,912 for math and programming competitions [T]. We keep [P]'s 32,768 and report Ref's hit-limit rate.
- **Ref@8k:** Ref is also scored with each output cut at 8,192 tokens, to match the students' cap. Generation is sequential, so the first 8,192 tokens of a 32,768-cap sample are a valid 8,192-cap sample with the same seed (INFERRED; exact only up to vLLM non-determinism).
- **Memory for long outputs (INFERRED from config).** The KV cache needs about 0.147 MB per token (2 × 36 layers × 8 heads × 128 dims × 2 bytes). A 32,768-token sequence needs about 4.8 GB (4.5 GiB). fp16 weights take 7.49 GiB, so after about 1 GiB of runtime overhead (a GUESS) roughly 5 GiB, about 36k tokens, is left for KV on a T4. So at most one full-length Ref sequence fits at a time, and Ref's wall-clock is set by its longest outputs. Measure it on 50 DEV problems first.

### 5.5 Stop rules

| Group | stop_token_ids | stop strings |
|---|---|---|
| B0, B0z, all trained runs | [151643] (`<\|endoftext\|>`, the training EOS) | `"\n\nProblem:"` |
| B0m | [151643] | `"Problem:"` (lm-eval's `until`) [T] |
| Ref | [151645, 151643] (ChatML turn end, then EOS) [T] | none |

### 5.6 Answer extraction and scoring

1. **Region.**
   - *Trained runs, B0z and Ref:* the text after the last `</think>`. If there is no `</think>`, the whole output (primary rule, following [D]'s recommendation).
   - *B0:* the whole output.
   - *Strict variant:* no `</think>` scores as wrong. Every decision is re-checked under it (§7.10).
2. **Answer.**
   - Take the last brace-balanced `\boxed{…}` in the region, using our own brace matcher.
   - Hand Math-Verify only the string `\boxed{X}`. This avoids its merging of nearby boxes into a set, which then scores False [T].
   - B0m is the exception: it uses Math-Verify's default extraction on the whole output, with `boxed_match_priority=0` [T].
3. **Scoring.**
   - `verify(parse(g), parse("\boxed{X}"))`, gold first; the argument order matters [T]. For MATH-500, `g = "$" + answer + "$"`. For DEV, `g` is built from `expected_answer` as in §3.2 step 6.
   - Run it in the main thread of a process-pool worker, with Math-Verify's 5-second timeouts [T].
4. **Status.** Every output gets a `parse_status`: `ok`, `no_box`, `unbalanced`, `parse_fail` or `timeout`. Anything other than `ok` with `verify == True` scores 0. Each status is counted separately in the report.
5. **Fallback count.** For every run, report the number of problem-samples scored correct only through the no-`</think>` fallback (`correct = 1`, `correct_strict = 0`). The fallback is more lenient for runs that hit the cap more often, and 81.1% of teacher traces contain `\boxed` inside the reasoning [D], so the students will imitate that.
6. **Grader audit (sizes are protocol choices).** Run after the single scoring pass (§8).
   - Hand-check 100 graded outputs: 50 scored correct and 50 scored wrong, stratified across runs.
   - The checkers see only the problem, the gold answer and the output text, with `run_id` and model hidden and the 100 outputs in random order. Both of us check all 100 independently and settle disagreements before unblinding. The unblinding key is opened only after all verdicts are recorded.
   - Report the grader's error rate. A grader bug found here is fixed for every run at once and logged as a deviation.

### 5.7 Samples per problem: the k rule

**Precision gain from k (ILLUSTRATIVE, from [M]).** Using Miller's toy variances at n = 500, the minimum detectable paired difference is:

| k | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Minimum detectable difference (points) | 8.4 | 6.6 | 5.5 | 4.9 |

Under these toy variances, going from 4 to 8 gains little. For similar arms (N1k vs C1k, N1k vs E1, i.e. P4 and P5, which need the most precision) the between-problem variance of the difference is probably much smaller, the σ²/k term dominates, and the gain from k is larger (INFERRED).

**Rule (protocol choice).** Applied once R is measured on DEV, before B0's first MATH-500 generation. The output goes into `docs/decisions.md` (§8).
- **Budget.** The eval quota hours available in weeks 2–3 are written as a number in `docs/decisions.md` before H(k) is computed: the weekly Kaggle quota of the accounts we use, named there (§9.2).
- **Projected cost.** H(k) = Σ over core and control checkpoints (B0 and B0z included) of 500 × k × L̄ / (3,600 × R), in Kaggle quota hours.
  - L̄ is the mean generated length. Before any student exists, it is the mean target length of the N1k manifest. For B0 and B0z it is their mean length measured on 50 DEV problems.
  - R is the aggregate tokens per second of one Kaggle T4 ×2 session, measured with the two-process layout of §5.3. The workload is the base model on 200 DEV prompts in the training template, k = 4, with `SamplingParams(min_tokens=L̄, max_tokens=L̄, ignore_eos=True)`. Wall-clock runs from process start, so model load and compile are included. R depends on output length through concurrency, so an R taken from short (B0) or long (Ref) outputs would not transfer to the students.
  - **Quota conversion.** Whether a T4 ×2 hour is charged as 1 or 2 quota hours is UNVERIFIED [T]. On day 1, read the quota meter before and after a 30-minute T4 ×2 session. Until then, count each session hour as 2 quota hours.
- **Choice.** Pick the largest k ∈ {8, 4, 2, 1} with H(k) ≤ 0.6 × the available hours. The other 40% is a reserve for Ref, reruns, session anchors (§5.9), DEV sensitivity runs (§6.3), bonus runs, and the selection pass (§3.2 step 15) if it runs on Kaggle.
- **Same k everywhere.** Every core and control checkpoint uses the same k.
- **Lowering k.** After N1k-s0, the first student in the §9.5 order, is generated, H is recomputed from N1k-s0's measured quota hours per sample and its `n_gen_tokens`, without scoring. k is lowered if and only if the rule then gives a smaller k, and never raised. Checkpoints already generated are analysed using their first k samples.
- **Ref** uses k = 1. It is a descriptive anchor, not part of any contrast.

### 5.8 Device and dtype for evaluation

- **Default:** every checkpoint, including B0, B0z, B0m and Ref, is evaluated on Kaggle T4 in fp16. A T4 cannot use bf16 in vLLM; it supports fp16 and fp32 [T].
- **Check (week 1, 50 DEV problems; [P] proposed about 50).** Compute per-token log-probs of the DEV targets two ways:
  - (a) vLLM 0.33.0 on a Kaggle T4 in fp16, with `SamplingParams(max_tokens=1, prompt_logprobs=0)` on prompt + target;
  - (b) transformers in fp32 on the Mac (MPS, or CPU if MPS fails) at the pinned revision.

  Report the non-finite count, and the max and mean |Δ log-prob| of (a) against (b). Repeat with the N1k-s0 adapter, the first trained checkpoint, before any student is generated on MATH-500, because LoRA deltas trained in bf16 are evaluated in fp16. A bf16-vs-fp16 comparison would have no reference: bf16 has fewer mantissa bits, so it would mostly measure bf16's own rounding.
- **Rule.** Keep T4 fp16 unless either holds:
  - (a) has any non-finite value;
  - any output of the first student generation contains a run of ≥ 50 consecutive token id 0 (`!`), a typical fp16-overflow symptom (INFERRED). This reads token ids only, not scores.
- **Fallback.** Evaluate in fp32 on Kaggle T4 ×2 with `dtype="float32"` and `pipeline_parallel_size=2` (or `tensor_parallel_size=2`). vLLM lists float32 as supported below CC 8.0 [T]; multi-GPU on Kaggle is UNVERIFIED. This roughly halves throughput (INFERRED), so lower k first (§9.4). If the fallback triggers after any MATH-500 generation, every already-generated group (B0, B0z, B0m, Ref, students) is re-generated on the fp32 stack, and the fp16 outputs are kept and reported (§8).
- **The other differences** are recorded and not checked further. A T4 also uses Triton attention and has no batch invariance [T]. Sober Look reports swings of up to 6–8 points across five clusters on AIME'24, a 30-problem benchmark [M].

### 5.9 Session drift and re-run noise

- **Session anchor.** In every Kaggle eval session, also generate B0 with sample seed 0 (exemplar set E0) on a fixed 100-problem anchor: the first 100 MATH-500 problems sorted by `sha256("3705:anchor:" + unique_id)`. Log the image tag, driver and CUDA version of each session.
- **At scoring time,** report D(B0-session_t, B0-original) on the anchor, with its interval, for every session. If any interval excludes 0, every contrast whose two arms were generated in different sessions is labelled "session-confounded" (§7.10).
- **Byte-identity re-run.** Re-run N1k-s0, sample seed 0, on 100 MATH-500 problems in a fresh session with identical settings. The size is a protocol choice. Report the share of byte-identical outputs and, at scoring time, the accuracy difference. This measures engine non-determinism. No decision depends on it.

### 5.10 What DEV is for

DEV (200 held-out problems from the training pool, §3.2) is used for:
- harness debugging and prompt-format fixes;
- the dtype check and the LoRA parity test;
- the R measurement and the Ref, B0 and B0z speed and length measurements;
- B0 on DEV (week 1), for the reported gate-2 comparison;
- the gate-2 mechanics check (§9.3);
- the DEV marker sensitivity runs (§6.3).

DEV is scored exactly like MATH-500 (§5.6), with the gold `g` built from `expected_answer` as in §3.2 step 6. DEV scores may be looked at any time.

**The selection pass (change 25)** runs on the 3,000 N3k problems, which come from the training pool like DEV. It is scored the same way, and its scores may be looked at any time. It involves no MATH-500 problem, so it is outside blind scoring (§8). It is not one of DEV's uses: nothing is debugged or tuned on it (§3.2 step 15).

MATH-500 is used only for the pre-registered runs, after the pre-registration commit, and is scored once (§8).

### 5.11 Evaluation runs and resume

- Evaluation runs as Kaggle "Save & Run All" (batch) versions, never in interactive sessions. Sessions are limited to 12 h, and interactive sessions idle out after 20 or 60 minutes; the two Kaggle pages conflict [T].
- `eval/generate.py` works in shards of 50 problems × k samples. It appends each finished shard to `results/raw/<run_id>.part-<gpu>.jsonl` and fsyncs it. On restart it skips every (unique_id, sample_idx) already present.
- Seeds are per request (§5.3), so a resumed shard uses the same seeds. Remaining differences come only from batch composition (no batch invariance on T4 [T]). The session of every row is logged in a `session_id` field.

### 5.12 Harness checklist (fixed)

Run at gate 1b and at the start of every eval session. Only a defect found by this checklist or by a failing DEV test may change the eval harness. A change applies to every group at once and is logged.
1. The tokenizer assertions of §3.2 step 3, on the eval tokenizer and one tokenized DEV prompt.
2. The output-cap assertion of §5.3.
3. The prompt id hashes equal the manifest values for every group (B0 per exemplar set, B0z, B0m, Ref).
4. The logged `SamplingParams`, stop rules, `max_tokens` and `max_model_len` equal §5.3–5.5.
5. The KV cache size and maximum concurrency lines are logged.
6. The extraction and parse-status unit tests pass (§5.6).
7. For students, the adapter sha256 matches the run config.

---

## 6. Metrics

### 6.1 Accuracy

- **Correctness:** c(r, i, j) ∈ {0, 1} is the correctness of sample j on problem i in run r.
- **Per-problem score:** s(r, i) = (1/k) Σ_j c(r, i, j).
- **Accuracy:** Acc(r) = (1/500) Σ_i s(r, i), reported in percentage points.
- **Primary scoring:** the primary extraction rule from §5.6. The strict variant re-checks every decision (§7.10).

### 6.2 Style markers (per output, then averaged per problem, then over problems)

| Marker | Exact definition | In P3? |
|---|---|---|
| Length | Number of generated token ids (`output_token_ids`), excluding a final stop token. Reasoning length (tokens before `</think>`) is also logged. | yes |
| Reflection rate | See regex R1 below the table: matches per 1,000 tokens of the decoded output | yes |
| Hit-limit rate | Share of outputs with vLLM `finish_reason == "length"` | no |
| Boxed-answer rate | Share of outputs where §5.6 step 2 finds a complete `\boxed{}` | no |
| Think-closure rate | Share of outputs whose `output_token_ids` contain 151668 (`</think>`), for template runs only | no |
| 4-gram repetition | Over the re-tokenized token ids t₁…t_L with L ≥ 4: 1 − (distinct 4-grams) / (L − 3). Outputs with L < 4 are excluded. | no |

**Reflection rate.** Lower-case the decoded output and collapse whitespace runs to one space. Count non-overlapping matches of R1, then divide by the token count of the decoded text re-tokenized with the pinned tokenizer, and multiply by 1,000:
```
R1 = r"\b(?:wait|hmm+|let me check|alternatively|verify)\b"
```
The list is the proposal's five terms [P]. Li et al.'s longer keyword bank [M] is reported as a secondary, descriptive variant.

**Token ids.** Re-tokenizing decoded text does not always give the generated ids back. So repetition and reflection rate are computed for both teacher and students on the decoded text re-tokenized with the pinned tokenizer. Generated length and think-closure use `output_token_ids`.

**P3 markers** are computed on outputs with `finish_reason == "stop"` only, and each run's hit-limit rate is reported next to them (§6.4).

### 6.3 Teacher reference values

These are computed on the 1,000 clean N1k targets, with the same tokenizer and the same code as §6.2:
- target length in tokens (reasoning + `\n</think>\n\n` + content, without EOS);
- reflection rate;
- 4-gram repetition;
- boxed rate (100% by the answer filter in §3.2);
- think closure (100% by construction).

As a preview, eligible sample rows average 2,166 tokens including the prompt (median 2,059, p90 3,564) [W], and the prompt alone has a median of 79 tokens [W]. These are before the answer filter and are recomputed on the actual N1k set in week 1. Rows that pass the answer filter average 2,068 tokens on the sample [R].

**Sensitivity (pre-registered).** The teacher levels come from training targets (mostly MSE, length-filtered), while the students' markers come from MATH-500, a different distribution. So a student that copies the teacher exactly can still land at m′ ≠ 1. Every core checkpoint is therefore also generated on DEV at k = 1 (200 problems, about 0.42M tokens per checkpoint, INFERRED from L̄ ≈ 2.1k). Its markers are rescaled against the teacher's own chosen DEV solutions, and the P3 crossing points on DEV are reported next to the MATH-500 ones. B0 on DEV comes from the week-1 run.

### 6.4 Rescaling for P3

- **Accuracy:** a′(N) = (Acc(N) − Acc(B0)) / (Acc(N1k) − Acc(B0)), so a′(N1k) = 1 by definition [P].
- **Markers:** m′(N) = (m(N) − m(B0)) / (m_teacher − m(B0)) [P].
- **Crossing point.**
  - *Accuracy:* the smallest N ∈ {100, 300, 1,000} with a′(N) ≥ 0.8. Accuracy therefore always crosses by N1k.
  - *Marker:* the smallest N with m′(N) in [0.8, 1.2]. m′ > 1.2 is reported as "overshoot" and does not count as crossed. A marker that never crosses gets "> 1,000".
  - *N3k* is not on this grid, so P3 is unchanged. Its a′ and m′ are reported descriptively (§7.9).
  - *H1k* (change 25) is not on this grid either. Its accuracy and markers appear in the per-run tables only.
  - Why the band: a student that rambles or loops to the 8,192 cap gets a length far above the teacher's, and degenerate "wait/hmm" loops inflate the reflection rate in the same way. Small-N SFT on long CoT inflating length is documented ([M]: Through the Valley; Sober Look Fig. 8). The band applies to markers only: accuracy above N1k's level is not degeneration.
- **Bootstrap replicates.** In a replicate where a denominator (Acc\*(N1k) − Acc\*(B0), or m_teacher − m\*(B0)) is 0 or has the opposite sign to its full-sample value, the ordering counts as not holding.
- **Dropping a marker.** If m_teacher lies inside the 95% bootstrap interval of m(B0), the marker cannot separate B0 from the teacher. It is dropped from P3, and the drop is reported. If one marker is dropped, P3 is judged on the other and labelled "one marker". If both are dropped, P3 is not tested.

---

## 7. Statistical analysis plan

### 7.1 Unit of analysis

- The unit is the MATH-500 problem. The k samples of a problem are averaged first, which handles clustering by problem.
- All k × 500 answers are never pooled into one standard error [M: Miller §3.1].
- For runs A and B, d(i) = s(A, i) − s(B, i), and D(A, B) = mean over i of d(i).

### 7.2 Paired bootstrap

- **Resamples.** Draw 10,000 vectors of 500 problem indices with replacement, using `numpy.random.default_rng(3705)`. This follows s1's 10,000 [M].
- **One matrix.** The same index matrix is used for every run, contrast and marker, so all estimates are jointly consistent.
- **Interval:** the 95% percentile interval of D\*.
- **Also reported, in Miller's Table 5 format [M]:**
  - the CLT paired standard error, sqrt(Var(d)/500);
  - the correlation of s(A, ·) and s(B, ·).

### 7.3 p-values

- **P1, P2, P4: paired sign-flip test** (a randomisation test).
  - Flip the sign of each d(i) independently with probability ½, 10,000 times (seed 3706).
  - p = (1 + #{|mean d\*| ≥ |D|}) / 10,001, two-sided.
  - The direction comes from the sign of D.
- **P5: TOST on two per-problem linear contrasts**, which carry Ĝ's uncertainty exactly.
  - u(i) = (2/3)·s(N1k, i) − s(C1k, i) + (1/3)·s(B0, i), so mean u = D(N1k, C1k) − G/3.
  - l(i) = (4/3)·s(N1k, i) − s(C1k, i) − (1/3)·s(B0, i), so mean l = D(N1k, C1k) + G/3.
  - Equivalence (−G/3 < D(N1k, C1k) < G/3) means ū < 0 and l̄ > 0. Equivalently, the retained share R = (Acc(C1k) − Acc(B0)) / G lies in (2/3, 4/3).
  - Using the §7.2 index matrix: p_u = (1 + #{ū\*_b ≥ 0}) / 10,001, p_l = (1 + #{l̄\*_b ≤ 0}) / 10,001, and p_TOST = max(p_u, p_l).
  - R is reported descriptively only, because it is unstable whenever bootstrap replicates of G come close to 0.
- **McNemar (descriptive).** An exact binomial test on the discordant pairs, using sample 0 only, because it needs one binary outcome per problem [M: Dror et al. 2018]. It is reported next to each sign-flip p and never changes a verdict.

### 7.4 Multiple comparisons

1. **One Holm family.** {P1, P2, P4, P5} are tested with Holm at a family-wise α of 0.05, with m = 4 fixed. A contrast that is not tested (P4 if E1 is cut) enters with p = 1. P5 enters with its p_TOST.
2. **Adjusted p-values.** Order the p-values: p₍₁₎ ≤ … ≤ p₍₄₎. Then p̃₍ⱼ₎ = max over i ≤ j of min(1, (4 − i + 1) · p₍ᵢ₎).
3. **P2 as a precondition.** P5 and P3 are read only if P2 is supported (Holm p̃ < 0.05 and D > 0). That is a logical precondition, because P5's margin is G/3 [P]. Dropping a rejection afterwards never raises the family-wise error. If P2 is not supported, we report "no gain to split" [P].
4. **P1 and P4 are always read**, whatever P2 shows.
5. **The cost.** If P2 has the smallest p, it is tested at α/4 = 0.0125 instead of 0.05. ILLUSTRATIVE: at k = 4 the significance threshold for P2 rises from about 3.9 to about 4.9 points.
6. **Always reported.** Unadjusted intervals and p-values appear in every table, next to the adjusted ones. They are descriptive (§7.8).

Holm (1979) is standard; we did not fetch a primary source for it [M].

### 7.5 P5 margin in plain words

C1k counts as "about as good as N1k" only if the data show that N1k − C1k is smaller than a third of the whole distillation gain, in both directions. Put differently, C1k must keep between two thirds and four thirds of the gain.

The proposal's wording, "the interval includes zero, or stays within a third of N1k − B0" [P], appears only in an appendix table, labelled "not a test of P5: an interval that includes zero is expected under low power". It is never quoted in the abstract, conclusions or figures.

**Feasibility (ILLUSTRATIVE).**
- The real standard errors are the bootstrap SEs of ū and l̄. As a rough guide, Miller's toy variances at k = 4 give a minimum detectable difference of about 5.5 points [M], i.e. a paired SE of about 5.5 / 2.80 ≈ 2.0 points for a single difference.
- If D̂ ≈ 0 and the SEs were that size, TOST at one-sided α = 0.05 would need Ĝ/3 > 1.645 × 2.0 ≈ 3.2 points, so Ĝ ≥ about 10 points. At Holm's stricter levels it needs about 13 points or more.
- l puts weight 4/3 on N1k, so its SE is usually larger than that of D(N1k, C1k) (INFERRED). Inconclusive is then even more likely than the 10–13-point estimate suggests.

So unless N1k − B0 is at least about 10–13 points, "inconclusive" is the expected outcome for P5. We keep the rule, because the ⅓ margin is the proposal's own [P]. The measured SEs replace these estimates in the report.

### 7.5b Feasibility for P1, P2 and P4 (ILLUSTRATIVE)

- Assumptions: Miller's toy variances, k = 4, paired SE ≈ 2.0 points.
- P2 at α = 0.05 needs |D| ≈ 3.9 points for significance and ≈ 5.5 for 80% power.
- At Holm's strictest level of the 4-member family (α/4), any member needs ≈ 4.9 points for significance and ≈ 6.6 for 80% power.
- [M]'s epoch effects are at most about 2 points (Small Models Struggle B.4: 0.270 → 0.276 for 2 → 3 epochs; Rethinking Generalization: 92.9 vs 94.9 at matched steps). So "inconclusive" is the expected P4 outcome.
- The proposal's "±4 points at 500 problems" is the Wilson half-width of a single accuracy (±4.4 at p = 0.5 [M]), not the detectable size of a paired difference.
- The measured SEs replace these numbers in the report.

### 7.6 Training-seed and data-draw noise

- **Seed differences.** Report D(N100-s1, N100-s0) and D(N300-s1, N300-s0), each with its interval. They show how much results move with the training seed alone. Our eval intervals do not include that source of noise [M: Dodge et al. 2020].
- **Confirmatory runs.** These are the seed-0 runs only, so no seed is picked after seeing the results.
- **P1 replicate rule (protocol choice).** If D(N100-s1, B0), or D(N100-d1, B0) if N100-d1 is run, has the opposite sign to D(N100-s0, B0), P1 is downgraded to inconclusive ("seed-sensitive" or "data-sensitive"). N100-s1 is never cut. If N100-d1 is cut (§9.4), P1 is labelled "single data draw".
- **Seed-inflated sensitivity (pre-registered).**
  - σ̂²_seed = max(0, ½ · mean over N ∈ {100, 300} of [D(N-s1, N-s0)² − SE²(N-s1, N-s0)]), with SE the paired CLT SE of §7.2.
  - It is a rough estimate: about 2 df; 1 df if N300-s1 is cut.
  - Each P2, P4 and P5 decision is recomputed with SE_infl = sqrt(SE² + c·σ̂²_seed) and normal tails. c = 1 for D(N1k, B0), c = 2 for D(N1k, E1), and c = 13/9 and 25/9 for the P5 contrasts ū and l̄ (sums of squared coefficients on trained runs, assuming independent seed effects). Holm is re-applied with m = 4, using P1's original p.
  - A verdict that changes is labelled "seed-sensitive" in every table and in the abstract.
- **Single seed elsewhere.** P2, P4 and P5 have one seed per arm. Their conclusions are stated as conditional on that seed, with the seed-inflated check next to them.

### 7.7 Stratification (exploratory)

- Accuracy and every primary contrast are broken down by MATH level (1–5) and by subject (7).
- These are labelled exploratory: at L1 (43 problems) a Wilson 95% half-width is about ±14 points [M].
- No per-level test counts as support for any prediction.

### 7.8 Decision rules

**Which statistic decides.** Only the rules in this table decide, using the statistic named in the Test column of §1.4:
- the Holm-adjusted sign-flip p (p̃) for P1, P2 and P4;
- for P5, the Holm-adjusted p_TOST for support, and the 95% bootstrap interval of ū for refutation (the same bootstrap tail count read the other way, §7.3);
- for P3, the crossing-order rule below.

The replicate rule (§7.6) and the pre-registered robustness checks (§7.10) can only downgrade a verdict, label it or change its wording; they never create support. Everything else is descriptive and never changes a verdict: bootstrap intervals of D, CLT SEs, McNemar and the unadjusted p-values. If an interval and its p-value disagree about zero, both are reported and the p-value verdict stands.

| Prediction | Supported | Refuted | Inconclusive |
|---|---|---|---|
| P2: N1k > B0 | Holm p̃ < 0.05 and D > 0 | Holm p̃ < 0.05 and D < 0 | otherwise |
| P1: N100 < B0 | Holm p̃ < 0.05, D < 0, and N100-s1 (and N100-d1, if run) also has D < 0 | Holm p̃ < 0.05, D > 0, and N100-s1 (and N100-d1, if run) also has D > 0 | otherwise, including any sign disagreement between s0 and a replicate ("seed-sensitive" or "data-sensitive") |
| P1 reading "format before skill" | P1 supported **and** both P3 markers have m′(N100) in [0.5, 1.2], computed as in §6.4 (the 0.5 is a protocol choice) | – | P1 supported but the markers did not move, or overshot. The dip is then reported without that reading; under-training is possible (39 steps). |
| P4: N1k > E1 | Holm p̃ < 0.05 and D > 0 | Holm p̃ < 0.05 and D < 0 | otherwise |
| P5: N1k ≈ C1k | Holm-adjusted p_TOST < 0.05 | the 95% bootstrap interval of ū lies entirely above 0 (C1k keeps less than 2/3 of the gain) | otherwise. If the 95% interval of l̄ lies entirely below 0, report "C1k better than N1k by more than G/3 (unexpected)". |
| P3: style first | Every P3 marker in use crosses at a strictly smaller N than accuracy, in ≥ 80% of bootstrap replicates; the point-estimate ordering also holds when N100-s1 and N300-s1 replace their s0 runs; and the verdict is the same with B0z as the anchor | Accuracy crosses at a strictly smaller N than every P3 marker in use (a marker that never crosses counts as "> 1,000"), under the same three stability conditions | otherwise: ties on the grid, mixed ordering, failed stability, or "anchor-dependent" |

Notes on the table:
- **P3 special cases.** If a′(N100) ≥ 0.8, report "accuracy saturates at the first grid point; P3 cannot be supported on this grid". If one marker is dropped (§6.4), P3 is judged on the other and labelled "one marker". If both are dropped, P3 is "not tested". If N300-s1 is cut, the seed condition uses N100-s1 alone and P3 is labelled "single seed at N300".
- **N300 is not a P1 point.** D(N300, B0) is exploratory. A dip at N300 without a supported dip at N100 does not support P1.
- **Wording of inconclusive results.** An inconclusive outcome is reported as "not detected; detectable difference ≈ X points at this n", with the measured minimum detectable difference. It is never written as "no difference", "no dip" or "epochs don't matter". Any such statement needs the 90% bootstrap interval of D inside ±3 points (protocol choice) and is labelled exploratory.
- **Sources of the thresholds.** The 0.8 crossing level is from [P]. The [0.8, 1.2] band, the [0.5, 1.2] reading band and the 80% bootstrap-stability level are protocol choices. A refuted prediction is reported as refuted [P].

### 7.9 Exploratory analyses (labelled as such)

- E1 − N300, a near step-matched comparison of coverage and repetition.
- D(N300, B0), and the per-set B0 accuracies (E0–E3).
- The N1k-ep1 and N1k-ep2 checkpoints.
- N3k: D(N3k, N1k) and D(N3k, B0), with their intervals and unadjusted p-values, and its a′ and m′ (§6.4). N3k is generated with the core k and graded in the single pass (§8), but it decides no prediction.
- H1k (change 25): D(H1k, N1k) and D(H1k, B0), with their intervals and unadjusted p-values. If the fallback applies, D(H300, N300) and D(H300, B0) instead.
  - Next to them, from `manifests/hard_stats.json`: W, the mean training-sequence length (`n_tokens`: prompt, target and EOS) and the source mix of H1k and of N1k, the number of problems in both sets, and how the failed samples failed (wrong answer, no parsable answer, cut at the cap).
  - H1k is generated with the core k and graded in the single pass (§8), but it decides no prediction.
  - Wording: "problems the base model failed vs random problems". A difference is not attributed to difficulty alone, and never worded as "hard problems teach more" (§10).
- The 1.7B runs, S1k and GSM8K.
- B0 and B0m next to the Qwen report's 54.10, after the single scoring pass (§8). The report labels it "MATH (4-shot, CoT)" with an unspecified prompt. [T] reads this as full MATH; [M] marks full MATH vs MATH-500 UNVERIFIED. Either way, it is not directly comparable to our MATH-500 number.
- Ref@32k and Ref@8k. For orientation, the Qwen3 report gives Qwen3-4B (thinking) 97.0 on MATH-500 (Table 17) [T], with its own prompt and 32,768-token setup.
- Accuracy against output length, hit-limit rate and repetition.
- The DEV marker crossing points (§6.3).
- Per-level and per-subject breakdowns.
- The proposal's P5 wording, in an appendix table only (§7.5).

### 7.10 Robustness checks and labels (pre-registered)

Each check below is computed for every decision it names. A verdict that changes gets the label in every table and in the abstract.

| Check | Rule | Label or effect | Applies to |
|---|---|---|---|
| Training-seed noise | Seed-inflated SEs (§7.6) | "seed-sensitive" | P2, P4, P5 |
| Replicates | Sign of N100-s1 and N100-d1 (§7.6) | P1 inconclusive, "seed-sensitive" or "data-sensitive" | P1 |
| Extraction | Every decision recomputed under the strict variant (§5.6) | "extraction-sensitive" | all |
| Anchor | B0z in place of B0 (below) | P3 "anchor-dependent" (inconclusive); prompt-relative wording for P1 and P2 | P1, P2, P3 |
| Session drift | Session anchor (§5.9) | "session-confounded" | contrasts whose arms come from different sessions |
| Exemplar sets | k = 1 | "single exemplar set" | B0 |

**Anchor robustness.** Every P1, P2 and P3 quantity is also computed with B0z in place of B0, with the same tests, unadjusted, and reported next to the primary. B0 is 4-shot, its exemplars show the short write-up only, and its prompt ends in `Solution:\n` rather than `<think>\n`, so B0's length and reflection rate are suppressed by the prompt itself. That is why B0z is the second anchor.
- P3 is supported or refuted only if the verdict is the same under both anchors; otherwise it is "anchor-dependent" (inconclusive).
- If D(N100, ·) or D(N1k, ·) differs in sign or significance between B0 and B0z, P1 and P2 are worded relative to the prompt ("N100 is below the 4-shot-prompted base"; "N1k beats the 4-shot-prompted base"). The mechanism wording ("format before skill", "distillation improves the model") is then not used.

---

## 8. Pre-registration, blind scoring and deviations

**What is committed, and when.** One commit, pushed **before the first MATH-500 generation of any model (B0 included)** and before any N-sweep training run. Target date: 11/13, together with gate 1a. It contains:
1. this protocol, agreed by both of us;
2. `predictions/2026-11-xx-distillation.md`: P1–P5, the decision rules of §7.8, and the date. The file follows the rules in `predictions/README.md`: a dated file name, never edited, committed before the runs. `predictions/README.md` is updated in the same commit, because it is worded for the KV-sharing plan: "what was measured on A0" becomes "what was measured before the runs (here: B0/DEV pilot numbers, if any)", and "before the conversions" becomes "before the runs or evaluations it covers";
3. all manifests and hashes from §3.6, except the two change-25 manifests and the entry of the H1k (or H300) training file in `hashes.json`, which are rule outputs and may be written later (§3.2 step 15). Gate 1a (pool, decontamination and frozen manifests) is therefore due 11/13;
4. the run-config template `configs/runs/*.yaml` with every §4.3 value, plus the eval and scoring code;
5. the dollar cap for the rented-GPU fallback (§4.11).

**Values fixed after the commit by pre-registered rules.** The precision option (§4.5), k (§5.7), the eval device and dtype (§5.8), the LoRA serving path (§5.3), the vLLM pin if the fallback is used (§4.1), and the H1k problem list with its size (§3.2 step 15). Run-time fields (git commit, GPU, driver, pip-freeze hash) are filled in at run time. Each rule output goes into `docs/decisions.md` with the measurement that triggered it, and is committed before the first run or generation that uses it. A rule output is not a deviation; a departure from a rule is.

**Smoke tests.** Week-1 smoke tests may run before the commit if they use only DEV, the reserve pool or toy data, and are never scored on MATH-500.

**Blind scoring.**
- MATH-500 outputs of every run are generated and stored as soon as the run exists. `eval/score.py` is run on MATH-500 **once**, after all core and control runs have been generated or cut.
- Only B0m and Ref, which are in no contrast, may be scored earlier.
- Before that pass, only score-free health numbers of MATH-500 outputs may be inspected: `parse_status` counts from extraction alone, hit-limit rate, `n_gen_tokens`, the token-id check of §5.8, and quota hours used. They can change the harness only through the fixed checklist (§5.12) or a failing DEV test.
- The grader audit (§5.6) runs after this pass, blind to run identity. Bonus runs are scored in a second pass afterwards.

**Deviations.** Every change after the commit gets a row in `docs/deviations.md`. A deviation never deletes a result: if the setup changes, the results of the earlier setup are still reported.

| # | Date | Section | What changed | Why | Decided on (DEV / bug / compute) | Runs affected | Re-run? | Who |
|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | |

---

## 9. Compute budget and schedule

### 9.1 Estimates (not measurements unless marked)

| Item | Basis | Estimate | Status |
|---|---|---|---|
| Training tokens, core + original controls (without N3k and H1k) | 9,400 example passes (N100 ×2 seeds, N300 ×2, N1k, E1, C1k) × 2,166 mean tokens [W] | ≈ 20.4M tokens | INFERRED; the mean is before the answer filter |
| N100-d1 (optional control) | 300 × 2,166 | ≈ 0.65M tokens | INFERRED |
| Training time on the 3060 | 20.4M ÷ 250–500 tokens/s [P] | ≈ 11–23 h | GUESS. Measured in week 1. |
| Training time, measured speed | 762 tokens/s over 49 steps (`results/week1/speed-qlora_adamw-2026-11-18.json`). Core + control with the actual subset means (`manifests/pool_counts.json`): ≈ 21.7M tokens | ≈ 7.9 h; ≈ 15.4 h with N3k; ≈ 17.9 h with N3k and H1k | INFERRED from a measurement |
| N3k (control since 2026-11-18) | 9,000 × 2,273 (the actual N3k mean, `manifests/pool_counts.json`) | ≈ 20.5M tokens, ≈ 7.5 h at 762 tokens/s | INFERRED from a measurement |
| Selection pass B0-sel (change 25) | 3,000 problems × 2 samples × B0's mean output length, which is measured on 50 DEV problems (§5.7) | 6,000 outputs. About 3.6M tokens if B0 writes about 600 tokens per answer; at most 49M at the cap | GUESS until B0's length is measured. On Kaggle it counts against the eval quota. |
| H1k (control since change 25) | 3,000 × 2,303 (the actual N1k mean, `manifests/pool_counts.json`; the failed problems may have longer solutions) | ≈ 6.9M tokens, ≈ 2.5 h at 762 tokens/s, plus one more student checkpoint to evaluate (≈ 1.0M × k tokens) | INFERRED from a measurement |
| S1k (bonus) | 3,000 × 2,166 | ≈ 6.5M tokens, ≈ 4–7 h | INFERRED / GUESS |
| Eval tokens per student checkpoint | 500 × k × L̄. If outputs resemble the training targets, L̄ ≈ 2.1k | ≈ 1.0M × k | INFERRED. L̄ measured on N1k-s0, the first student generated. |
| Eval, 9 student checkpoints at k = 4 (the original 7 plus N3k and H1k) | ≈ 37M tokens ÷ 500–1,500 tokens/s aggregate ([P]'s guess was for the whole eval) | ≈ 7–21 h; up to ≈ 82 h if outputs run to the 8,192 cap | GUESS (7-checkpoint values × 9/7) |
| B0 and B0z | Two more checkpoints at the same k (§5.7). A zero-shot base model after `<think>\n` may often run to the cap. | lengths measured on 50 DEV problems | to be measured in week 1 |
| DEV sensitivity runs (§6.3) | 200 × 2.1k per core checkpoint, k = 1 | ≈ 0.42M tokens each | INFERRED |
| Ref | at most 500 × 32,768 ≈ 16.4M tokens; at most one full-length sequence fits per T4 (§5.4) | unknown; measured on 50 DEV problems | to be measured in week 1 |
| Kaggle quota | "30 hours or sometimes higher" per week; 12 h sessions; T4 ×2 with 29 GB RAM [T] | – | Per-GPU charging UNVERIFIED [T]; until the day-1 reading, 2 quota hours per session hour |

Notes:
- **Ceiling from T4 bandwidth (INFERRED).** A T4 has 320+ GB/s of memory bandwidth [R: nvidia.com T4 page]. With 8.04 GB of fp16 weights, that is at most about 40 decode steps per second per GPU. With concurrency bounded by a ~36k-token KV cache (§5.4), that gives roughly 300–600 tokens/s per T4 at 2–3k-token outputs, and much less near 8k.
- **64 h (the original 7 checkpoints at the cap; about 82 h with N3k and H1k) is more than two weeks** of one account's 30 h/week quota [T]. That is why k follows a rule (§5.7), both of us evaluate on our own accounts (§9.2), and the cut order (§9.4) exists.

### 9.2 Machines

| Machine | Does | Does not |
|---|---|---|
| Emily's RTX 3060 12 GB (WSL2) | All core, control and bonus training | Evaluation |
| Kaggle T4 ×2 | All evaluation (vLLM, fp16, or fp32 under §5.8) | Training, except as the last fallback (§4.11) |
| Yihan's Mac Studio (M5 Max, 36 GB) | Data pipeline, decontamination, manifests, B0m prompt rendering, fp32 reference passes (§5.3, §5.8), scoring, style markers, statistics, figures | Training or generation for any reported run (no CUDA, no vLLM [P][T]) |
| Colab T4 | Spare. Runs must checkpoint and resume [P]. | – |

- **Kaggle accounts.** Each of us evaluates under our own Kaggle account; the quota hours used per account are logged.
- **Selection pass (change 25).** It is generation on training-pool problems, not evaluation of a reported run. It may run on Kaggle or on the lab 3060, with the same vLLM pin and the §5.12 checklist, and on one kind of machine for the whole pass (§3.2 step 15).

### 9.3 Gates

| Gate | Date | What it unlocks |
|---|---|---|
| Pre-registration + gate 1a | 11/13 | N1k-s0 training may start |
| Gate 1b | 11/17 | MATH-500 generation of B0, B0z, B0m and Ref; students once gate 2 has passed |
| Gate 2 | when N1k-s0's DEV check passes; target ≤ 11/22 [P] | MATH-500 generation of trained checkpoints |
| Gate 3 | 11/29 | The single scoring pass (§8) |
| First draft | 12/09 [P] | – |

**Pre-registration and gate 1a (11/13).**
- Pass criteria:
  - (a) the §8 commit is pushed;
  - (b) the pool is built and decontaminated, with frozen manifests and at least 3,316 eligible problems (INFERRED: 3,100 for N3k and N100-d1 + 200 DEV + 16 exemplars);
  - (c) the unit tests of §3.4 and §4.6, the §4.5 memory test and the §4.9 resume test pass.
- If it fails:
  - no MATH-500 generation and no N-sweep training;
  - if memory fails even with QLoRA, make Qwen3-1.7B-Base the main student, as a logged deviation [P];
  - if the 3060 is unusable, use the §4.11 fallback.

**Gate 1b (11/17).**
- Pass criteria:
  - (d) the §5.8 dtype check is done and the eval device is fixed; the LoRA serving path and the parity test with the random adapter (§5.3) are done;
  - (e) the day-1 checks (§12) and the §5.12 checklist pass on Kaggle;
  - (f) k has been chosen by §5.7;
  - (g) B0, B0z, B0m and Ref are generated on MATH-500.
- At gate 1b, B0m is scored. Within ±10 points of 54.10 is a sanity note, not a trigger.
- For B0 and B0z, only score-free health numbers are inspected: `parse_status` counts, hit-limit rate, and the share of outputs cut by the stop string before any `\boxed{}`. Whatever their values, the same fixed checklist (§5.12) is run. Only a defect found by it or by a DEV test may change the harness, for every group at once, logged.
- If it fails: no student is generated on MATH-500 before gate 1b passes.

**Gate 2 (passed when N1k-s0's DEV check passes; target ≤ 11/22).**
- Pass criteria (mechanics only, on DEV):
  - (a) the mean loss over the final epoch is below the mean over the first 50 steps;
  - (b) the §4.6 label/EOS unit test, the §3.2 step 3 tokenizer assertions and the no-truncation assertion pass on the actual N1k-s0 batches.
- Reported, never a trigger:
  - the share of DEV outputs with `</think>` and a parsable `\boxed{}`;
  - the DEV accuracy of N1k-s0 vs B0, as point estimates, with the same k and §5.3–5.6 settings and the gold of §3.2 step 6. B0 on DEV is run in week 1.
- If it fails:
  - only a defect shown by a failing test (labels, EOS, template bytes, truncation, loss normalisation) may be fixed;
  - learning rate, epochs, rank, batch size and the template are never changed at gate 2;
  - the first setup stays confirmatory unless such a defect is logged. If one is, the fixed setup becomes confirmatory, every core and control run is re-run, and the first-setup results go in an appendix.
- No trained checkpoint is generated on MATH-500 before gate 2 is passed.

**Gate 3 (11/29).**
- Pass criteria: N100 (s0 and s1), N300 (both seeds), N1k, E1 and C1k are trained and generated on MATH-500.
- If it fails: cut scope in the order of §9.4. Then the single scoring pass runs (§8).

### 9.4 Cut order

**Never cut:** B0, N100-s0, N100-s1, N300-s0, N1k-s0, C1k-s0, the style markers, the predictions [P]. N100-s1 is on this list because P1's replicate rule depends on it. It costs only 39 training steps (about 0.65M tokens, INFERRED: 300 passes × 2,166) and one checkpoint's share of evaluation.

**What may trigger a cut.** A cut is triggered only by the §9.1 compute numbers, logged in `docs/deviations.md` with those numbers and a timestamp before any trained checkpoint is scored.

Cut in this order:
1. The bonus runs: the 1.7B runs, S1k, N1k-ep1 and -ep2, GSM8K, and the DEV marker-sensitivity runs (§6.3).
2. N100-d1. P1 is then labelled "single data draw".
3. N300-s1.
4. The two controls added after the course feedback: N3k first, then H1k (or H300).
   - Without N3k, the amount curve ends at N1k, and the report says so (change 23).
   - Without H1k, there is no failed-problem comparison, and the report says so (change 25).
   - H1k is cut here only when its list exists (§3.2 step 15) and the run cannot be trained or generated in time.
   - If there is no list, there is no H run: either the rule gave none (W < 300), or the selection pass never finished. Neither is a cut, and neither requires N3k or any other run to be cut. The report says which case applied.
5. E1. P4 then enters Holm with p = 1 and is reported as not tested.
6. Lower k (8 → 4 → 2 → 1) for every checkpoint at once.
7. Evaluate on the pre-registered 250-problem half of MATH-500 (MATH-250).
   - Within each level, sort `unique_id` by `sha256("3705:" + unique_id)` and take the first L1 21, L2 45, L3 53, L4 64 and L5 67 problems. This is half of each level by largest remainder, with the one tie given to L3. [P]'s risk table proposes a stratified 250-problem subset; this fixes it in advance.
   - All contrasts, intervals, Holm tests and P3 values then use the same 250 problems for every arm, including arms already generated on all 500. Their 500-problem accuracies are reported descriptively only.

B0m is generated and scored at gate 1b, so it is not in the cut order. B0z and Ref are kept unless step 7 is reached.

### 9.5 Training order (fixed)

N1k-s0 → gate-2 DEV check → C1k-s0 → N300-s0 → N100-s0 → N100-s1 → E1-s0 → H1k-s0 → N3k-s0 → N300-s1 → N100-d1 → bonus runs.

- N3k-s0 (1,125 steps, about 7.5 h at 762 tokens/s, §9.1) comes after the five never-cut runs and E1, so it cannot delay them (change 23).
- H1k-s0 (375 steps, about 2.5 h) comes before N3k-s0 because it is three times cheaper. If its list (§3.2 step 15) is not committed when its turn comes, training moves on, and H1k-s0 trains as soon as the list is committed (change 25).

- C1k-s0 may start while N1k-s0's DEV check runs.
- Students are generated on MATH-500 in this same order, so N1k-s0 is the first student for the k recomputation (§5.7), the dtype and parity repeats (§5.3, §5.8) and the token-id check (§5.8).
- The five never-cut trained runs total 7,500 example passes, ≈ 16.2M tokens (≈ 9–18 h at 250–500 tokens/s; INFERRED: 7,500 × 2,166). They must finish by 11/25.
- Week 3 contains Thanksgiving (Thursday 2026-11-26). Lab access that week is UNVERIFIED (Emily, §12).
- Gate 2 is an event, not a date. Trained checkpoints can therefore be generated on MATH-500 from gate 1b (11/17) as soon as gate 2 has passed, and the generation window runs to 11/29.

---

## 10. Threats to validity and mitigations

| Threat | Why it matters | Mitigation |
|---|---|---|
| Contamination of the training data | All three confirmed leaks are AoPS rewordings that the card's claim does not cover [D] | Problem-level 13-gram, 8-gram and fuzzy checks, plus a two-rater audit (one human, one AI model with human review) of the 50 nearest pairs with a stopping rule (§3.3); counts reported |
| Contamination of the student's pretraining | Qwen3-4B-Base may have seen MATH problems | Shared by all arms, so it mainly shifts levels. It is not removed by pairing: training can change how much memorised MATH content is recalled, differently by arm (fine-tuning may unlock memorised answers). Reported as a limitation; claims are about MATH-500 accuracy, not uncontaminated ability. |
| Length-cap selection bias | The cap favours shorter, likely easier problems. AoPS falls from 18.2% to 10.1% of the pool [D]. For 35.6% of length-eligible problems only their shorter solutions pass [D]. | Report the source mix and length distribution of every subset. The claims are about short-trace distillation [P]. Report per-level results. |
| Answer-type selection (§3.2 step 6) | Math-Verify keeps about 30% of length-eligible rows and favours single-expression answers. On the sample, the AoPS share among passing rows is 12.3% vs 10.1%, and mean length is 2,068 vs 2,166 tokens [R]. | Report the pass rate by source, and the source and length mix before and after the filter. |
| Domain mismatch | About 90% of the length-eligible pool is MSE questions [D], while MATH-500 is competition math | Report the source mix; the per-subject results are exploratory. The DEV marker sensitivity (§6.3) shows how much the benchmark shift moves P3. |
| LoRA capacity | LoRA learns less than full fine-tuning at large scale (Biderman et al. 2024) [M] | At small to medium scale, LoRA has matched full SFT [M]. r = 64 was within about 1 point in Li et al. [M]. Reported as a limitation. |
| QLoRA train/eval mismatch (if §4.5 picks QLoRA) | The adapter was trained against NF4 weights but is evaluated on 16-bit weights | Loss gap on DEV measured and reported (§4.5) |
| Reasoning-style pretraining | Qwen3's stage-2 pretraining raised the share of STEM, reasoning and synthetic data [M] | B0z and C1k separate format recall from content learning. The rest is discussed as a limitation. |
| Too few steps at small N | N100 gets 39 steps | The P1 reading depends on the markers (§7.8). The N1k-ep1/ep2 points give dynamics. |
| Sampling noise | Minimum detectable difference about 5.5–8.4 points at n = 500 (ILLUSTRATIVE [M]); P4 is likely inconclusive (§7.5b) | k rule (§5.7), paired tests. Inconclusive is an allowed outcome and is worded as "not detected", with the detectable difference (§7.8). |
| Training-seed and data-draw noise | Seeds alone can move fine-tuning results substantially [M] | Second seeds at N100 and N300, an optional second draw at N100, and the seed-inflated check (§7.6); single-seed conclusions are flagged |
| Template and few-shot sensitivity | Sober Look found large effects of templates and output caps [M] | Prompts are fixed in advance. B0 averages over 4 exemplar sets (§3.2.1). B0z is the second anchor (§7.10). |
| Forking paths | Fixes, cuts or statistics chosen after seeing MATH-500 bias the verdicts | Blind single scoring pass (§8); mechanics-only gate 2 (§9.3); cuts triggered by compute numbers only (§9.4); one deciding statistic per prediction (§7.8) |
| Extraction leniency differs by arm | The no-`</think>` fallback helps runs that hit the cap more often | Fallback-only correct counts reported (§5.6); every decision re-checked under the strict rule (§7.10) |
| C1k breaks coherence rather than content | A small student may be confused by inconsistent numbers in a way a 32B model is not | Corruption rate kept below Li et al.'s cliff (§3.4). The optional S1k separates structure from content. "C1k ≈ B0" is read as "content or coherence matters", not as proof that content matters. |
| H1k differs from N1k in more than difficulty (change 25) | Problems that the base model fails probably have longer solutions and a different mix of sources. "Failed" also covers outputs with no parsable answer and correct answers that Math-Verify cannot match. s1 reports that selecting by difficulty alone gives a worse set than difficulty, diversity and quality together. | One descriptive run with no prediction. The length and source mix of both sets, their overlap and the way each failed sample failed are reported (§7.9). The result is worded as "problems the base model failed vs random problems". |
| Single student family | Qwen only; the 1.7B bonus run is the same family | Stated as a limitation |
| Eval device and dtype | fp16 on T4. Sober Look reports swings of up to 6–8 points across five clusters on AIME'24, a 30-problem benchmark [M]. | One device and dtype for every checkpoint, the fp32 reference check, the session anchors and the re-run check (§5.8–5.9) |
| Grader errors | Math-Verify has edge cases [T] | Unit tests, the parse-status breakdown, and the blinded 100-output hand audit (§5.6) |

---

## 11. Reproducibility and repo layout

Proposed layout. `data/`, `checkpoints/` and `results/raw/` are already gitignored, so committed manifests live in `manifests/`, not under `data/`.

```
docs/protocol-distillation.md      this file
docs/research/                     research notes and reference scripts cited here (Appendix D)
docs/decisions.md                  outputs of pre-registered rules (§8)
docs/deviations.md                 deviations log (§8)
predictions/YYYY-MM-DD-distillation.md
configs/runs/<run_id>.yaml         one per run in §2
manifests/                         ids and hashes (§3.6), committed
prep/                              build_pool.py, decontam.py, make_subsets.py, corrupt.py, shuffle_steps.py, tests/, requirements-prep.lock
training/                          train_lora.py, requirements-train.lock
eval/                              generate.py, score.py, markers.py, select_hard.py (change 25), requirements-eval.lock
analysis/                          stats.py, figures.py
results/scores/<run_id>.jsonl      per-sample scores without text (small), committed
results/summary/                   tables and figures, each naming its run ids and commit
results/raw/<run_id>.part-<gpu>.jsonl   full outputs, gitignored
data/, checkpoints/                gitignored
```

The existing `eval/vartrack.py` and `training/task_finetune_test.py` belong to the KV-sharing plan and stay as they are.

**Results schema.** One row per problem × run × sample. `results/raw` holds every field; `results/scores` drops `output_text` and `output_token_ids`.

| Field | Type | Meaning |
|---|---|---|
| `run_id` | str | e.g. `N1k-s0` |
| `unique_id`, `level`, `subject` | str, int, str | From MATH-500 |
| `sample_idx`, `sample_seed` | int, int | j and its seed |
| `exemplar_set` | int or null | E0–E3 for B0, null otherwise |
| `prompt_sha256` | str | Hash of the prompt token id list (§5.2) |
| `output_text` | str | Raw only |
| `output_token_ids` | list[int] | Generated ids, excluding the final stop token (raw only) |
| `n_gen_tokens`, `n_reasoning_tokens` | int | §6.2 |
| `finish_reason` | str | `stop` or `length` |
| `think_closed` | bool | Contains 151668 |
| `extracted_answer`, `gold_answer` | str | §5.6 |
| `parse_status` | str | `ok`, `no_box`, `unbalanced`, `parse_fail`, `timeout` |
| `correct`, `correct_strict` | int | Primary and strict extraction |
| `n_reflection`, `rep4` | int, float | §6.2 |
| `model_sha`, `adapter_path`, `adapter_sha256` | str | What was evaluated |
| `engine`, `dtype`, `gpu`, `max_tokens`, `max_model_len`, `temperature`, `top_p`, `top_k` | str / num | Settings actually used |
| `session_id` | str | Kaggle session that produced the row (§5.11) |
| `eval_commit`, `timestamp` | str | Code version and time |

**Regenerating every number.**
1. `prep/` rebuilds the data from the pinned shards and the manifests, with `prep/requirements-prep.lock`, and checks `hashes.json`. The lab PC rebuilds the training files this way. Alternatively, Yihan sends the built files privately; they are never committed. Either way, `hashes.json` must match before the first training step. The H1k file is rebuilt from `manifests/hard_select.jsonl` by `eval/select_hard.py build`, which checks its sha256 against `manifests/hard_stats.json` (change 25).
2. `training/train_lora.py --config configs/runs/<id>.yaml` retrains a run.
3. `eval/generate.py` and then `eval/score.py` produce `results/raw` and `results/scores`.
4. `analysis/stats.py` reads only `results/scores`, the teacher values and `manifests/hard_stats.json` (which H run exists, §3.2 step 15), and writes every table and figure.

Each summary records the commits, the config hashes and the manifest hash. Retraining is not bit-exact; scoring and statistics are.

---

## 12. Roles and week-1 checklist

The roles follow [P]'s suggestion and can swap. The two lines hand off only through adapter uploads (§5.3), checkpoint paths and manifests.

**Day-1 environment check**

*Emily (lab PC)*
- [ ] In WSL2, run `nvidia-smi` and record the driver, the CUDA version and total memory. It must be 12,288 MiB: NVIDIA sells the RTX 3060 in 12 GB and 8 GB versions [R]. Confirm no other process uses the GPU, and drive the monitor from another GPU if possible, since Windows takes VRAM from a display GPU.
- [ ] Run `free -g`. WSL2 gives the VM 50% of the Windows memory by default [R: Microsoft WSL docs]. Set `%UserProfile%\.wslconfig` to `[wsl2] memory=<host RAM − 4GB>` and `swap=16GB`.
- [ ] Keep `HF_HOME`, `data/` and `checkpoints/` on the WSL ext4 filesystem, never under `/mnt/c` [R: Microsoft WSL docs].
- [ ] Install the torch CUDA build that the host driver supports. Confirm admin rights for installing WSL and updating the driver (UNVERIFIED for this lab).
- [ ] Set `UNSLOTH_DISABLE_PINNED_MEMORY=1` for every run (smoke, speed and real), so all runs take the same offload path; record it in the run config. Pinned memory is limited under WSL [R: NVIDIA CUDA on WSL guide], and Unsloth otherwise falls back silently to a slower path (`unsloth_zoo/gradient_checkpointing.py` L86–118) [R].
- [ ] If WSL2 cannot be installed, fall back to native-Windows Unsloth (documented with an RTX 3060 [T]) for training only, logged as a deviation.

*Yihan (Kaggle)*
- [ ] On Kaggle T4 ×2, run `python -V`, `nvidia-smi`, `pip install vllm==0.33.0`, and a 10-prompt `LLM.generate`. If that fails, pin the fallback vLLM release (§4.1).
- [ ] Read the quota meter before and after a 30-minute T4 ×2 session (§5.7).

**Yihan (data and evaluation)**
- [ ] Download shards 0–7 at the pinned revision and verify the sha256s (§3.2, step 1)
- [ ] Build the pool with counts at every step; commit `pool_counts.json`
- [ ] Answer-filter pass rate by source (§3.2 step 6)
- [ ] Decontamination: 13-gram, 8-gram, fuzzy, and the TF-IDF audit (Emily as second rater); commit the blocklist (§3.3)
- [ ] Fixed order, DEV, the 16 exemplars, nested subsets and N100-d1; manifests and hashes (§3.6)
- [ ] `corrupt.py` and `shuffle_steps.py` with unit tests: final box intact, character and token length unchanged, ⌈m/2⌉ numbers changed (§3.4–3.5)
- [ ] Render and hash the 500 B0m prompts on the Mac (§4.1)
- [ ] Eval env on Kaggle: tokenizer assertions, output-cap assertion, per-request seed check (`n=1, seed=j`), the §5.12 checklist (§5.3)
- [ ] LoRA serving path and parity test with a random adapter (§5.3)
- [ ] fp32 reference pass on the Mac, and the fp16 side of the dtype check on Kaggle (§5.8)
- [ ] Extraction and scoring unit tests, including Math-Verify's edge cases (§5.6)
- [ ] R measurement; B0, B0z and Ref speed and length on 50 DEV problems; choose k by the rule (§5.7)
- [ ] B0 on DEV, for the reported gate-2 comparison (§9.3)
- [ ] After the pre-registration commit and gate 1b: B0, B0z, B0m and Ref generated on MATH-500; B0m scored

**Emily (training)**
- [ ] WSL2 + Unsloth environment on the 3060; commit the lock file (§4.1)
- [ ] Loader call and abort checks (§4.2)
- [ ] Memory test: 30 steps on the 240 longest reserve-pool examples; choose the precision option (§4.5)
- [ ] Label and masking unit test on the trainer's own batch (§4.6)
- [ ] Loss-normalisation check (§4.3)
- [ ] Warmup and `max_steps` assertions (§4.4)
- [ ] 50-step speed test on real batches; tokens per second
- [ ] Checkpoint and resume test (§4.9)
- [ ] Per-step uuid logging, `random_state` and the LoRA-init hash; confirm the N1k / C1k / E1 order identities (§4.7)
- [ ] Adapter upload to a private Kaggle Dataset (§5.3)
- [ ] Confirm unattended (or remote) access to the lab PC, 24/7, through 11/29, including Thanksgiving week
- [ ] End-to-end smoke run on reserve-pool problems (ranks ≥ 3,101, not DEV or exemplars), scored on DEV only

**Both**
- [ ] Review this protocol and agree or change it (by 11/12)
- [ ] Agree the dollar cap for the rented-GPU fallback (§4.11)
- [ ] Pin Qwen3-1.7B-Base (§3.1)
- [ ] Write and commit the predictions file, update `predictions/README.md`, and push the pre-registration commit (§8, by 11/13)
- [ ] The 50-pair paraphrase check, as two independent raters: Emily by hand, Claude Mythos 5.2 for Yihan (§3.3 step 5, change 24). The model's pass-1 verdicts were recorded and reviewed by Yihan on 2026-11-18; Emily's are open.
- [ ] The selection pass for H1k (change 25): B0-sel on the N3k problems, on the lab 3060 when it is free (Emily) or on Kaggle (Yihan). Yihan scores it, applies the rule and commits the two manifests before H1k-s0 trains (§3.2 step 15).
- [ ] The blinded 100-output grader audit, after the scoring pass (§5.6)
- [ ] Confirm the course rules: the Ed post on format and deadline, whether a workshop-paper replication counts, and the AI-use policy [P]

---

## Appendix A. Exact prompt templates

`⏎` marks a newline. Everything else is literal.

**A.1 Training example; prompt for B0z and all trained runs.**

Prompt (loss-masked):
```
Problem:⏎{problem}⏎Please reason step by step, and put your final answer within \boxed{}.⏎⏎Solution:⏎<think>⏎
```
Target (trained on):
```
{reasoning_content}⏎</think>⏎⏎{content}<|endoftext|>
```
For evaluation the prompt is the same string, and generation continues after `<think>⏎`. `<think>` and `</think>` must tokenize to 151667 and 151668 (§3.2, step 3). `<|endoftext|>` is token 151643 and is appended as an id, not as text.

**A.2 B0 (4-shot).** For sample j, the four exemplar blocks of set E(j mod 4), then the test block, joined by `⏎⏎`:
```
Problem:⏎{exemplar problem}⏎Please reason step by step, and put your final answer within \boxed{}.⏎⏎Solution:⏎{exemplar content}
```
The test block is the same with the test problem and nothing after `Solution:⏎`. Stop string: `⏎⏎Problem:`.

**A.3 B0m (Minerva 4-shot).** Rendered once on the Mac with lm-eval 0.4.13's `minerva_math500` task, version 3.1, using `fewshot_context(doc, num_fewshot=4)` (§4.1). Each block is `Problem:⏎{problem}⏎⏎Solution:`, followed by the fixed solution. Each solution ends with the sentence "Final Answer: The final answer is $X$. I hope it is correct." [T]. Generation settings come from §5.3, not lm-eval's greedy decoding and 256-token cap.

**A.4 Ref.**
```python
messages = [{"role": "user", "content": problem + "\nPlease reason step by step, and put your final answer within \\boxed{}."}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
```
The prompt is then tokenized with the pinned Qwen3-4B tokenizer and passed as token ids (§5.2).

## Appendix B. Corruption example

This toy example was written for this protocol; it is not a dataset row. It was produced by `docs/research/corrupt_ref.py` (no arguments), with uuid `toy-0001` and master seed 3705 [W]. It has m = 16 numbers (11 in the reasoning, 5 in the write-up; the boxed 5 is excluded), so ⌈m/2⌉ = 8 numbers were changed.

Reasoning, before:
```
We need 3x + 5 = 20, so 3x = 15 and x = 5.

Wait, let me check: 3(5) + 5 = 20. Yes.

So the answer is 5.
```
Reasoning, after:
```
We need 3x + 9 = 20, so 3x = 92 and x = 6.

Wait, let me check: 9(4) + 5 = 71. Yes.

So the answer is 5.
```
Write-up, before:
```
Subtract 5 from both sides: 3x = 15. Divide by 3: x = 5.

\boxed{5}
```
Write-up, after:
```
Subtract 4 from both sides: 3x = 15. Divide by 3: x = 7.

\boxed{5}
```

What it shows:
- the words, "Wait, let me check", line breaks and order are kept;
- each changed number keeps its digit count;
- the final `\boxed{5}` is untouched;
- the derivation no longer supports the answer.

## Appendix C. Glossary in plain words

| Term | Plain meaning |
|---|---|
| Distillation | Training a small model on answers written by a stronger model |
| COT / TIR | Plain written reasoning / reasoning that calls a code tool. We use COT only. |
| Base model | A pretrained model before instruction or chat tuning |
| LoRA / QLoRA | Training small added matrices instead of the whole model / the same, on a 4-bit compressed copy of the model |
| Epoch | One pass over the training set |
| Effective batch | Number of examples averaged into one weight update |
| Warmup / cosine schedule | The learning rate ramps up briefly, then falls smoothly to zero |
| Loss masking | The prompt tokens are not trained on; only the answer tokens are |
| EOS | The token that tells the model to stop |
| pass@1 | Chance that one sampled answer is right, here averaged over k samples |
| k | Number of answers sampled per problem |
| Paired difference | Comparing two models problem by problem on the same questions |
| Bootstrap | Re-drawing the 500 problems with replacement many times to see how much a number wobbles |
| Sign-flip test | Randomly swapping which model "won" each problem, to see whether the real difference could be luck |
| Holm correction | A rule that makes p-values stricter when several predictions are tested at once |
| Holm family | The four predictions P1, P2, P4 and P5, tested together so that the chance of any false "supported" stays at 5% |
| Equivalence test (TOST) | A test that two results differ by less than a set margin, rather than merely "not proven different" |
| Minimum detectable difference | The smallest real difference the experiment would usually notice |
| Blind scoring | Generating every model's answers first and grading them all in one pass at the end, so no choice can be steered by early scores |
| n-gram overlap | Two texts share a run of n identical words |
| Indel similarity | How few insertions and deletions turn one text into the other, as a 0–1 score |
| Decontamination | Removing training problems that also appear in the test set |
| Nested subsets | The 100 problems are inside the 300, which are inside the 1,000 |
| Selection pass | The base model tries each of the 3,000 candidate problems twice. The first 1,000 problems it gets wrong both times, in the fixed order, form the H1k set (the first 300 if fewer than 1,000 fail; none below 300; change 25). |
| DEV set | Held-out practice problems used for debugging, so the test set is never used to make choices |
| Style marker | A measurable habit of the output (length, "wait" words), separate from being right |
| Rescaled score | 0 = the base model's level, 1 = the target level |
| fp16 / bf16 | Two 16-bit number formats. A T4 cannot use bf16 in vLLM (only fp16 or fp32) [T]. |
| Pre-registration | Committing the plan and predictions before seeing results |

## Appendix D. Provenance

To be committed under `docs/research/` with this protocol, so that the source tags resolve:

| File | What it contains |
|---|---|
| `research-data.md` [D] | Dataset structure, counts, token lengths, 13-gram decontamination, with exact commands and scripts |
| `research-tooling.md` [T] | Pins, Unsloth, TRL, vLLM, Math-Verify and lm-eval facts, platform limits, pitfalls P1–P9 |
| `research-methods.md` [M] | Li et al. (both papers), statistics (Miller, Dror, Bowyer, Sober Look, Dodge), decontamination conventions, N-sweep precedents |
| `corrupt_ref.py` [W] | Reference implementation of §3.4 and §3.5. With no arguments it prints Appendix B. With the 5,000-row sample and tokenizer as arguments, it prints the §3.2 and §3.4–3.5 measurements. |
| `ngram8.py` and its report [W] | 13-gram and 8-gram overlap against MATH-500 and GSM8K over all 89,406 COT problems (§3.3) |
| [D] scripts | `allshards_meta.py`, `stream_cot.py`, `tokenize_sample.py`, `length_report.py`, `decontam.py`, `decontam2.py`, `check_pairs.py`, `check_pairs2.py`, `misc.py`, `struct_report.py`, `meta_stats.py`, `schema.py`, `peek.py`, `example_row.py`, `multi_boxed.py` |
| [T] scripts | `mv_test.py`, `mv_test2.py`, `render_minerva.py`, `count_tokens.py` |
| [M] scripts | `power.py`, `h2t.py` |
| [R] review checks | `tokcheck.py`, `elig.py`, `mvfilter2.py`, `st_compare.py` |

- **Dataset-derived files stay out of git (§3.7):** `allshards_meta.parquet`, `cot_struct_all.parquet` and `cot_sample5000.parquet`. Rebuild them with `allshards_meta.py`, then `stream_cot.py`. The sample is `numpy.random.default_rng(3705).choice(285516, 5000, replace=False)` over the COT rows in shard/row order [D].
- **Third-party source** read for [R] (pinned wheels and docs of unsloth, unsloth_zoo, transformers, TRL, vLLM, numpy, WSL and NVIDIA pages) is cited by package version, file and line, and is not committed.
- **Paths.** The research notes' local scratch paths were replaced on commit; scripts sit flat in `docs/research/`. Dataset-derived files and raw downloads stay out of git.

Commands for [W] and [R]. These run in the research venv with Python 3.11 and transformers 5.22.1 [D], except `mvfilter2.py`, which runs in the eval venv with math-verify 0.9.0 [T]:
```bash
python -I corrupt_ref.py                                        # Appendix B
python -I corrupt_ref.py cot_sample5000.parquet tok/            # §3.2 step 5, §3.4, §3.5, §6.3 preview
python -I ngram8.py allshards_meta.parquet cot_struct_all.parquet math500-test.jsonl gsm8k-main-test.parquet
python -I tokcheck.py tok/                                      # §3.2 step 3
python -I elig.py cot_sample5000.parquet tok/ ntok.tsv          # length-eligible rows for the answer filter
python -I mvfilter2.py cot_sample5000.parquet ntok.tsv          # §3.2 step 6 pass rates
curl -sL -A "Mozilla/5.0 (research-script)" https://icml.cc/virtual/2025/52467   # venue check
```
Here `tok/` is a folder with the five pinned files: `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `config.json`. A folder with `tokenizer.json` alone reproduces the tokenizer trap of §3.2 step 3, not the numbers.

Key primary sources:
- Dataset card: `huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4/raw/84d42ad0cb960f07f951b9baa9ed2b46a5a18c66/README.md`
- Qwen3-4B-Base and Qwen3-4B pinned files on Hugging Face
- Qwen3 report: arXiv 2505.09388
- Li et al.: arXiv 2502.07374 and 2502.12143
- Statistics: Miller, arXiv 2411.00640; Dror et al., ACL P18-1128; Bowyer et al., arXiv 2503.01747; Sober Look, arXiv 2504.07086; Dodge et al., arXiv 2002.06305
- Software: vLLM v0.33.0 docs and source; Math-Verify (commit `ba3d3aaff23b`); lm-eval v0.4.13; unsloth / unsloth_zoo 2026.11.2 wheels; transformers 5.17.0; TRL 1.15.0
- Kaggle docs: `kaggle.com/docs/notebooks` and `kaggle.com/docs/efficient-gpu-usage`
- Platform docs: Microsoft WSL `wsl-config.md` and `filesystems.md`; NVIDIA CUDA on WSL user guide; NVIDIA T4 and RTX 3060 product pages
