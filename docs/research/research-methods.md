# METHODS research notes for the BC3705 distillation protocol

Last updated: 2026-11-05 (METHODS agent, workflow `protocol-wf`)

How to read this file:
- Every number carries its source. Most sources are arXiv HTML pages fetched with `curl -sL -A "Mozilla/5.0 (research-bot)" https://arxiv.org/html/<id>`, converted to text, and grepped. Raw copies are in `src/` next to this file.
- **UNVERIFIED** means I looked and could not confirm it from a primary source.
- **ILLUSTRATIVE** marks numbers I computed myself under stated assumptions (`tools/power.py`). They are not facts from the literature.
- Sections 1–6 report what papers say. Section 7 is my reading of novelty. Section 8 lists protocol implications, which are recommendations, not findings.

---

## 1. Li, Cao, Griggs et al., "LLMs Can Easily Learn to Reason from Demonstrations: Structure, not content, is what matters!" (arXiv 2502.07374)

Source: https://arxiv.org/html/2502.07374 (v2, 18 Feb 2025). I also fetched v1, https://arxiv.org/html/2502.07374v1. Running `diff` on Section 4 of the two versions shows no differences.

### 1.1 Setup of the perturbation study (Section 4)
- **Student:** Qwen2.5-32B-Instruct. This is an *instruct* model, not a base model. ("All models are trained with base Qwen2.5-32B-Instruct", Table 2 caption.)
- **Teacher / data:** QwQ-32B-Preview traces. They "select a subset of 4618 correct responses as the training set (out of the 12k math data in Section 3)". All perturbations are applied to this 4,618-sample set.
- **Training mode for the perturbation runs is UNVERIFIED.** The text says only "We train models on each separate variant of the dataset with the same hyperparameters as in Section 3". Section 3 defines two recipes:
  - full SFT: batch 96, LR 1e-5, warm-up ratio 0.1, linear decay, Llama-Factory;
  - LoRA: the same recipe "except a 1e-4 learning rate".

  The paper never says which recipe Section 4 used. Do not describe these runs as LoRA.
- **LoRA ranks used elsewhere in the paper:** r=64 for the QwQ-sample runs (Table 1) and r=256 for the 17k-R1 run (Table 3).
- **Evaluation:** MATH500, AIME24, AMC23, OlympiadBench, plus LiveCodeBench in Section 3. Table 2's "Avg." is the mean of the four math benchmarks. The decoding parameters for the main evaluations are UNVERIFIED: a grep for temperature/greedy/top-p finds only the Best-of-N study, which used T=0.5 and top-p 0.8. No seeds, standard errors or confidence intervals are reported. Note also that AIME24 has 30 problems, so 1 problem = 3.3 points.

### 1.2 Content perturbations (Section 4.1)
| Perturbation | What exactly was done | Rates |
|---|---|---|
| Wrong answers | They "train the model using an equivalent number of samples (4.6k) that lead to the wrong answer". These are naturally wrong QwQ traces, not answers edited after the fact. | n/a |
| Corrupted digits | "replacing each digit with a random number between 0 and 9". The unit is a single digit, not a whole number. The abstract and intro instead say "50% of numbers in training samples are randomly changed". | 20%, 50%, 70%, 100% |
| Removed reasoning keywords | GPT-4o-mini identifies sentences with reasoning keywords, and "a fraction of them" are randomly removed. The keyword bank is in Appendix B: "Alternatively", "Wait", "Just to be thorough", "Just to make sure", "Let me just double-check", "Let me try another", "Let me verify", "Let me check", "Hmm", "But", "Maybe I should consider", "Maybe I can consider". | 20%, 50%, 100% |

**Whether digit corruption also touched the solution block / final answer is UNVERIFIED.** Section 4.2 says explicitly that structural edits were applied to the thoughts only. Section 4.1 makes no such statement for digits.

### 1.3 Structure perturbations (Section 4.2)
- Llama-3.3-70B-Instruct splits each trace into steps, "with boundaries determined by occurrences of backtracking, self-validation, reflection, or other breaks".
- Each edit is applied to "33%, 67%, or 100% of reasoning steps in the 4,618 correct traces", giving nine dataset variants.
- **Deletion:** remove steps.
- **Insertion:** "replace a subset of each trace's reasoning steps with a random sample of reasoning steps from other samples in the training set that lead to correct results".
- **Shuffle:** randomise the step order. This keeps the domain of each step.
- "All modifications are performed on the thoughts, while the solution block is left unmodified."

### 1.4 Key result numbers (Table 2; columns MATH500 / Avg of 4 math benchmarks)
| Condition | MATH500 | Avg |
|---|---|---|
| Original (no FT) | 84.8 | 56.7 |
| Correct (4.6k) | 89.2 | 66.3 |
| Wrong answers | 88.6 | 63.1 |
| Digits 20% | 88.4 | 64.5 |
| Digits 50% | 87.6 | 64.2 |
| Digits 70% | 85.6 | 62.0 |
| **Digits 100%** | **5.4** | **2.7** |
| Keywords removed 20% | 87.2 | 62.3 |
| Keywords removed 50% | 87.6 | 65.9 |
| Keywords removed 100% | 86.6 | 63.0 |
| Shuffled 33% / 67% / 100% | 85.6 / 82.0 / 81.8 | 62.3 / 57.2 / 56.1 |
| Deleted 33% / 67% / 100% | 88.2 / 84.2 / 79.2 | 62.3 / 53.5 / 49.5 |
| Inserted 33% / 67% / 100% | 86.6 / 81.8 / 77.0 | 63.7 / 52.0 / 44.5 |

**The cliff matters for our control.** At 70% digit corruption the drop is small: Avg is 62.0, 4.3 below "Correct". At 100% corruption performance collapses: Avg 2.7, MATH500 5.4, which is far *below* the untrained model. A "numbers randomised" control therefore needs three things specified:
1. the unit: digit or whole number;
2. the rate;
3. whether the final answer and solution section are touched.

Under Li et al., a 100%-rate control does not test "structure without content". It produces a collapse.

### 1.5 Other results in the same paper that matter for us
- **The paper has its own N sweep (Section 3.2, Fig. 2).** "We investigate the effect of distillation data size, ranging from 4k to 64k samples from R1". It used full FT on Qwen2.5-32B-Instruct. With 16k samples the average went "from average 54.2 to 69.4". The intermediate points appear only in the figure. The smallest N is 4k, more than 4× our largest N.
- **LoRA vs full FT (Table 1, QwQ samples).** At 7k samples: SFT reaches MATH500 87.8, LoRA r=64 reaches 86.6. At 17k samples: SFT 87.8, LoRA 86.6. The authors' text: "a model fine-tuned with LoRA using just 7k QwQ samples performs comparably to one trained on 17k".
- **Other students (Section 5.2).** They trained on 17k R1 samples for Qwen2.5-7B-Math, Qwen2.5-7B-Base, Qwen2.5-7B-Instruct, Llama-3.1-8B, Qwen2.5-14B-Base, Qwen2.5-14B-Instruct, Gemma2-27B-it and Qwen2.5-32B-Instruct. "seven out of eight models improve noticeably". The numbers are in the figure only.
- **Short CoT control (Table 4).** NuminaMath-CoT short CoT on the same prompts gave MATH500 70.4 (base 84.8, long CoT 89.2), so short-CoT SFT *hurt* the instruct student.

---

## 2. Li, Yue, Xu et al., "Small Models Struggle to Learn from Strong Reasoners" (arXiv 2502.12143)

Source: https://arxiv.org/html/2502.12143. The version read is v3, dated 13 Nov 2025 in the arXiv stamp. **The venue "ICML 2025 AI for Math workshop" is UNVERIFIED.** The arXiv abs page I fetched has no comments field, and the HTML does not name the venue. Cite it as arXiv v3.

- **Students:** "the Instruct version of" Qwen2.5-0.5B/1.5B/3B/7B/14B/32B and Llama3.2-1B/3B, Llama3.1-8B, Llama3.3-70B (Section 3.1, Table 4). Base models appear only in the Fig. 5 analysis, which reports "Small base models experience more significant learnability gap than Instruct models". The text gives no numbers for base models.
- **Training data:** "the 7,500 prompt set of MATH". Teachers produce responses by rejection sampling with greedy decoding by default.
  - Long-CoT teacher: QwQ-32B-Preview. Short-CoT teacher: Qwen2.5-32B-Instruct.
  - Large/small teacher pairs: Qwen2.5-72B-Instruct vs Qwen2.5-3B-Instruct, Llama3.1-70B vs 8B-Instruct, Gemma2-27B-it vs 9B-it.
  - Appendix A.2 says they "filter out problem-solution pairs that are correct for both models". The wording is ambiguous as to whether those pairs are kept or dropped.
- **Training recipes:**
  - Full FT for students "less than 14B": LR 1e-5, cosine schedule, **2 epochs**, 4 devices × per-device batch 2, AdamW, max sequence 16,384 (Table 5).
  - LoRA for students "larger than 14B": LR 1e-4, 2 epochs, per-device batch 1, LoRA target "full", cosine schedule, warm-up 0.03, max sequence 16,384 (Table 6).
  - The boundary ("<14B" vs ">14B") leaves 14B itself unassigned.
  - Framework: LLaMA-Factory on 4× A100-80GB.
- **Benchmarks:** MATH, GSM8K, AMC 2023, AIME 2024, OlympiadBench (English math subset). The reported score is the 5-benchmark average.
  - The benchmark is called "MATH". The paper does not say MATH-500, so don't relabel it.
  - Decoding: zero-shot, greedy, max 16k generated tokens.
  - Grading: exact match first, then Qwen-32B-Instruct as judge if the answer is not an exact match.
- **Long vs short CoT gap (Table 1, Δ = P_Long − P_Short, 5-benchmark average):**
  - Qwen2.5 Instruct: 0.5B −4.7, 1.5B −7.1, 3B −3.1, 7B +1.7, 14B +4.9, 32B +13.7.
  - Llama: 3.2-1B −3.7, 3.2-3B −0.6, 3.1-8B +3.7, 3.3-70B +3.8.

  The sign flips between 3B and 7B.
- **Mix Distillation:** α = weight of long CoT (or of large-teacher CoT) data. They "set α=0.2 in both configurations". The Table 3 caption calls this "a 1:4 ratio" of long to normal CoT. Fig. 6 shows α=0.2 gave the best average.
  - Qwen2.5-3B-Instruct (Table 3, MATH / Avg): long CoT 56.2 / 40.3; short CoT 61.0 / 43.4; Mix-Long 64.7 / 45.9; Mix-Large 65.8 / 45.8.
  - Mean output lengths: long CoT 3384.7, short 575.7, Mix-Long 1248.9 tokens.
- **N is not varied.** I grepped for "data size", "number of training", "training size", "sample size" and "subset" and found no sweep over the number of training samples. Training is fixed at the 7.5k MATH prompts.
- **Epoch and LR sensitivity (Appendix B.4).** The student is Qwen2.5-1.5B-Instruct and the data is long CoT. Values are 5-benchmark averages.
  - Epochs at LR 1e-5: 2 → 0.270, 3 → 0.276, 4 → 0.286, 5 → 0.272. This is essentially flat.
  - LR at 3 epochs: 1e-4 → 0.133, 5e-5 → 0.179, 1e-5 → 0.276, 5e-6 → 0.272.
  - Short CoT: 0.341.

  This bears directly on our "1 vs 3 epochs" arm: here more epochs barely moved long-CoT performance, while a too-high LR destroyed it.
- Don't copy the paper's typos. Table 2 and Table 7 write "Llama-3.2-8B/70B" where the models are 3.1-8B and 3.3-70B.

---

## 3. Statistical practice for LLM evals

### 3.1 Miller 2024, "Adding Error Bars to Evals" (arXiv 2411.00640, v1, 1 Nov 2024)
Source: https://arxiv.org/html/2411.00640

The paper's five recommendations, verbatim from the list in Section 1:
1. "Computing standard errors of the mean using the Central Limit Theorem"
2. "When questions are drawn in related groups, computing clustered standard errors"
3. "Reducing variance by resampling answers and by analyzing next-token probabilities"
4. "When two models are being compared, conducting statistical inference on the question-level paired differences, rather than the population-level summary statistics"
5. "Using power analysis to determine whether an eval (or a random subsample) is capable of testing a hypothesis of interest"

Details we will use:
- **SE formulas.** SE_CLT = sqrt(Var(s)/n) (Eq. 1); for binary scores, SE = sqrt(p(1−p)/n) (Eq. 2); 95% CI = mean ± 1.96·SE (Eq. 3). Miller regards bootstrapping "as unnecessary unless a complicated sampling scheme or estimator is being used".
- **Resampling (Section 3.1).** Sample each question K times and compute the SE *across question-level mean scores*. "computing a pooled standard error across all KN answers will be inconsistent". Under a uniform-difficulty toy model, Var(K>1) = Var(K=1)·(1+2/K)/3. K=2 cuts variance by 1/3, K=4 by 1/2, and the limit is 2/3.
- **"Don't touch the thermostat!" (Section 3.3).** Do not lower the temperature to reduce variance "unless the purpose is to study the model at the new temperature".
- **Paired differences (Section 4.2, Eq. 7).** SE_paired = sqrt(Var(s_A−s_B)/n). Equivalently, SE_paired = sqrt(SE_A² + SE_B² − 2·SE_A·SE_B·Corr). Miller recommends reporting the pairwise difference, its SE, the 95% CI and the score correlation (Table 5 format). Eq. 8 gives a paired *and* clustered version.
- **Power (Section 5, Eqs. 9–10).** The required number of questions is n = (z_{α/2}+z_β)²·(ω² + σ_A²/K_A + σ_B²/K_B)/δ². Miller's worked examples:
  - δ=0.03, α=0.05, power 0.8 and ω²=1/9 gives n≈969.
  - n=198 with K going from 1 to 10 shrinks the MDE from 13.2% to 7.5%.

  My script reproduces 0.133 and 0.076.
- Miller does **not** mention McNemar or permutation tests: `grep -c -i mcnemar` and `grep -c -i permutation` both return 0 on the text.

### 3.2 When McNemar, paired bootstrap, paired t-test or Wilcoxon apply
- **Dror et al. 2018, "The Hitchhiker's Guide to Testing Statistical Significance in NLP" (ACL, P18-1128).** Source: https://aclanthology.org/P18-1128.pdf, run through `pdftotext`.
  - McNemar's test "is designed for paired nominal observations (binary labels)" and is "applied to a 2 × 2 contingency table". It is χ² with 1 df "with a sufficiently large number of disagreements".
  - Paired bootstrap is "very similar to approximate randomization of the permutation test, with the difference that the sampling is done with replacements". It "is less effective for small test sets".
  - Decision tree (Fig. 1): if the statistic's distribution is known, use a parametric test. Otherwise, use bootstrap or randomization for small data, and sampling-free non-parametric tests for large data.
- **Applying this to us.**
  - McNemar is valid only when each model gives **one binary outcome per question**, e.g. greedy decoding or K=1.
  - With **K>1 samples per question**, each question's score is a fraction in [0,1]. Then use a test on per-question means. One option is a paired t-test or Wilcoxon signed-rank test, which is what Sober Look does (Section 3.3 below). The other is a **paired bootstrap that resamples questions**. s1 (arXiv 2501.19393, Table 2) reports "95% paired bootstrap confidence intervals for differences relative to the s1K model using 10,000 bootstrap samples". For example, 1K-random vs s1K on MATH500 gives CI [−4.8%, 0.0%].
  - Never pool all K×N answers into one SE (Miller Section 3.1).
- **Bowyer, Aitchison, Ivanova 2025, "Position: Don't Use the CLT in LLM Evals With Fewer Than a Few Hundred Datapoints" (arXiv 2503.01747 v3).**
  - In small-N settings, CLT intervals usually come out "too small".
  - Bootstrap CIs (K=10,000) are also poorly calibrated there.
  - "We would, therefore, recommend using WS [Wilson score] or Bayesian intervals". For paired comparisons: "We would recommend using the paired Bayes method".
  - Library: https://github.com/sambowyer/bayes_evals.
- **Multiple comparisons.** Our design has several contrasts: N=0/100/300/1000, epochs, and the corrupted control. The protocol should either pre-register a single primary contrast or apply a Holm correction across the contrast family. This is standard statistics. I did **not** fetch a primary source for Holm (1979) in this pass, so treat it as general knowledge.

### 3.3 Variance sources Miller does not cover
- **Evaluation seeds, hardware and templates: Hochlehnert et al. 2025, "A Sober Look at Progress in Language Model Reasoning" (arXiv 2504.07086 v2).**
  - Seeds: across 20 seeds, "Pass@1 values show surprisingly high standard deviation—ranging from 5 to 15 percentage points across seeds", worst on AIME'24 and AMC'23.
  - Hardware: the same model evaluated on five clusters "varied by up to 8% for OpenRS-1.5B and 6% for DeepSeek-R1-Distill-7B on AIME'24".
  - Generation length: models "are heavily sensitive to output length limits" (Fig. 8).
  - Templates: "Using no prompt templates yields worse performance" for instruct models (Fig. 9). Base models such as Qwen2.5-Math "may benefit from prompt-free setups".
  - Their standard setup: LightEval 0.8.1 with vLLM, 10 seeds for AIME/AMC, 3 seeds for MATH500. Significance testing uses per-problem accuracy averaged over seeds, paired between model and baseline, with a "paired t-test" and "Wilcoxon signed-rank"; significance is reported at p<0.01 and p<0.001.
  - They also recommend "Tune hyperparameters (such as temperature and top_p) separately for each model". **This conflicts with Miller's "don't touch the thermostat".** The protocol must pick one and state why. I am not resolving it here.
- **Training seeds: Dodge et al. 2020, "Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping" (arXiv 2002.06305).** "even with the same hyperparameter values, distinct random seeds can lead to substantially different results". Weight initialisation and training-data order "both contribute comparably to the variance of out-of-sample performance". Their setting was BERT on GLUE, not LLM SFT.
  - **Implication:** each N cell is a separate training run. Miller's paired SE covers sampling of eval questions and generations only, so a single run per cell makes every conclusion conditional on that seed. Some later evidence is reassuring. Rethinking Generalization (arXiv 2604.06628) says, in its Section 3 extensions, that "running the experiment on different seeds shows that the performance and response length are relatively stable across s[eeds]". A 2026 Apple-Silicon LoRA case study (arXiv 2606.31048, abstract) reports 5 training seeds with std 0.18% on MATH-500. Both are single settings.

### 3.4 MATH-500 facts used for power and subgroups
- **Origin:** in the PRM800K README (https://github.com/openai/prm800k), OpenAI "expanded the training set to include 4,500 MATH test split problems ... evaluate our models only on the remaining 500 held-out problems ... selected these 500 test problems uniformly at random".
- **Composition** (`HuggingFaceH4/MATH-500`, test.jsonl downloaded from `main`; the HF API reports sha `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`): 500 problems.
  - By level: L1 43, L2 90, L3 105, L4 128, L5 134.
  - By subject: Algebra 124, Counting & Probability 38, Geometry 41, Intermediate Algebra 97, Number Theory 62, Prealgebra 82, Precalculus 56.
- **ILLUSTRATIVE Wilson 95% half-widths:**
  - n=43 (L1): ±14.3 points at p=0.5, ±11.7 at p=0.8.
  - n=134 (L5): ±8.3 / ±6.7.
  - n=500: ±4.4 / ±3.5.

  Per-level or per-subject results should be labelled exploratory.
- **ILLUSTRATIVE minimum detectable effects** at n=500, α=0.05 two-sided, power 0.8, from Miller Eq. 10 via `tools/power.py`:
  - With Miller's own toy variances (ω²=1/9, σ²=1/6 per model): K=1 → 8.4 points, K=2 → 6.6, K=4 → 5.5, K=8 → 4.9, K=16 → 4.6.
  - Greedy decoding with binary scores, paired: MDE ≈ 2.80·sqrt(p_disc/500), where p_disc is the fraction of questions on which the two models disagree. p_disc 0.10 → 4.0 points, 0.15 → 4.9, 0.20 → 5.6, 0.25 → 6.3, 0.30 → 6.9.
  - These variances and discordance rates are assumptions. Replace them with estimates from a pilot run.

---

## 4. Decontamination conventions

| Work | Rule | Source |
|---|---|---|
| GPT-3 (Brown et al. 2020), **training-data filter** | 13-gram overlaps (lowercase, whitespace-delimited words, punctuation removed). The colliding 13-gram plus "a 200 character window around it" is removed. Pieces <200 chars are discarded. Documents split into >10 pieces are dropped entirely. 13-grams matching >10 training documents are ignored. A bug left some overlaps in place. | https://arxiv.org/html/2005.14165, Appendix C |
| GPT-3, **benchmark-overlap analysis** | "N is the 5th percentile example length in words", with "a minimum value of 8 on non-synthetic tasks" and "a maximum value of 13". An example is "dirty" if it has any N-gram overlap with any training document. | same, Appendix C |
| Tülu 3 (arXiv 2411.15124 v5, Section 3.2) | Prompts only. "8-gram matching". A test instance overlaps a training instance "if more than 50% of the test tokens have 8-gram matches with the same training instance". A training set counts as contaminated if it overlaps >2% of any eval's instances. They also tried full-string and embedding matching and found n-gram the most useful. | https://arxiv.org/html/2411.15124 |
| s1 (arXiv 2501.19393 v3, Appendix C.5) | "checking for an 8-gram overlap" against MATH500, GPQA Diamond and AIME24; questions with "more than an 8-gram overlap" are excluded. AIME 2022–2023 are also excluded because they were used for development. | https://arxiv.org/html/2501.19393 |
| open-r1 `scripts/decontaminate.py` | Follows s1. Word 8-grams (`--ngram_size` default 8) after lowercasing and whitespace normalisation, checked against `HuggingFaceH4/MATH-500`, AIME 2024/2025 and GPQA-Diamond. Only the prompt/problem column is checked. | https://raw.githubusercontent.com/huggingface/open-r1/main/scripts/decontaminate.py |
| OpenThoughts (arXiv 2506.04178 v2, Appendix F) | Two criteria, either of which flags a sample: (a) normalized Indel (LCS) similarity ≥ 75%; (b) any shared 13-gram, with tokens from the **Qwen2-7B-Instruct tokenizer** rather than words. Tuned on a 3,092-contaminated / 3,000-clean test set; misses 12 of 3,092 and discards 1.4% of clean samples. | https://arxiv.org/html/2506.04178 |
| Qwen2.5-Math (arXiv 2409.12122, Section 4) | "13-gram matching" after text normalisation, plus "the ratio of the longest common subsequence must exceed 0.6". Applied to problems *or* solutions for post-training data. | https://arxiv.org/html/2409.12122 |
| LIMO (arXiv 2502.03387 v3) | "deduplication against all evaluation benchmarks with n-gram matching". **The value of n is not stated.** | https://arxiv.org/html/2502.03387 |
| OpenMathReasoning (arXiv 2504.16891) → Nemotron-Math lineage | "Following [41] we use an LLM-based comparison to remove questions that closely resemble those in popular math benchmarks". Ref [41] is Yang et al. 2023 (arXiv 2311.04850, the lmsys LLM-decontaminator). Table 1 shows 550K → 540K at this stage. NeMo-Skills documents the method as top-k embedding retrieval followed by an LLM judge. | https://arxiv.org/html/2504.16891; https://raw.githubusercontent.com/NVIDIA/NeMo-Skills/main/docs/pipelines/decontamination.md |
| Yang et al. 2023 (arXiv 2311.04850) | String matching such as n-gram overlap is "insufficient"; paraphrased or translated test items "can easily bypass these decontamination measures". | https://arxiv.org/abs/2311.04850 |

**Nemotron-SFT-Math-v4: decontamination provenance and MATH-500 coverage are UNVERIFIED.**
- The card (README at revision 84d42ad0…, fetched from `huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4/raw/84d42ad0cb960f07f951b9baa9ed2b46a5a18c66/README.md`) says only "Decontaminated to avoid overlap with public benchmarks". That bullet sits under the *Math StackExchange subset*. The AoPS subset's bullets don't mention decontamination.
- The card names no method and no benchmark list.
- The parent card (nvidia/Nemotron-Math-v2) says "We further perform benchmark decontamination by removing problems that overlap with public math datasets".
- The Nemotron-Math paper (arXiv 2512.15489, Section 2.1) says the AoPS source "is adopted from the OpenMathReasoning dataset" and that "the same decontamination process is applied" to StackExchange-Math. That points to the LLM-based method above.
- The NeMo-Skills `main`-branch recipe `recipes/openmathreasoning/configs/problem_sdg/qwen-instruct.yaml` lists `decontamination_datasets: math, aime24, aime25, amc23, college_math, gaokao2023en, gsm8k, minerva_math, olympiadbench, omni-math`. However:
  - the file's recent commits are dated 2025-08 to 2025-09, so this is current code, not proof of what was run for the dataset;
  - the current repo has no `math` dataset directory (it has `hendrycks_math` and `math-500`), so whether `math` meant the full 5,000-problem MATH test (a superset of MATH-500) is UNVERIFIED.
- **Conclusion:** the protocol should run its own check of every training problem we sample against the 500 MATH-500 problems. Use (a) word or token 13-gram and 8-gram overlap and (b) a fuzzy LCS/Indel ratio, e.g. OpenThoughts' ≥0.75 or Qwen2.5-Math's >0.6. Report the hit counts and drop all hits. Optionally add an embedding top-k plus manual or LLM check, since Yang et al. 2023 show n-gram matching misses paraphrases.

---

## 5. Prior work that sweeps N (number of distillation examples)

**What each study held fixed or changed along the N axis.** This is the most important table for designing our sweep.

| Work | Student (base or instruct; size) | Teacher → data | N values | What else changed with N | Key finding |
|---|---|---|---|---|---|
| Li et al. 2502.07374, Section 3.2 | Qwen2.5-32B-**Instruct**, full FT | DeepSeek-R1 | 4k → 64k | Not stated (figure only) | "16k is enough": avg 54.2 → 69.4 |
| LIMO 2502.03387 v3, Section 6.3.5 | Qwen2.5-32B-**Instruct**, full FT, LR 5e-6, 15 epochs, batch 64 | traces from a 2,125-problem pool, rule-scored for quality (generator model not checked here) | 400, 800, 1,200, 1,600, 2,000 | **Nested top-ranked subsets by quality score**, so N is confounded with quality | 400 samples: AIME24 16.5 → 57.5, MATH500 79.4 → 94.8. Plateau after 800 (800 → 1.2k: +0.9 AIME, −0.2 MATH500). 2k: 69.6 / 95.8. A separate model-size sweep at 800 (Qwen2.5-3B to 72B Instruct) gives AIME24 from 2.5 (3B) to 68.3 (72B). |
| s1 2501.19393 v3 | Qwen2.5-32B-**Instruct**, full FT, 5 epochs, LR 1e-5, batch 16 | Gemini Flash Thinking | 1K vs 59K-full, plus 1K-random / diverse / longest | Selection rule differs per 1K set | 59K-full MATH500 92.8 vs s1K 93.0, paired-bootstrap CI [−2.6%, 2.2%]. 1K-random 90.6, CI [−4.8%, 0.0%]. |
| OpenThoughts 2506.04178 v2 | Qwen2.5-7B-**Instruct** | QwQ-32B (final) | 0.3K, 1K, 3K, 10K, 30K, 100K, …, 1.2M; pipeline ablations at 31.6K | **Hyperparameters change by scale** (Table 9): <1K LR 1e-5, batch 32, 13 epochs; 1K–3.16K 2e-5/96/7; 3.16K–31.6K 4e-5/128/5; >31.6K 8e-5/512/5 with packing | "strong positive correlation between scale and performance"; "some benchmarks are saturating (AMC23, MATH500) at the largest scale". Numbers are in figures only. |
| NaturalThoughts 2507.01921 v1 | Llama-3.1-8B-**Instruct**, Qwen2.5-7B-**Instruct**, Llama-3.3-70B-Instruct | DeepSeek-R1 on NaturalReasoning questions | 1k, 10k, 100k, 500k (random), plus selection variants | **Epochs change**: 10 (1k), 6 (10k), 8 (100k/500k). Constant LR 2e-5. | Llama-8B MATH-500: base 49.1 → random 1k 57.8 → 10k 61.3 → 100k 67.5 → 500k 72.3 (LIMO 56.5, S1K 59.4). Qwen-7B MATH-500: base 69.7 → 10k 79.0 → 100k 80.8 → 500k 83.1. The tables' "±" values are **not labelled** as SE or SD. |
| Through the Valley 2506.07712 v2 (EMNLP 2025 per search snippet; venue not checked) | 9 **instruct** models, 0.5B–14B (Qwen2.5, Llama3.x, Gemma3-1B), full FT | DeepSeek-R1 (OpenR1-Math-220k) | 8k, 16k, 32k, 64k, 128k, 220k | Epochs 4/4/4/3/3/2 and batch 8 → 128 change with N; LR 5e-5 | "Long CoT Degradation": accuracy drops at 8k; Qwen2.5-14B recovers by 16k; 1.5B "slightly surpasses its baseline with 32k"; 0.5B and Gemma-3-1B never recover (14 → 11, 24 → 15). |
| Valley of Code Reasoning 2510.06101 v1 | Qwen2.5-7B-**Instruct**, Llama3.1-8B-**Instruct** (code, not math) | Reasoning-model traces | 1K, 10K, 30K | **Nested random subsets** (1K ⊂ 10K ⊂ 30K). 5 epochs. | Performance "first drops as data quantity increases, then it steadily increases". "correctness of outputs in training data makes no difference". |
| Teaching Reasoning w/o RL or Distillation 2507.09850 v3 | Qwen2.5-32B **base** (7B and 14B base also tried) | QwQ-32B-Preview, about 3.4–3.8K-token traces on a fixed 50 problems | 10 → 50 | Fixed LR 1e-5, no warm-up, batch 1,024 as stated (with N=20 this must involve packing or repetition; the paper doesn't say which) | 20 examples beat Qwen2.5-Math-72B-Instruct on Comp-Math-24-25: pass@1 72B-Instruct baseline 11.72 vs 32B-base after 20-example SFT 17.10; maj@64 16.14 vs 27.73. **7B and 14B base "not able to effectively enter reasoning mode"**. 50 incorrect-answer traces activated reasoning "to a comparable extent" as 50 correct ones. |
| Rethinking Generalization in Reasoning SFT 2604.06628 v2 | Qwen3-14B-**Base**, Qwen3-8B-Base | Qwen3-32B (DeepSeek-R1 also tried) | Fixed 640-step budget: 20k×8 epochs (batch 256) vs 2.5k×8 epochs (batch 32) vs 20k×1 epoch (batch 32) | Total steps held fixed | MATH500 95.1 / 94.9 / 92.9; AIME24 66.0 / 61.7 / 48.0. "repeated exposure was more effective than one-pass coverage". Benchmarks show a "dip-and-recovery" pattern over training. |
| Phi-4-Mini-Reasoning 2504.21233 v1 | Phi-4-Mini, 3.8B (an instruct-style model; card not checked) | DeepSeek-R1, about 10M rollouts on 1.6M questions | **Not an N sweep** | — | Naive small-data SFT *hurt*: MATH-500 went from 71.8 to 57.8 (+LIMO) and to 47.0 (+S1K). The full 4-stage recipe reaches 94.6. Distillation stages used LR 1e-5, 5 epochs, batch 128. |
| Yeo et al. 2502.03373 v1 | Llama-3.1-8B **base** | QwQ-32B-Preview (long) vs Qwen2.5-Math-72B-Instruct (short) | SFT tokens scaled via the rejection-sampling budget N per prompt (long CoT up to about 3.5B tokens; short CoT about 0.25B → 1.5B) | — | Long CoT reaches "over 70%" MATH-500 "and has yet to plateau even at 3.5B tokens"; short CoT "converges below 55%". |
| Small Models Struggle 2502.12143 | Instruct 0.5B–70B | (see Section 2) | **No N sweep** | — | Epochs 2–5 flat for long CoT (Section 2). |

### 5.1 Decoding precedent (MATH-500 / MATH evaluation settings)
| Work | Decoding / length cap / repeats |
|---|---|
| Small Models Struggle | greedy, 16k max tokens |
| OpenThoughts | T=0.7, top_p 1.0, 32,768 tokens; MATH500 "single pass" |
| NaturalThoughts | Qwen T=0.7, top-p 1.0; Llama T=0.6, top-p 0.95; 16,384 tokens; MATH-500 pass@1 averaged over 16 seeds |
| Phi-4-Mini-Reasoning | T=0.6, top_p 0.95, 32K; 3 runs |
| Through the Valley | T=0.6, top-p 0.95, 16,384 cap; k=4 samples for MATH500 |
| Yeo et al. | T=0.7, top-p 0.95, 16,384 |
| Sober Look | analysis runs T=0.8, top_p 0.9, 32,768; 3 seeds for MATH500; recommends tuning temperature per model |
| Li et al. 2502.07374 | UNVERIFIED for the main eval (Best-of-N used T=0.5, top-p 0.8) |
| Miller 2024 | do not lower temperature to cut variance |

Training-sequence-length warning from s1 (Appendix D.1): training with a 4,096 sequence length cut off 74% of training samples. That gave MATH500 90.0% with 5,324 average thinking tokens, vs 91.0% with 3,268 tokens at 32,768 and 0% cut off. Our ≤4,096-token filter avoids truncating training samples, but it shifts the length distribution of the training data. See Section 8.

### 5.2 LoRA-specific precedent (for the LoRA / QLoRA choice)
- **Thinking Machines, "LoRA Without Regret" (J. Schulman et al., 29 Sep 2025).** Source: https://thinkingmachines.ai/blog/lora/.
  - "For supervised fine-tuning on small-to-medium-sized instruction-tuning and reasoning datasets, LoRA performs the same as full fine-tuning."
  - "Optimal LR is 10 times higher for LoRA."
  - "LoRA performs better when applied to all weight matrices, especially MLP and MoE layers. Attention-only LoRA underperforms".
  - LoRA "is less tolerant of large batch sizes".
  - Their experiments used Llama 3 and Qwen3 models on Tulu3 and an OpenThoughts3 subset, sweeping the LR for every condition with a constant LR schedule.
- **Biderman et al. 2024, "LoRA Learns Less and Forgets Less" (arXiv 2405.09673).** In the standard low-rank settings, LoRA "substantially underperforms full finetuning" for code and math at about 100K instruction pairs and 20B continued-pretraining tokens. LoRA "better maintains the base model's performance on tasks outside the target domain".
- Li et al. 2502.07374 used LoRA LR 1e-4 vs full-FT LR 1e-5, and r=64 matched full SFT within about 1 point on MATH500 (Section 1.5). Small Models Struggle also used LoRA LR 1e-4 vs full-FT LR 1e-5.

### 5.3 Student-model facts
- Qwen3 Technical Report (arXiv 2505.09388 v1, Table 7): **Qwen3-4B-Base MATH = 54.10** (Section 3 lists "MATH (4-shot, CoT)"). GSM8K is 87.79. Comparison bases: Qwen2.5-3B-Base MATH 42.64 and Qwen2.5-7B-Base MATH 49.80.
  - **Whether this is the full MATH test or MATH-500 is UNVERIFIED.** Either way it is a few-shot number, not our zero-shot N=0 protocol.
  - The report also says "Qwen3-1.7B/4B/8B/14B/32B-Base achieve comparable performance to Qwen2.5-3B/7B/14B/32B/72B-Base".
- Pretraining confound (same report, Section 3): the "Reasoning Stage (S2)" increased "the proportion of STEM, coding, reasoning, and synthetic data" for about 5T tokens at sequence length 4,096. Qwen2.5-Math was used to generate synthetic math data. So Qwen3-4B-Base may already have seen reasoning-style text, which bears on how a "content-corrupted" control behaves.

---

## 6. Content-corruption precedent beyond Li et al.
- **2507.09850 (Section 5.1):** 50 incorrect-final-answer QwQ traces were about as effective as 50 correct ones on Qwen2.5-32B base. Removing the top-10 reasoning phrases (Section 5.2) also still activated reasoning.
- **Valley of Code (2510.06101):** correct-only vs incorrect-only 6K subsets made "no difference" for code distillation into 7–8B instruct models.
- **Beyond Semantics (arXiv 2505.13775 v4).** This is a different regime: "0.5B parameter Qwen models ... trained from scratch" on grid-maze shortest-path (A*) traces. Models trained on traces swapped between problems "achieve performance largely comparable to those trained on correct traces", and generalise better out of distribution. It is **not** LLM fine-tuning, so use it only as conceptual support.
- **None of these randomises numbers inside correct traces on a small base model at N≤1,000**, as far as this search found.

---

## 7. Novelty assessment (within this search budget: 5 web searches plus direct arXiv fetches)

**What already exists and is close:**
- Li et al. 2502.07374 already ran the content-vs-structure perturbations, including digit corruption at 20–100%. But:
  - the student was 32B-Instruct;
  - the training set was a fixed 4.6k samples, with no N crossed with perturbation;
  - training mode is unstated;
  - no error bars are reported.
- 2507.09850 already showed that tiny N (10–50) works on a **32B base** model. It also showed failure at 7B/14B base, and that correct and incorrect traces work comparably.
- LIMO and s1 already showed that about 400–1,000 samples suffice, but only for 32B instruct models.
- OpenThoughts, NaturalThoughts, Through the Valley and Valley of Code ran N sweeps on 0.5B–14B **instruct** students. Their smallest points are 0.3K (OpenThoughts), 1k (NaturalThoughts, Valley of Code) and 8k (Valley). They also changed epochs and batch size with N.

**What I did not find** (stated as "not found within this search budget", not as "first"): a study that crosses a **content-corruption control with N in the 100–1,000 range** on a **~4B base model** trained with **LoRA**, with MATH-500 and paired error bars.

**The priors point in opposite directions, which makes the question informative:**
- *Robustness prior.* Li et al. 2502.07374, 2507.09850 Section 5.1 and Valley of Code predict that content corruption up to about 70% costs little.
- *Small-model-failure prior.* Small Models Struggle (Δ<0 at ≤3B, worse for base models), Phi-4-Mini (LIMO/S1K degrade 3.8B), Through the Valley (degradation at the smallest N for ≤3B) and 2507.09850 (7B/14B base fail at N≤50) predict that small students with small N may get *worse* than N=0.
- *Inference, not a sourced fact:* the Qwen3 report says Qwen3-4B-Base scores comparably to Qwen2.5-7B-Base, but only on base-model benchmarks. That says nothing about learnability. Small Models Struggle's sign flip (Table 1: Qwen2.5-7B-Instruct Δ_Long = +1.7, 3B-Instruct −3.1) is for *instruct* students. The same paper reports a *larger* gap for base models (Takeaway 5). Benchmark comparability alone would put Qwen3-4B-Base near the threshold, but the base-vs-instruct finding pushes it toward the failure prior. Treat the outcome as genuinely open.

---

## 8. Implications for the protocol (recommendations, not findings)
1. **Pre-register the corruption spec.** State the unit (digit vs whole number), the rate (Li et al. found ≤70% mild and 100% catastrophic), whether only the reasoning segment is touched, and whether the final answer and `\boxed{}` are preserved. Consider two rates (e.g. 50% and 100%), or justify a single rate using Li et al.'s cliff.
2. **Keep everything except N fixed, or report what changed.** The precedents changed epochs and batch size with N, which confounds N with optimisation. Options:
   - **Nested random subsets** (as in Valley of Code) so N is not confounded with quality (unlike LIMO).
   - Either a fixed number of epochs, or a fixed number of optimiser steps with an extra matched-steps arm. Rethinking Generalization found that a matched step budget with repeated exposure beats one pass.
   - Precedent at N≤1K uses many epochs: OpenThoughts 13, NaturalThoughts 10, LIMO 15, s1 5. So "1 epoch at N=1000" is likely under-trained relative to the literature. Frame the epoch arm as an optimisation-sufficiency check. This fits with Section 2's finding that epochs barely mattered: Small Models Struggle B.4 tested only 2–5 epochs, never 1. The only direct 1-vs-many evidence found is Rethinking Generalization's matched-step result on Qwen3-14B-Base: 1 epoch gave AIME24 48.0 vs 61.7 for 8 epochs (MATH500 92.9 vs 94.9).
3. **Decontaminate ourselves.** Section 4 above: n-gram plus fuzzy check against MATH-500, with hit counts reported.
4. **Use one evaluation stack.** Run every cell, including N=0, on one fixed hardware and software stack with logged versions; Sober Look saw 6–8 points of cross-hardware variance. With the Mac lacking CUDA and vLLM, it is better to run all evaluation on a single CUDA box.
5. **Define the N=0 baseline precisely.** Fix the exact prompt and template, and zero-shot vs few-shot, for the base model. Qwen3's 54.10 is 4-shot and on an unverified split, so it is not directly comparable.
6. **Log truncation and length.** Record the truncation rate at the generation cap and the mean output length per cell. Precedent caps are 16k–32k tokens, and small-N SFT inflates length (Valley; Sober Look Fig. 8).
7. **Statistics.**
   - Unit of analysis: the question.
   - With K samples per question, use the per-question mean, a paired bootstrap over questions (10k resamples, as in s1) or a paired t-test/Wilcoxon (as in Sober Look). With greedy/K=1, McNemar (exact binomial on discordant pairs when discordant counts are small).
   - Report the paired difference, SE, 95% CI and the correlation (Miller Table 5).
   - Pre-register one primary contrast or apply Holm across contrasts.
   - Per-level results are exploratory, with Wilson or Bayesian intervals.
   - Run a small pilot to estimate ω² and σ² before fixing K.
8. **Training seeds.** If compute allows, use ≥2–3 seeds for the N=100 and N=300 cells, where variance is likely largest. Otherwise state "single training seed per cell" as an explicit limitation, citing Dodge et al. 2020.
9. **Temperature.** Choose between Miller's "fixed temperature" and Sober Look's "tune per model". Document the choice and keep it fixed across all N cells.

---

## 9. Sources and commands
- arXiv HTML: `curl -sL -A "Mozilla/5.0 (research-bot)" -o <id>.html https://arxiv.org/html/<id>`, then `python3 -I tools/h2t.py` and `grep`. IDs: 2502.07374 (+v1), 2502.12143, 2411.00640, 2502.03387, 2501.19393, 2506.04178, 2504.21233, 2507.01921, 2502.03373, 2411.15124, 2409.12122, 2005.14165, 2512.15489, 2504.16891, 2504.07086, 2503.01747, 2002.06305, 2506.07712, 2505.13775, 2507.09850, 2510.06101, 2604.06628, 2505.09388.
- arXiv abs pages for metadata or abstracts: 2502.07374, 2502.12143, 2411.00640, 2604.06628, 2510.06101, 2602.04118, 2508.09883, 2606.31048, 2511.19333, 2311.04850, 2405.09673.
- Dror et al. 2018: `curl -sL https://aclanthology.org/P18-1128.pdf` then `pdftotext -layout`.
- Hugging Face:
  - `https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4/raw/84d42ad0cb960f07f951b9baa9ed2b46a5a18c66/README.md`
  - `https://huggingface.co/datasets/nvidia/Nemotron-Math-v2/raw/main/README.md` (repo sha 8e793210e175b6406c752a870f585f62de98c0d3 per the HF API)
  - `https://huggingface.co/api/datasets/HuggingFaceH4/MATH-500`
  - `https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl`
- GitHub:
  - `raw.githubusercontent.com/huggingface/open-r1/main/{README.md,scripts/decontaminate.py}`
  - `raw.githubusercontent.com/openai/prm800k/main/README.md`
  - `raw.githubusercontent.com/NVIDIA/NeMo-Skills/main/docs/pipelines/decontamination.md`
  - `raw.githubusercontent.com/NVIDIA-NeMo/Skills/main/recipes/openmathreasoning/configs/problem_sdg/qwen-instruct.yaml`
  - `api.github.com/repos/NVIDIA-NeMo/Skills/git/trees/main?recursive=1` and `.../commits?path=...`
- Blog: https://thinkingmachines.ai/blog/lora/
- Web searches (5 used): Qwen3-4B-Base SFT scaling; small-model corrupted-trace SFT; Qwen3 base 1K long-CoT; LoRA plus 100/300/1000 sweep; "few hundred" plus randomized-numbers control. These surfaced 2506.07712, 2505.13775, 2510.06101, 2604.06628, 2602.04118, 2508.09883 and 2606.31048; each was then checked against arXiv directly.
- ILLUSTRATIVE calculations: `tools/power.py`. It reproduces Miller's worked example: n=198, K 1 → 10 gives 0.133 → 0.076, vs the paper's 13.2% → 7.5%.
