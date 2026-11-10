# Proposal draft: how much can a 4B model learn from DeepSeek-V4-Pro?

_Draft v2, 2026-11-05, Yihan. Both of us agreed on this direction on 2026-11-09. The course proposal as submitted is [proposal-one-pager.md](proposal-one-pager.md)._

_This is the alternative to [plan.md](plan.md) (cross-layer KV sharing), which [gate 1](../results/2026-11-05-gate1.md) and the [fine-tuning test](../results/2026-11-05-finetune-test-360m-mps.md) put in doubt._

_The exact procedure (data, training, evaluation, statistics, decision rules) is in [protocol-distillation.md](protocol-distillation.md). Where the two differ, the protocol's "Changes from proposal v2" list explains why._

_v2 changes:_
- _Short solutions only (≤ 4,096 tokens), and the CoT subset only._
- _At most 1,000 examples._
- _GSM8K is now a bonus._
- _New content-corrupted control group._
- _Explicit style-vs-ability test._
- _Smaller compute estimate._

## In one paragraph

We teach Qwen3-4B-Base with short math solutions written by DeepSeek-V4-Pro. Only two things change between runs: how many examples the student sees, and how many times. Then we plot the MATH-500 score against the amount of distillation. Earlier work found that small models trained on a small amount of long reasoning can get *worse*, so we look for where the curve dips and where it recovers. A control trained on solutions with corrupted content but intact structure tells us whether the student learns problem-solving or just the teacher's style.

## Research questions and predictions

1. **Amount:** how does MATH-500 accuracy change with the number of distilled examples N (0, 100, 300, 1,000)?
2. **Repetition:** at N = 1,000, does 3 epochs beat 1 epoch?
3. **Ability vs style:**
   - Do style markers (output length, reflection words) reach the teacher's level before accuracy does?
   - How much of the gain survives when the solutions' content is corrupted but their structure is kept?

Predictions (to be committed with a date in `predictions/` before any training run):

- All comparisons are **paired** on the same 500 MATH-500 problems, with bootstrap 95% intervals on the difference. "Above" or "below" means the whole interval is on that side of zero.
- **P1, early dip:** N100 − B0 is below zero. The student copies the reasoning format before it can use it.
- **P2, recovery:** N1k − B0 is above zero.
- **P3, style first:** on a 0-to-1 scale between B0 and the teacher's data, the style markers pass 0.8 at a smaller N than accuracy does.
- **P4, repetition:** N1k (3 epochs) − E1 (1 epoch) is above zero.
- **P5, structure over content:** N1k − C1k is small: its interval includes zero, or stays within a third of N1k − B0.
  - This follows the finding that perturbing content in long chain-of-thought matters little while breaking structure matters a lot ([Li et al. 2025, *Structure, not content*](https://arxiv.org/abs/2502.07374)).
  - If it holds for a 4B student too, much of what distillation transfers is format and procedure, not the teacher's specific steps.
- P3 and P5 are only read if P2 holds. If N1k barely beats B0, there is no gain to split, and we report that instead.

These are predictions, not conclusions. A refuted prediction is reported as refuted.

## Why this is worth doing

- **The learnability gap.** [*Small Models Struggle to Learn from Strong Reasoners*](https://arxiv.org/abs/2502.12143) (Li et al., [ICML 2025 AI for Math workshop poster](https://icml.cc/virtual/2025/52467)) found that models of 3B parameters or fewer do not consistently benefit from long chain-of-thought distillation, and that mixing long and short reasoning helps.
  - Their students are Qwen2.5 (0.5B–32B) and Llama (1B–70B) Instruct models, trained on the 7.5k MATH prompts.
  - As far as we read, they vary epochs and learning rate but not the number of training examples.
- **Small curated sets can hurt.** In the [Phi-4-Mini-Reasoning paper](https://arxiv.org/html/2504.21233v1) (Table 1), fine-tuning Phi-4-Mini on LIMO or S1K drops MATH-500 from 71.8 to 57.8 and 47.0.
- **Large distillation works.** [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) reaches 83.9 on MATH-500 after fine-tuning on 800k samples curated with DeepSeek-R1.
- **Structure vs content.** [Li et al. 2025](https://arxiv.org/abs/2502.07374) showed this on a 32B student with a DeepSeek-R1 teacher; we test it at 4B with a 2026 teacher.
- **The gap we fill.** We did not find the following measured:
  - the curve between those ends (one teacher, one student, only N changing);
  - a 2026 teacher with a base 4B student;
  - the gain split into style and ability.

  This rests on a handful of searches, not a literature review. We search more before the proposal claims a gap.

**Course category:** a scaled-down replication of Li et al. (learnability gap), extended with a data-amount curve and a style/ability breakdown.
- Open question: the course lists ACL / EMNLP / NAACL / NeurIPS papers for replication, and the learnability-gap paper is an ICML *workshop* paper. Check the Ed post.
- If it doesn't count, frame the project as "evaluating LLMs" instead.

## Data

One teacher, one dataset: [nvidia/Nemotron-SFT-Math-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4). Per its card:

- 545,431 samples and 6.31B tokens, about 11.6k tokens per sample on average.
- The samples come in two subsets:
  - **COT** (285,516): plain chain-of-thought;
  - **TIR** (259,915): tool-integrated reasoning.
- Solutions were generated by DeepSeek-V4-Pro (High mode).
- Problems come from AoPS and Math StackExchange. Trivially solvable problems and proof-style questions were filtered out.
- Final answers were checked against reference answers, and only matching samples were kept.
- The card says the problems were decontaminated against public benchmarks.
- License: CC BY 4.0 for AoPS-derived samples, CC BY-SA 4.0 for the Math StackExchange ones. Fine for coursework, with attribution.

Preparation:
1. Use the **COT subset only**. TIR solutions call a code tool that our student won't have at test time.
2. Keep problems with a single checkable final answer (`\boxed{}`).
3. **Keep only samples of ≤ 4,096 tokens** (prompt + solution).
   - At an average of 11.6k tokens, this keeps a minority of the data. Week 1 measures what share, by difficulty and source.
   - **This filter is a bias we report:** short solutions tend to belong to easier problems. So our curve describes distillation of short reasoning, not of the teacher's full behaviour.
   - Li et al. suggest short traces suit small students anyway.
4. Run our own decontamination: 13-gram overlap against the MATH-500 test set, and drop matches. Don't rely on the card alone.
5. Shuffle once with a fixed seed and take nested subsets (the first 100, 300 and 1,000), so curve points differ only in N.
6. **Content-corrupted copy** of the 1,000-example set, for the control group:
   - inside the reasoning, replace 50% of the numbers with random numbers of the same length;
   - keep every step, its order, the reflection words and the final answer line.

   This corrupts *content*. Shuffling the *steps* would be a structural perturbation, which Li et al. found does hurt. A step-shuffled control (S1k) is an optional extra, at the cost of one more training run.

Not used:
- the Jackrong repackaging (about half of it is 30k–40k-token proof-grading tasks);
- the V4-Flash and V4.1-Flash sets (different teachers);
- anything generated by Claude.

## Student and groups

Student: [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base), 4.0B parameters, Apache-2.0.
- Its own report gives it 54.10 on MATH (4-shot CoT) and 87.79 on GSM8K ([Qwen3 technical report](https://arxiv.org/abs/2505.09388), Table 7).
- That leaves room on MATH and little on GSM8K.
- Its pretraining already included synthetic STEM and reasoning data (Qwen3 report, Section 3.1, stage 2), though the report doesn't describe long chain-of-thought data there. So early gains may partly be the student *recalling* a familiar format rather than learning something new, which is one more reason for the C1k control.

Training:
- **Method:** LoRA (rank 64, all linear layers), bf16, gradient checkpointing, loss on the solution only.
- **Learning rate:** 1e-4 with cosine decay and 3% warmup.
- **Controls:** the same template, data order and seed for every group, except where stated.
- **Tooling:** [Unsloth](https://github.com/unslothai/unsloth) (QLoRA, chunked cross-entropy).
  - Qwen3's ~152k-token vocabulary makes the logits tensor several GB for a long sequence.
  - Chunked loss plus the 4,096-token cap is what makes a 12 GB 3060 workable.
- **Limitation:** full fine-tuning of a 4B model doesn't fit our hardware. LoRA's own ceiling is a limitation we report.

| Group | Training data | N | Epochs | Seeds | Purpose |
|---|---|---|---|---|---|
| B0 | none (base, 4-shot) | 0 | – | – | floor |
| N100 | clean | 100 | 3 | 1 | early dip? |
| N300 | clean | 300 | 3 | 2 | early dip, noise check |
| N1k | clean | 1,000 | 3 | 1 | recovery? |
| E1 | clean | 1,000 | 1 | 1 | repetition axis |
| C1k | content-corrupted | 1,000 | 3 | 1 | ability vs style |
| Ref | none (Qwen3-4B official, thinking mode) | – | – | – | what a full post-training pipeline reaches |
| Bonus | clean | 3,000; and Qwen3-1.7B-Base at 300 and 1,000 | 3 | 1 | longer curve; size axis across the 3B line |

## Evaluation

- **Benchmark:** MATH-500 (all 500 problems). GSM8K is a bonus only: the base model already scores 87.79 there, which leaves little room to show a gain.
- **Generation:**
  - vLLM, temperature 0.6, top-p 0.95, one sample per problem (pass@1);
  - up to 8,192 new tokens for students;
  - Ref (thinking mode) gets up to 32,768 tokens, or its score is reported as capped.
- **Prompts:**
  - B0 gets a 4-shot prompt in the same `\boxed{}` answer format. The 4 examples are drawn from the training pool, never from the test set.
  - Without the shots, a base model often doesn't answer in a scorable format, and the N = 0 point would be unfairly low.
  - The Qwen3 report's 54.10 (4-shot CoT) is a sanity anchor for B0.
  - Trained groups are zero-shot with the training template.
- **Same setup for every point:** every checkpoint is evaluated on the same GPU type and dtype.
  - A T4 has no bf16, so it would run Qwen3-4B in fp16.
  - Week 1 compares fp16 on a T4 with bf16 on the 3060 on about 50 problems before choosing.
- **Scoring:** answer equivalence with [math-verify](https://github.com/huggingface/Math-Verify), with bootstrap 95% intervals (about ±4 points at 500 problems).
- **Style markers per output:**
  - length in tokens;
  - reflection words per 1,000 tokens ("wait", "hmm", "let me check", "alternatively", "verify");
  - share that hit the length limit;
  - share ending with a `\boxed{}` answer;
  - 4-gram repetition rate.

  The teacher's level of each marker is measured on the training solutions themselves.
- **Style-vs-ability test (P3):**
  - Rescale each marker and accuracy to 0 at B0 and 1 at the clean N1k (accuracy) or the teacher's level (markers).
  - Report the smallest N at which each crosses 0.8.

How to read the results:
- Accuracy dips at N100–N300 while the markers are already near the teacher's level → the student learned the format before the skill (P1, P3).
- C1k close to N1k → the gain comes mostly from structure, not the teacher's specific content (P5).
- C1k close to B0 → the content matters.
- N1k still well below Ref → a ceiling from capacity, LoRA, data amount or the length cap. The bonus groups help tell these apart.

## Compute and time

Order-of-magnitude guesses, not measurements.

| Work | Amount | Guess |
|---|---|---|
| Training | 9,100 example-epochs × ≤ 4k tokens ≈ 25M tokens | 15–30 h on the 3060, at a guessed 250–500 tokens/s |
| Evaluation | 8 checkpoints (B0, Ref, N100, N300 ×2, N1k, E1, C1k) × 500 problems × 2k–4k tokens ≈ 8–16M generated tokens | 2–9 h with vLLM, at a guessed 500–1,500 tokens/s; Ref takes longer |

The training figure is N100 ×3 + N300 ×3 ×2 seeds + N1k ×3 + E1 + C1k ×3.

Machines:
- **Emily's lab RTX 3060 (12 GB):** training with Unsloth. Needs WSL2 or Linux.
- **Yihan's Mac Studio (M5 Max, 36 GB):** data preparation and analysis.
  - A 360M model trained there at about 1.9k tokens/s. 4B is unmeasured.
  - vLLM doesn't run there.
- **Kaggle T4 ×2:** evaluation with vLLM (check the weekly quota).
- **Colab T4:** spare. Free sessions have time limits, so runs must checkpoint and resume.

Week 1 measures both speeds. Gate 1 then confirms the group list.

## Roles and schedule

Suggested split (can swap). The two lines hand off only through checkpoint paths.

| Line | Suggested owner | Work |
|---|---|---|
| Data + evaluation | Yihan | COT filtering, length cap, decontamination, nested subsets, corrupted copy, vLLM eval harness, style markers, B0 and Ref runs |
| Training | Emily | 3060 environment (WSL2 + Unsloth), LoRA pipeline, all training runs, training curves |
| Predictions + report | Both | Predictions committed before week 2; each writes their own line's methods and results |

```mermaid
gantt
    title Four weeks with a gate at the end of each
    dateFormat YYYY-MM-DD
    axisFormat %m/%d
    section Decide
    Direction agreed                 :milestone, m0, 2026-11-07, 0d
    Proposal due                     :milestone, m1, 2026-11-09, 0d
    section Week 1 data and pipeline
    Filter and cap and decontaminate :a1, 2026-11-09, 7d
    Eval harness and B0 and Ref      :a2, 2026-11-09, 7d
    Unsloth pipeline and 4B speed    :a3, 2026-11-09, 7d
    Gate 1                           :milestone, g1, 2026-11-15, 0d
    section Week 2 main curve
    Train N100 and N300 and N1k      :b1, 2026-11-16, 7d
    Evaluate each checkpoint         :b2, 2026-11-16, 7d
    Gate 2                           :milestone, g2, 2026-11-22, 0d
    section Week 3 controls
    E1 and C1k and second seed       :c1, 2026-11-23, 7d
    Style markers vs accuracy        :c2, 2026-11-23, 7d
    Gate 3                           :milestone, g3, 2026-11-29, 0d
    section Week 4 write-up
    Figures and report               :d1, 2026-11-30, 7d
    First draft                      :milestone, m2, 2026-12-09, 0d
```

Gates (each must pass before the next stage):
1. **11/15:** the following are done:
   - the eval harness works, and B0 is within about ±10 points of the reported 54. That figure is for full MATH with Qwen's own eval stack, so it is a sanity check, not a target; outside that range, check the harness;
   - Ref is scored;
   - the data is filtered, capped and decontaminated, with at least 1,000 samples left;
   - both speeds are measured;
   - the eval GPU and dtype are fixed.

   If not:
   - raise the cap to 6,144 tokens, or make Qwen3-1.7B the main student;
   - if the 3060 environment is still stuck, move training to Kaggle or a rented GPU.
2. **11/22:** N1k beats B0 on MATH-500.
   - If not, check the training setup (learning rate, template, cap) before reading the curve.
3. **11/29:** the main curve, E1 and C1k are complete.
   - If not, cut scope in the order below.

The first draft is targeted for 12/9, so that it can be submitted before 12/12 (Yihan leaves New York 12/13). The final deadline still needs confirming.

## Risks and cut order

| Risk | Response |
|---|---|
| The 4,096-token cap leaves too few or only trivial problems | Report the share kept by difficulty; raise the cap to 6,144 with Unsloth if memory allows |
| 4B training or eval is much slower than guessed | Drop the second seed and E1; evaluate on a stratified 250-problem MATH-500 subset |
| Contamination found | Drop matched problems; report the count |
| The base model fails the answer format even with 4 shots | Fix the prompt on dev problems from the training pool before gate 1, never on test problems |
| LoRA caps learning | Report it; the 1.7B bonus gives a second point |

Cut order when short on time: bonus groups → second seed → E1. Never cut: B0, N100, N300, N1k, C1k, the style markers and the predictions.

## Open questions

- [x] Emily agrees to switch to this direction (agreed 11/9)
- [x] Proposal format and deadline: taken from the Gradescope template. The one-pager anchors on two EMNLP 2025 papers, so the workshop-paper question no longer matters
- [ ] The lab 3060 can run WSL2 + Unsloth + vLLM, or a cloud GPU budget is set
- [ ] Share of COT samples within 4,096 tokens, and their difficulty mix
- [ ] A broader literature search on distillation data-size curves for small models
- [ ] Kaggle's weekly GPU quota

## References

- Li et al., [Small Models Struggle to Learn from Strong Reasoners](https://arxiv.org/abs/2502.12143), ICML 2025 AI for Math workshop
- Li et al., [LLMs Can Easily Learn to Reason from Demonstrations: Structure, not content, is what matters!](https://arxiv.org/abs/2502.07374), 2025
- Microsoft, [Phi-4-Mini-Reasoning](https://arxiv.org/abs/2504.21233), Table 1
- DeepSeek, [DeepSeek-R1-Distill-Qwen-1.5B model card](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
- Qwen, [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388), Table 7
- NVIDIA, [Nemotron-SFT-Math-v4 dataset card](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4)
- Qwen, [Qwen3-4B-Base model card](https://huggingface.co/Qwen/Qwen3-4B-Base)
- [Unsloth](https://github.com/unslothai/unsloth); Hugging Face, [Math-Verify](https://github.com/huggingface/Math-Verify)
