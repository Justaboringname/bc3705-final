# Plan: what does cross-layer KV sharing lose?

_Written 2026-11-05 by Yihan Zhu. Supersedes the 2026-11-01 plan (the DeepSeek API / three-track version), which is kept in git history._

> **Status (updated 2026-11-05):** **gate 1 did not pass** — the original SmolLM2-360M gets 0.3–0.4 on two-hop (chance 0.25) and order ① is not better than order ②, so the core prediction below has no basis on the original model. See [results/2026-11-05-gate1.md](../results/2026-11-05-gate1.md). The proposal is due 2026-11-09; the direction (fine-tune every group on the task first, or fall back to the default project with a cross-lingual extension) must be decided by 2026-11-07. The rest of this document is the plan as written before gate 1 and has not been revised.

## One-line plan

Take one base model, SmolLM2-360M, and convert it into several cross-layer KV-sharing architectures. Give every variant the same continued training (same data, same steps). Then compare what they lose on long-context retrieval and two-hop reasoning, and explain why with interpretability tools. The team is now two people, and the scope has been cut for two.

An analogy: a 32-floor office building processing one long document.

- **Original (decoder-only):** every floor reads the document itself and keeps its own notes (each layer has its own KV).
- **YOCO / CED style:** only the bottom 16 floors read the document. The top 16 floors never read it; they only look up the notes floor 16 hands up.
- **What goes missing:** the top floors used to do a "second pass" on every line of the document. After the conversion that pass is gone. The question position at the end can still look things up across the top floors.

**Research question:** what is missing from floor 16's notes, and which kinds of reasoning fail because of it?

## Replication anchor and course category

Course category: a scaled-down replication of a NAACL 2025 paper, extended to retrieval and interpretability.

Anchor paper: [Wu, Wu & Tu, A Systematic Study of Cross-Layer KV Sharing for Efficient LLM Inference](https://arxiv.org/abs/2410.14442), NAACL 2025 main conference, code at [whyNLP/LCKV](https://github.com/whyNLP/LCKV).

- It unifies YOCO, CLA and LCKV in one framework: YOCO is "pizza-bottom" and CLA is "lasagna-bottom".
- Its main experiments train 110M and 1.1B models from scratch; Appendix D converts existing TinyLlama weights.
- It measures only perplexity and LM-harness commonsense tasks, not retrieval or long context. That gap is our extension.

Replication target: test whether the paper's finding, that bottom-type configurations halve the KV cache with little loss, holds when converting an existing model.

DeepSeek-V4.1-Flash appears only in the introduction, as motivation that industry already uses similar structures. The claim that its decoder takes KV directly from the encoder output comes only from secondhand blogs; the [paper's abstract](https://arxiv.org/abs/2609.19969) doesn't say so, so the report does not cite it as fact.

## Experimental groups

Four required groups, all from the same SmolLM2-360M checkpoint, with the same data, steps and seed.

| Group | What it is | Rules out |
|---|---|---|
| A0 | Original, no training | Reference |
| A1 | Original + the same continued training | "It just trained a bit longer" |
| A2 | YOCO style: the top half sees only layer 16's notes | (main subject) |
| A3 | CLA: adjacent layer pairs share one set of notes; cache also halved | "It just has less cache" |

If A3 doesn't drop and A2 does, the problem is "upper layers can only see the middle layer," not "less cache."

**Bonus (if time allows):**
- A4: split point at layer 8 / layer 24.
- A second random seed for A2 and A3.
- The teammate's original nanoGPT from-scratch training, as a scaled-down replication of the paper's main experiment.

**Not doing:** the paper's top / middle configurations. They need iterative multi-pass training and slow prefill, which the 3060 can't handle. No sliding-window attention in the bottom half either.

**Continued-training rules (if any is broken, the controls fail):**
1. Plain language-model loss on a fixed corpus. No distillation to A0: otherwise A1 just equals A0 and the control is empty.
2. Training sequence length covers the test lengths. Otherwise a long-context drop can't be told apart between "the notes are missing something" and "the new projections never saw long inputs."
3. New KV projections start from LCKV's built-in "copy weights" initialization; the averaging method in `convert_pretrained.py` is the fallback.
4. Confirm each group's `layer_types` string against the code in week 1.

## Tasks and pre-registered predictions

The core comparison is two orders of the two-hop task: we predict A2 drops on order ① and roughly holds on order ②. All tasks are synthesized locally (RULER style) with adjustable difficulty. Required lengths 1K / 2K / 4K, 8K as a bonus. The number of items is set in week 1 from inference speed.

1. **Single-needle retrieval:** basic check.
2. **Two-hop variable tracking, two orders:**
   - Order ① "B=5 … A=B … A=?": when the model reads A=B it has already seen B=5. The original's upper layers can write "A=5" right at that line; after conversion this step can only happen in the bottom 16 layers. **Prediction: A2 drops.**
   - Order ② "A=B … B=5 … A=?": when the model reads A=B it doesn't yet know B. Both architectures can only do both hops from the question position. **Prediction: roughly no drop.**
3. **Verbatim copy of random strings** (bonus).
4. **Replication part:** perplexity + an LM-harness subset (e.g. HellaSwag, ARC-Easy, PIQA).

How to read the results:
- ① drops, ② doesn't → evidence that the middle-layer notes lack the upper layers' second pass.
- A3 (CLA) doesn't drop on ① → rules out "just less cache."
- Both drop, or neither drops → the prediction is refuted; it still goes into the report.

These are predictions to test, not conclusions. In order ②, the model might also write "A=5" backwards at the B=5 line, so ② may not hold up completely.

## Interpretability

Write predictions on the original model first, then run the conversions; afterwards, explain how the converted model compensates.

**Pre-registered predictions** (done before the conversions, committed to [`predictions/`](../predictions/) with a date):
- On A0, use probing / logit lens to find the layer from which the value "5" becomes readable at the A=B position in order ①.
- If it only appears after layer 16 → predict A2 drops on ①. If it appears before layer 24, the bonus "split at 24" group should not drop.

**Post-hoc explanation:**
- Activation patching: swap activations between A0 and A2 to locate which layers do the two hops after conversion.
- Attention analysis: check whether A2 moves the compositional reasoning to the question position.

Main figure: readability of the value "5" at each layer, layer on the x-axis, a vertical line at the split point.

## Roles

Split into a training line and an evaluation line that hand off only through checkpoint paths, so they run in parallel. Suggestion: Emily takes training, since the original plan was Emily's training plan and Emily knows the lab machine better. The two can swap.

| Line | Suggested owner | Work | Deliverables |
|---|---|---|---|
| Training | Emily | WSL2 / Linux environment, LCKV code, A1–A3 conversion and continued training, 135M throughput smoke test | Checkpoints for each group, training curves |
| Evaluation | Yihan | Synthetic task generators, A0 ceiling check, evaluation of all groups, perplexity / LM-harness | Results tables and main figure |
| Interpretability | Yihan leads, Emily helps | Pre-registered probing predictions, activation patching, attention analysis | Prediction record, layer-wise figures |
| Report | Both | Each writes methods and results for their own line; introduction and discussion together | Final report, one-pager |

In week 1 the evaluation line gets the full pipeline working on A0 without waiting for training. Sync at least once a week and use the gates below to decide whether to move on.

## Timeline and gates

Four weeks; each week ends with a gate that must pass before the next stage. Compress the whole schedule once the deadline on Ed is confirmed.

| Week | Training line | Evaluation / interpretability line |
|---|---|---|
| **1 · Environment and ceiling check** | Get LCKV running on WSL2 / Linux; smoke-test on 135M and measure tokens/s | Write the synthetic task generators; A0 ceiling check; pre-registered probing, predictions written down |
| **Gate 1 (the critical one):** does the original get near-perfect two-hop? Does the environment work? | | If not → shorten lengths, or fine-tune all groups on the task first; if the environment is still stuck → move to a cloud GPU |
| **2 · Conversion and continued training** | A1–A3 continued training: same data, same steps, LM loss, sequence length covers test lengths | Run A0 perplexity / LM-harness baselines; hook up A1's early checkpoints |
| **Gate 2:** is A2's and A3's perplexity close to A1's? | | If not → add a step of training and re-evaluate; never draw conclusions from undertrained models |
| **3 · Evaluation and interpretability** | (support) | All groups: single-needle retrieval + both two-hop orders at 1K / 2K / 4K. Interpretability: activation patching, attention analysis; bonus groups if there is room |
| **Gate 3:** are the core results complete? | | If not → cut scope in the order under [Risks](#risks-and-cut-order); A0–A3 and both orders are always kept |
| **4 · Report and figures** | Each person writes methods and results for their line; introduction and discussion together | Main figures: two-hop accuracy × length × group; readability of "5" at each layer |

Gate 1 matters most: if the original model can't do two-hop, there is nothing to lose and every later comparison is meaningless.

## Compute and environment

Base model SmolLM2-360M, because the LCKV code supports only the Llama architecture (Qwen3 won't work), and a 3060 12 GB should fit full-parameter training.

- **Model:** the [official config](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/raw/main/config.json) is Llama architecture, 32 layers, 15 attention heads / 5 KV heads, 8192 context, vocabulary 49152. The usable context may be shorter; the ceiling check decides.
- **Memory:** bf16 + gradient checkpointing, batch 1 + gradient accumulation. Expected to fit; not measured yet.
- **Speed:** smoke-test on SmolLM2-135M first, measure tokens/s, then set the training budget per group. Rough guess: tens of millions of tokens per group take a few hours. Estimate only.
- **Environment:** LCKV needs flash-attn and nvcc, and the lab machine runs Windows. Use WSL2 or Linux; if it still doesn't work by the end of week 1, rent a cloud GPU.
- **Tracking:** this private GitHub repo + wandb, as in the original plan.

## Risks and cut order

When short on time, cut in this order: 8K length → copy task → second seed → split points 8 / 24 → activation patching. A0–A3, both two-hop orders and the pre-registered probing are always kept.

| Risk | Response |
|---|---|
| The original can't do two-hop, so there is nothing to lose | Shorten lengths, or fine-tune all groups on the task with the same data first |
| Continued training isn't enough and every converted group breaks | Watch the loss curves; A2's perplexity should be close to A1's; if not, add a step of training |
| flash-attn won't install on Windows | WSL2; still stuck at the end of week 1 → cloud GPU |
| 360M training is too slow | Fewer tokens per group, or run the full set on 135M first |

Responses to the teammate's three objections:
- **Attribution:** the only variable is how KV is shared; A1 rules out extra training, A3 rules out less cache.
- **Null results:** difficulty is adjustable; the two orders make different predictions; no drop is itself a finding.
- **External dependencies:** everything is local, no APIs.

## Open questions

The deadline and the one-pager format are not confirmed; they decide whether the four-week plan gets compressed.

- [ ] Read Nick Deas's 11/3 Ed post [Final Project One Pager Details](https://edstem.org/us/courses/106696/discussion/8477484); confirm the deadline and format (update 2026-11-05: proposal due 2026-11-09; final deadline still to confirm)
- [ ] Decide the direction after gate 1 failed, by 2026-11-07 (see [results/2026-11-05-gate1.md](../results/2026-11-05-gate1.md#next-step))
- [ ] Confirm roles: who takes training, who takes evaluation
- [ ] Confirm whether the lab 3060 can run WSL2 + flash-attn, or set a cloud GPU budget
- [ ] Confirm the teammate agrees to drop the DeepSeek API direction and make nanoGPT from-scratch training a bonus

## References

- [Wu, Wu & Tu, A Systematic Study of Cross-Layer KV Sharing for Efficient LLM Inference (NAACL 2025)](https://arxiv.org/abs/2410.14442)
- [whyNLP/LCKV code](https://github.com/whyNLP/LCKV)
- [SmolLM2-360M official config](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/raw/main/config.json)
- [ECHO-LLaMA (arXiv 2505.17331), converting LLaMA to cross-layer shared KV](https://arxiv.org/abs/2505.17331)
- [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression (arXiv 2609.19969)](https://arxiv.org/abs/2609.19969)

Related work also includes YOCO (NeurIPS 2024) and SwiftKV; add formal citations when writing the report.
