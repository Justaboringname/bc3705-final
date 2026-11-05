# Plan: does saving memory make the model make things up more?

_Plan v2, written 2026-11-01. Moved into the repo 2026-11-05._

> **Status:** this is a plan. No experiments have run. Every cost, runtime and sample size is an estimate. Not yet confirmed: the deadline, whether the instructor accepts a combined project, and university GPU access.
>
> **Team change (2026-11-05):** the team is now two people, Cooper and Emily. Track B (Llama + kvpress, HalluKV replication) has no owner. The core scope below assumed three people (shared harness + Track A + Track B, with Track C as a bonus), so it has to be re-decided before the 11/14 freeze.

## The question

Long-context models save money by compressing the KV cache, the stored memory a model keeps after reading the context and then looks up repeatedly. We test whether this saving makes the model more likely to make up answers, and at what context length problems start.

DeepSeek-V4.1-Flash-1017 ("1017") is 510 GB, too big for us to run, so we measure its real behavior through the API. We tune compression itself on Llama and on small models we train.

Each track can be delivered on its own. If one fails, the others still go into the paper.

ACL 2026 HalluKV measured hallucination scores rising up to 3.36× under strong compression on 7–8B models. It tested direct KV deletion on summarization. Our search (a dozen or so queries, not a systematic review) found no controlled hallucination measurements for CED, sparse retrieval, FP4 or replay.

### What we can and cannot claim

| We can write | We cannot write |
|---|---|
| How 1017, as a deployed system, changes in hallucination and wrong answers with length | "CED or compression raised 1017's hallucination rate" |
| The causal interaction of compression budget and length on Llama | Any transfer of small-model size or direction to 1017 |
| Whether CED and FP4 can produce a given failure mode in small models | |
| Behavioral differences between 1017 and Opus 5.5 | |
| With compute: the effect of the replay switch in that implementation | |

1017 has no uncompressed version of the same weights, and the API has no compression switch, so no result supports the right-hand claim.

### Where 1017's 890 bytes per token go

| Part | Bytes per token |
|---|---|
| Encoder main KV | 432 |
| Decoder main KV | 288 |
| Indexer | 170 |
| **Total** | **890** |

Computed from the official config; matches the technical report. The decoder has a single global KV, so the last 20 layers all read the layer-20 representation.

## Team

Each person spends about 12–15 hours a week (estimate).

| Person | Machine | Owns | Delivers |
|---|---|---|---|
| Cooper | M5 Max 36 GB, Claude Max | Shared evaluation harness; Track A (1017 via API); Opus 5.5 reference line; pre-registration and overall statistics; contact with instructor and HPC | Open-source evaluation harness, 1017 length curves, run-boundary table |
| _unassigned_ (was Olivia) | needs ≥24 GB VRAM | Track B: real compression sweep on Llama; modify kvpress to randomize evidence keep/evict; scaled-down HalluKV replication; human labeling and judge calibration | Compression budget × length causal results, ACL paper replication report |
| Emily | RTX 3060 12 GB | Track C: CED in nanoGPT; FP4 QAT; 24 training runs; memory heatmaps and memory surgery | Small-model ablation results and interpretability demo |

Original cross-checks (three-person version): Emily reviews Cooper's scorer, Cooper reviews Track B's configs and logs, Track B's owner recomputes Emily's statistics. The tracks share only the scoring rules and item specs; their run environments are independent. **Re-pair once the team is settled.**

## Benchmarks

Headline results use public, established benchmarks scored by script, not by people. Humans only spot-check script errors. Most existing benchmarks cannot separate "says I don't know" from "makes something up", so each context is also asked a no-answer version. MMNeedle (NAACL 2025) is the precedent.

| Benchmark | Source | Tests | Length | License | Our use |
|---|---|---|---|---|---|
| OpenAI MRCR | OpenAI; the DeepSeek V4 report uses it to compare with Claude and Gemini | Find the k-th of several similar items in a long conversation | 4K–1M, 100 items per bin | MIT | Track A main; Track B up to 32K |
| RULERv2 | NVIDIA, NeurIPS 2025 workshop | Multi-key retrieval and QA | 8K–1M | Apache-2.0 | Track A main; Track B up to 32K |
| LongBench v2 | ACL 2025; used by the V4 and V4.1 reports | 503 real long-document multiple-choice questions | 8K–2M words | Apache-2.0 | Track A sample check, not for hallucination |
| NoLiMa | ICML 2025 | Finding evidence with no literal overlap with the question | 250–32K, appendix to 128K | Adobe Research, OK for teaching/research | Track A small sample |
| BABILong | NeurIPS 2024 | Multi-step reasoning in long text | up to 10M | Code Apache-2.0, data unlabeled | Track A small sample; Track C training and test |
| MultiNews | LongBench v1, used by HalluKV | Hallucination in long-document summaries | ~2K words average | to check | Track B replication |
| LongMemEval | ICLR 2025 | Real long-conversation memory, includes 30 no-answer items | ~115K / 1.5M | MIT | If time allows; direction only |

- **SWE-Bench Pro is not a main benchmark.** It is an established coding-agent benchmark (ICML 2026, 642 public items), but it tests code repair, its context length cannot be controlled, and it has no hallucination labels. If time allows, its HARD-51 subset can serve as a real-task check.
- CorpusQA: no public repo or license found, not used. RIKER is the closest match to hallucination-vs-length but is a preprint with no stated item license; methods reference only.

## Shared rules (all tracks)

These decide whether results are interpretable. **Freeze on 11/14; no changes after.** Details in [`shared/README.md`](../shared/README.md).

| Rule | How | Why |
|---|---|---|
| Official items first | Headline results use official items and scoring, e.g. MRCR's SequenceMatcher similarity | Comparable with published numbers |
| No-answer twin | Ask the same context twice: once the official question, once about something absent. MRCR: ask for a k beyond the real count. RULERv2: ask for a key that was never inserted | Seeing both hits and false alarms separates bad memory from making things up |
| Five-category scoring | Report the official score, then classify into correct, abstain, misattribution, fabrication, invalid. Definitions follow SimpleQA and AbstentionBench | Lower accuracy is not the same as hallucination; we need to see where errors go |
| Script scoring | MRCR: compare output against every item in the conversation. RULERv2: compare with the registered value. Badly formatted outputs go to human review | Fully scripted; no LLM grading, no whole-text matching |
| Mechanism probe | Small sample from the RULERv2 generator: lengthen only by adding text at the front, keeping evidence-to-end distance fixed at `64 / 320 / 4K / 64K` | Official items confound length and evidence position; this separates them |
| Instructions after the document | Answer format fixed at the end; score only the final answer; save the reasoning | Rules out the model simply forgetting the instruction |
| Stratified human audit | At least 100 per category, all hallucination samples, auditors blind to condition | Overall agreement can hide errors in the main category |

## Tracks

### Track A — evaluate the real 1017 (main experiment; LLM evaluation)

Official API, `deepseek-flash`. Log the date and the returned `model` field on every call, because the alias may later point to a new version.

| Item | Setting |
|---|---|
| Main benchmarks | MRCR 2- and 8-needle, five bins `4K–128K`, 100 items per bin. RULERv2 at `8K / 32K / 128K`, 6 tasks, 50 items each |
| Thinking setting | `none` for mechanism, `high` for deployment. `high` runs only `8K–16K` and `64K–128K` |
| Checks and scouting | LongBench v2 sample of 200, NoLiMa 200, BABILong 2 tasks. `256K`–`1M` only 20 items per bin |
| Cost saving | Follow-up calls on the same context hit the cache; cached reads cost about 2% of a miss. Randomize call order so cache state is not tied to a condition |
| Question-position probe | At `8K`, place the question `64 / 112 / 144 / 192 / 512` tokens from the end, 200 items per point, about $1.2–2.4. Mirrors agents with instructions first and tool output after |
| Cache state | Secondary: same request cold, just cached, and cached after a delay; check consistency |
| Main test | As length grows, do fabrication and misattribution rise on no-answer items? Risk difference, item-paired permutation test |

**Opus 5.5 reference line.** MRCR 2-needle at `8K–16K` and `64K–128K`, 100 items per bin, original and no-answer once each, via Batch at half price, estimated ~$50 from Cooper's Max monthly $100 API credit. Compared only with 1017's `high` setting; not part of the main test. Opus 5.5's thinking cannot be turned off and it has no logprobs. It is a closed-model reference, not an uncompressed control. Use a Console organization API key; never script batches against a subscription.

### Track B — real compression sweep on Llama (main experiment; ACL replication) — _owner needed_

The only experiment that randomizes compression and length on a real large model. Conclusions apply to KV eviction only and do not transfer to V4.1.

| Item | Setting |
|---|---|
| Model and tool | Llama-3.1-8B + kvpress SnapKV, `window_size` 8, pinned version |
| Items | RULERv2 and MRCR up to `32K`; evidence positions from the official generators and data fields |
| Factors | Out-of-window budget `64 / 256 / 1024 / uncompressed` × length `2K / 8K / 32K` × distance `64 / 320` |
| Key change | A press subclass that randomly forces evidence to be kept or evicted, plus a twin document with the evidence replaced by unrelated text |
| Two main questions | With evidence present, does compression induce fabrication? With evidence gone, does leftover cache make fabrication more likely than having no evidence at all? |
| Samples and compute | 400 item groups, ~170M tokens; at an assumed 1–2K tokens/s, about 24–48 GPU hours |
| HalluKV replication | Llama-3-8B, MultiNews 100 documents × uncompressed, SnapKV@64, SnapKV@1024 = 300 outputs; human-label 60 for calibration. Verify direction and sentence-level accumulation only; don't chase 3.36× |

HalluKV's code is not in the HeadKV repo, so its mitigation method is a bonus only. The press subclass comes first because without controlling evidence keep/evict, compression may simply delete the distractor, and a drop in hallucination would not mean safer.

### Track C — small-model ablation and interpretability (exploratory; default course direction)

The only place CED and FP4 can really be switched on and off, since every configuration is retrained. Results only show that a mechanism can produce a pattern.

| Item | Setting |
|---|---|
| Implementation | Rewrite on nanoGPT, ~300–400 lines, ~17M parameters. Drop MoE, Engram, DSpark; no separate indexer |
| Data | BABILong official training set qa1–qa5 at `1K / 2K`. No-answer version removes the supporting facts |
| Ablation | KV structure `per-layer / CED shared` × precision `no quantization / FP4 QAT` × 6 seeds = 24 runs |
| Compute | Length ≤2K, ~300M tokens per run, est. 2.5–6.2 hours each, 60–150 GPU hours total. Measure in week 1 |
| Fairness | Match parameters and compute; report both same-steps and same-loss comparisons |
| Quantization comparison | Fork from one parent: one branch post-hoc quantized, one QAT fine-tuned; measure how much training adaptation blocks the damage |
| Metric names | False-presence errors, misattribution and copy errors. Not "hallucination rate": a toy model has no world knowledge to fabricate |
| Interpretability | Memory heatmap: reconstruct the source from shared memory. Memory surgery: replace a memory segment and check whether the answer changes. Plot attention trajectories to the evidence |

### Optional — real-weight replay switch (main tracks don't depend on it)

SGLang has `--no-enable-decoder-swa-bounded-replay`, so the same 1017 weights can be compared with replay on and off. The strongest figure we could have; Cooper leads. Needs the instructor to route Empire AI 8×H200, about $2/hour, 40 node-hours ≈ $80. The H200 rate is not listed separately; this uses the Alpha rate. SGLang's 1017 config on H200 is not verified (only the base Flash is); if we fall back, label the checkpoint change.

## Six-week schedule (three-person version; re-plan for two)

Cooper leaves New York the night of 12/13, so the plan targets submission before 12/12. Adjust once the course deadline is known.

| Week | Everyone | Cooper | Track B | Emily |
|---|---|---|---|---|
| 11/2–11/8 | Ask instructor, file HPC request, confirm roles | Get MRCR and RULERv2 running, ~$3 API pilot, link Console org | Secure GPU, run kvpress on 1 sample | Measure 3060 speed, build baseline |
| 11/9–11/15 | 11/14 freeze rules and pre-register; 11/15 decide on optional track | Estimate sample size and noise from the pilot | Write press subclass and twin documents | Confirm the model can learn "not in the document" |
| 11/16–11/22 | Weekly progress check | Track A main runs | Track B main runs | Pass the gate by 11/22, then launch all runs |
| 11/23–11/29 | Thanksgiving week, adjust individually | `high` setting and Opus 5.5 reference line | Wrap up Track B, HalluKV replication | Continue training |
| 11/30–12/6 | 12/4 freeze analysis, finish human audit | Overall statistics and run-boundary table | Replication report and judge calibration | Heatmaps and memory surgery |
| 12/7–12/13 | 12/9 first draft, submit before 12/12, make slides | Integrate paper, release harness | Write Track B section | Write Track C section |

## Gates and stop-losses

The full design exceeds three people × six weeks by roughly 1.3–1.8× (reviewer's rough estimate), so the core was set as shared harness + Track A + Track B, with Track C and the optional track as bonuses. **With two people this needs re-deciding.**

| When | Check | If it fails |
|---|---|---|
| 11/8 | Track B has a ≥24 GB GPU | Try 1 sample on Cooper's Mac, then consider a short rental. Don't run a quantized version on the 3060: it doesn't fit and adds a confound |
| Pilot | Hallucination rate at 128K is not at the floor | Switch once to 8-needle or a harder RULERv2 bin. If still at the floor, make misattribution and accuracy the primary endpoint and pre-register that |
| Pilot | Repeated identical requests are stable enough | Drop logprob analysis; use only the five-category results |
| Pilot | 1M requests don't time out | Lower the cap to the longest length that runs; don't extrapolate |
| Pilot | The second call on the same context really hits the cache | Keep only the `none` main experiment and fewer repeated settings; otherwise budget roughly doubles |
| 11/15 | Written PI consent | Cancel the optional track; stop waiting |
| 11/22 | Small model learns the task; none of the three outcomes at floor or ceiling | Shrink Track C to the CED factor only, or turn it into an interpretability report |
| 11/29 | Optional track's short prompts match the official API | Fall back to the base model and label it, or cancel |
| Any time | DeepSeek spend reaches $40 | No new experiments; finish running ones; cut the longest bins first |
| 12/4 | Analysis freeze | Mark unfinished cells missing; don't change the claim wording |

- **Floor for an A (three-person version):** shared harness, Track A and Track B each with pre-registered conclusions; HalluKV direction replicated; human audit passed.
- **Stretch: submission.** ARR deadline listed as 2027-01-04, stretch goal only. Submission would also need a second model family and a real-task check. Without real-weight experiments, a workshop is more realistic.

## Budget (estimates)

| Item | Estimate | Paid by | Notes |
|---|---|---|---|
| DeepSeek API | $30–40 | Team | Off-peak only: avoid 20:00–23:00 and 01:00–05:00 US Eastern. Repeated calls on one context use the cache |
| HalluKV judge | ~$10 | Team | Cheap model judges everything; human spot checks calibrate |
| Opus 5.5 reference line | ~$50 | Cooper's Max credit | Credit expires monthly; Cooper's subscription must not lapse before the runs |
| RTX 3060, Mac | $0 | Own | Confirm the 3060 can be used continuously; ask Cooper before heavy jobs on the Mac |
| Insomnia | $0 | University | Instructor applies for a teaching account; GPU access unconfirmed |
| 48 GB GPU short rental | $25–40 | Team, fallback | Only if university GPUs fall through; price unverified |
| Empire AI | ~$80 | PI, optional | Billed to the PI; needs written confirmation first |

Azure's $100 student credit is not counted: it can't be used on Marketplace, and OpenRouter has no Azure endpoint for 1017. Third-party hosts are replication side evidence only, because their serving configs are not visible.

## Open questions

**For the instructor (this week)**
- Final deadline, proposal and presentation dates
- Whether evaluation, replication and interpretability can be combined into one project
- Whether we can get Insomnia teaching accounts
- Whether they can help with, or introduce a PI for, Empire AI
- The course's rules on AI-tool use and disclosure

**For the team (new, 2026-11-05)**
- With two people, what is the core: shared harness + Track A + Track C? Or does someone pick up Track B?
- New cross-check pairing

## Paper structure

Introduction and related work by everyone; methods cover the shared rules; results in one section per track, written by its owner; Cooper integrates the discussion. Every citation checked by hand.

## Main sources

- [HalluKV](https://aclanthology.org/2026.acl-long.1542/)
- [V4.1 technical report](https://arxiv.org/abs/2609.19969)
- [1017 model page](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
- [YOCO](https://arxiv.org/abs/2405.05254)
- [OpenAI MRCR](https://huggingface.co/datasets/openai/mrcr)
- [RULERv2](https://nvidia-nemo.github.io/Skills/evaluation/long-context)
- [LongBench v2](https://arxiv.org/abs/2412.15204)
- [NoLiMa](https://arxiv.org/abs/2502.05167)
- [BABILong](https://arxiv.org/abs/2406.10149)
- [MMNeedle](https://arxiv.org/abs/2406.11230)
- [SWE-Bench Pro](https://arxiv.org/abs/2509.16941)
- [kvpress](https://github.com/NVIDIA/kvpress)
- [SGLang](https://github.com/sgl-project/sglang)
- [DeepSeek pricing](https://api-docs.deepseek.com/quick_start/pricing)
- [Empire AI](https://www.cuit.columbia.edu/empire-ai)
- [CUIT HPC](https://www.cuit.columbia.edu/hpc)
- [Max API credits](https://support.claude.com/en/articles/17154008-monthly-api-credits-for-max-ultra-and-team-plans)
