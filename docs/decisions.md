# Decisions

Outputs of pre-registered rules (protocol §8, "Values fixed after the commit by pre-registered rules"), each with the measurement that triggered it. A rule output is not a deviation; a departure from a rule goes in `docs/deviations.md`. Newest first.

## 2026-11-20 · §5.7 budget for the k rule: 120 Kaggle quota hours, two accounts (Yihan)

Written at 23:07 ET (2026-11-21 04:07Z), before R is known and before H(k) is computed. The R session `k1121-r` started inside Kaggle version `bc3705-k1121` at 04:01Z and had not returned.
- **Accounts (§9.2: each of us evaluates under our own account):** `justaboringname` (Yihan) and `emilylzy` (Emily).
- **Quota hours available in weeks 2–3 (to the 11/29 gate 3):**
  - 30 h per account per week. Yihan's meter shows 30.00 h total; for Emily we use Kaggle's stated weekly quota.
  - The window contains two weekly refreshes, 2026-11-21 00:00Z and 2026-11-28 00:00Z, as `kaggle quota` reports them.
  - 2 accounts × 30 h × 2 = **120 quota hours**.
  - The 11/28 hours can only be used between 11/27 19:00 ET and the 11/29 gate.
- **For H(k):** 0.6 × 120 = 72 quota hours, with q = 1 quota hour per session hour (the day-1 reading above). The other 40% (48 h) is the reserve of §5.7.
- **Known risk:** a k that turns out too large for the time left is handled by the §9.4 cut order. That order cuts runs before it lowers k.

## 2026-11-20 · §5.8 dtype check: T4 fp16 kept (rule (a) did not fire); §5.3 parity repeat with N1k-s0: pass (Yihan)

Run by Claude Opus 5.5. Both sides use the first 50 DEV targets: 106,541 target tokens, 50 per file.
- **(a) vLLM fp16.** Kaggle session `k1120-dev`, Tesla T4, `vllm==0.33.0`, `prompt_logprobs=0`. Files `results/raw/logprobs/vllm-base-fp16.jsonl` and `vllm-N1k-s0-fp16.jsonl` (gitignored). The N1k-s0 adapter sha256 is `1e474dba…`, as in `configs/runs/N1k-s0.yaml`.
- **(b) transformers fp32 on the Mac (MPS).** `transformers==5.23.0` (+ `peft==0.21.3` for N1k-s0), with `eval/logprob_ref.py` at `1be63b2`. Files `ref-base-fp32.jsonl` and `ref-N1k-s0-fp32.jsonl` (gitignored).
  - The earlier version of `logprob_ref.py` ran out of memory on this Mac, which has 36 GB and no swap. On 2026-11-20 it caused a kernel panic at 18:15 during the fp32 load.
  - `1be63b2` loads the bf16 checkpoint and casts it to fp32 in place, which is exact. It computes the log-softmax in chunks, which gives the same values: max |diff| 3e-6 against the one-shot version on a 712-token DEV example. See that commit for the measurements.
- **Summaries** (`results/summary/logprobs/`, made by `compare_logprobs.py` at `1be63b2`):

| Comparison | Non-finite (a / b) | mean \|Δ\| | max \|Δ\| |
|---|---|---|---|
| base, 50 targets (`dtype-base.json`) | 0 / 0 | 0.00194 | 0.0668 |
| N1k-s0, 50 targets (`dtype-n1k-s0.json`) | 0 / 0 | 0.00187 | 0.226 (one token) |

**Output (§5.8): rule (a) did not fire, so T4 fp16 is kept.**
- (a) has no non-finite value, neither on the base nor on the N1k-s0 repeat.
- The rule's other trigger is a run of ≥ 50 consecutive token id 0. It is read on N1k-s0's first generation, so the device stays fp16 pending that check.

**Parity (§5.3, N1k-s0 repeat).** `parity-n1k-s0.json` uses the first 20 DEV targets, 48,665 tokens.
- Tolerance: 2 × the base mean |Δ| = 0.00388.
- Mean |Δ| of the N1k-s0 pair: 0.00200, within the tolerance.
- The adapter moves the fp32 mean log-prob from −0.8849 to −0.6874, a shift of 0.197, which is beyond the tolerance. The served shift (vLLM fp16) is also 0.197.

**Output: pass.** `eval/generate.py`'s `check_gate_record` accepts this file. It is the `--gate-record` for every student generation on MATH-500.

**Still owed for gate 1b (d):** the parity test with the random r = 64 adapter (§5.3, week 1).

## 2026-11-20 · §12 day-1 check passed; §4.1 vLLM pin stays 0.33.0; §5.7 quota conversion = 1 (Yihan)

Run by Claude Opus 5.5 on Yihan's Kaggle account.

**Session `k1120-day1`.** Kaggle T4 ×2, 2× Tesla T4 15 GB, driver 580.178.04, CUDA 13.0, Python 3.13.16. Inputs: the private datasets `bc3705-code` (`git archive` of `c61c2cb`) and `bc3705-data` (7 files, each sha256-checked against `manifests/hashes.json` before upload and at load). The version was pushed with `kaggle kernels push --accelerator NvidiaTeslaT4` (Kaggle CLI 2.2.5), a committed run, which is what "Save & Run All" makes (§5.11). The script, `results/raw/kaggle-kernels/k1120-day1/day1.py` (gitignored), only copies the code input and calls `eval/kaggle/day1_check.py --install --hold-minutes 30` as in `eval/kaggle/README.md` §2.
- `pip install -r eval/requirements-eval.txt`: return code 0, 247 s. Imports: vllm 0.33.0, torch 2.14.0+cu130, transformers 5.20.2, jinja2 3.1.6, pytest 8.4.2, math_verify ok.
- Each T4 in its own process: the tokenizer assertions pass (EOS 151643), and the output cap returns exactly 4,096 tokens (`finish_reason` length, no override log line). The 10-prompt generation on the first 10 DEV problems (B0z prompt, seed 0) gives 10/10 `stop`, 6,405 tokens on each GPU, at 113 and 104 tokens/s. The seed check passes: the same seed gives the same ids within a batch and across calls, and another seed differs. The KV cache is 32,224 tokens, a maximum concurrency of 2.62× at 12,288 tokens per request. The Ref tokenizer's EOS is 151645, and its chat template renders.
- Output: `day-1 checks PASSED`. Record `results/sessions/k1120-day1.json`. `pip freeze` is in `results/sessions/k1120-day1.pip-freeze.txt` and is committed as `eval/requirements-eval.lock` (§4.1).

**Output (§4.1): vLLM 0.33.0 installs and generates on Kaggle T4, so the fallback pin is not needed.**

**Quota conversion (§5.7).** The quota meter was read with the CLI's `kaggle quota` (GPU "used" hours), not by hand in the web UI. The same number is under Settings → Quotas as "Kaggle GPU". Before was 0.00 h at 19:05:37Z, after 0.51 h at 19:36:56Z. The version was RUNNING from 19:05:45Z and COMPLETE at the 19:36:56Z poll, about 0.52 h of wall clock including start-up. **Output: 1 quota hour per session hour on T4 ×2.** The GPU quota total is 30 h. The next refresh reported by `kaggle quota` on 2026-11-20 is 2026-11-21T00:00Z.

## 2026-11-19 · §3.2 step 15 (change 25) H1k selection: `H1k-s0` (Emily)

**Rule.** The base model answers each of the 3,000 N3k problems twice with the B0 prompt (run `B0-sel`: sample 0 with exemplar set E0 and seed 0, sample 1 with E1 and seed 1). A problem is failed if both samples score 0. H1k-s0 trains on the first 1,000 failed problems by rank. If fewer than 1,000 fail but at least 300 do, it is H300-s0. Below 300 there is no run.

**Selection pass.** Session `lab3060-b0sel-r4` on the lab RTX 3060, WSL2, driver 610.88.
- Engine: vLLM 0.33.0, fp16, one process (`--n-gpus 1`), eval commit `88ef361`. All 6,000 rows carry that commit, one engine, one dtype and one GPU (INTERFACES reading 40).
- Lab mode (INTERFACES reading 47): `--gpu-memory-utilization 0.88`, `--enforce-eager` and `VLLM_USE_FLASHINFER_SAMPLER=0`. The session record keeps all three. The sampling parameters, seeds, token cap and stop rules are those of §5.3–5.5. The §5.12 checklist passed.
- Generation ran 14:47–22:22 on 2026-11-19. The 6,000 outputs average 690 tokens (median 445, max 8,192).
- Three earlier attempts stopped before any output was written: pytest was missing for the §5.12 extraction tests; the vLLM default memory share did not fit; then the KV cache did not fit. Their session records (`lab3060-b0sel`, `lab3060-b0sel-r3`) stay on the lab PC and are not committed.

**Scoring.** `eval/score.py --dataset n3k --run B0-sel --k 2`, on the lab PC in the prep env.
- Sample accuracy is 27.27% (strict 27.27%).
- parse_status counts: ok 5,789, no_box 158, unbalanced 1, timeout 52. Anything other than ok scores 0.
- Report: `results/summary/scoring/n3k/B0-sel.json`.

**Output: `H1k-s0`.**
- W = 1,863 problems failed on both samples. 638 failed on one, and 499 were solved on both.
- The first 1,000 failed problems by rank run up to rank 1,577.
- 628 of them are also in N1k.
- Mean `n_tokens`: H1k 2,520 vs N1k 2,303.
- `data/train/H1k.jsonl` has sha256 `4a58ae300b44f9d1…`. `select_hard.py build` rebuilt the same file from the committed list.
- Config: `configs/runs/H1k-s0.yaml` (375 steps, warmup 11, seed 0).
- Written once with `select --write` on 2026-11-19 (select commit `df6fded`). Records: `manifests/hard_select.jsonl` and `manifests/hard_stats.json`, with ids and scores only.

**For the report (protocol §7.9, §10).** H1k differs from N1k in more than difficulty. Its solutions are about 9% longer, and 372 of its 1,000 problems differ from N1k's. Report the length and source mix of both sets next to D(H1k-s0, N1k-s0), and word the result as "problems the base model failed vs random problems".

## 2026-11-17 · §4.5 precision: `qlora_adamw` (Emily)

**Rule.** Try bf16 LoRA + AdamW, then bf16 LoRA + 8-bit AdamW, then QLoRA + AdamW. Each option runs 30 optimiser steps on the 240 longest reserve-pool examples, longest first. An option passes if there is no OOM and the minimum of `torch.cuda.mem_get_info()[0]` after every micro-step is ≥ 0.75 GiB. The first option that passes is used for every trained run.

**Setup.** Lab RTX 3060 12 GB (WSL2, driver 610.88). Unsloth 2026.11.2, torch 2.14.1+cu130, commit `06bcc9f`. Data: `data/reserve/longest240.jsonl` (sha256 `7ce24e22affba76a…`, matches `manifests/hashes.json`): 240 rows, 3,994–4,095 tokens, median 4,044, 970,336 tokens in total. Before the test, 573 MiB of the GPU was in use by Windows (desktop compositor, WSLg Xwayland).

| Option | OOM | max allocated (GiB) | max reserved (GiB) | min free (GiB) | 30 steps (s) | Result |
|---|---|---|---|---|---|---|
| `bf16_adamw` | no | 10.316 | 11.150 | 0.000 | 1,408.5 | fail |
| `bf16_adamw8bit` | no | 9.573 | 10.352 | 0.410 | 1,278.0 | fail |
| `qlora_adamw` | no | 5.316 | 6.221 | 4.700 | 1,303.8 | **pass** |

**Output: `qlora_adamw`.** The base is plain bitsandbytes NF4, quantised on the fly from the pinned official weights (§4.2): `bnb_4bit_quant_type=nf4`, `bnb_4bit_use_double_quant=True`, compute dtype bf16. LoRA adapters are fp32 with 132,120,576 trainable parameters. The LoRA-A hash for seed 0 is the same as under bf16 (`2d11faec…`). `precision: qlora_adamw` is set in `configs/runs/_template.yaml` and `configs/runs/smoke-s0.yaml`.

**Observations.**
- bf16 did not OOM even though free memory reached 0.00 GiB. Under WSL the Windows driver can spill allocations into system RAM rather than fail, so "no OOM" alone does not show that memory is sufficient. The 0.75 GiB margin is the guard against this. bf16 took about 10% longer than 8-bit for the same 30 steps, which is consistent with some spilling, but this was not measured directly.
- 8-bit was 0.34 GiB short. The lab PC's hardware cannot be changed, so the display cannot move off the 3060. We did not retest with WSLg off, and the rule output stands as measured.

**Consequences (§4.5, "If QLoRA is chosen").**
- [ ] Evaluate the adapters on the pinned 16-bit base (§5).
- [ ] On 20 DEV examples, report the mean target-token loss under the training stack (NF4 base) and under the eval stack (16-bit base). List the gap as a limitation.

Records: `results/week1/memory-{bf16_adamw,bf16_adamw8bit,qlora_adamw}-2026-11-17.json`.

## 2026-11-17 · §4.3 loss-normalisation check: pass (Emily)

The check is run under `qlora_adamw`. It passes if the logged step-1 loss is within 1% of the token-weighted mean CE over the step's target tokens, recomputed with the adapter disabled, and if the two references (token-weighted mean and mean of per-sequence means) are more than 2% apart, so that the check can tell them apart.

| Run | Step-1 examples | logged vs token mean | logged vs mean of sequence means | references apart | Result |
|---|---|---|---|---|---|
| 1 | the seeded first step of `smoke300` | 0.03% | 0.11% | 0.14% | inconclusive |
| 2 | 4 shortest + 4 longest of `smoke300` | 0.025% | 1.15% | 1.14% | inconclusive |
| 3 | 4 highest-loss of the shortest third + 4 lowest-loss of the longest third of `smoke300` | 0.013% | 23.5% | ≈ 31% | **pass** |

Runs 1 and 2 were not failures. Their eight examples had similar per-sequence losses, so the two references nearly coincided. For run 3 the examples were chosen to make the test sensitive. A throwaway script (not committed) scored every `smoke300` example by per-sequence target loss under the NF4 base with no adapter, which is the step-1 model. The pass criteria were not changed. In all three runs the logged loss matched the token-weighted mean, as §4.3 requires.

Records: `results/week1/losscheck-qlora_adamw-2026-11-17-run{1-smoke300,2-len8,3-spread}.json`. The label test (§4.6) passed under every precision and in every mode (`results/week1/labelcheck-qlora_adamw-2026-11-17.json`).
