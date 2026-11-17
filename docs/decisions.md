# Decisions

Outputs of pre-registered rules (protocol §8, "Values fixed after the commit by pre-registered rules"), each with the measurement that triggered it. A rule output is not a deviation; a departure from a rule goes in `docs/deviations.md`. Newest first.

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
