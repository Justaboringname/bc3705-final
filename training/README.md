# Training line

Owner: Emily (roles can swap). Machine: lab RTX 3060 12 GB, WSL2 Ubuntu. Protocol: [§4](../docs/protocol-distillation.md#4-training-procedure) and the week-1 checklist in [§12](../docs/protocol-distillation.md#12-roles-and-week-1-checklist).

| File | What it does |
|---|---|
| `setup_env.sh` | Day-1 checks (GPU must be 12,288 MiB, `.wslconfig`, ext4 paths), venv, torch + `unsloth==2026.11.2` within the caps of §4.1, pinned model download, tokenizer assertions, `requirements-train.lock` |
| `train_lora.py` | The training script (§4.2–4.10). Modes: `train`, `labelcheck`, `losscheck`, `memory`, `speed` |
| `train_common.py` | Template (Appendix A.1), hand-built labels, collator, §4.6 batch test, §4.3 constants, config validation. No GPU imports, so it is unit-tested on any machine |
| `make_smoke_data.py` | Superseded fallback: provisional smoke data from one shard, from before the reserve pool existed |
| `memory_test.sh` | §4.5: tries `bf16_adamw` → `bf16_adamw8bit` → `qlora_adamw`, stops at the first pass |
| `resume_test.sh` | §4.9: stop at step 20, resume, compare steps 21–30 with an uninterrupted run |
| `compare_step_logs.py` | Compares two `step_log.jsonl` files (resume test; N1k / C1k / E1 order identities, §4.7) |
| `tests/` | CPU unit tests (`python -m pytest -q training/tests`) |

Run configs live in [`configs/runs/`](../configs/runs/): `_template.yaml` for real runs, `smoke-s0.yaml` for week-1 tests. Only the `run:` block may differ between trained runs. The `fixed:` block must equal §4.3, and `train_lora.py` refuses to start otherwise.

## Day 1: environment

Clone the repo **inside WSL2 on ext4** (e.g. `~/bc3705-final`), never under `/mnt/c`:

```bash
bash training/setup_env.sh check
```

Fix any FAIL. For the `.wslconfig` warning, create the file in Windows, run `wsl --shutdown` in PowerShell, reopen Ubuntu and check again. Then:

```bash
bash training/setup_env.sh install
```

```bash
bash training/setup_env.sh verify
```

`verify` downloads Qwen3-4B-Base at the pinned revision (~8 GB), runs the tokenizer assertions and the unit tests, and writes `training/requirements-train.lock`. Commit the lock file and `results/env/3060-<date>.txt`. Put `WANDB_API_KEY` in `.env` (copy `.env.example`). From now on, start every shell with:

```bash
source ~/venvs/bc3705-train/bin/activate
```

The activate script also sets `UNSLOTH_DISABLE_PINNED_MEMORY=1` and `HF_HOME`.

## Day 2: week-1 tests

1. **Smoke data**: the reserve-pool files from the data line (never scored on MATH-500, never a reported run). In the prep env (`prep/README.md`), build them from the pinned shards and check every hash against `manifests/hashes.json`:
   ```bash
   python prep/download.py
   python prep/materialize.py --from shards --check
   ```
   This writes `data/reserve/smoke300.jsonl` (used by `smoke-s0.yaml`, whose `train_file_sha256` is checked at startup) and `data/reserve/longest240.jsonl`.
2. **Memory test** (§4.5, gate 1a) on the 240 longest reserve-pool examples:
   ```bash
   bash training/memory_test.sh data/reserve/longest240.jsonl
   ```
3. **Label test** (§4.6) and **loss-normalisation check** (§4.3), with the precision that passed (here `bf16_adamw`):
   ```bash
   python training/train_lora.py --config configs/runs/smoke-s0.yaml --mode labelcheck --precision bf16_adamw
   ```
   ```bash
   python training/train_lora.py --config configs/runs/smoke-s0.yaml --mode losscheck --precision bf16_adamw
   ```
4. **Speed test** (50 steps). Send the tokens/s to Yihan; it sets the schedule and k:
   ```bash
   python training/train_lora.py --config configs/runs/smoke-s0.yaml --mode speed --precision bf16_adamw
   ```
5. **Resume test** (§4.9):
   ```bash
   bash training/resume_test.sh bf16_adamw
   ```
6. **End-to-end smoke run** (114 steps on 300 problems; adapters saved at each epoch end):
   ```bash
   python training/train_lora.py --config configs/runs/smoke-s0.yaml --precision bf16_adamw
   ```

Each test writes a JSON summary to `results/week1/` (small; commit it). Copy the memory-test numbers and the chosen option into `docs/decisions.md`, then set `precision:` in every run config.

Run long jobs inside `tmux` so they survive a closed terminal. If a real run is interrupted, rerun the same command with `--resume`.

## What `train_lora.py` enforces

- **§4.2.** The exact loader call. Aborts on "Ignoring revision" in the load log, or if `_name_or_path` or the adapter's `base_model_name_or_path` is not `Qwen/Qwen3-4B-Base`.
- **§3.2 step 3.** The tokenizer assertions at startup. Pad = 151654.
- **§4.3.** LoRA r = alpha = 64, dropout 0, all 7 linear layers. Exactly 132,120,576 trainable parameters, otherwise it aborts.
- **§4.4.** Integer `warmup_steps` and `max_steps`. The schedule is asserted before step 1, and every epoch must end on a multiple of ⌈N/8⌉.
- **§4.6.** Labels are built by hand and checked on the trainer's own first batch. Sequences over 4,096 tokens raise an error instead of being truncated.
- **§4.7.** The seed goes to both `random_state` and the trainer. The LoRA-A hash is recorded, and every step's uuids are logged to `step_log.jsonl`.
- **§4.9.** Full checkpoints every 50 steps (last two kept). Adapter-only safetensors at each epoch end, with their sha256 recorded.
- **§4.10.** wandb (loss, lr, grad norm, tokens/s, peak memory). `run_record.json` holds the commit, GPU, driver, pip-freeze hash and the env var.

Not verified on the 3060 yet: everything that touches Unsloth/TRL internals (collator pass-through, `skip_prepare_dataset`, `disable_adapter` in the loss check). The label test and the schedule assertions exist to catch these, and they stop the run with a clear message.

## Earlier direction

`task_finetune_test.py` belongs to the dropped KV-sharing plan ([results](../results/2026-11-05-finetune-test-360m-mps.md)). It stays as it is. Its `requirements.txt` is unrelated to the train env above.
