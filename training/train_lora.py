#!/usr/bin/env python
"""LoRA / QLoRA distillation of DeepSeek-V4-Pro math solutions into Qwen3-4B-Base.

Implements protocol §4 (training procedure). Run inside the train env built by
training/setup_env.sh, on the RTX 3060 (WSL2), from the repo root.

Modes
  train       a real run (default); also used by the resume test with overrides
  labelcheck  build the trainer, run the §4.6 label test on its first batch, exit
  losscheck   one optimiser step, then the §4.3 loss-normalisation check
  memory      §4.5 memory test: 30 steps, longest examples first, no saving
  speed       50 steps on real batches; tokens per second

Examples
  python training/train_lora.py --config configs/runs/N1k-s0.yaml
  python training/train_lora.py --config configs/runs/smoke-s0.yaml --mode labelcheck --precision bf16_adamw
  python training/train_lora.py --config configs/runs/smoke-s0.yaml --mode memory \
      --precision bf16_adamw --train-file data/reserve/longest240.jsonl

Every run writes to its output_dir:
  step_log.jsonl    per optimiser step: uuids, tokens, loss, grad norm, lr, seconds (§4.7)
  load_log.txt      everything printed while loading the base model (§4.2 abort check)
  run_record.json   config + run-time fields (§4.10): commit, GPU, driver, pip-freeze hash, LoRA-A hash ...
and a copy of the record (or the test result) to results/runs/ or results/week1/.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import io
import json
import logging
import math
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

# Must be set before Unsloth is imported (protocol §12): every run takes the same offload path.
os.environ.setdefault("UNSLOTH_DISABLE_PINNED_MEMORY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import yaml  # noqa: E402

import train_common as C  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
GIB = 2 ** 30
TEST_STEPS = {"memory": 30, "speed": 50, "losscheck": 1, "labelcheck": 1}
MEMORY_MIN_FREE_GIB = 0.75

LOADER_CALL = (
    'FastLanguageModel.from_pretrained("Qwen/Qwen3-4B-Base", '
    'revision="906bfd4b4dc7f14ee4320094d8b41684abff8539", use_exact_model_name=True, '
    'fast_inference=False, max_seq_length=4096, load_in_4bit={q})'
)


def die(msg: str, code: int = 1):
    print(f"\nABORT: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from .env into os.environ (never printed)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({type(e).__name__})"


def runtime_fields() -> dict:
    freeze = sh([sys.executable, "-m", "pip", "freeze"])
    return {
        "git_commit": sh(["git", "rev-parse", "HEAD"]),
        "git_dirty": bool(sh(["git", "status", "--porcelain"])),
        "gpu": sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
        "pip_freeze_sha256": hashlib.sha256(freeze.encode()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "UNSLOTH_DISABLE_PINNED_MEMORY": os.environ.get("UNSLOTH_DISABLE_PINNED_MEMORY"),
        "started_utc": now_utc(),
    }


# ------------------------------------------------------------------ loading (§4.2)

class _Tee(io.TextIOBase):
    def __init__(self, stream, buf):
        self.stream, self.buf = stream, buf

    def write(self, s):
        self.stream.write(s)
        self.buf.write(s)
        return len(s)

    def flush(self):
        self.stream.flush()


def load_base(load_in_4bit: bool, out_dir: Path):
    """The exact loader call of §4.2, with everything it prints captured for the abort check."""
    from unsloth import FastLanguageModel

    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    loggers = [logging.getLogger(n) for n in ("", "transformers", "unsloth", "unsloth_zoo", "peft")]
    for lg in loggers:
        lg.addHandler(handler)
    try:
        with warnings.catch_warnings(record=True) as wlist, \
                contextlib.redirect_stdout(_Tee(sys.stdout, buf)), \
                contextlib.redirect_stderr(_Tee(sys.stderr, buf)):
            warnings.simplefilter("always")
            model, tok = FastLanguageModel.from_pretrained(
                "Qwen/Qwen3-4B-Base",
                revision="906bfd4b4dc7f14ee4320094d8b41684abff8539",
                use_exact_model_name=True,
                fast_inference=False,
                max_seq_length=4096,
                load_in_4bit=load_in_4bit,
            )
    finally:
        for lg in loggers:
            lg.removeHandler(handler)
    log = buf.getvalue() + "\n" + "\n".join(f"[warning] {w.message}" for w in wlist)
    (out_dir / "load_log.txt").write_text(log)

    if "Ignoring revision" in log:
        die("the load log contains 'Ignoring revision': the pinned revision was dropped (§4.2)")
    name = getattr(model.config, "_name_or_path", None)
    if name != C.BASE_MODEL:
        die(f"model.config._name_or_path = {name!r}, expected {C.BASE_MODEL!r} (§4.2)")
    commit = getattr(model.config, "_commit_hash", None)
    if commit is not None and commit != C.BASE_REVISION:
        die(f"loaded commit {commit}, expected {C.BASE_REVISION}")
    return model, tok, {"loader_log_ok": True, "loaded_commit_hash": commit}


def lora_a_hash(model) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if "lora_A" in name:
            h.update(name.encode())
            h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def check_adapter_dir(path: Path) -> dict:
    cfg = json.loads((path / "adapter_config.json").read_text())
    base = cfg.get("base_model_name_or_path")
    if base != C.BASE_MODEL:
        die(f"{path}/adapter_config.json base_model_name_or_path = {base!r}, expected {C.BASE_MODEL!r}")
    st = path / "adapter_model.safetensors"
    if not st.exists():
        die(f"{st} missing: adapters must be saved as safetensors (§4.9)")
    return {"path": str(path), "adapter_sha256": C.sha256_file(st)}


def apply_think_patch(model, torch, patch: dict) -> dict:
    """Deviation 5 (setup 2): overwrite row 151668 of the tied embed_tokens / lm_head once with e*,
    after the §4.2 loader call and before get_peft_model. It stays frozen (LoRA trains linear layers only)."""
    raw = C.load_think_patch(patch["file"], patch["sha256"])
    row = C.THINK_PATCH_ROW
    emb = model.get_input_embeddings().weight
    out = model.get_output_embeddings().weight
    if emb.data_ptr() != out.data_ptr():
        die("embed_tokens and lm_head are not one Parameter here; deviation 5 assumes tied rows")
    if emb.dtype != torch.bfloat16 or emb.shape[1] != C.HIDDEN_SIZE:
        die(f"embed_tokens is {emb.dtype} {tuple(emb.shape)}, expected bf16 [*, {C.HIDDEN_SIZE}]")

    def rows_hash(t):
        h = hashlib.sha256()
        cpu = t.detach().to("cpu").contiguous().view(torch.int16)
        h.update(cpu[:row].numpy().tobytes())
        h.update(cpu[row + 1:].numpy().tobytes())
        return h.hexdigest()

    before = rows_hash(emb)
    old = emb[row].detach().to("cpu").view(torch.int16).numpy().tobytes()
    vec = torch.frombuffer(bytearray(raw), dtype=torch.int16).view(torch.bfloat16)
    with torch.no_grad():
        emb[row].copy_(vec.to(emb.device))
    now = emb[row].detach().to("cpu").view(torch.int16).numpy().tobytes()
    if now != raw:
        die("row 151668 after the patch differs from e*'s bytes")
    if rows_hash(emb) != before:
        die("the patch changed rows other than 151668")
    if out[row].detach().to("cpu").view(torch.int16).numpy().tobytes() != raw:
        die("lm_head row 151668 does not show the patch (tie broken)")
    info = {"row": row, "file": str(patch["file"]), "sha256": patch["sha256"], "tied": True,
            "old_row_sha256": hashlib.sha256(old).hexdigest(), "other_rows_sha256": before}
    print(f"think patch: row {row} <- e* {patch['sha256'][:16]}… (tied, other rows unchanged)", flush=True)
    return info


# ------------------------------------------------------------------ step recording

def build_callbacks(TrainerCallback, torch, uuids, out_dir, n_examples, mode, stop_after, model_ref,
                    strict_epochs, append_log, max_steps, epochs):
    spe = C.steps_per_epoch(n_examples)

    class StepRecorder(TrainerCallback):
        """Logs uuids/tokens/loss per optimiser step and samples free memory after
        every micro-step (§4.5, §4.7). Fed by DistillTrainer.compute_loss."""

        def __init__(self):
            self.cur_idx, self.cur_tokens = [], 0
            self.pending, self.records = {}, []
            self.min_free = math.inf
            self.t_last = None
            self.fh = open(out_dir / "step_log.jsonl", "a" if append_log else "w", encoding="utf-8")
            self.adapters = []

        # called from compute_loss, once per micro-batch
        def on_micro_batch(self, idxs, ntok):
            self.cur_idx += idxs
            self.cur_tokens += ntok

        def _sample_mem(self):
            free, _ = torch.cuda.mem_get_info()
            self.min_free = min(self.min_free, free)

        def on_train_begin(self, args, state, control, **kw):
            # §4.4: assert the schedule before the first step, not after hours of training
            if state.max_steps != max_steps:
                die(f"trainer.state.max_steps = {state.max_steps}, expected {max_steps}")
            if strict_epochs and state.num_train_epochs != epochs:
                die(f"trainer plans {state.num_train_epochs} epochs, expected {epochs}: "
                    f"steps per epoch must be ceil(N/8) = {spe}")
            print(f"schedule ok: max_steps {state.max_steps}, epochs {state.num_train_epochs}, "
                  f"{spe} steps per epoch", flush=True)
            self.t_last = time.perf_counter()

        def on_substep_end(self, args, state, control, **kw):
            self._sample_mem()

        def on_step_end(self, args, state, control, **kw):
            self._sample_mem()
            t = time.perf_counter()
            self.pending[state.global_step] = {
                "step": state.global_step,
                "epoch": round(state.epoch or 0.0, 4),
                "uuids": [uuids[i] for i in self.cur_idx],
                "n_seq": len(self.cur_idx),
                "n_tokens": self.cur_tokens,
                "seconds": round(t - self.t_last, 3),
            }
            self.t_last = t
            self.cur_idx, self.cur_tokens = [], 0
            if stop_after is not None and state.global_step >= stop_after:
                control.should_training_stop = True
            return control

        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            if "loss" not in logs:
                return
            rec = self.pending.pop(state.global_step, {"step": state.global_step})
            rec.update(loss=logs.get("loss"), grad_norm=logs.get("grad_norm"),
                       learning_rate=logs.get("learning_rate"))
            self.records.append(rec)
            self.fh.write(json.dumps(rec) + "\n")
            self.fh.flush()

        def on_epoch_end(self, args, state, control, **kw):
            if mode != "train" or stop_after is not None:
                return
            k = int(round(state.epoch))
            if state.global_step % spe == 0:
                path = out_dir / f"epoch-{state.global_step // spe}"
            elif strict_epochs:
                die(f"epoch {k} ended at step {state.global_step}, expected a multiple of {spe} (§4.4)")
            elif state.global_step == state.max_steps:   # smoke run with --max-steps, ended mid-epoch
                path = out_dir / f"final-step-{state.global_step}"
            else:
                return
            model_ref["model"].save_pretrained(str(path))   # adapter only, safetensors (§4.9)
            self.adapters.append({"epoch": k, "step": state.global_step, **check_adapter_dir(path)})
            print(f"[epoch {k}] adapter saved to {path}", flush=True)

        def on_train_end(self, args, state, control, **kw):
            self.fh.close()

    return StepRecorder()


def make_trainer_cls(SFTTrainer, torch):
    class DistillTrainer(SFTTrainer):
        def __init__(self, *a, sequential=False, recorder=None, **kw):
            self._sequential, self._recorder = sequential, recorder
            super().__init__(*a, **kw)

        def _get_train_sampler(self, *a, **kw):
            if self._sequential:   # memory test: longest first, in file order (§4.5)
                return torch.utils.data.SequentialSampler(self.train_dataset)
            return super()._get_train_sampler(*a, **kw)

        def compute_loss(self, model, inputs, *a, **kw):
            idx = inputs.pop("example_idx", None)
            if idx is None:
                die("example_idx missing from the batch: Unsloth/TRL replaced the collator or the columns")
            if self._recorder is not None and model.training:
                self._recorder.on_micro_batch(idx.tolist(), int(inputs["attention_mask"].sum()))
            return super().compute_loss(model, inputs, *a, **kw)

        def log(self, logs, *a, **kw):
            r = self._recorder
            if r is not None and "loss" in logs:
                rec = r.pending.get(self.state.global_step, {})
                if rec.get("seconds"):
                    logs["tokens_per_sec"] = rec["n_tokens"] / rec["seconds"]
                logs["peak_mem_allocated_gib"] = torch.cuda.max_memory_allocated() / GIB
                logs["peak_mem_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
            return super().log(logs, *a, **kw)

    return DistillTrainer


# ------------------------------------------------------------------ checks

def loss_norm_check(model, torch, examples, step_idx, logged_loss) -> dict:
    """§4.3: the step loss must be the mean CE over all target tokens of the effective
    batch, not the mean of per-sequence means. Recomputes step 1 with the adapter
    disabled (= the initial model, since LoRA B starts at zero)."""
    sums, counts, means = 0.0, 0, []
    with torch.no_grad(), model.disable_adapter():
        for i in step_idx:
            ex = examples[i]
            ids = torch.tensor([ex["input_ids"]], device="cuda")
            lab = torch.tensor([ex["labels"]], device="cuda")
            out = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=lab)
            n = int((lab[:, 1:] != C.IGNORE).sum())
            m = float(out.loss)
            means.append(m)
            sums += m * n
            counts += n
    token_mean = sums / counts
    seq_mean = sum(means) / len(means)
    rel = abs(logged_loss - token_mean) / token_mean
    sep = abs(token_mean - seq_mean) / token_mean
    return {
        "logged_step1_loss": logged_loss,
        "token_weighted_mean": token_mean,
        "mean_of_sequence_means": seq_mean,
        "rel_diff_logged_vs_token_mean": rel,
        "rel_diff_logged_vs_seq_mean": abs(logged_loss - seq_mean) / seq_mean,
        "ratio_logged_over_token_mean": logged_loss / token_mean,
        "references_separated": sep > 0.02,
        "pass": rel < 0.01 and sep > 0.02,
        "note": "pass needs |logged - token mean| < 1% and the two references > 2% apart; "
                "if they are not apart, use examples with more varied lengths",
    }


# ------------------------------------------------------------------ main

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", default="train", choices=["train", "labelcheck", "losscheck", "memory", "speed"])
    ap.add_argument("--precision", choices=list(C.PRECISIONS), help="override (week-1 tests, before §4.5 is decided)")
    ap.add_argument("--train-file", help="override run.train_file (smoke configs and test modes only)")
    ap.add_argument("--output-dir", help="override run.output_dir")
    ap.add_argument("--max-steps", type=int, help="override (smoke configs only; resume test)")
    ap.add_argument("--save-steps", type=int, help="override (smoke configs only; resume test saves at 20)")
    ap.add_argument("--stop-after-step", type=int, help="stop after this step's checkpoint (resume test)")
    ap.add_argument("--resume", action="store_true", help="resume from the last checkpoint in output_dir (§4.9)")
    ap.add_argument("--wandb", dest="wandb", action="store_true", default=None, help="force wandb on")
    ap.add_argument("--no-wandb", dest="wandb", action="store_false", help="force wandb off")
    return ap.parse_args()


def main():
    args = parse_args()
    load_dotenv(REPO / ".env")
    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    run = cfg["run"]
    is_smoke = run.get("kind") == "smoke"
    test_mode = args.mode != "train"

    errs = C.validate_config(cfg, allow_null_precision=args.precision is not None)
    if errs:
        die("invalid config " + str(cfg_path) + ":\n  - " + "\n  - ".join(errs))
    if args.precision and cfg.get("precision") and args.precision != cfg["precision"]:
        die(f"--precision {args.precision} conflicts with config precision {cfg['precision']}")
    if (args.train_file or args.max_steps or args.save_steps) and not (is_smoke or test_mode):
        die("--train-file / --max-steps / --save-steps are only allowed for smoke configs or test modes")
    if os.environ.get("UNSLOTH_DISABLE_PINNED_MEMORY") != "1":
        die("UNSLOTH_DISABLE_PINNED_MEMORY must be 1 for every run (§12)")

    precision = args.precision or cfg["precision"]
    load_in_4bit, optim = C.PRECISIONS[precision]
    seed = int(run["seed"])
    train_file = Path(args.train_file or run["train_file"])
    out_dir = Path(args.output_dir or run["output_dir"])
    if test_mode and not args.output_dir:
        out_dir = out_dir.parent / f"{out_dir.name}-{args.mode}-{precision}"
    out_dir.mkdir(parents=True, exist_ok=True)

    max_steps = TEST_STEPS.get(args.mode) or args.max_steps or run["max_steps"]
    warmup = C.warmup_steps(max_steps) if max_steps != run["max_steps"] else run["warmup_steps"]
    save_steps = args.save_steps or C.FIXED["save_steps"]
    use_wandb = args.wandb if args.wandb is not None else (args.mode == "train")
    if use_wandb and not os.environ.get("WANDB_API_KEY"):
        die("wandb logging is required for runs (§4.10) but WANDB_API_KEY is not set in .env; "
            "use --no-wandb only for smoke tests")

    # ---- data file identity (§11 step 1)
    file_sha = C.sha256_file(train_file)
    want = run.get("train_file_sha256")
    if want and not args.train_file and file_sha != want:
        die(f"{train_file} sha256 {file_sha} != config {want}")

    record = {
        "config_path": str(cfg_path), "config": cfg, "mode": args.mode, "precision": precision,
        "optim": optim, "load_in_4bit": load_in_4bit, "seed": seed, "train_file": str(train_file),
        "train_file_sha256": file_sha, "max_steps": max_steps, "warmup_steps": warmup,
        "save_steps": save_steps, "loader_call": LOADER_CALL.format(q=load_in_4bit),
        "overrides": {k: v for k, v in vars(args).items() if v not in (None, False) and k != "config"},
        **runtime_fields(),
    }
    print(json.dumps({k: record[k] for k in ("mode", "precision", "train_file", "max_steps", "warmup_steps",
                                              "git_commit", "gpu")}, indent=2), flush=True)

    # ---- heavy imports: Unsloth first, so it can patch transformers / TRL
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch
    import transformers
    import trl
    import peft
    from datasets import Dataset
    from transformers import TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    record["versions"] = {
        "unsloth": getattr(unsloth, "__version__", "?"), "torch": torch.__version__,
        "cuda": torch.version.cuda, "transformers": transformers.__version__,
        "trl": trl.__version__, "peft": peft.__version__,
    }
    if not torch.cuda.is_available():
        die("CUDA is not available")
    if torch.cuda.get_device_capability(0) < (8, 0):
        die("bf16 needs compute capability >= 8.0 (the RTX 3060 is 8.6)")

    # ---- model (§4.2) and LoRA (§4.3)
    model, tok, load_info = load_base(load_in_4bit, out_dir)
    record.update(load_info)
    C.check_tokenizer(tok)
    tok.pad_token = "<|vision_pad|>"
    assert tok.pad_token_id == C.PAD_ID
    if not load_in_4bit and model.dtype != torch.bfloat16:
        die(f"base loaded in {model.dtype}, expected bfloat16")
    qc = getattr(model.config, "quantization_config", None)
    record["quantization_config"] = qc.to_dict() if hasattr(qc, "to_dict") else qc
    if load_in_4bit:
        qd = record["quantization_config"] or {}
        if qd.get("bnb_4bit_quant_type") != "nf4":
            die(f"QLoRA must use plain bitsandbytes NF4, got {qd}")

    if cfg.get("think_patch"):                       # deviation 5, setup 2 only; setup-1 configs have none
        record["think_patch"] = apply_think_patch(model, torch, cfg["think_patch"])

    set_seed(seed)
    model = FastLanguageModel.get_peft_model(
        model,
        r=C.FIXED["lora_r"],
        lora_alpha=C.FIXED["lora_alpha"],
        lora_dropout=C.FIXED["lora_dropout"],
        target_modules=C.FIXED["target_modules"],
        bias="none",
        use_gradient_checkpointing=C.FIXED["use_gradient_checkpointing"],
        random_state=seed,          # its default 3407 would give s0 and s1 the same init (§4.7)
        use_rslora=False,
        loftq_config=None,
    )
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_train != C.EXPECTED_LORA_PARAMS:
        die(f"{n_train:,} trainable parameters, expected {C.EXPECTED_LORA_PARAMS:,} "
            "(LoRA on the 7 linear layers only; embeddings and lm_head frozen)")
    peft_base = model.peft_config["default"].base_model_name_or_path
    if peft_base != C.BASE_MODEL:
        die(f"peft base_model_name_or_path = {peft_base!r}, expected {C.BASE_MODEL!r}")
    record["lora_a_hash"] = lora_a_hash(model)
    record["trainable_params"] = n_train
    record["lora_dtype"] = str(next(p.dtype for n, p in model.named_parameters() if "lora_A" in n))
    print(f"LoRA-A hash {record['lora_a_hash'][:16]}…  trainable {n_train:,}", flush=True)

    # ---- data (§4.6): hand-built labels, never truncated
    rows = C.load_rows(train_file)
    examples = [C.encode_example(tok, r) for r in rows]
    uuids = [r["uuid"] for r in rows]
    if args.mode == "memory":
        order = sorted(range(len(examples)), key=lambda i: -len(examples[i]["input_ids"]))
        rows = [rows[i] for i in order]
        examples = [examples[i] for i in order]
        uuids = [uuids[i] for i in order]
    n_examples = len(examples)
    if args.mode == "train" and not args.train_file and n_examples != run["n_examples"]:
        die(f"{train_file} has {n_examples} rows, config says {run['n_examples']}")
    lens = sorted(len(e["input_ids"]) for e in examples)
    record["data"] = {"n_examples": n_examples, "max_len": lens[-1], "median_len": lens[len(lens) // 2],
                      "total_tokens": sum(lens)}
    ds = Dataset.from_list([{"input_ids": e["input_ids"], "labels": e["labels"], "example_idx": i}
                            for i, e in enumerate(examples)])

    # ---- trainer (§4.3, §4.4, §4.9, §4.10)
    model_ref = {"model": model}
    stop_after = args.stop_after_step
    strict_epochs = max_steps == run["max_steps"] and not args.train_file
    recorder = build_callbacks(TrainerCallback, torch, uuids, out_dir, n_examples, args.mode, stop_after, model_ref,
                               strict_epochs=strict_epochs, append_log=args.resume,
                               max_steps=max_steps, epochs=run["epochs"])
    saving = args.mode == "train"
    sft_args = SFTConfig(
        output_dir=str(out_dir),
        run_name=run["run_id"],
        seed=seed,
        per_device_train_batch_size=C.FIXED["per_device_train_batch_size"],
        gradient_accumulation_steps=C.FIXED["gradient_accumulation_steps"],
        max_steps=max_steps,
        num_train_epochs=run["epochs"],
        warmup_steps=int(warmup),
        learning_rate=C.FIXED["learning_rate"],
        lr_scheduler_type=C.FIXED["lr_scheduler_type"],
        weight_decay=C.FIXED["weight_decay"],
        max_grad_norm=C.FIXED["max_grad_norm"],
        optim=optim,
        bf16=True,
        fp16=False,
        max_length=C.MAX_LEN,
        packing=C.FIXED["packing"],
        logging_steps=1,
        save_strategy="steps" if saving else "no",
        save_steps=save_steps,
        save_total_limit=C.FIXED["save_total_limit"],
        report_to=["wandb"] if use_wandb else "none",
        remove_unused_columns=False,
        dataset_kwargs={"skip_prepare_dataset": True},
        dataloader_num_workers=0,
    )
    if use_wandb:
        os.environ.setdefault("WANDB_PROJECT", "bc3705-distill")
    Trainer = make_trainer_cls(SFTTrainer, torch)
    trainer = Trainer(
        model=model,
        args=sft_args,
        train_dataset=ds,
        processing_class=tok,
        data_collator=C.Collator(),
        callbacks=[recorder],
        sequential=(args.mode == "memory"),
        recorder=recorder,
    )
    record["trainer_args"] = {k: str(getattr(trainer.args, k, None)) for k in (
        "gradient_checkpointing", "optim", "lr_scheduler_type", "warmup_steps", "max_steps", "max_length",
        "packing", "seed", "data_seed")}

    # ---- §4.6 label test on the trainer's own batch (every mode, before any step)
    batch = next(iter(trainer.get_train_dataloader()))
    C.check_batch(batch, examples)
    record["label_test"] = "pass"
    print("label test: pass (trainer batch == hand-built labels, EOS last, first target after <think>\\n)",
          flush=True)
    if args.mode == "labelcheck":
        return finish(record, out_dir, args.mode, precision, ok=True)

    # ---- train
    torch.cuda.reset_peak_memory_stats()
    oom = False
    t0 = time.perf_counter()
    try:
        trainer.train(resume_from_checkpoint=True if args.resume else None)
    except torch.cuda.OutOfMemoryError as e:
        if args.mode != "memory":
            raise
        oom = True
        record["oom_error"] = str(e).splitlines()[0]
    record["train_seconds"] = round(time.perf_counter() - t0, 1)
    st = trainer.state
    if not oom and args.mode == "train" and stop_after is None:
        if st.max_steps != max_steps:
            die(f"trainer.state.max_steps = {st.max_steps}, expected {max_steps} (§4.4)")
        if st.global_step != max_steps:
            die(f"stopped at step {st.global_step}, expected {max_steps}")
    record["state"] = {"global_step": st.global_step, "max_steps": st.max_steps,
                       "num_train_epochs": st.num_train_epochs}
    lr_by_step = {r["step"]: r.get("learning_rate") for r in recorder.records}
    record["lr_check"] = {"step_1": lr_by_step.get(1), f"step_{warmup}": lr_by_step.get(warmup),
                          f"step_{st.global_step}": lr_by_step.get(st.global_step)}
    mem = {
        "max_memory_allocated_gib": torch.cuda.max_memory_allocated() / GIB,
        "max_memory_reserved_gib": torch.cuda.max_memory_reserved() / GIB,
        "min_free_gib": (recorder.min_free / GIB) if recorder.min_free < math.inf else None,
        "total_gib": torch.cuda.get_device_properties(0).total_memory / GIB,
    }
    record["memory"] = mem

    ok = True
    if args.mode == "memory":
        ok = (not oom) and mem["min_free_gib"] is not None and mem["min_free_gib"] >= MEMORY_MIN_FREE_GIB \
            and st.global_step == max_steps
        record["memory_test"] = {"pass": ok, "rule": f"no OOM and min free >= {MEMORY_MIN_FREE_GIB} GiB over "
                                 f"{max_steps} steps on the longest examples (§4.5)"}
    elif args.mode == "speed":
        recs = [r for r in recorder.records if r["step"] >= 2 and r.get("seconds")]
        tok_total = sum(r["n_tokens"] for r in recs)
        sec_total = sum(r["seconds"] for r in recs)
        tps = tok_total / sec_total
        record["speed"] = {
            "tokens_per_sec": tps, "steps_measured": len(recs), "excluded": "step 1 (warm-up/compile)",
            "hours_never_cut_16.2M_tokens": 16.2e6 / tps / 3600,
            "hours_core_and_control_20.4M_tokens": 20.4e6 / tps / 3600,
            "hours_N1k_6.5M_tokens": 3000 * 2166 / tps / 3600,
        }
        print(f"\nspeed: {tps:.0f} tokens/s  ->  never-cut runs ≈ {record['speed']['hours_never_cut_16.2M_tokens']:.1f} h",
              flush=True)
    elif args.mode == "losscheck":
        r1 = next(r for r in recorder.records if r["step"] == 1)
        idx = [uuids.index(u) for u in r1["uuids"]]
        record["loss_norm_check"] = loss_norm_check(model, torch, examples, idx, r1["loss"])
        ok = record["loss_norm_check"]["pass"]
        print(json.dumps(record["loss_norm_check"], indent=2), flush=True)
    else:  # train
        record["adapters"] = recorder.adapters
        record["resumed"] = bool(args.resume)

    return finish(record, out_dir, args.mode, precision, ok=ok)


def finish(record: dict, out_dir: Path, mode: str, precision: str, ok: bool):
    record["finished_utc"] = now_utc()
    record["ok"] = ok
    name = "run_record.json"
    if record.get("resumed"):   # keep the first record; an interruption is logged next to it (§4.9)
        name = f"run_record-resume-{record['started_utc'].replace(':', '')}.json"
    (out_dir / name).write_text(json.dumps(record, indent=2, default=str))
    run_id = record["config"]["run"]["run_id"]
    if mode == "train":
        runs_dir = REPO / "results" / "runs" / ("setup2" if record.get("think_patch") else "")
        dest = runs_dir / (f"{run_id}.json" if name == "run_record.json" else f"{run_id}-{name}")
    else:
        dest = REPO / "results" / "week1" / f"{mode}-{precision}-{record['started_utc'][:10]}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(record, indent=2, default=str))
    print(f"\n{'OK' if ok else 'FAIL'}: {mode} ({precision}). Record: {dest}", flush=True)
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
