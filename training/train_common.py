"""Pure helpers for the training line: template, labels, collator, checks, run configs.

Nothing here imports torch, Unsloth or transformers at module level, so the unit
tests in training/tests/ run on any machine (no GPU, no model download).

Protocol references: Appendix A.1 (template), §3.2 step 3 (tokenizer checks),
§4.3 (fixed hyperparameters), §4.4 (steps), §4.6 (labels and masking).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

# ---------------------------------------------------------------- constants

INSTR = "\nPlease reason step by step, and put your final answer within \\boxed{}."
EOS_ID = 151643          # <|endoftext|>, appended as an id, never as text (Appendix A.1)
PAD_ID = 151654          # <|vision_pad|>, distinct from EOS (§4.6)
THINK_OPEN_ID = 151667   # <think>
THINK_CLOSE_ID = 151668  # </think>
THINK_OPEN_IDS = [THINK_OPEN_ID, 198]            # "<think>\n"
THINK_CLOSE_IDS = [198, THINK_CLOSE_ID, 271]     # "\n</think>\n\n"
MAX_LEN = 4096
IGNORE = -100

BASE_MODEL = "Qwen/Qwen3-4B-Base"
BASE_REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"

# §4.3: identical for every trained run. Every run config repeats this block,
# and train_lora.py refuses to start if any value differs.
FIXED = {
    "base_model": BASE_MODEL,
    "base_revision": BASE_REVISION,
    "max_seq_length": MAX_LEN,
    "lora_r": 64,
    "lora_alpha": 64,
    "lora_dropout": 0.0,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "learning_rate": 1.0e-4,
    "lr_scheduler_type": "cosine",
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "per_device_train_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "packing": False,
    "use_gradient_checkpointing": "unsloth",
    "compute_dtype": "bfloat16",
    "save_steps": 50,
    "save_total_limit": 2,
}

# §4.5 options, tried in this order by the memory test: (load_in_4bit, optimiser name)
PRECISIONS = {
    "bf16_adamw": (False, "adamw_torch"),
    "bf16_adamw8bit": (False, "adamw_8bit"),
    "qlora_adamw": (True, "adamw_torch"),
}

# 36 layers x r=64 x sum(in+out) over the 7 target matrices (= 57,344), §4.3
EXPECTED_LORA_PARAMS = 36 * 64 * 57_344   # 132,120,576

RUN_KINDS = {"core", "control", "bonus", "smoke"}

# ---------------------------------------------------------------- template

def train_text(problem: str, reasoning: str, content: str) -> tuple[str, str]:
    """Appendix A.1. Identical to docs/research/corrupt_ref.py::train_text."""
    prompt = f"Problem:\n{problem}{INSTR}\n\nSolution:\n<think>\n"
    target = f"{reasoning}\n</think>\n\n{content}"
    return prompt, target


def check_tokenizer(tok) -> None:
    """§3.2 step 3. Run at startup of every training process."""
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    got_open, got_close = enc("<think>\n"), enc("\n</think>\n\n")
    assert got_open == THINK_OPEN_IDS, f"'<think>\\n' -> {got_open}, expected {THINK_OPEN_IDS}"
    assert got_close == THINK_CLOSE_IDS, f"'\\n</think>\\n\\n' -> {got_close}, expected {THINK_CLOSE_IDS}"
    assert tok.eos_token_id == EOS_ID, f"eos id {tok.eos_token_id}, expected {EOS_ID}"
    pad = tok.convert_tokens_to_ids("<|vision_pad|>")
    assert pad == PAD_ID, f"<|vision_pad|> -> {pad}, expected {PAD_ID}"


def encode_example(tok, row: dict) -> dict:
    """Build input_ids and labels by hand (§4.6). Prompt and target are tokenized
    separately, then concatenated (§3.2 step 3). Never truncates: raises instead."""
    prompt, target = train_text(row["problem"], row["reasoning_content"], row["content"])
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(target, add_special_tokens=False)["input_ids"]
    uid = row.get("uuid", "?")
    if p[-2:] != THINK_OPEN_IDS:
        raise ValueError(f"{uid}: prompt does not end with <think>\\n ids: {p[-4:]}")
    if THINK_OPEN_ID in t or t.count(THINK_CLOSE_ID) != 1:
        raise ValueError(f"{uid}: target must contain exactly one </think> and no <think>")
    if EOS_ID in p or EOS_ID in t:
        raise ValueError(f"{uid}: EOS id found inside the text")
    ids = p + t + [EOS_ID]
    if len(ids) > MAX_LEN:
        raise ValueError(f"{uid}: {len(ids)} tokens > {MAX_LEN}; the pool should have filtered it (§3.2 step 5)")
    labels = [IGNORE] * len(p) + t + [EOS_ID]
    return {"input_ids": ids, "labels": labels, "n_prompt": len(p), "n_target": len(t) + 1}


class Collator:
    """Right-pads with PAD_ID (labels with -100) and carries example_idx through,
    so the trainer can log which examples made up every step (§4.7)."""

    def __init__(self, pad_id: int = PAD_ID, max_len: int = MAX_LEN, tensor_fn=None):
        self.pad_id, self.max_len, self.tensor_fn = pad_id, max_len, tensor_fn

    def __call__(self, features: list[dict]) -> dict:
        to_t = self.tensor_fn
        if to_t is None:
            import torch
            to_t = lambda x: torch.tensor(x, dtype=torch.long)
        L = max(len(f["input_ids"]) for f in features)
        if L > self.max_len:
            raise ValueError(f"batch has a sequence of {L} tokens > {self.max_len}")
        ids, labels, mask = [], [], []
        for f in features:
            n = len(f["input_ids"])
            assert len(f["labels"]) == n
            ids.append(list(f["input_ids"]) + [self.pad_id] * (L - n))
            labels.append(list(f["labels"]) + [IGNORE] * (L - n))
            mask.append([1] * n + [0] * (L - n))
        return {
            "input_ids": to_t(ids),
            "labels": to_t(labels),
            "attention_mask": to_t(mask),
            "example_idx": to_t([int(f["example_idx"]) for f in features]),
        }


def _tolist(x):
    return x.tolist() if hasattr(x, "tolist") else list(x)


def check_batch(batch: dict, expected: list[dict]) -> int:
    """§4.6 unit test on the trainer's own batch. `expected[i]` is encode_example()
    of example i. Raises AssertionError on the first problem; returns rows checked."""
    ids_b, lab_b = _tolist(batch["input_ids"]), _tolist(batch["labels"])
    mask_b, idx_b = _tolist(batch["attention_mask"]), _tolist(batch["example_idx"])
    for ids, lab, mask, idx in zip(ids_b, lab_b, mask_b, idx_b, strict=True):
        exp = expected[idx]
        n = sum(mask)
        assert len(ids) <= MAX_LEN, f"example {idx}: sequence of {len(ids)} > {MAX_LEN}"
        assert ids[:n] == exp["input_ids"], f"example {idx}: input_ids differ from the hand-built ones"
        assert lab[:n] == exp["labels"], f"example {idx}: labels differ from the hand-built ones"
        assert all(x == IGNORE for x in lab[n:]), f"example {idx}: padding is not masked"
        live = [i for i, x in enumerate(lab) if x != IGNORE]
        assert live, f"example {idx}: no target tokens"
        assert lab[live[-1]] == EOS_ID, f"example {idx}: last target label is {lab[live[-1]]}, not EOS"
        first = live[0]
        assert ids[first - 2:first] == THINK_OPEN_IDS, (
            f"example {idx}: first target token is not right after <think>\\n")
    return len(idx_b)

# ---------------------------------------------------------------- schedule (§4.4)

def steps_per_epoch(n: int, ga: int = FIXED["gradient_accumulation_steps"]) -> int:
    return math.ceil(n / ga)


def warmup_steps(total: int) -> int:
    return max(1, round(0.03 * total))

# ---------------------------------------------------------------- configs

def validate_config(cfg: dict, allow_null_precision: bool = False) -> list[str]:
    """Return a list of problems with a run config (empty list = valid)."""
    errs = []
    fixed = cfg.get("fixed") or {}
    for k, v in FIXED.items():
        if k not in fixed:
            errs.append(f"fixed.{k} missing")
        elif fixed[k] != v:
            errs.append(f"fixed.{k} = {fixed[k]!r}, protocol §4.3 says {v!r}")
    for k in fixed:
        if k not in FIXED:
            errs.append(f"fixed.{k} is not a §4.3 setting")
    run = cfg.get("run") or {}
    missing = [f"run.{k} missing" for k in ("run_id", "kind", "train_file", "n_examples", "epochs",
                                            "max_steps", "warmup_steps", "seed", "output_dir")
               if run.get(k) is None]
    if missing:
        return errs + missing
    if run["kind"] not in RUN_KINDS:
        errs.append(f"run.kind must be one of {sorted(RUN_KINDS)}")
    total = run["epochs"] * steps_per_epoch(run["n_examples"])
    if run["max_steps"] != total:
        errs.append(f"run.max_steps = {run['max_steps']}, §4.4 gives {total}")
    if run["warmup_steps"] != warmup_steps(total):
        errs.append(f"run.warmup_steps = {run['warmup_steps']}, §4.4 gives {warmup_steps(total)}")
    if not isinstance(run["warmup_steps"], int) or not isinstance(run["max_steps"], int):
        errs.append("run.warmup_steps and run.max_steps must be integers, never ratios (§4.4)")
    prec = cfg.get("precision")
    if prec is None and not allow_null_precision:
        errs.append("precision is null: run the §4.5 memory test first, or pass --precision")
    elif prec is not None and prec not in PRECISIONS:
        errs.append(f"precision must be one of {list(PRECISIONS)}")
    if run["kind"] != "smoke" and not run.get("train_file_sha256"):
        errs.append("run.train_file_sha256 is required for non-smoke runs (§11 step 1)")
    errs += validate_think_patch(cfg)
    return errs

# ---------------------------------------------------------------- deviation 5 (setup 2), conditional

THINK_PATCH_ROW = THINK_CLOSE_ID      # row 151668 of the tied embed_tokens / lm_head
HIDDEN_SIZE = 2560                    # Qwen3-4B-Base


def load_think_patch(path: str | Path, sha256: str, hidden: int = HIDDEN_SIZE) -> bytes:
    """The bf16 bytes of e* (docs/deviations.md row 5), checked against the sha256 the config names.
    Returns raw little-endian bf16 bytes; the caller turns them into a tensor."""
    raw = Path(path).read_bytes()
    if len(raw) != 2 * hidden:
        raise ValueError(f"{path}: {len(raw)} bytes, expected {2 * hidden} (bf16 x {hidden})")
    got = hashlib.sha256(raw).hexdigest()
    if got != sha256:
        raise ValueError(f"{path}: sha256 {got} != config {sha256}")
    return raw


def validate_think_patch(cfg: dict) -> list[str]:
    """A setup-2 config names its patch as think_patch: {row, file, sha256}. Setup-1 configs have none."""
    p = cfg.get("think_patch")
    if p is None:
        return []
    errs = [f"think_patch.{k} missing" for k in ("row", "file", "sha256") if k not in p]
    if not errs and p["row"] != THINK_PATCH_ROW:
        errs.append(f"think_patch.row = {p['row']}, deviation 5 patches only {THINK_PATCH_ROW}")
    return errs

# ---------------------------------------------------------------- files

def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def load_rows(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    need = {"uuid", "problem", "reasoning_content", "content"}
    for i, r in enumerate(rows):
        miss = need - r.keys()
        if miss:
            raise ValueError(f"{path} row {i}: missing fields {sorted(miss)}")
    uuids = [r["uuid"] for r in rows]
    if len(set(uuids)) != len(uuids):
        raise ValueError(f"{path}: duplicate uuids")
    return rows
