#!/usr/bin/env python
"""Teacher-forced per-token log-probs of DEV targets with transformers in fp32 on the Mac (protocol §5.8 (b), §5.3).

  python eval/logprob_ref.py --tag ref-base-fp32 --n 50                                  # §5.8 (b), the bare base
  python eval/logprob_ref.py --tag ref-random-r64-fp32 --n 20 --adapter-dir checkpoints/random-r64
                                                                                          # §5.3 parity, week 1
  python eval/logprob_ref.py --tag ref-N1k-s0-fp32 --n 50 --adapter-dir DIR --adapter-sha256 HEX
                                                                                          # §5.3/§5.8 repeat, N1k-s0

The base is Qwen/Qwen3-4B-Base at the pinned revision, loaded with dtype=float32 (transformers 5.x would otherwise
load config.dtype, bf16), on MPS, or on CPU if MPS is missing or fails (§5.8 (b)). With --adapter-dir the PEFT
adapter is applied with peft.PeftModel.from_pretrained (§5.3 "transformers + PEFT in fp32 on the Mac").

Memory (the reference Mac has 36 GB of unified memory and no swap): the bf16 checkpoint is loaded straight onto the
device (device_map) as stored and cast to fp32 one parameter at a time (exact, see load_model), never as a CPU copy
that is then moved, and never through from_pretrained(dtype=float32), whose load peaked at 23 GiB on MPS. The
target log-probs are computed in chunks of LOGIT_CHUNK positions (lm_head, then log_softmax over the full vocabulary), never as one [L, 151,936]
logits tensor and its log_softmax (about 2.5 GB each at L = 4,096). The values are those of model(...).logits:
Qwen3ForCausalLM computes logits = lm_head(model.model(...).last_hidden_state), and each position's log_softmax
does not depend on the other positions. On 2026-11-20 the earlier one-shot version took the process footprint to
25 GiB on the longest of the first 50 DEV examples and was killed before it could exhaust memory.

Examples are the first N DEV rows in file order (INTERFACES.md section 4.1). For each, prompt + target is
training/train_common.py::encode_example (Appendix A.1, EOS included), and logprobs[t] = log p(target_ids[t] | the
ids before it). One JSONL row per example goes to results/raw/logprobs/<tag>.jsonl (gitignored), in the format of
INTERFACES.md section 10, which eval/logprob_vllm.py writes too and eval/compare_logprobs.py reads.

torch, transformers and peft are imported inside the functions that need them. The pure helpers here (example
selection, the target slice, the row format) are shared with logprob_vllm.py and tested on toy arrays.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

ROW_KEYS = ("uuid", "n_prompt", "target_ids", "logprobs", "model", "adapter_sha256", "dtype", "engine", "device")
MODEL = f"{C.BASE_MODEL}@{C.BASE_REVISION}"
N_DTYPE_CHECK = 50        # §5.8: 50 DEV problems
N_PARITY = 20             # §5.3: 20 DEV targets
LOGIT_CHUNK = 512         # target positions per lm_head + log_softmax call: about 2 x 512 x 151,936 x 4 B = 0.6 GB
TAG_RE = re.compile(r"[A-Za-z0-9._-]{1,80}")

# ---------------------------------------------------------------- examples (shared with logprob_vllm.py)


def dev_rows(n: int, data_root: Path = C.DATA, hashes_path: Path = C.HASHES) -> list[dict]:
    """The first n DEV problems in file order (sha256 checked), as rows for C.T.encode_example."""
    if not 1 <= n <= C.N_DEV:
        raise ValueError(f"n must be in 1..{C.N_DEV}, got {n}")
    return [{"uuid": p.unique_id, "problem": p.problem, "reasoning_content": p.reasoning_content,
             "content": p.content} for p in C.load_problems("dev", data_root, hashes_path)[:n]]


def encode_rows(tok, rows: list[dict]) -> list[dict]:
    """prompt + target ids of each example: C.T.encode_example, the training code, so the target is exactly what
    training learned (Appendix A.1, final EOS 151643 included). Returns {"uuid", "ids", "n_prompt"} per row."""
    out = []
    for r in rows:
        ex = C.T.encode_example(tok, r)
        out.append({"uuid": r["uuid"], "ids": list(ex["input_ids"]), "n_prompt": ex["n_prompt"]})
    return out


def target_slice(n_prompt: int, n_total: int) -> tuple[int, int]:
    """Positions whose next-token distribution scores the target: logits at position p predict token p + 1, so
    target token t (sequence position n_prompt + t) is scored by position n_prompt + t - 1. Returns the half-open
    range [n_prompt - 1, n_total - 1) of logit rows, one per target token."""
    if not 1 <= n_prompt < n_total:
        raise ValueError(f"need 1 <= n_prompt < n_total, got n_prompt={n_prompt}, n_total={n_total}")
    return n_prompt - 1, n_total - 1


def log_softmax(x):
    """Row-wise log-softmax in float64 (numpy reference; the torch path uses torch.log_softmax in float32)."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def target_logprobs_np(logits, ids: list[int], n_prompt: int) -> list[float]:
    """Numpy reference of what logprob_ref computes with torch: logits [L, V] of the whole sequence `ids`
    (len L) -> log p(ids[n_prompt + t] | ids[:n_prompt + t]) for every target token t."""
    import numpy as np
    s, e = target_slice(n_prompt, len(ids))
    lp = log_softmax(np.asarray(logits)[s:e])
    tgt = np.asarray(ids[n_prompt:], dtype=np.int64)
    return [float(v) for v in lp[np.arange(len(tgt)), tgt]]

# ---------------------------------------------------------------- adapter and rows (shared)


def adapter_sha256(adapter_dir: Path, expected: str | None = None) -> str:
    """sha256 of adapter_model.safetensors (the §5.3 hand-off hash). The adapter must be a safetensors PEFT
    adapter on Qwen/Qwen3-4B-Base (§4.2 abort check, §4.9), and equal `expected` when given (§5.12 item 7)."""
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("base_model_name_or_path") != C.BASE_MODEL:
        raise ValueError(f"{adapter_dir}: base_model_name_or_path {cfg.get('base_model_name_or_path')!r}, "
                         f"expected {C.BASE_MODEL!r}")
    st = adapter_dir / "adapter_model.safetensors"
    if not st.exists():
        raise ValueError(f"{st} missing: adapters are saved as safetensors (§4.9)")
    sha = C.sha256_file(st)
    if expected is not None and sha != expected:
        raise ValueError(f"{st}: sha256 {sha} != expected {expected}")
    return sha


def make_row(uuid: str, ids: list[int], n_prompt: int, logprobs: list[float], *, adapter_sha256: str | None,
             dtype: str, engine: str, device: str) -> dict:
    """One row of results/raw/logprobs/<tag>.jsonl (INTERFACES.md section 10), keys in ROW_KEYS order."""
    target = list(ids[n_prompt:])
    if len(logprobs) != len(target):
        raise ValueError(f"{uuid}: {len(logprobs)} log-probs for {len(target)} target tokens")
    if dtype not in ("float32", "float16"):
        raise ValueError(f"dtype must be float32 or float16, got {dtype!r}")
    return {"uuid": uuid, "n_prompt": n_prompt, "target_ids": target, "logprobs": [float(v) for v in logprobs],
            "model": MODEL, "adapter_sha256": adapter_sha256, "dtype": dtype, "engine": engine, "device": device}


def logprobs_path(tag: str, results_root: Path = C.RESULTS) -> Path:
    """results/raw/logprobs/<tag>.jsonl (gitignored with results/raw/)."""
    if not TAG_RE.fullmatch(tag or ""):
        raise ValueError(f"tag must match {TAG_RE.pattern}, got {tag!r}")
    return Path(results_root) / "raw" / "logprobs" / f"{tag}.jsonl"


def write_rows(path: Path, rows: list[dict], overwrite: bool = False) -> None:
    """Whole-file write in prep's layout. Non-finite log-probs are kept as JSON NaN / -Infinity, never coerced,
    so compare_logprobs.py can count them (§5.8)."""
    if Path(path).exists() and not overwrite:
        raise ValueError(f"{path} exists; pass --overwrite to replace it")
    for r in rows:
        if tuple(r) != ROW_KEYS:
            raise ValueError(f"row keys {tuple(r)}, expected {ROW_KEYS}")
    C.write_jsonl(path, rows)

# ---------------------------------------------------------------- transformers + PEFT, fp32 (Mac)


def pick_device(requested: str) -> str:
    """"auto": MPS when torch has it, else CPU (§5.8 (b))."""
    import torch
    if requested == "cpu":
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if requested == "mps":
        raise ValueError("MPS requested but not available")
    return "cpu"


def checkpoint_dtypes(local_files_only: bool = False) -> set[str]:
    """The stored dtypes of every tensor in the pinned base checkpoint, read from the safetensors headers only."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    snap = Path(snapshot_download(C.BASE_MODEL, revision=C.BASE_REVISION, allow_patterns=["*.safetensors"],
                                  local_files_only=local_files_only))
    out: set[str] = set()
    for f in sorted(snap.glob("*.safetensors")):
        with safe_open(str(f), framework="pt") as sf:
            out.update(sf.get_slice(k).get_dtype() for k in sf.keys())
    return out


def cast_params_fp32(model, device: str) -> None:
    """Cast every parameter to fp32 in place, one at a time, releasing each bf16 copy (and, on MPS, the allocator's
    cache) before the next, so peak memory stays near the fp32 weights. model.parameters() yields a tied weight
    (lm_head = embed_tokens) once, so it stays tied. Floating buffers must already be fp32 (rotary inv_freq is
    computed in fp32 whatever the load dtype)."""
    import torch
    for p in model.parameters():
        if p.dtype != torch.float32:
            p.data = p.data.float()
            if device == "mps":
                torch.mps.empty_cache()
    bad = sorted(f"{n} {b.dtype}" for n, b in model.named_buffers() if b.is_floating_point()
                 and b.dtype != torch.float32)
    if bad:
        raise ValueError(f"non-fp32 floating buffers after a bf16 load: {bad}")
    model.config.dtype = torch.float32


def load_model(adapter_dir: Path | None, local_files_only: bool = False, device: str = "cpu"):
    """The pinned base in fp32, eval mode, on `device`, plus the PEFT adapter if given. Returns (model, engine).
    The checkpoint stores bf16 (checked from its headers), so it is loaded onto the device as stored (about 8 GB)
    and cast to fp32 in place by cast_params_fp32. bf16 -> fp32 is exact, so the weights equal those of
    from_pretrained(dtype=float32), which on this Mac briefly needs more memory than it has (module docstring)."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    stored = checkpoint_dtypes(local_files_only)
    if stored != {"BF16"}:
        raise ValueError(f"the base checkpoint stores {sorted(stored)}, not only BF16: loading it as bf16 would not "
                         "be lossless")
    model = AutoModelForCausalLM.from_pretrained(C.BASE_MODEL, revision=C.BASE_REVISION, dtype=torch.bfloat16,
                                                 device_map=device, local_files_only=local_files_only)
    cast_params_fp32(model, device)
    engine = f"transformers=={transformers.__version__}"
    if adapter_dir is not None:
        import peft
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False, torch_device=device)
        engine += f"+peft=={peft.__version__}"
    model.eval()
    bad = sorted({str(p.dtype) for p in model.parameters()} - {"torch.float32"})
    if bad:
        raise ValueError(f"model has non-fp32 parameters {bad}; §5.8 (b) is an fp32 reference")
    return model, engine


def causal_lm(model):
    """The causal LM itself: under a PEFT wrapper, its base model, whose LoRA layers are injected in place and stay
    active in its own forward."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def target_logprobs_torch(model, ids: list[int], n_prompt: int, device: str,
                          chunk: int = LOGIT_CHUNK) -> list[float]:
    """The torch twin of target_logprobs_np: one forward pass of the decoder over prompt + target, then, for the
    target_slice rows in chunks of `chunk`, lm_head, fp32 log-softmax over the full vocabulary, and the gather at
    the target ids. Same values as log_softmax(model(...).logits[0, s:e]) (see the module docstring)."""
    import torch
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    s, e = target_slice(n_prompt, len(ids))
    lm = causal_lm(model)
    out: list[float] = []
    with torch.inference_mode():
        x = torch.tensor([ids], dtype=torch.long, device=device)
        h = lm.model(input_ids=x, use_cache=False).last_hidden_state[0]          # [L, hidden], after the final norm
        tgt = torch.tensor(ids[n_prompt:], dtype=torch.long, device=device)
        for a in range(s, e, chunk):
            b = min(a + chunk, e)
            lp = torch.log_softmax(lm.lm_head(h[a:b]).float(), dim=-1)
            out += lp.gather(-1, tgt[a - s:b - s, None])[:, 0].cpu().tolist()
    return out


def run(examples: list[dict], model, engine: str, device: str, adapter_sha: str | None) -> list[dict]:
    """Log-probs of every example on one device; raises whatever torch raises (main falls back to CPU)."""
    model.to(device)
    rows = []
    for i, ex in enumerate(examples):
        lps = target_logprobs_torch(model, ex["ids"], ex["n_prompt"], device)
        rows.append(make_row(ex["uuid"], ex["ids"], ex["n_prompt"], lps, adapter_sha256=adapter_sha,
                             dtype="float32", engine=engine, device=device))
        bad = sum(not math.isfinite(v) for v in lps)
        print(f"[{i + 1}/{len(examples)}] {ex['uuid']}: {len(lps)} target tokens, {bad} non-finite", file=sys.stderr)
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="output name: results/raw/logprobs/<tag>.jsonl")
    ap.add_argument("--n", type=int, default=N_DTYPE_CHECK, help="first N DEV rows (50 for §5.8, 20 for §5.3)")
    ap.add_argument("--adapter-dir", type=Path, help="PEFT adapter directory (none = the bare base)")
    ap.add_argument("--adapter-sha256", help="expected sha256 of adapter_model.safetensors")
    ap.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    ap.add_argument("--local-files-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--data-root", type=Path, default=C.DATA)
    ap.add_argument("--hashes", type=Path, default=C.HASHES)
    ap.add_argument("--results-root", type=Path, default=C.RESULTS)
    a = ap.parse_args(argv)
    try:
        out = logprobs_path(a.tag, a.results_root)
        if out.exists() and not a.overwrite:
            raise ValueError(f"{out} exists; pass --overwrite to replace it")
        sha = adapter_sha256(a.adapter_dir, a.adapter_sha256) if a.adapter_dir else None
        if a.adapter_sha256 and not a.adapter_dir:
            raise ValueError("--adapter-sha256 needs --adapter-dir")
        tok = C.load_tokenizer("base", local_files_only=a.local_files_only)
        examples = encode_rows(tok, dev_rows(a.n, a.data_root, a.hashes))
        device = pick_device(a.device)
        model, engine = load_model(a.adapter_dir, a.local_files_only, device)
    except ValueError as e:
        sys.exit(f"logprob_ref: {e}")
    failed = None
    try:
        rows = run(examples, model, engine, device, sha)
    except (RuntimeError, NotImplementedError) as e:
        if device != "mps" or a.device == "mps":
            raise
        failed = f"{type(e).__name__}: {e}"
    if failed:
        # Free the MPS copy before a CPU copy exists: two 16 GB copies do not fit in 36 GB without swap.
        import gc
        import torch
        model = None
        gc.collect()
        torch.mps.empty_cache()
        print(f"MPS failed ({failed}); reloading on CPU and redoing every example (§5.8 (b))", file=sys.stderr)
        model, engine = load_model(a.adapter_dir, a.local_files_only, "cpu")
        rows = run(examples, model, engine, "cpu", sha)
    write_rows(out, rows, a.overwrite)
    n_tok = sum(len(r["logprobs"]) for r in rows)
    n_bad = sum(not math.isfinite(v) for r in rows for v in r["logprobs"])
    print(json.dumps({"out": str(out), "examples": len(rows), "target_tokens": n_tok, "nonfinite": n_bad,
                      "engine": engine, "device": rows[0]["device"], "adapter_sha256": sha}))


if __name__ == "__main__":
    main()
