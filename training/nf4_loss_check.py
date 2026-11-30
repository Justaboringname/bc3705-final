#!/usr/bin/env python
"""Protocol §4.5, "If QLoRA is chosen": mean target-token loss of a trained adapter on the first 20 DEV examples
under the TRAINING stack (the NF4 base of §4.2, loaded with the exact loader of train_lora.load_base), to set next to
the same quantity under the EVAL stack (the pinned 16-bit base), which is already on record in the §5.3 parity file
results/summary/logprobs/parity-<run>.json (vLLM fp16 on a T4, and transformers fp32 on the Mac).

  python training/nf4_loss_check.py --run N1k-s0                    # lab 3060, train env

Examples, prompt + target and the target slice are exactly eval/logprob_ref.py's (dev_rows, encode_rows,
target_logprobs_torch), so the token set is the parity file's (n_tokens is checked against it). The adapter is
applied with peft.PeftModel.from_pretrained on the NF4 base, as trained (bnb 4-bit linear layers, bf16 compute,
lm_head not quantized); log-softmax is taken in fp32. MATH-500 is not touched.

Writes results/raw/logprobs/train-<run>-nf4.jsonl (gitignored) and results/summary/logprobs/nf4-vs-16bit-<run>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from eval import common as EC  # noqa: E402
from eval import logprob_ref as LR  # noqa: E402

import yaml  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="N1k-s0")
    ap.add_argument("--n", type=int, default=20, help="first N DEV examples (§4.5: 20)")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    cfg = yaml.safe_load((ROOT / f"configs/runs/{a.run}.yaml").read_text())
    epochs = cfg["run"]["epochs"]
    adapter_dir = ROOT / f"checkpoints/{a.run}/epoch-{epochs}"
    sha = LR.adapter_sha256(adapter_dir, cfg["adapter"]["sha256"])
    parity_path = ROOT / f"results/summary/logprobs/parity-{a.run.lower()}.json"
    parity = json.loads(parity_path.read_text())

    out_raw = LR.logprobs_path(f"train-{a.run}-nf4")
    out_sum = ROOT / f"results/summary/logprobs/nf4-vs-16bit-{a.run.lower()}.json"
    for p in (out_raw, out_sum):
        if p.exists() and not a.overwrite:
            sys.exit(f"{p} exists; pass --overwrite")

    import torch
    import peft
    import transformers
    from peft import PeftModel
    from train_lora import load_base  # the exact §4.2 loader, NF4

    with tempfile.TemporaryDirectory() as td:
        model, tok, load_info = load_base(True, Path(td))
    model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    model.eval()
    engine = f"unsloth-nf4+transformers=={transformers.__version__}+peft=={peft.__version__}"

    examples = LR.encode_rows(tok, LR.dev_rows(a.n))
    rows = []
    for i, ex in enumerate(examples):
        lps = LR.target_logprobs_torch(model, ex["ids"], ex["n_prompt"], "cuda")
        # LR.make_row only allows float32/float16 (the eval-stack dtypes); this row records the NF4 training stack.
        rows.append({"uuid": ex["uuid"], "n_prompt": ex["n_prompt"], "target_ids": ex["ids"][ex["n_prompt"]:],
                     "logprobs": lps, "model": LR.MODEL, "adapter_sha256": sha,
                     "dtype": "nf4-base/bfloat16-compute", "engine": engine,
                     "device": torch.cuda.get_device_name(0)})
        print(f"[{i + 1}/{len(examples)}] {ex['uuid']}: {len(lps)} target tokens", file=sys.stderr)
    LR.write_rows(out_raw, rows, a.overwrite)

    lps = [v for r in rows for v in r["logprobs"]]
    n_tok, n_bad = len(lps), sum(not math.isfinite(v) for v in lps)
    if n_tok != parity["n_tokens"]:
        sys.exit(f"token count {n_tok} != the parity file's {parity['n_tokens']}: not the same targets")
    nll_nf4 = -sum(lps) / n_tok
    nll_fp16 = -parity["a"]["mean_logprob"]
    nll_fp32 = -parity["b"]["mean_logprob"]
    summary = {
        "kind": "nf4_vs_16bit_loss",
        "protocol": "§4.5 'If QLoRA is chosen'",
        "run": a.run,
        "adapter_sha256": sha,
        "n_examples": len(rows),
        "n_tokens": n_tok,
        "nonfinite": n_bad,
        "train_stack": {"base": "NF4 (bitsandbytes, double quant), bf16 compute, Unsloth loader of §4.2",
                        "engine": engine, "device": torch.cuda.get_device_name(0), "mean_nll": nll_nf4,
                        "loaded_commit_hash": load_info.get("loaded_commit_hash")},
        "eval_stack_fp16": {"source": str(parity_path.relative_to(ROOT)) + " a",
                            "engine": parity["a"]["engine"], "device": parity["a"]["device"],
                            "mean_nll": nll_fp16},
        "eval_stack_fp32": {"source": str(parity_path.relative_to(ROOT)) + " b",
                            "engine": parity["b"]["engine"], "device": parity["b"]["device"],
                            "mean_nll": nll_fp32},
        "gap_nf4_minus_fp16": nll_nf4 - nll_fp16,
        "gap_nf4_minus_fp32": nll_nf4 - nll_fp32,
        "relative_gap_vs_fp32": (nll_nf4 - nll_fp32) / nll_fp32,
    }
    out_sum.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("n_tokens", "nonfinite", "gap_nf4_minus_fp32", "relative_gap_vs_fp32")}
                     | {"nll_nf4": nll_nf4, "nll_fp16": nll_fp16, "nll_fp32": nll_fp32}))


if __name__ == "__main__":
    main()
