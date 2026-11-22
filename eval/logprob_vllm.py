#!/usr/bin/env python
"""Teacher-forced per-token log-probs of DEV targets through vLLM on a Kaggle T4 (protocol §5.8 (a), §5.3 parity).

  python eval/logprob_vllm.py --tag vllm-base-fp16 --n 50                                   # §5.8 (a)
  python eval/logprob_vllm.py --tag vllm-random-r64-fp16 --n 20 --adapter-dir DIR --adapter-sha256 HEX
                                                                                             # §5.3 parity, week 1
  python eval/logprob_vllm.py --tag vllm-N1k-s0-fp16 --n 50 --adapter-dir DIR --adapter-sha256 HEX
                                                                                             # §5.3/§5.8 repeat

The quantity is the one eval/logprob_ref.py computes in fp32 on the Mac, through the serving path of §5.3:
  LLM(model=Qwen/Qwen3-4B-Base, revision=<pin>, tokenizer_revision=<pin>, dtype="half", generation_config="vllm",
      max_model_len=12288 [, enable_lora=True, max_lora_rank=64, max_loras=1])
  one request per example: TokensPrompt(prompt_token_ids=prompt + target ids) with
      SamplingParams(max_tokens=1, prompt_logprobs=0) [and LoRARequest(name, 1, adapter_dir)]
with VLLM_ENABLE_V1_MULTIPROCESSING=0 set before vLLM is imported. The engine values come from eval/common.py
(C.ENGINE_KWARGS, C.LORA_KWARGS, C.ENGINE_ENV); this script builds its own LLM and does not import engines.py.

Checked at the v0.33.0 tag: RequestOutput.prompt_logprobs is a list as long as the prompt whose element 0 is None
and whose element p is {prompt_ids[p]: Logprob(logprob, rank, decoded_token)} (vllm/logprobs.py
create_prompt_logprobs, append_logprobs_for_next_position). The values are the fp32 log-softmax of the fp16 logits
(vllm/v1/worker/gpu_model_runner.py _get_prompt_logprobs_dict, Sampler.compute_logprobs), with no sampling
processors applied. Requests with prompt_logprobs skip the prefix-cache read (SamplingParams.__post_init__).

Writes results/raw/logprobs/<tag>.jsonl in the format of INTERFACES.md section 10. --dtype float32 is only for
the §5.8 fallback stack.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import logprob_ref as LR  # noqa: E402

PROMPT_LOGPROBS = 0           # §5.8 (a): the log-prob of each prompt token only
MAX_TOKENS = 1
VLLM_DTYPES = {"half": "float16", "float32": "float32"}

# ---------------------------------------------------------------- pure parts (tested with fake outputs)


def _logprob_value(v) -> float:
    """A vLLM Logprob object (its .logprob) or a bare float."""
    return float(getattr(v, "logprob", v))


def prompt_logprobs_to_targets(prompt_logprobs, ids: list[int], n_prompt: int) -> list[float]:
    """Target log-probs from RequestOutput.prompt_logprobs for the sequence `ids` = prompt + target:
    logprobs[t] = prompt_logprobs[n_prompt + t][ids[n_prompt + t]]. Element 0 must be None (vLLM never scores the
    first prompt token), and every scored position must hold its own prompt token id."""
    LR.target_slice(n_prompt, len(ids))
    plp = list(prompt_logprobs) if prompt_logprobs is not None else None
    if plp is None or len(plp) != len(ids):
        raise ValueError(f"prompt_logprobs has {None if plp is None else len(plp)} entries for {len(ids)} prompt ids")
    if plp[0] is not None:
        raise ValueError("prompt_logprobs[0] is not None: positions are not aligned with the prompt ids")
    out = []
    for pos in range(n_prompt, len(ids)):
        entry = plp[pos]
        if entry is None or ids[pos] not in entry:
            raise ValueError(f"position {pos}: no log-prob for prompt token {ids[pos]}")
        out.append(_logprob_value(entry[ids[pos]]))
    return out


def engine_kwargs(dtype: str, with_lora: bool, gpu_memory_utilization: float | None = None,
                  tensor_parallel_size: int = 1, pipeline_parallel_size: int = 1, enforce_eager: bool = False) -> dict:
    """LLM(...) keyword arguments: the pinned base and tokenizer revisions, the §5.3 engine values from common.py,
    max_model_len 12,288 (every DEV prompt + target is <= 4,096 tokens, §3.2 step 5), and LoRA for an adapter.
    The parallel sizes are only for the §5.8 fp32 fallback stack (float32 across both T4s)."""
    if dtype not in VLLM_DTYPES:
        raise ValueError(f"dtype must be one of {list(VLLM_DTYPES)}, got {dtype!r}")
    if tensor_parallel_size < 1 or pipeline_parallel_size < 1:
        raise ValueError("parallel sizes must be >= 1")
    kw = {"model": C.BASE_MODEL, "revision": C.BASE_REVISION, "tokenizer_revision": C.BASE_REVISION,
          **C.ENGINE_KWARGS, "dtype": dtype, "max_model_len": C.MAX_MODEL_LEN}
    if with_lora:
        kw.update(C.LORA_KWARGS)
    if gpu_memory_utilization is not None:
        kw["gpu_memory_utilization"] = gpu_memory_utilization
    if tensor_parallel_size > 1:
        kw["tensor_parallel_size"] = tensor_parallel_size
    if pipeline_parallel_size > 1:
        kw["pipeline_parallel_size"] = pipeline_parallel_size
    if enforce_eager:                   # the lab 3060 (INTERFACES reading 47): no CUDA graphs, so the KV cache fits
        kw["enforce_eager"] = True
    return kw

# ---------------------------------------------------------------- vLLM (Kaggle)


def run(examples: list[dict], adapter_dir: Path | None, adapter_sha: str | None, dtype: str,
        gpu_memory_utilization: float | None = None, tensor_parallel_size: int = 1,
        pipeline_parallel_size: int = 1, enforce_eager: bool = False) -> list[dict]:
    """All examples in one LLM.generate call (outputs come back in request order); returns logprob rows in
    example order."""
    kw = engine_kwargs(dtype, adapter_dir is not None, gpu_memory_utilization, tensor_parallel_size,
                       pipeline_parallel_size, enforce_eager)
    os.environ.update(C.ENGINE_ENV)                 # before vLLM is imported (§5.3 determinism)
    import torch
    import vllm
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest

    llm = LLM(**kw)
    C.check_base_tokenizer(llm.get_tokenizer())     # §3.2 step 3 on the engine's tokenizer
    sp = SamplingParams(max_tokens=MAX_TOKENS, prompt_logprobs=PROMPT_LOGPROBS)
    lora = LoRARequest("adapter", 1, str(adapter_dir)) if adapter_dir is not None else None
    outs = llm.generate([TokensPrompt(prompt_token_ids=ex["ids"]) for ex in examples], sp, lora_request=lora)
    if len(outs) != len(examples):
        raise ValueError(f"{len(outs)} outputs for {len(examples)} requests")
    engine, device = f"vllm=={vllm.__version__}", torch.cuda.get_device_name(0)
    rows = []
    for ex, o in zip(examples, outs):
        if list(o.prompt_token_ids) != ex["ids"]:
            raise ValueError(f"{ex['uuid']}: vLLM's prompt ids differ from ours")
        lps = prompt_logprobs_to_targets(o.prompt_logprobs, ex["ids"], ex["n_prompt"])
        rows.append(LR.make_row(ex["uuid"], ex["ids"], ex["n_prompt"], lps, adapter_sha256=adapter_sha,
                                dtype=VLLM_DTYPES[dtype], engine=engine, device=device))
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="output name: results/raw/logprobs/<tag>.jsonl")
    ap.add_argument("--n", type=int, default=LR.N_DTYPE_CHECK, help="first N DEV rows (50 for §5.8, 20 for §5.3)")
    ap.add_argument("--adapter-dir", type=Path, help="PEFT adapter directory (none = the bare base)")
    ap.add_argument("--adapter-sha256", help="expected sha256 of adapter_model.safetensors")
    ap.add_argument("--dtype", choices=list(VLLM_DTYPES), default=C.ENGINE_KWARGS["dtype"],
                    help="half (default, §5.8); float32 only for the §5.8 fallback stack")
    ap.add_argument("--gpu-memory-utilization", type=float,
                    help="lower vLLM's default only if the prompt-logprob pass runs out of memory; log it")
    ap.add_argument("--tensor-parallel-size", type=int, default=1, help="§5.8 fallback stack only")
    ap.add_argument("--pipeline-parallel-size", type=int, default=1, help="§5.8 fallback stack only")
    ap.add_argument("--enforce-eager", action="store_true",
                    help="the lab 3060 only (INTERFACES reading 47; the T_C records of deviation 3)")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--data-root", type=Path, default=C.DATA)
    ap.add_argument("--hashes", type=Path, default=C.HASHES)
    ap.add_argument("--results-root", type=Path, default=C.RESULTS)
    a = ap.parse_args(argv)
    try:
        out = LR.logprobs_path(a.tag, a.results_root)
        if out.exists() and not a.overwrite:
            raise ValueError(f"{out} exists; pass --overwrite to replace it")
        if a.adapter_sha256 and not a.adapter_dir:
            raise ValueError("--adapter-sha256 needs --adapter-dir")
        sha = LR.adapter_sha256(a.adapter_dir, a.adapter_sha256) if a.adapter_dir else None
        examples = LR.encode_rows(C.load_tokenizer("base"), LR.dev_rows(a.n, a.data_root, a.hashes))
        rows = run(examples, a.adapter_dir, sha, a.dtype, a.gpu_memory_utilization, a.tensor_parallel_size,
                   a.pipeline_parallel_size, a.enforce_eager)
        LR.write_rows(out, rows, a.overwrite)
    except ValueError as e:
        sys.exit(f"logprob_vllm: {e}")
    n_tok = sum(len(r["logprobs"]) for r in rows)
    n_bad = sum(not math.isfinite(v) for r in rows for v in r["logprobs"])
    print(json.dumps({"out": str(out), "examples": len(rows), "target_tokens": n_tok, "nonfinite": n_bad,
                      "engine": rows[0]["engine"], "device": rows[0]["device"], "dtype": rows[0]["dtype"],
                      "adapter_sha256": sha, "gpu_memory_utilization": a.gpu_memory_utilization,
                      "tensor_parallel_size": a.tensor_parallel_size,
                      "pipeline_parallel_size": a.pipeline_parallel_size}))


if __name__ == "__main__":
    main()
