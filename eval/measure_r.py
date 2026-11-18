#!/usr/bin/env python
"""Measure R, the aggregate generated tokens per second of one Kaggle T4 x2 session (protocol §5.7).

The workload is fixed by §5.7: the base model, the 200 DEV prompts in the training template (Appendix A.1), k = 4,
SamplingParams(min_tokens = max_tokens = L-bar, ignore_eos=True), with the two-process layout of §5.3 (one
process per T4, problems split by index parity). Wall clock runs from process start, so model load and compile
count. L-bar is the student value, `python eval/k_rule.py lbar` (R depends on output length).

  CUDA_VISIBLE_DEVICES=0 python eval/measure_r.py --gpu 0 --session-id k1119r --lbar 2240 --eval-commit <sha> &
  CUDA_VISIBLE_DEVICES=1 python eval/measure_r.py --gpu 1 --session-id k1119r --lbar 2240 --eval-commit <sha>

Each process adds its part to results/sessions/<session_id>-R.json; once both parts are there the file also holds
R = all generated tokens / (last process end - first process start), which eval/k_rule.py reads.
"""
from __future__ import annotations

import os
import time

PROCESS_T0 = time.time()        # as early as possible; process_start_epoch() refines it on Linux

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import engines as E  # noqa: E402
from eval import generate as G  # noqa: E402
from eval import k_rule as K  # noqa: E402
from eval import prompts as PR  # noqa: E402

K_R = 4                          # §5.7: k = 4
GROUP = "B0z"                    # base weights, Appendix A.1 prompt, no adapter


def process_start_epoch() -> float:
    """Wall-clock time this process started: /proc/self/stat field 22 (clock ticks since boot) + /proc/stat btime
    on Linux (Kaggle); the module's first-line time elsewhere."""
    try:
        stat = Path("/proc/self/stat").read_text()
        ticks = int(stat.rsplit(")", 1)[1].split()[19])
        btime = next(int(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                     if line.startswith("btime"))
        return btime + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError, StopIteration):
        return PROCESS_T0


def r_requests(prompts: list[PR.Prompt], lbar: int, k: int = K_R) -> list[E.GenRequest]:
    """k requests per prompt (seeds 0..k-1), each forced to exactly lbar tokens: §5.3 sampling, min_tokens =
    max_tokens = lbar, ignore_eos, and no stop strings or stop ids (they could end an output early)."""
    if lbar < 1:
        raise ValueError("lbar must be >= 1")
    return [E.GenRequest(p.token_ids, {**C.SAMPLING, "n": 1, "seed": j, "min_tokens": lbar, "max_tokens": lbar,
                                       "ignore_eos": True})
            for p in prompts for j in range(k)]


def part_record(gpu: int, outputs: list[E.GenOutput], lbar: int, start: float, end: float, engine: E.Engine) -> dict:
    """One process's measurement. Every output must have exactly lbar tokens."""
    bad = [i for i, o in enumerate(outputs) if len(o.token_ids) != lbar]
    if bad:
        raise ValueError(f"{len(bad)} outputs do not have exactly {lbar} tokens (min_tokens = max_tokens)")
    tokens = sum(len(o.token_ids) for o in outputs)
    return {"part": gpu, "requests": len(outputs), "lbar": lbar, "k": K_R, "generated_tokens": tokens,
            "start_epoch": start, "end_epoch": end, "wall_seconds": end - start,
            "tokens_per_second_part": tokens / (end - start), "engine": engine.info(),
            "kv_cache": engine.kv_cache_info()}


def add_part(results_root: Path, session_id: str, record: dict, n_gpus: int) -> dict:
    """Store this part in results/sessions/<session_id>-R.json; add the aggregate R once all parts are in."""
    def fn(doc):
        doc.pop("records", None)
        doc.setdefault("parts", {})[f"part-{record['part']}"] = record
        doc["n_gpus"] = n_gpus
        if len(doc["parts"]) == n_gpus:
            doc["aggregate"] = K.r_from_parts(doc["parts"])
    return G.update_session(results_root, session_id, fn, suffix="-R")


def main(argv=None, *, engine_factory=None, base_tok=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--session-id", required=True)
    ap.add_argument("--lbar", type=int, required=True, help="round(L-bar) from `python eval/k_rule.py lbar`")
    ap.add_argument("--n-gpus", type=int, default=2)
    ap.add_argument("--backend", choices=E.BACKENDS, default="vllm")
    ap.add_argument("--eval-commit")
    ap.add_argument("--data-root", type=Path, default=C.DATA)
    ap.add_argument("--hashes", type=Path, default=C.HASHES)
    ap.add_argument("--results-root", type=Path, default=C.RESULTS)
    a = ap.parse_args(argv)
    start = process_start_epoch()
    try:
        G.session_file(a.results_root, a.session_id)               # validates the id
        dev = C.load_problems("dev", a.data_root, a.hashes)
        share = C.gpu_share(dev, a.gpu, a.n_gpus)
        tok = base_tok if base_tok is not None else C.load_tokenizer("base")
        ctx = PR.PromptContext("dev", base_tok=tok)
        longest = PR.longest_prompt(GROUP, dev, ctx)[0]
        if longest + a.lbar > C.MAX_MODEL_LEN:
            raise ValueError(f"longest DEV prompt {longest} + {a.lbar} > {C.MAX_MODEL_LEN}")
        cfg = E.EngineConfig(group=GROUP, max_model_len=C.max_model_len(GROUP, longest))
        cuda = str(a.gpu) if (a.backend == "vllm" and a.n_gpus > 1) else None
        engine = (engine_factory(cfg) if engine_factory else
                  E.make_engine(a.backend, cfg, dataset="dev", tokenizer=tok, cuda_visible_devices=cuda))
        C.check_base_tokenizer(engine.get_tokenizer(), dev_problem=dev[0].problem)
        outs = engine.generate(r_requests([PR.build_prompt(GROUP, p, 0, ctx) for p in share], a.lbar))
        rec = part_record(a.gpu, outs, a.lbar, start, time.time(), engine)
        rec["eval_commit"] = a.eval_commit or C.git_commit()
        rec["environment"] = G.environment_info(freeze=a.backend == "vllm")
        doc = add_part(a.results_root, a.session_id, rec, a.n_gpus)
    except (ValueError, AssertionError) as e:
        sys.exit(f"measure_r.py: {e}")
    print(json.dumps({"part": rec["part"], "tokens": rec["generated_tokens"],
                      "wall_seconds": round(rec["wall_seconds"], 1), "aggregate": doc.get("aggregate")}, indent=2))
    return doc


if __name__ == "__main__":
    main()
