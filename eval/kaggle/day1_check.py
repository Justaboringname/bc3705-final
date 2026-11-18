#!/usr/bin/env python
"""Yihan's Kaggle day-1 checks (protocol §12 "Day-1 environment check", §4.1 eval env, §5.3, §5.7 "Quota
conversion"). Run on Kaggle T4 x2 from the repo root, in a "Save & Run All" version (eval/kaggle/README.md):

  python eval/kaggle/day1_check.py --session-id k1119-day1 --install --data-root /kaggle/input/bc3705-data

It does, and records in results/sessions/<session_id>.json (kind "day1" and "day1-generate"):
1. `python -V`: vLLM 0.33.0 needs Python 3.11-3.14 (§4.1, UNVERIFIED for Kaggle's image).
2. `nvidia-smi`: two Tesla T4, driver and CUDA version.
3. `pip install -r eval/requirements-eval.txt` (vllm==0.33.0, math-verify[antlr4_11_0]==0.9.0), then `pip freeze`
   to results/sessions/<session_id>.pip-freeze.txt: commit it as eval/requirements-eval.lock (§4.1).
   In a fresh interpreter: the vLLM, jinja2 (Ref chat template), pytest (§5.12 item 6) and math_verify imports.
4. On each T4 in its own process (the §5.3 two-process layout): the §3.2 step 3 tokenizer assertions on
   llm.get_tokenizer(), the §5.3 output-cap assertion (exactly 4,096 tokens), a 10-prompt LLM.generate in the
   training template (DEV rows, or toy problems without --data-root; never MATH-500), the per-request seed
   check (same seed -> same ids within a batch and across calls; another seed -> different ids), the KV-cache
   line, and the Ref tokenizer's EOS (the EOS vLLM uses for Ref, renderers/base.py L444-451).
5. Keeps the session open until --hold-minutes (default 30) after start, for the §5.7 quota reading: read the
   GPU quota meter before you start the version and after it ends, and record both with
   `python eval/kaggle/run_session.py record-quota`.
If vLLM 0.33.0 fails to install or generate, §4.1 says: pin the newest release that works (>= 0.8.5), edit
eval/requirements-eval.txt and record the pin in the protocol before the pre-registration commit.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import engines as E  # noqa: E402
from eval import generate as G  # noqa: E402
from eval import prompts as PR  # noqa: E402

PY_OK = ((3, 11), (3, 14))          # vLLM 0.33.0 requires Python 3.11-3.14 (research-tooling.md section 0)
N_PROMPTS = 10
SEED_CHECK_TOKENS = 512
TOY_PROBLEMS = [f"What is {a} + {b}?" for a, b in [(2, 3), (17, 25), (101, 99), (7, 8), (12, 30), (45, 55),
                                                     (3, 4), (60, 6), (14, 28), (9, 91)]]
IMPORTS = ("vllm", "jinja2", "pytest", "math_verify", "transformers", "torch")


def python_ok(v=sys.version_info) -> bool:
    return PY_OK[0] <= tuple(v[:2]) <= PY_OK[1]


def day1_problems(data_root: Path | None, hashes: Path, n: int = N_PROMPTS) -> list[C.Problem]:
    """The first n DEV problems if the DEV file is there (sha256 checked), else n toy problems. Never MATH-500."""
    if data_root is not None and C.data_file("dev", data_root).exists():
        return C.load_problems("dev", data_root, hashes)[:n]
    return [C.Problem("dev", i, f"toy-{i}", q, "", "", None, None) for i, q in enumerate(TOY_PROBLEMS[:n])]


def import_versions() -> dict:
    """Import each package in a fresh interpreter (after the pip install) and report its version or the error."""
    out = {}
    for mod in IMPORTS:
        p = subprocess.run([sys.executable, "-c", f"import {mod}; print(getattr({mod}, '__version__', 'ok'))"],
                           capture_output=True, text=True, timeout=600)
        out[mod] = p.stdout.strip() if p.returncode == 0 else f"FAILED: {(p.stderr or '').strip()[-300:]}"
    return out


def first_difference(a: list[int], b: list[int]) -> int | None:
    """The first token index where two id lists differ (the shorter length if one is a prefix); None if equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def seed_check(engine: E.Engine, prompt: PR.Prompt) -> dict:
    """§12 "per-request seed check (n=1, seed=j)": seed 0 twice in one batch gives the same ids, and seed 1 gives
    different ids (with overwhelming probability at T = 0.6 over 512 tokens). These two decide "ok".
    Seed 0 again in a second call, alone, is reported with the first token where it diverges, but does not decide:
    a T4 has no batch invariance, so outputs may differ with batch composition (§5.3, §5.11)."""
    kw = lambda j: {**C.sampling_kwargs("B0z", j), "max_tokens": SEED_CHECK_TOKENS}
    a, b, c = engine.generate([E.GenRequest(prompt.token_ids, kw(0)), E.GenRequest(prompt.token_ids, kw(0)),
                               E.GenRequest(prompt.token_ids, kw(1))])
    (d,) = engine.generate([E.GenRequest(prompt.token_ids, kw(0))])
    res = {"same_seed_same_batch": a.token_ids == b.token_ids, "other_seed_differs": a.token_ids != c.token_ids}
    return {"ok": all(res.values()), **res, "same_seed_across_calls": a.token_ids == d.token_ids,
            "across_calls_first_difference": first_difference(list(a.token_ids), list(d.token_ids)),
            "across_calls_decides": False}


def generate_part(a) -> int:
    """Step 4 on one GPU (CUDA_VISIBLE_DEVICES set by the parent)."""
    rec = {"kind": "day1-generate", "part": a.gpu, "started": C.utc_now(), "checks": {}}
    t0 = time.time()
    try:
        tok = C.load_tokenizer("base")
        problems = day1_problems(a.data_root, a.hashes)
        ctx = PR.PromptContext("dev", base_tok=tok)
        prompts = [PR.build_prompt("B0z", p, 0, ctx) for p in problems]
        engine = E.make_engine(a.backend, E.EngineConfig(group="B0z", max_model_len=C.MAX_MODEL_LEN), dataset="dev",
                               tokenizer=tok)
        rec["engine"] = engine.info()
        rec["checks"]["tokenizer"] = G.check_engine_tokenizer("B0z", engine.get_tokenizer(), problems[0], prompts[0])
        rec["checks"]["output_cap"] = G.output_cap_check(engine, prompts[0].token_ids)
        t1 = time.time()
        outs = engine.generate([E.GenRequest(p.token_ids, C.sampling_kwargs("B0z", 0)) for p in prompts])
        dt = time.time() - t1
        n_tok = sum(len(o.token_ids) for o in outs)
        rec["checks"]["generate_10"] = {"ok": len(outs) == len(prompts), "prompts": len(prompts),
                                        "source": "DEV" if problems[0].unique_id[:4] != "toy-" else "toy",
                                        "seconds": round(dt, 1), "generated_tokens": n_tok,
                                        "tokens_per_second": n_tok / dt if dt else None,
                                        "finish_reasons": [o.finish_reason for o in outs],
                                        "stop_reasons": [o.stop_reason for o in outs]}
        rec["checks"]["seed"] = seed_check(engine, prompts[0])
        rec["checks"]["kv_cache"] = G.kv_check(engine)
        try:
            ref = C.load_tokenizer("ref")
            rec["ref_tokenizer"] = {"ok": True, "eos_token_id": ref.eos_token_id,
                                    "chat_template_renders": bool(PR.ref_prompt_text(problems[0].problem, ref))}
        except Exception as e:  # jinja2 missing, or the Ref check failed: both are day-1 findings
            rec["ref_tokenizer"] = {"ok": False, "detail": f"{type(e).__name__}: {e}"}
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["finished"], rec["wall_seconds"] = C.utc_now(), round(time.time() - t0, 1)
    ok = "error" not in rec and all(v.get("ok") for v in rec["checks"].values()) and rec["ref_tokenizer"]["ok"]
    rec["ok"] = ok
    G.append_session_record(a.results_root, a.session_id, rec)
    print(json.dumps(rec, indent=2, default=str), flush=True)
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", nargs="?", default="all", choices=["all", "generate"],
                    help="'generate' is the per-GPU child process; run without it")
    ap.add_argument("--session-id", required=True)
    ap.add_argument("--install", action="store_true", help="pip install -r eval/requirements-eval.txt first")
    ap.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--gpu", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--hold-minutes", type=float, default=30.0, help="keep the session open this long (§5.7)")
    ap.add_argument("--backend", choices=E.BACKENDS, default="vllm")
    ap.add_argument("--data-root", type=Path, help="folder with dev/DEV.jsonl (the bc3705-data dataset)")
    ap.add_argument("--hashes", type=Path, default=C.HASHES)
    ap.add_argument("--results-root", type=Path, default=C.RESULTS)
    a = ap.parse_args(argv)
    G.session_file(a.results_root, a.session_id)                    # validates the id
    if a.mode == "generate":
        return generate_part(a)

    t0 = time.time()
    rec = {"kind": "day1", "started": C.utc_now(), "python": platform.python_version(),
           "python_ok_for_vllm": python_ok(), "nvidia_smi": G.nvidia_smi()}
    print(f"python {rec['python']} (vLLM 0.33.0 needs 3.11-3.14: {'ok' if rec['python_ok_for_vllm'] else 'NO'})")
    print(json.dumps(rec["nvidia_smi"], indent=2), flush=True)
    if a.install:
        t1 = time.time()
        p = subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "eval" / "requirements-eval.txt")],
                           capture_output=True, text=True)
        rec["pip_install"] = {"returncode": p.returncode, "seconds": round(time.time() - t1, 1),
                              "tail": (p.stdout + p.stderr)[-2000:]}
        print(f"pip install: return code {p.returncode} in {rec['pip_install']['seconds']} s", flush=True)
    text, sha = G.pip_freeze()
    freeze_path = G.session_file(a.results_root, a.session_id, ".pip-freeze").with_suffix(".txt")
    freeze_path.parent.mkdir(parents=True, exist_ok=True)
    freeze_path.write_text(text, encoding="utf-8")
    rec["pip_freeze"] = {"path": str(freeze_path), "sha256": sha}
    rec["imports"] = import_versions()
    print(json.dumps(rec["imports"], indent=2), flush=True)

    procs = []
    for g in a.gpus:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}
        cmd = [sys.executable, str(Path(__file__).resolve()), "generate", "--gpu", str(g), "--session-id", a.session_id,
               "--backend", a.backend, "--hashes", str(a.hashes), "--results-root", str(a.results_root)]
        if a.data_root:
            cmd += ["--data-root", str(a.data_root)]
        procs.append((g, subprocess.Popen(cmd, cwd=ROOT, env=env)))
    rec["generate_returncodes"] = {f"gpu{g}": p.wait() for g, p in procs}

    left = a.hold_minutes * 60 - (time.time() - t0)
    if left > 0:
        print(f"holding the session for {left / 60:.1f} more minutes (§5.7 quota reading)", flush=True)
        while left > 0:
            time.sleep(min(60.0, left))
            left = a.hold_minutes * 60 - (time.time() - t0)
    rec["finished"], rec["wall_seconds"] = C.utc_now(), round(time.time() - t0, 1)
    G.append_session_record(a.results_root, a.session_id, rec)
    ok = rec["python_ok_for_vllm"] and all(c == 0 for c in rec["generate_returncodes"].values()) and \
        rec.get("pip_install", {}).get("returncode", 0) == 0
    print(f"\nday-1 checks {'PASSED' if ok else 'FAILED'}; details in "
          f"{G.session_file(a.results_root, a.session_id)}\n"
          f"Session wall clock {rec['wall_seconds'] / 3600:.2f} h on T4 x2. Read the GPU quota meter now and "
          f"record before/after with: python eval/kaggle/run_session.py record-quota --session-id {a.session_id} "
          f"--before <h> --after <h>", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
