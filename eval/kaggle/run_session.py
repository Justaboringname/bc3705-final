#!/usr/bin/env python
"""One Kaggle T4 x2 eval session, for a "Save & Run All" version (protocol §5.3 "Parallelism", §5.9, §5.11, §5.12).
Run from the repo root after `pip install -r eval/requirements-eval.txt` (eval/kaggle/README.md):

  python eval/kaggle/run_session.py run --session-id k1120a --dataset math500 --k 4 --runs B0 B0z \
      --prereg-commit <40-hex> --eval-commit <40-hex> --data-root /kaggle/input/bc3705-data \
      --results-root /kaggle/working/results --resume-from /kaggle/input/<previous-version-output>/results
  python eval/kaggle/run_session.py run ... --runs N1k-s0 --adapter N1k-s0=/kaggle/input/n1k-s0-adapter
  python eval/kaggle/run_session.py run --session-id k1120sel --dataset n3k --k 2 --runs B0-sel \
      --eval-commit <40-hex> --data-root /kaggle/input/bc3705-data --results-root /kaggle/working/results   # change 25
  python eval/kaggle/run_session.py measure-r --session-id k1119r --lbar 2240 --eval-commit <40-hex> \
      --data-root /kaggle/input/bc3705-data --results-root /kaggle/working/results
  python eval/kaggle/run_session.py record-quota --session-id k1120a --before 3.5 --after 9.8    # on the Mac

`run` does:
1. Copies raw part files and session files from every --resume-from folder that are not in --results-root yet, so
   a killed session resumes where the last version stopped (§5.11).
2. Records the session's environment (image variables, driver, CUDA, pip freeze) in results/sessions/<id>.json.
3. On MATH-500, generates this session's anchor B0-anchor-<id> first (§5.9: B0, seed 0, set E0, anchor-100).
4. For each run, starts eval/generate.py twice, one process per T4 (CUDA_VISIBLE_DEVICES=0 / 1, --gpu 0 / 1), waits
   for both, and stops the session at the first failure. Logs: results/raw/logs/<id>/<run>.part-<gpu>.log.
   B0m and Ref always get k = 1; the anchor and the re-run always use the anchor-100 set.
5. Prints, per run, how many of the planned (problem, sample) pairs exist: a completeness count, no score.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import generate as G  # noqa: E402


def logs_dir(results_root: Path, session_id: str) -> Path:
    """Process logs: results/raw/logs/<session_id>/ (gitignored with results/raw/; the session JSON keeps the
    lines the checklist needs)."""
    return Path(results_root) / "raw" / "logs" / session_id


def parse_adapters(items) -> dict[str, str]:
    """--adapter RUN=DIR, one per student run in this session."""
    out = {}
    for it in items or []:
        run, sep, path = it.partition("=")
        if not sep or not run or not path:
            raise ValueError(f"--adapter takes RUN=DIR, got {it!r}")
        C.get_run(run)
        out[run] = path
    return out


def session_steps(runs: list[str], dataset: str, session_id: str) -> list[str]:
    """The runs of this session in order; on MATH-500 the session anchor comes first (§5.9, Protocol question 26)."""
    steps = list(dict.fromkeys(runs))
    for r in steps:
        C.check_generate_allowed(C.get_run(r), dataset)
    if dataset == "math500":
        aid = C.anchor_run_id(session_id)
        steps = [aid] + [r for r in steps if r != aid]
    return steps


def run_k(run_id: str, k: int) -> int:
    """B0m and Ref always use k = 1 (§2, §5.7); the selection pass always uses its two samples (change 25); every
    other run uses the session's --k."""
    run = C.get_run(run_id)
    if run.fixed_samples is not None:
        return len(run.fixed_samples)
    return 1 if run.group in ("B0m", "Ref") else k


def run_subset(run_id: str, subset: str) -> str:
    """Anchors and the re-run always use the anchor-100 set (§5.9); every other run uses --subset."""
    return "all" if C.get_run(run_id).problems != "all" else subset


DEADLINE_HOURS = 11.5          # deviation 8: a version stops at 12 h; no shard may be projected past 11.5 h


def parse_ref_seconds(items) -> dict[str, float]:
    """--ref-seconds-per-output KEY=S, KEY a run id or a group (B0, B0z, B0m, Ref, student): deviation 8's
    reference per-output times (students: N1k-s0's from the pilot; B0m and the anchors: B0's; Ref: k1121-dev)."""
    out = {}
    for it in items or []:
        key, sep, val = it.partition("=")
        if not sep or not key:
            raise ValueError(f"--ref-seconds-per-output takes KEY=SECONDS, got {it!r}")
        if key not in C.GROUPS:
            C.get_run(key)
        s = float(val)
        if not s > 0:
            raise ValueError(f"--ref-seconds-per-output {key}: seconds must be > 0, got {val!r}")
        out[key] = s
    return out


def ref_seconds_for(run_id: str, table: dict[str, float]) -> float | None:
    """A run's reference per-output time: its own entry, else its group's."""
    return table.get(run_id, table.get(C.get_run(run_id).group))


def deadline_epoch(a) -> float | None:
    """Deviation 8: version start (written by the notebook's first cell) + 11.5 h, or None without --version-start."""
    start = getattr(a, "version_start_epoch", None)
    return None if start is None else float(start) + 3600.0 * float(getattr(a, "deadline_hours", DEADLINE_HOURS))


def generate_cmd(run_id: str, gpu: int, a, adapters: dict[str, str]) -> list[str]:
    cmd = [sys.executable, str(ROOT / "eval" / "generate.py"), "--run", run_id, "--dataset", a.dataset,
           "--gpu", str(gpu), "--n-gpus", str(a.n_gpus), "--k", str(run_k(run_id, a.k)), "--session-id", a.session_id,
           "--data-root", str(a.data_root), "--hashes", str(a.hashes), "--results-root", str(a.results_root),
           "--subset", run_subset(run_id, a.subset), "--dtype", a.dtype]
    if getattr(a, "shard_size", None) is not None:
        cmd += ["--shard-size", str(a.shard_size)]
    dl = deadline_epoch(a)
    if dl is not None:
        ref = ref_seconds_for(run_id, parse_ref_seconds(getattr(a, "ref_seconds_per_output", None)))
        if ref is None:
            raise ValueError(f"{run_id}: --version-start-epoch needs a reference per-output time for it "
                             f"(--ref-seconds-per-output {run_id}=S or {C.get_run(run_id).group}=S, deviation 8)")
        cmd += ["--deadline-epoch", f"{dl:.3f}", "--ref-seconds-per-output", f"{ref:g}"]
    for flag in ("prereg_commit", "eval_commit"):
        if getattr(a, flag):
            cmd += [f"--{flag.replace('_', '-')}", getattr(a, flag)]
    gmu = getattr(a, "gpu_memory_utilization", None)
    if gmu is not None and C.get_run(run_id).group != "Ref":
        cmd += ["--gpu-memory-utilization", str(gmu)]
        if a.enforce_eager:                           # lab 3060: no CUDA graphs, so the KV cache fits (reading 47)
            cmd.append("--enforce-eager")
    # The Ref retries of §5.3 apply to Ref only; under the §5.8 fp32 fallback every run needs both T4s.
    if C.get_run(run_id).group == "Ref" or a.dtype == "float32":
        if a.enforce_eager:
            cmd.append("--enforce-eager")
        for flag in ("tensor_parallel_size", "pipeline_parallel_size"):
            if getattr(a, flag) != 1:
                cmd += [f"--{flag.replace('_', '-')}", str(getattr(a, flag))]
    if C.get_run(run_id).group == "student":
        if run_id not in adapters:
            raise ValueError(f"{run_id} is a student run: pass --adapter {run_id}=<adapter dir>")
        cmd += ["--adapter-dir", adapters[run_id]]
        if a.dataset == "math500":            # §5.3 parity test with the N1k-s0 adapter comes first
            if not getattr(a, "gate_record", None):
                raise ValueError(f"{run_id} on MATH-500 needs --gate-record <parity summary of the N1k-s0 adapter>")
            cmd += ["--gate-record", str(a.gate_record)]
    return cmd


def copy_resume(src_roots, dst_root: Path) -> list[str]:
    """Copy raw part files and session files that are missing in dst_root (never overwrite)."""
    copied = []
    for src in src_roots or []:
        src = Path(src)
        for pattern in ("raw/*.jsonl", "raw/dev/*.jsonl", "raw/n3k/*.jsonl", "sessions/*.json", "sessions/*.txt"):
            for f in sorted(src.glob(pattern)):
                dst = dst_root / f.relative_to(src)
                if dst.exists():
                    print(f"resume: keeping {dst} (already present)", flush=True)
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                copied.append(str(dst))
    return copied


def predownload(groups) -> None:
    """Fetch the pinned weights once, before two processes start, so they do not download the same files at the
    same time (§3.1 pins). Hub cache only; nothing is written to the results folder."""
    from huggingface_hub import snapshot_download
    for g in sorted(set(groups)):
        repo, rev = C.model_for(g)
        print(f"downloading {repo}@{rev[:8]} ...", flush=True)
        snapshot_download(repo, revision=rev)


def run_pair(cmds: list[tuple[int, list[str]]], log_dir: Path, label: str, n_gpus: int) -> dict[int, int]:
    """Start one process per GPU, wait for all, print each log's tail. Returns {gpu: return code}."""
    log_dir.mkdir(parents=True, exist_ok=True)
    procs = []
    for gpu, cmd in cmds:
        env = {**os.environ}
        if n_gpus > 1:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        log = open(log_dir / f"{label}.part-{gpu}.log", "w", encoding="utf-8")
        procs.append((gpu, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    t0, codes = time.time(), {}
    while len(codes) < len(procs):
        time.sleep(30)
        for gpu, p, log in procs:
            if gpu not in codes and p.poll() is not None:
                codes[gpu] = p.returncode
                log.close()
        print(f"[{label}] {time.time() - t0:.0f} s, finished parts: {sorted(codes)}", flush=True)
    for gpu, _, _ in procs:
        tail = (log_dir / f"{label}.part-{gpu}.log").read_text(encoding="utf-8", errors="replace")[-3000:]
        print(f"----- {label} part {gpu} (exit {codes[gpu]}) -----\n{tail}", flush=True)
    return codes


def completeness(run_id: str, a) -> dict:
    """How many planned (unique_id, sample_idx) pairs of a run exist in its part files (no score)."""
    run = C.get_run(run_id)
    problems = C.load_problems(a.dataset, a.data_root, a.hashes)
    ids = [p.unique_id for p in G.select_problems(run, a.dataset, problems, run_subset(run_id, a.subset))]
    samples = C.sample_indices(run, run_k(run_id, a.k))
    rows = C.read_raw(run_id, a.dataset, a.results_root)
    errs = C.check_complete(rows, ids, samples)
    return {"rows": len(rows), "planned": len(ids) * len(samples), "complete": not errs, "detail": errs}


def cmd_run(a) -> int:
    adapters = parse_adapters(a.adapter)
    steps = session_steps(a.runs, a.dataset, a.session_id)
    cmds = {r: [(g, generate_cmd(r, g, a, adapters)) for g in range(a.n_gpus)] for r in steps}   # fail early
    copied = copy_resume(a.resume_from, a.results_root)
    text, sha = G.pip_freeze()
    freeze = G.session_file(a.results_root, a.session_id, ".pip-freeze").with_suffix(".txt")
    freeze.parent.mkdir(parents=True, exist_ok=True)
    freeze.write_text(text, encoding="utf-8")
    if a.dataset == "math500" and (getattr(a, "shard_size", None) is None or deadline_epoch(a) is None):
        print("note: MATH-500 without --shard-size / --version-start-epoch runs shards of 50 with no deadline guard; "
              "deviation 8, once agreed, passes both", flush=True)
    G.append_session_record(a.results_root, a.session_id, {
        "kind": "session-start", "started": C.utc_now(), "steps": steps, "dataset": a.dataset, "k": a.k,
        "shard_size": getattr(a, "shard_size", None), "deadline_epoch": deadline_epoch(a),
        "resume_copied": copied, "environment": {**G.environment_info(freeze=False), "pip_freeze_sha256": sha}})
    if not a.no_predownload:
        predownload(C.get_run(r).group for r in steps)
    log_dir = logs_dir(a.results_root, a.session_id)
    status = 0
    for r in steps:
        codes = run_pair(cmds[r], log_dir, r, a.n_gpus)
        if any(codes.values()):
            status = G.EXIT_FP16_RULE if G.EXIT_FP16_RULE in codes.values() else 1
            print(f"{r}: a process failed {codes}; stopping this session", flush=True)
            break
    summary = {}
    for r in steps:
        try:
            summary[r] = completeness(r, a)
        except ValueError as e:
            summary[r] = {"error": str(e)}
    G.append_session_record(a.results_root, a.session_id, {"kind": "session-end", "finished": C.utc_now(),
                                                           "status": status, "completeness": summary})
    print(json.dumps(summary, indent=2), flush=True)
    return status


def cmd_measure_r(a) -> int:
    cmds = []
    for g in range(a.n_gpus):
        cmd = [sys.executable, str(ROOT / "eval" / "measure_r.py"), "--gpu", str(g), "--n-gpus", str(a.n_gpus),
               "--session-id", a.session_id, "--lbar", str(a.lbar), "--data-root", str(a.data_root),
               "--hashes", str(a.hashes), "--results-root", str(a.results_root)]
        if a.eval_commit:
            cmd += ["--eval-commit", a.eval_commit]
        cmds.append((g, cmd))
    codes = run_pair(cmds, logs_dir(a.results_root, a.session_id), "measure-r", a.n_gpus)
    return 0 if not any(codes.values()) else 1


def cmd_record_quota(a) -> int:
    """§5.7 "Quota conversion": the quota meter before and after a session, read by hand."""
    G.append_session_record(a.results_root, a.session_id, {
        "kind": "quota", "recorded": C.utc_now(), "quota_hours_before": a.before, "quota_hours_after": a.after,
        "quota_hours_used": round(a.after - a.before, 3), "note": a.note})
    print(f"recorded {a.after - a.before:.2f} quota hours for session {a.session_id}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="generate runs on both T4s")
    r.add_argument("--dataset", required=True, choices=C.DATASETS)
    r.add_argument("--k", required=True, type=int)
    r.add_argument("--runs", required=True, nargs="+")
    r.add_argument("--adapter", action="append", help="RUN=DIR for each student run")
    r.add_argument("--prereg-commit")
    r.add_argument("--subset", default="all")
    r.add_argument("--dtype", default="half", choices=["half", "float32"], help="float32: §5.8 fallback only")
    r.add_argument("--enforce-eager", action="store_true",
                   help="Ref retry 1 (§5.3); for non-Ref runs only with --gpu-memory-utilization (lab 3060, reading 47)")
    r.add_argument("--tensor-parallel-size", type=int, default=1, help="Ref retry 2 / §5.8; with --n-gpus 1")
    r.add_argument("--pipeline-parallel-size", type=int, default=1, help="§5.8 fallback; with --n-gpus 1")
    r.add_argument("--resume-from", nargs="*", default=[])
    r.add_argument("--gpu-memory-utilization", type=float, default=None,
                   help="non-Ref runs on the lab 3060 (INTERFACES reading 47); default: vLLM's 0.92")
    r.add_argument("--gate-record", type=Path,
                   help="students on MATH-500: the §5.3 parity summary of the N1k-s0 adapter (compare_logprobs.py)")
    r.add_argument("--no-predownload", action="store_true")
    r.add_argument("--shard-size", type=int, default=None, help="§5.11: generate.py's 50; deviation 8: 10")
    r.add_argument("--version-start-epoch", type=float, default=None,
                   help="deviation 8: unix time the Kaggle version started (the notebook's first cell writes it)")
    r.add_argument("--deadline-hours", type=float, default=DEADLINE_HOURS,
                   help="deviation 8: no shard projected to end later than this after the version start")
    r.add_argument("--ref-seconds-per-output", action="append", metavar="KEY=S",
                   help="deviation 8: reference per-output seconds per run id or group (needed with "
                        "--version-start-epoch)")
    m = sub.add_parser("measure-r", help="§5.7 R measurement on both T4s")
    m.add_argument("--lbar", required=True, type=int)
    q = sub.add_parser("record-quota", help="record the quota meter readings of a session")
    q.add_argument("--before", required=True, type=float)
    q.add_argument("--after", required=True, type=float)
    q.add_argument("--note", default="")
    for p in (r, m, q):
        p.add_argument("--session-id", required=True)
        p.add_argument("--results-root", type=Path, default=C.RESULTS)
    for p in (r, m):
        p.add_argument("--eval-commit")
        p.add_argument("--n-gpus", type=int, default=2)
        p.add_argument("--data-root", type=Path, default=C.DATA)
        p.add_argument("--hashes", type=Path, default=C.HASHES)
    a = ap.parse_args(argv)
    try:
        G.session_file(a.results_root, a.session_id)
        return {"run": cmd_run, "measure-r": cmd_measure_r, "record-quota": cmd_record_quota}[a.cmd](a)
    except ValueError as e:
        sys.exit(f"run_session.py: {e}")


if __name__ == "__main__":
    sys.exit(main())
