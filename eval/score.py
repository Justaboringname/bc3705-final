#!/usr/bin/env python
"""Score raw generations: answer extraction, Math-Verify, markers, score rows (protocol §5.6, §5.10, §8, §11).

  python eval/score.py --dataset dev --run RUN_ID [--run ...] [--k K]                    # DEV: any time (§5.10)
  python eval/score.py --dataset n3k --run B0-sel --k 2                                  # selection pass (change 25)
  python eval/score.py --dataset math500 --run B0m [--run Ref --run Ref@8k]             # early (§8, gate 1b)
  python eval/score.py --dataset math500 --single-pass --k K --runs <every scored core/control run> \\
                       [--cut <runs declared cut>] [--subset {all,math250}]               # the one blind pass (§8)
  python eval/score.py --dataset math500 --bonus-pass --run S1k-s0 [...]                 # after the single pass
  python eval/score.py --health --dataset {dev,math500,n3k} --run RUN_ID                 # score-free, any time
  common flags: [--workers N] [--data-root data] [--hashes manifests/hashes.json] [--results-root results]
                [--score-commit SHA40] [--repo-root .] [--local-files-only]
  single pass only: [--drop-anchor SESSION_ID ...]   an incomplete session anchor, left out and recorded

Reads results/raw/[dev/]<run_id>.part-<gpu>.jsonl and writes:
  results/scores/<run_id>.jsonl                  MATH-500 score rows (§11 without output_text / output_token_ids), in
                                                 raw-row order (part 0, then part 1); C.validate_row(row, "score")
  results/raw/scores-dev/<run_id>.jsonl          DEV score rows (gitignored: gold_answer is dataset text, §3.6)
  results/summary/scoring/<dataset>/<run_id>.json  the per-run report: accuracy (primary and strict) over the problems
                                                 the pass requires (MATH-250 under --subset math250), every
                                                 parse_status count, the §5.6 step 5 fallback count, box_fallback
  results/scores/single_pass.json                after the single pass (its existence = "already scored", §8)
  results/summary/health/<dataset>/<run_id>.json --health only: parse_status counts from extraction and parse()
                                                 of the prediction, hit-limit rate, n_gen_tokens, stop-string cuts
                                                 before any \\boxed{}, the §5.8 token-id check. No gold, no verify,
                                                 no markers.

Guard (ii), blind scoring (§8): C.check_score_allowed decides what may be scored on MATH-500. Before the single
pass writes anything, every run in it must be complete (C.check_complete). Resume: score rows are appended per
chunk, with fsync, to results/raw/score-partial/<dataset>/<run_id>.jsonl (gitignored); a rerun skips rows already
there, and the final file is written once the run is done. An interrupted single pass may be resumed only with
the same declaration. Math-Verify runs in the main thread of worker processes (§5.6 step 3); a worker stuck past
HARD_TIMEOUT seconds is killed and its output scores 0 with status timeout; a worker that dies is not a timeout: its
item is retried once on a fresh worker, and a second death stops everything before any score file is written.
Markers come from eval/markers.py::marker_fields with the pinned base tokenizer (§6.2), in this process.
On MATH-500, guard (i) is checked again with git (verify_prereg: one prereg_commit on every row, a commit holding the
dated predictions file and preceding every eval commit) and guard (iii) on every row (engine "vllm==...").
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import multiprocessing as mp
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from multiprocessing.connection import wait
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import extract as X  # noqa: E402

HARD_TIMEOUT = 60.0      # seconds per output; Math-Verify's 5 s alarms cannot interrupt C-level big-number work
CHUNK = 500              # rows scored between two fsynced appends to the partial file (resume granularity)
TOKEN0_RUN = 50          # §5.8: a run of >= 50 consecutive token id 0 is the fp16-overflow symptom
RAW_COPIED = tuple(f for f in C.SCORE_FIELDS if C.FILLED_BY[f] == "generate")
RERUN, RERUN_OF = "N1k-s0-rerun", "N1k-s0"           # §5.9 byte-identity re-run and the run it repeats
REAL_ENGINE_PREFIX = "vllm=="   # engines.VllmEngine.name; every debug engine has another name (guard iii)
DEFAULT_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 2))

# ---------------------------------------------------------------- Math-Verify worker pool (§5.6 step 3)


@contextlib.contextmanager
def _env(**kv):
    """Set environment variables while worker processes start (they inherit them), then restore."""
    old = {k: os.environ.get(k) for k in kv}
    os.environ.update(kv)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class WorkerPool:
    """Runs fn(item) in the main thread of spawned worker processes, one item at a time per worker.
    A worker busy for more than hard_timeout seconds is killed and replaced, and its item is reported as
    ("killed", "hard_timeout"): that is a real grading timeout (§5.6 step 4). A worker that dies is not: it is
    replaced and its item is tried once more on the fresh worker, and a second death of the same item stops
    everything with ValueError (as does an exception inside fn). So a broken environment, e.g. a script without an
    `if __name__ == "__main__":` guard that every spawned worker re-runs, can never turn outputs into zeros.
    Workers start with PYTHONHASHSEED=0, so anything printed from sets is the same on every run."""

    def __init__(self, workers: int, fn: Callable = X.grade, hard_timeout: float = HARD_TIMEOUT):
        if workers < 1:
            raise ValueError("--workers must be >= 1")
        self.n, self.fn, self.hard_timeout = workers, fn, hard_timeout
        self.ctx = mp.get_context("spawn")
        self.pool: list[dict] = []

    def _spawn(self) -> dict:
        parent, child = self.ctx.Pipe()
        with _env(PYTHONHASHSEED="0"):
            p = self.ctx.Process(target=X.worker_loop, args=(child, self.fn), daemon=True)
            p.start()
        child.close()
        return {"p": p, "conn": parent, "i": None, "t": 0.0}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        for w in self.pool:
            with contextlib.suppress(OSError, ValueError):
                w["conn"].send(None)
        for w in self.pool:
            w["p"].join(timeout=5)
            if w["p"].is_alive():
                w["p"].kill()
        self.pool = []

    def map(self, items: list) -> list[tuple[str, object]]:
        """[("ok", fn(item)) | ("killed", "hard_timeout")] in item order. Raises ValueError when an item kills its
        worker twice."""
        if not items:
            return []
        while len(self.pool) < self.n:
            self.pool.append(self._spawn())
        out: list = [None] * len(items)
        nxt, done = 0, 0
        retried: set[int] = set()

        def send(w: dict, i: int) -> None:
            for _ in range(3):
                try:
                    w["conn"].send((i, items[i]))
                    break
                except (BrokenPipeError, OSError):     # the worker died between two items: replace it
                    w["p"].kill()
                    w.update(self._spawn())
            else:
                self.close()
                raise ValueError("could not hand an item to a fresh scoring worker three times in a row; "
                                 "workers die as they start (check the environment)")
            w["i"], w["t"] = i, time.monotonic()

        def feed(w: dict) -> None:
            nonlocal nxt
            w["i"] = None
            if nxt >= len(items):
                return
            send(w, nxt)
            nxt += 1

        for w in self.pool:
            feed(w)
        while done < len(items):
            busy = [w for w in self.pool if w["i"] is not None]
            for conn in wait([w["conn"] for w in busy], timeout=0.5):
                w = next(x for x in busy if x["conn"] is conn)
                try:
                    i, ok, val = conn.recv()
                except EOFError:                                  # the worker died, e.g. killed by the OS
                    i = w["i"]
                    w["p"].kill()
                    if i in retried:
                        self.close()
                        raise ValueError(f"a scoring worker died twice on item {i}; nothing more is scored. A dead "
                                         f"worker is not a grading timeout: check the environment (a script that "
                                         f"calls score.main needs an `if __name__ == \"__main__\":` guard, because "
                                         f"every spawned worker imports it)")
                    retried.add(i)
                    w.update(self._spawn())
                    send(w, i)                                    # the same item, once more, on a fresh worker
                    continue
                if ok is False:
                    self.close()
                    raise ValueError(f"scoring worker failed on item {i}: {val}")
                out[i] = ("ok", val)
                done += 1
                feed(w)
            now = time.monotonic()
            for w in self.pool:
                if w["i"] is not None and now - w["t"] > self.hard_timeout:
                    w["p"].kill()
                    out[w["i"]] = ("killed", "hard_timeout")
                    done += 1
                    w.update(self._spawn())
                    feed(w)
        return out


def grade_results(raw: list[tuple[str, object]]) -> list[X.GradeResult]:
    """Pool output -> GradeResult; a worker killed past HARD_TIMEOUT means the output scores 0 with status timeout
    (§5.6 step 4). Any other kind of kill is not a grading outcome and raises."""
    out = []
    for kind, val in raw:
        if kind == "ok":
            out.append(val)
        elif kind == "killed" and val == "hard_timeout":
            out.append(X.GradeResult("timeout", False, None, None, "hard_timeout"))
        else:
            raise ValueError(f"grading result {kind}/{val} is not a Math-Verify outcome; nothing is scored")
    return out


@contextlib.contextmanager
def make_grader(workers: int):
    """The Math-Verify grader used by the CLI: a worker pool (§5.6 step 3). Tests replace this function."""
    with WorkerPool(workers) as pool:
        yield lambda items: grade_results(pool.map(items))

# ---------------------------------------------------------------- loaders (tests replace these)


def load_problems(dataset: str, data_root: Path, hashes: Path) -> list[C.Problem]:
    return C.load_problems(dataset, data_root=data_root, hashes_path=hashes)


def load_marker_fn(local_files_only: bool = False) -> Callable[[str, list[int]], dict]:
    """§6.2 markers for one output, by eval/markers.py with the pinned base tokenizer for every group, Ref and
    Ref@8k included (markers.load_marker_tokenizer). local_files_only: from the Hugging Face cache only."""
    from eval import markers as M
    tok = M.load_marker_tokenizer(local_files_only=local_files_only)
    return lambda text, ids: M.marker_fields(text, ids, tok)


def load_ref_decode(local_files_only: bool = False) -> Callable[[list[int]], str]:
    """Ref@8k text (§5.4): the kept ids decoded with the pinned Ref tokenizer, skip_special_tokens=True, which is
    vLLM 0.33.0's SamplingParams default. Not byte-identical to vLLM's incremental text in every case (UNVERIFIED)."""
    tok = C.load_tokenizer("ref", local_files_only=local_files_only)
    return lambda ids: tok.decode(ids, skip_special_tokens=True)


def verify_prereg(sha: str, eval_commits, repo_root: Path) -> dict:
    """Guard (i) on the scoring Mac (§8): C.check_prereg with git required. Tests replace this function."""
    return C.check_prereg(sha, repo_root, eval_commits, require_git=True)


def prereg_of(rows_by_run: dict[str, list[dict]]) -> str:
    """The one pre-registration commit every MATH-500 row carries (guard i). Rows with another value, or none, mean
    that some generation did not follow guard (i), and nothing is scored."""
    values = {r.get("prereg_commit") for rows in rows_by_run.values() for r in rows}
    if len(values) != 1 or None in values:
        by = {str(v): sorted(run for run, rows in rows_by_run.items() if any(r.get("prereg_commit") == v for r in rows))
              for v in values}
        raise ValueError(f"MATH-500 rows must carry one and the same prereg_commit (§8), found {by}")
    return values.pop()


def resolve_score_commit(flag: str | None) -> str:
    sha = flag or C.git_commit()
    if not sha or not C.COMMIT_RE.fullmatch(sha):
        raise ValueError("no git commit for score_commit; run from a git checkout or pass --score-commit <40-hex sha>")
    return sha

# ---------------------------------------------------------------- raw rows


def ref8k_row(row: dict, decode: Callable[[list[int]], str] | None) -> dict:
    """§5.4 Ref@8k from one Ref raw row: keep output_token_ids[:8192]; n_gen_tokens >= 8192 means the 8,192-cap
    sample stopped on its length (an exactly-8,192-token output stopped only at token 8,193). Only a cut output
    gets new text, decoded from the kept ids; an output that is not cut keeps vLLM's own text. max_tokens is the
    8,192 cap the derived run represents."""
    ids = list(row["output_token_ids"])
    out = dict(row)
    out["run_id"] = "Ref@8k"
    out["max_tokens"] = C.REF_8K_CAP
    if len(ids) > C.REF_8K_CAP:
        if decode is None:
            raise ValueError("Ref@8k: a cut output needs the Ref tokenizer to decode")
        out["output_token_ids"] = ids[:C.REF_8K_CAP]
        out["output_text"] = decode(out["output_token_ids"])
    out["n_gen_tokens"] = len(out["output_token_ids"])
    if row["n_gen_tokens"] >= C.REF_8K_CAP:
        out["finish_reason"], out["stop_reason"] = "length", None
    return out


def read_run(run_id: str, dataset: str, results_root: Path, ref_decode_loader=None) -> list[dict]:
    """Raw rows of a run in raw-row order (part 0, then part 1). Ref@8k is derived from Ref's rows (§5.4)."""
    if run_id != "Ref@8k":
        return C.read_raw(run_id, dataset, results_root)
    rows = C.read_raw("Ref", dataset, results_root)
    need = any(len(r["output_token_ids"]) > C.REF_8K_CAP for r in rows)
    decode = (ref_decode_loader or load_ref_decode)() if need else None
    return [ref8k_row(r, decode) for r in rows]


def check_raw_rows(rows: list[dict], run_id: str, dataset: str, problem_ids) -> list[str]:
    """Every row is a valid raw row of this run and dataset, on a known problem, with no duplicate key; on MATH-500
    every row also comes from the real engine (guard iii, §5.10: engine "vllm==<version>")."""
    if not rows:
        return [f"{run_id}: no raw rows under results/raw for dataset {dataset}"]
    group = C.get_run(run_id).group
    errs, seen = [], set()
    for n, r in enumerate(rows):
        bad = C.validate_row(r, "raw")
        if r.get("run_id") != run_id:
            bad.append(f"run_id {r.get('run_id')!r}")
        if r.get("group") != group:
            bad.append(f"group {r.get('group')!r}, expected {group!r}")
        if r.get("dataset") != dataset:
            bad.append(f"dataset {r.get('dataset')!r}")
        if dataset in ("math500", C.SELECTION_DATASET) and not str(r.get("engine", "")).startswith(REAL_ENGINE_PREFIX):
            bad.append(f"engine {r.get('engine')!r}: only the real engine generates on MATH-500 or runs the "
                       f"selection pass (guard iii, §5.10, change 25)")
        if r.get("unique_id") not in problem_ids:
            bad.append(f"unknown unique_id {r.get('unique_id')!r}")
        key = (r.get("unique_id"), r.get("sample_idx"))
        if key in seen:
            bad.append(f"duplicate {key}")
        seen.add(key)
        if bad:
            errs.append(f"{run_id} row {n}: " + "; ".join(bad))
    vals = {C.with_legacy_nulls(r).get("logit_bias_sha256") for r in rows}       # deviation 3
    if len(vals) > 1:
        errs.append(f"{run_id}: rows with different logit_bias_sha256 {sorted(map(str, vals))}; a run is decoded "
                    f"with one rule")
    elif dataset == "math500" and group != "Ref":
        want = C.logit_bias_sha256_for(group)
        if vals != {want}:
            errs.append(f"{run_id}: MATH-500 rows decoded with logit_bias {sorted(map(str, vals))}, the committed "
                        f"manifest gives {want} (deviation 3)")
    return errs


def required_set(run: C.Run, problems: list[C.Problem], k: int, subset: str) -> tuple[list[str], list[int]]:
    """(unique_ids, sample_idx) a run must cover before it is scored (eval/INTERFACES.md section 7.3): anchor-100
    for anchors and the re-run (§5.9), MATH-250 under --subset math250 (§9.4 step 7), else every problem."""
    if run.problems == "anchor100":
        ids = C.anchor_ids(problems)
    elif subset == "math250":
        ids = C.math250_ids(problems)
    else:
        ids = [p.unique_id for p in problems]
    return ids, C.sample_indices(run, k)


def anchor_runs(results_root: Path) -> list[str]:
    """Every B0-anchor-<session_id> run with a MATH-500 raw part file (§5.9), sorted."""
    base = Path(results_root) / "raw"
    ids = {p.name.split(".part-")[0] for p in base.glob(f"{C.ANCHOR_PREFIX}*.part-*.jsonl")}
    return sorted(i for i in ids if C.SESSION_ID_RE.fullmatch(i[len(C.ANCHOR_PREFIX):]))

# ---------------------------------------------------------------- scoring


@dataclass
class Scorer:
    dataset: str
    problems: dict[str, C.Problem]
    grader: Callable[[list[X.GradeItem]], list[X.GradeResult]]
    markers: Callable[[str, list[int]], dict]
    score_commit: str
    results_root: Path
    notes: Counter = field(default_factory=Counter)      # killed workers in this invocation
    log: Callable[[str], None] = lambda s: print(s, flush=True)


def assemble(raw: dict, vals: dict, gold: str, marks: dict, score_commit: str) -> dict:
    """One §11 score row: the raw fields minus output_text / output_token_ids, then the §5.6 fields, the gold
    string handed to parse(), the five §6.2 marker fields and score_commit, in C.SCORE_FIELDS order."""
    if set(marks) != set(C.MARKER_FIELDS):
        raise ValueError(f"marker_fields returned {sorted(marks)}, expected {sorted(C.MARKER_FIELDS)}")
    src = {**raw, **vals, "gold_answer": gold, **marks, "score_commit": score_commit}
    # a raw row written before deviation 3 has no logit_bias_sha256; its score row leaves it out too, so re-scoring
    # setup-1 rows reproduces their score files byte for byte (validate_row reads the absent field as null)
    return {f: src[f] for f in C.SCORE_FIELDS if f in src or f not in C.LEGACY_NULL_FIELDS}


def score_chunk(rows: list[dict], sc: Scorer) -> list[dict]:
    """Score rows: extraction (§5.6 steps 1-2) here, Math-Verify (steps 3-4) through sc.grader, markers (§6.2)."""
    exs = [X.extract(r["output_text"], r["group"]) for r in rows]
    golds = [sc.problems[r["unique_id"]].gold for r in rows]
    jobs = [(n, X.grade_item_for(ex, g)) for n, (ex, g) in enumerate(zip(exs, golds))]
    jobs = [(n, it) for n, it in jobs if it is not None]
    results = sc.grader([it for _, it in jobs])
    if len(results) != len(jobs):
        raise ValueError("the grader returned the wrong number of results")
    by_n = {n: res for (n, _), res in zip(jobs, results)}
    sc.notes.update(res.note for res in results if res.note)
    out = []
    for n, (r, ex, g) in enumerate(zip(rows, exs, golds)):
        row = assemble(r, X.outcome(ex, by_n.get(n)), g, sc.markers(r["output_text"], r["output_token_ids"]),
                       sc.score_commit)
        errs = C.validate_row(row, "score")
        if errs:
            raise ValueError(f"{r['run_id']} {r['unique_id']} sample {r['sample_idx']}: invalid score row: {errs}")
        out.append(row)
    return out


def partial_path(run_id: str, dataset: str, results_root: Path) -> Path:
    """Where finished chunks of an unfinished run wait (gitignored, under results/raw/)."""
    if dataset not in C.DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}")
    return Path(results_root) / "raw" / "score-partial" / dataset / f"{run_id}.jsonl"


def load_partial(path: Path, raw_by_key: dict, score_commit: str) -> dict | None:
    """Rows already scored by an interrupted attempt, by (unique_id, sample_idx). None if the file is stale: a row
    whose raw fields no longer match the raw file, or that another score_commit wrote."""
    if not path.exists():
        return {}
    keep = {}
    for r in C.read_jsonl(path):
        key = (r.get("unique_id"), r.get("sample_idx"))
        raw = raw_by_key.get(key)
        raw = None if raw is None else C.with_legacy_nulls(raw)
        if raw is None or r.get("score_commit") != score_commit or any(r.get(f) != raw[f] for f in RAW_COPIED):
            return None
        keep[key] = r
    return keep


def score_run(run_id: str, rows: list[dict], sc: Scorer) -> list[dict]:
    """Score every raw row of one run, resumably, and write its score file (C.score_path) in raw-row order."""
    keys = [(r["unique_id"], r["sample_idx"]) for r in rows]
    ppath = partial_path(run_id, sc.dataset, sc.results_root)
    done = load_partial(ppath, dict(zip(keys, rows)), sc.score_commit)
    if done is None:
        sc.log(f"{run_id}: the partial file {ppath} is stale (other raw rows or score_commit); scoring from scratch")
        ppath.write_bytes(b"")
        done = {}
    elif done:
        sc.log(f"{run_id}: resuming, {len(done)} of {len(rows)} rows already scored")
    todo = [r for r, key in zip(rows, keys) if key not in done]
    for s in range(0, len(todo), CHUNK):
        part = score_chunk(todo[s:s + CHUNK], sc)
        C.append_jsonl(ppath, part)
        done.update(((r["unique_id"], r["sample_idx"]), r) for r in part)
        sc.log(f"{run_id}: {len(done)}/{len(rows)} rows scored")
    final = [done[key] for key in keys]
    out = C.score_path(run_id, sc.dataset, sc.results_root)
    tmp = out.with_name(out.name + ".tmp")
    C.write_jsonl(tmp, final)
    os.replace(tmp, out)
    if ppath.exists():
        ppath.unlink()
    return final


def gold_failures(problems: list[C.Problem], grader) -> list[str]:
    """unique_ids whose gold string g gives nothing from Math-Verify's parse() (or times out inside Math-Verify).
    Every sample of such a problem scores 0, so they are listed in every report rather than silently scored.
    This runs before any output is graded, so it is also the canary for a broken grading environment: a gold that
    the grader could not grade at all (a killed worker) stops everything before any score file is written."""
    res = grader([X.GradeItem("boxed", p.gold, None) for p in problems])
    killed = [(p.unique_id, r.note) for p, r in zip(problems, res) if r.note]
    if killed:
        raise ValueError(f"the grader could not grade {len(killed)} gold strings (workers killed: "
                         f"{sorted({n for _, n in killed})}), e.g. {killed[:3]}; nothing was scored")
    return [p.unique_id for p, r in zip(problems, res) if r.status != "ok"]


def run_report(rows: list[dict], k: int | None = None, ids=None) -> dict:
    """§5.6 steps 4-5 and §6.1 for one run: accuracy (per problem over samples, then over problems), strict
    accuracy, every parse_status count, and the samples correct only through the no-</think> fallback
    (correct = 1, correct_strict = 0). With k, only samples with sample_idx < k count (§5.7 lowered k). With `ids`
    (the problems the pass requires, e.g. MATH-250, §9.4 step 7), only those problems count."""
    keep = None if ids is None else set(ids)
    use = [r for r in rows if (k is None or r["sample_idx"] < k) and (keep is None or r["unique_id"] in keep)]
    by_p: dict[str, list[dict]] = defaultdict(list)
    for r in use:
        by_p[r["unique_id"]].append(r)
    acc = lambda f: (100 * sum(sum(r[f] for r in v) / len(v) for v in by_p.values()) / len(by_p)) if by_p else None
    status = Counter(r["parse_status"] for r in use)
    return {"n_rows": len(use), "n_problems": len(by_p), "k": k,
            "accuracy": acc("correct"), "accuracy_strict": acc("correct_strict"),
            "parse_status": {s: status.get(s, 0) for s in C.PARSE_STATUSES},
            "fallback_only_correct": sum(r["correct"] == 1 and r["correct_strict"] == 0 for r in use),
            "boxed": sum(bool(r["boxed"]) for r in use)}


def box_fallbacks(raw_rows: list[dict], k: int | None = None, ids=None) -> int:
    """Outputs whose chosen box (§5.6 step 2, the last brace-balanced \\boxed{} by prep's matcher) is followed by a
    later `\\boxed{` the matcher could not close, e.g. a box cut off at the length cap, or one that contains an
    escaped brace such as \\left\\{ (Protocol question). Their status is "ok" when the earlier box parses, so this
    count is reported next to the parse_status counts."""
    keep = None if ids is None else set(ids)
    return sum(X.later_open_box(X.extract(r["output_text"], r["group"]).region)
               for r in raw_rows if (k is None or r["sample_idx"] < k) and (keep is None or r["unique_id"] in keep)
               and C.EXTRACTION[r["group"]] == "last_boxed")


def report_path(run_id: str, dataset: str, results_root: Path) -> Path:
    return C.summary_dir(results_root) / "scoring" / dataset / f"{run_id}.json"


def write_report(run_id: str, rows: list[dict], sc: Scorer, k: int | None, gold_fail: list[str], *,
                 ids=None, subset: str = "all", raw_rows: list[dict] | None = None, extra: dict | None = None) -> dict:
    """The per-run report. `ids`: the problems the pass requires (C.math250_ids under --subset math250, anchor-100 for
    anchors and the re-run); accuracy counts those only, and a run that also has other problems gets their
    all-row accuracy as "accuracy_all_rows_descriptive" (§9.4 step 7: "500-problem accuracies are reported
    descriptively only")."""
    present = {r["unique_id"] for r in rows}
    path = C.score_path(run_id, sc.dataset, sc.results_root)
    rep = {"run_id": run_id, "dataset": sc.dataset, "subset": subset,
           "n_required_problems": None if ids is None else len(set(ids)), **run_report(rows, k, ids),
           "gold_parse_failures": sorted(u for u in gold_fail if u in present),
           "worker_kills_this_invocation": dict(sc.notes),
           "score_file": path.relative_to(sc.results_root).as_posix(), "score_sha256": C.sha256_file(path),
           "score_commit": sc.score_commit, "timestamp": C.utc_now()}
    if ids is not None and present - set(ids):
        rep["accuracy_all_rows_descriptive"] = run_report(rows, k)["accuracy"]
    if raw_rows is not None:
        rep["box_fallback"] = box_fallbacks(raw_rows, k, ids)
    rep.update(extra or {})
    C.write_json(report_path(run_id, sc.dataset, sc.results_root), rep)
    st = rep["parse_status"]
    acc = "n/a" if rep["accuracy"] is None else f"{rep['accuracy']:.2f}"
    acc_s = "n/a" if rep["accuracy_strict"] is None else f"{rep['accuracy_strict']:.2f}"
    sc.log(f"{run_id}: {rep['n_rows']} rows, {rep['n_problems']} problems; accuracy {acc} (strict {acc_s}); "
           f"parse_status {st}; fallback-only correct {rep['fallback_only_correct']}")
    return rep

# ---------------------------------------------------------------- health mode (§8, §9.3 gate 1b)


def longest_run(ids: list[int], value: int = 0) -> int:
    best = cur = 0
    for t in ids:
        cur = cur + 1 if t == value else 0
        best = max(best, cur)
    return best


def health_numbers(rows: list[dict], statuses: list[str], group: str) -> dict:
    """The score-free numbers §8 allows before the single pass: parse_status counts from extraction and parse()
    of the prediction, the hit-limit rate, n_gen_tokens, the share of outputs cut by the stop string before any
    complete \\boxed{} (gate 1b; None for Ref, which has no stop string) and the §5.8 count of outputs with
    >= 50 consecutive token id 0. No gold, no verify, no marker."""
    n = len(rows)
    lens = [r["n_gen_tokens"] for r in rows]
    stops = C.STOP_STRINGS[group]
    cut = [r for r in rows if r["finish_reason"] == "stop" and r.get("stop_reason") in stops
           and C.P.last_boxed_span(r["output_text"]) is None] if stops else None
    st = Counter(statuses)
    return {"n_outputs": n,
            "parse_status": {s: st.get(s, 0) for s in C.PARSE_STATUSES},
            "hit_limit_rate": sum(r["finish_reason"] == "length" for r in rows) / n if n else None,
            "n_gen_tokens": {"mean": statistics.fmean(lens) if lens else None,
                             "median": statistics.median(lens) if lens else None, "max": max(lens, default=None)},
            "stop_string_cut_before_box": None if cut is None else {"count": len(cut), "share": len(cut) / n if n else None},
            "token0_run_ge50": sum(longest_run(r["output_token_ids"]) >= TOKEN0_RUN for r in rows)}


def health_run(run_id: str, dataset: str, results_root: Path, grader, ref_decode_loader=None) -> dict:
    run = C.get_run(run_id)
    rows = read_run(run_id, dataset, results_root, ref_decode_loader)
    if not rows:
        raise ValueError(f"{run_id}: no raw rows under results/raw for dataset {dataset}")
    exs = [X.extract(r["output_text"], run.group) for r in rows]
    jobs = [(n, X.grade_item_for(ex, None)) for n, ex in enumerate(exs)]
    jobs = [(n, it) for n, it in jobs if it is not None]
    res = dict(zip((n for n, _ in jobs), grader([it for _, it in jobs])))
    statuses = [ex.status if ex.status is not None else res[n].status for n, ex in enumerate(exs)]
    out = {"run_id": run_id, "dataset": dataset, "group": run.group, **health_numbers(rows, statuses, run.group),
           "sessions": sorted({r["session_id"] for r in rows}), "eval_commits": sorted({r["eval_commit"] for r in rows}),
           "code_commit": C.git_commit(), "timestamp": C.utc_now()}
    path = C.summary_dir(results_root) / "health" / dataset / f"{run_id}.json"
    C.write_json(path, out)
    print(f"{run_id} ({dataset}): {out['n_outputs']} outputs; parse_status {out['parse_status']}; "
          f"hit-limit {out['hit_limit_rate']:.3f}; n_gen_tokens {out['n_gen_tokens']}; "
          f"stop cut before box {out['stop_string_cut_before_box']}; token-0 runs {out['token0_run_ge50']} -> {path}",
          flush=True)
    return out

# ---------------------------------------------------------------- CLI


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=C.DATASETS, required=True)
    ap.add_argument("--run", "--runs", dest="runs", action="extend", nargs="+", default=[], metavar="RUN_ID")
    ap.add_argument("--cut", action="extend", nargs="+", default=[], metavar="RUN_ID",
                    help="single pass only: runs declared cut (§9.4)")
    ap.add_argument("--k", type=int, help="samples per problem (§5.7); required for the single pass")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--single-pass", action="store_true", help="the one blind MATH-500 scoring pass (§8)")
    mode.add_argument("--bonus-pass", action="store_true", help="bonus runs, after the single pass (§8)")
    mode.add_argument("--health", action="store_true", help="score-free health numbers only (§8)")
    ap.add_argument("--subset", choices=("all", "math250"), default="all", help="single pass only (§9.4 step 7)")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--data-root", type=Path, default=C.DATA)
    ap.add_argument("--hashes", type=Path, default=C.HASHES)
    ap.add_argument("--results-root", type=Path, default=C.RESULTS)
    ap.add_argument("--manifests", type=Path, default=C.MANIFESTS,
                    help="single pass only: the folder with hard_stats.json, which says which H run exists (change 25)")
    ap.add_argument("--score-commit", help="40-hex sha of the scoring code (default: git HEAD)")
    ap.add_argument("--repo-root", type=Path, default=C.ROOT,
                    help="the git checkout that holds the pre-registration commit (guard i, §8)")
    ap.add_argument("--drop-anchor", action="extend", nargs="+", default=[], metavar="SESSION_ID",
                    help="single pass only: an incomplete session anchor (§5.9) left out of the pass and recorded")
    ap.add_argument("--local-files-only", action="store_true",
                    help="load the pinned tokenizers from the Hugging Face cache only (no Hub requests)")
    return ap.parse_args(argv)


def check_args(a: argparse.Namespace) -> str:
    """The scoring mode ("dev", "early", "single", "bonus" or "health"), after checking the flag combination."""
    if not a.runs and not a.single_pass:
        raise ValueError("name at least one --run")
    if a.dataset in C.POOL_DATASETS and (a.single_pass or a.bonus_pass):
        raise ValueError("--single-pass and --bonus-pass are MATH-500 passes; DEV and the selection pass on the N3k "
                         "problems are scored any time (§5.10, change 25)")
    if a.cut and not a.single_pass:
        raise ValueError("--cut belongs to --single-pass")
    if a.drop_anchor and not a.single_pass:
        raise ValueError("--drop-anchor belongs to --single-pass")
    if a.subset != "all" and not a.single_pass:
        raise ValueError("--subset belongs to --single-pass (§9.4 step 7)")
    if a.single_pass and a.k is None:
        raise ValueError("--single-pass needs --k (the §5.7 k recorded in docs/decisions.md)")
    for r in a.runs + a.cut:
        run = C.get_run(r)
        if not run.supported:
            raise ValueError(f"{r} is not supported by this eval code")
        C.check_pool_pairing(run, a.dataset)       # B0-sel on n3k only, in every mode including --health
    if a.health:
        return "health"
    if a.dataset in C.POOL_DATASETS:          # training-pool data: DEV, or the N3k problems of the selection pass
        return "dev"
    return "single" if a.single_pass else "bonus" if a.bonus_pass else "early"


def declaration_path(results_root: Path) -> Path:
    return partial_path("single_pass.declaration", "math500", results_root).with_suffix(".json")


def check_declaration(results_root: Path, decl: dict) -> None:
    """An interrupted single pass resumes only with the same runs, cuts, anchors, k and subset."""
    path = declaration_path(results_root)
    if path.exists():
        prev = json.loads(path.read_text(encoding="utf-8"))
        if prev != decl:
            raise ValueError(f"an interrupted single pass was declared as {prev}; resume it with the same flags "
                             f"(this call: {decl})")
    else:
        C.write_json(path, decl)


def dropped_anchor_runs(a: argparse.Namespace, root: Path, found: list[str], problem_list, k: int) -> list[str]:
    """--drop-anchor SESSION_ID: a session anchor that a failed process left incomplete (§5.9, §5.11). It is left out
    of the single pass and recorded in single_pass.json as "dropped_anchors", and its session is then reported
    without an anchor (stats.py). Only an incomplete anchor may be dropped: a complete one is a result, and §8 says
    a deviation never deletes a result. Nothing is deleted from results/raw."""
    out = []
    for sid in dict.fromkeys(a.drop_anchor):
        aid = C.anchor_run_id(sid)
        if aid not in found:
            raise ValueError(f"--drop-anchor {sid}: no raw part file of {aid} under {root}/raw")
        ids, samples = required_set(C.get_run(aid), problem_list, k, "all")
        if not C.check_complete(C.read_raw(aid, "math500", root), ids, samples):
            raise ValueError(f"--drop-anchor {sid}: {aid} is complete, and a complete anchor is scored (§5.9, §8)")
        out.append(aid)
    return out


def score_main(a: argparse.Namespace, mode: str) -> int:
    root = Path(a.results_root)
    marker = C.single_pass_marker(root)
    sp = json.loads(marker.read_text(encoding="utf-8")) if marker.exists() else None
    runs, cut = list(dict.fromkeys(a.runs)), list(a.cut)
    k = a.k if (a.k is not None or mode == "dev") else 1
    anchors, rerun, dropped = [], [], []
    h_rule = None
    if mode == "single":
        anchors = anchor_runs(root)
        rerun = [RERUN] if C.raw_paths(RERUN, "math500", root) else []
        h_rule = C.h_rule_output(a.manifests)      # change 25: the H run this pass names is the one the rule gave
    # guard (ii), blind scoring (§8): refuse before reading any output
    C.check_score_allowed(a.dataset, runs + anchors + rerun, "early" if mode == "dev" else mode, cut,
                          single_pass_done=marker.exists(), subset=a.subset, k=k if mode == "single" else None,
                          single_pass=sp, h_rule=h_rule)
    if a.drop_anchor:                              # completeness only: no output text is read
        dropped = dropped_anchor_runs(a, root, anchors, load_problems(a.dataset, a.data_root, a.hashes), k)
        anchors = [x for x in anchors if x not in dropped]
    score_commit = resolve_score_commit(a.score_commit)
    problem_list = load_problems(a.dataset, a.data_root, a.hashes)
    problems = {p.unique_id: p for p in problem_list}
    ref_loader = functools.partial(load_ref_decode, local_files_only=a.local_files_only)

    # every run is read and checked before anything is scored; on MATH-500 every run must be complete
    all_runs, errs, rows_by_run, required = runs + anchors + rerun, [], {}, {}
    for r in all_runs:
        rows = read_run(r, a.dataset, root, ref_loader)
        bad = check_raw_rows(rows, r, a.dataset, problems)
        if not bad and k is not None:
            ids, samples = required_set(C.get_run(r), problem_list, k, a.subset)
            required[r] = ids
            bad = [f"{r}: {e}" for e in C.check_complete(rows, ids, samples)]
        errs += bad
        rows_by_run[r] = rows
    if errs:
        raise ValueError("nothing was scored:\n  " + "\n  ".join(errs[:20]) + ("\n  ..." if len(errs) > 20 else ""))
    prereg, prereg_info = None, None
    if a.dataset == "math500":                     # guard (i) on the rows themselves, with git (§8)
        prereg = prereg_of(rows_by_run)
        if mode == "bonus" and prereg != (sp or {}).get("prereg_commit"):
            raise ValueError(f"these rows carry prereg_commit {prereg}, the single pass {(sp or {}).get('prereg_commit')}")
        eval_commits = sorted({r["eval_commit"] for rows in rows_by_run.values() for r in rows})
        prereg_info = verify_prereg(prereg, eval_commits, Path(a.repo_root))
    if mode == "bonus":                            # a re-run scored now must come from sessions after the pass
        late = sorted({r["session_id"] for x in runs if C.get_run(x).priority == "rerun" for r in rows_by_run[x]}
                      & set((sp or {}).get("sessions", [])))
        if late:
            raise ValueError(f"the re-run has rows from sessions of the single pass {late}; it is not a bonus run")
    decl = {"runs": runs, "cut": cut, "anchors": anchors, "rerun": rerun, "dropped_anchors": dropped, "k": k,
            "subset": a.subset, "prereg_commit": prereg, "h_rule": h_rule,
            "h_stats_sha256": C.h_stats_sha256(a.manifests) if mode == "single" else None}
    if mode == "single":
        check_declaration(root, decl)

    extra = {}
    for r in all_runs:
        if C.get_run(r).priority == "rerun":       # §5.9: fresh session, identical settings (labelled, not refused)
            orig = rows_by_run.get(RERUN_OF) or C.read_raw(RERUN_OF, a.dataset, root)
            probs = C.rerun_problems(rows_by_run[r], orig)
            extra[r] = {"rerun_check": {"comparable": not probs, "not_comparable_because": probs}}
    marker_fn = load_marker_fn(local_files_only=a.local_files_only)
    seen = {x["unique_id"] for rows in rows_by_run.values() for x in rows}
    used = [p for p in problem_list if p.unique_id in seen]
    with make_grader(a.workers) as grader:
        sc = Scorer(a.dataset, problems, grader, marker_fn, score_commit, root)
        gold_fail = gold_failures(used, grader)
        if gold_fail:
            sc.log(f"WARNING: Math-Verify parses nothing from the gold of {len(gold_fail)} problems; every sample of "
                   f"them scores 0: {gold_fail[:10]}")
        for r in all_runs:
            sc.notes.clear()
            final = score_run(r, rows_by_run[r], sc)
            write_report(r, final, sc, k if a.k is not None else None, gold_fail, ids=required.get(r),
                         subset=a.subset, raw_rows=rows_by_run[r], extra=extra.get(r))
    if mode == "single":
        sessions = sorted({x["session_id"] for rows in rows_by_run.values() for x in rows})
        C.write_json(marker, {**decl, "prereg": prereg_info, "sessions": sessions, "score_commit": score_commit,
                              "timestamp": C.utc_now()})
        declaration_path(root).unlink()
        print(f"single pass done: {marker}", flush=True)
    return 0


def health_main(a: argparse.Namespace) -> int:
    loader = functools.partial(load_ref_decode, local_files_only=a.local_files_only)
    with make_grader(a.workers) as grader:
        for r in dict.fromkeys(a.runs):
            health_run(r, a.dataset, Path(a.results_root), grader, loader)
    return 0


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        mode = check_args(a)
        return health_main(a) if mode == "health" else score_main(a, mode)
    except ValueError as e:
        sys.exit(f"score.py: {e}")


if __name__ == "__main__":
    sys.exit(main())
