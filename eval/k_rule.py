#!/usr/bin/env python
"""The §5.7 k rule: samples per MATH-500 problem from the measured budget. Pure arithmetic; the numbers it prints go
into docs/decisions.md by hand (§8 "Values fixed after the commit by pre-registered rules").

  # L-bar before any student exists: the mean target length of the N1k training targets (§5.7)
  python eval/k_rule.py lbar --train data/train/N1k.jsonl
  # L-bar of B0 / B0z: mean n_gen_tokens of their DEV outputs on the first 50 DEV problems (§5.7, §5.10)
  python eval/k_rule.py lbar-dev --run B0
  # choose k (before B0's first MATH-500 generation)
  python eval/k_rule.py choose --budget-hours 60 --r-json results/sessions/<sid>-R.json \
      --lbar-student 2240 --lbar-b0 610 --lbar-b0z 3900 [--quota-per-session-hour 2]
  # after N1k-s0 is generated: recompute from its quota hours and n_gen_tokens; k is never raised (§5.7)
  python eval/k_rule.py recompute --budget-hours 60 --k-current 4 --n1k-quota-hours 9.5 \
      --lbar-b0 610 --lbar-b0z 3900 [--results-root results]

The rule (§5.7):
  H(k) = q x sum over core and control checkpoints c of 500 x k x L_c / (3,600 x R)    [Kaggle quota hours]
  k    = the largest k in {8, 4, 2, 1} with H(k) <= 0.6 x the available quota hours.
- c runs over C.SINGLE_PASS_RUNS: B0, B0z and the ten students (B0m, at k = 1, and Ref are in the 40% reserve).
- L_c: B0 and B0z from their DEV lengths; every student from the N1k target mean (before any student exists).
- R: aggregate generated tokens per second of one Kaggle T4 x2 session (eval/measure_r.py).
- q: quota hours charged per session hour; 2 until the day-1 meter reading says otherwise (§5.7 "Quota conversion").
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

SHARE = 0.6                     # §5.7: 60% of the available hours; 40% reserve
N_PROBLEMS = C.N_MATH500
DEFAULT_Q = 2.0                 # §5.7 "Quota conversion": 2 quota hours per session hour until measured
N_DEV_LENGTH = 50               # §5.7: B0 and B0z lengths on 50 DEV problems

# ---------------------------------------------------------------- pure arithmetic


def lbars_for(runs, l_student: float, l_b0: float, l_b0z: float) -> dict[str, float]:
    """L-bar per checkpoint: B0 and B0z their own; every student the student value (§5.7)."""
    out = {}
    for r in runs:
        g = C.get_run(r).group
        if g == "B0":
            out[r] = float(l_b0)
        elif g == "B0z":
            out[r] = float(l_b0z)
        elif g == "student":
            out[r] = float(l_student)
        else:
            raise ValueError(f"{r} ({g}) is not a core-k checkpoint of §5.7")
    return out


def projected_hours(k: int, lbars: dict[str, float], r: float, q: float = DEFAULT_Q, n: int = N_PROBLEMS) -> float:
    """H(k) in Kaggle quota hours: q x sum_c n x k x L_c / (3,600 x R)."""
    if r <= 0 or q <= 0:
        raise ValueError("R and q must be > 0")
    return q * sum(n * k * L / (3600.0 * r) for L in lbars.values())


def choose_k(budget_hours: float, lbars: dict[str, float], r: float, q: float = DEFAULT_Q,
             share: float = SHARE) -> tuple[int | None, dict[int, float]]:
    """(k, {k: H(k)}): the largest k in {8, 4, 2, 1} with H(k) <= share x budget; None when not even k = 1 fits
    (then §9.4's cut order applies; this function does not choose cuts)."""
    table = {k: projected_hours(k, lbars, r, q) for k in C.K_CHOICES}
    fits = [k for k in C.K_CHOICES if table[k] <= share * budget_hours]
    return (max(fits) if fits else None), table


def r_from_parts(parts: dict) -> dict:
    """Aggregate R of one two-process session (eval/measure_r.py): all generated tokens over the session's wall
    clock, from the first process start to the last process end (§5.7 "with the two-process layout")."""
    vals = list(parts.values())
    if not vals:
        raise ValueError("no measure_r parts")
    tokens = sum(p["generated_tokens"] for p in vals)
    wall = max(p["end_epoch"] for p in vals) - min(p["start_epoch"] for p in vals)
    return {"R": tokens / wall, "generated_tokens": tokens, "wall_seconds": wall, "parts": sorted(parts)}


def recompute(k_current: int, budget_hours: float, n1k_lengths: list[int], n1k_quota_hours: float,
              l_b0: float, l_b0z: float, runs=C.SINGLE_PASS_RUNS, q: float = DEFAULT_Q,
              share: float = SHARE) -> dict:
    """§5.7 "Lowering k": after N1k-s0 is generated, H is recomputed from N1k-s0's measured quota hours and its
    n_gen_tokens (no scoring). R becomes N1k-s0's effective rate, sum(n_gen_tokens) / (session hours x 3,600)
    with session hours = quota hours / q, and every student's L-bar becomes N1k-s0's mean n_gen_tokens.
    k is lowered iff the rule then gives a smaller k, never raised."""
    if k_current not in C.K_CHOICES:
        raise ValueError(f"k_current must be one of {C.K_CHOICES}")
    if not n1k_lengths or n1k_quota_hours <= 0:
        raise ValueError("need N1k-s0's n_gen_tokens and its quota hours")
    r_eff = sum(n1k_lengths) / (n1k_quota_hours / q * 3600.0)
    l_student = statistics.fmean(n1k_lengths)
    k_new, table = choose_k(budget_hours, lbars_for(runs, l_student, l_b0, l_b0z), r_eff, q, share)
    k = None if k_new is None else min(k_new, k_current)
    return {"k_current": k_current, "k_rule": k_new, "k": k, "lowered": k is not None and k < k_current,
            "R_effective": r_eff, "lbar_student": l_student, "n1k_outputs": len(n1k_lengths),
            "H": table, "budget_hours": budget_hours, "share": share, "q": q}

# ---------------------------------------------------------------- deviation 6: measured cost per sample

N_MATH250 = sum(C.MATH250_PER_LEVEL.values())       # §9.4 step 7


def _epoch(ts: str) -> float:
    import datetime as dt
    return dt.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()


def record_bias(rec: dict) -> str | None:
    """The logit_bias_sha256 a generate record ran with (generate.py notes it under think_tie); None for records
    written before deviation 3, which ran without the bias."""
    return (rec.get("think_tie") or {}).get("logit_bias_sha256")


INVOCATION_GAP_SECONDS = 300       # parts of one invocation start together (run_session starts both T4s at once)


def invocations(recs: list[dict]) -> list[list[dict]]:
    """Split one session's records of a run into invocations: parts whose start times lie within 5 minutes of the
    previous part's start belong together, so the gap between two invocations is never counted as cost."""
    out: list[list[dict]] = []
    for r in sorted(recs, key=lambda r: _epoch(r["started"])):
        if out and _epoch(r["started"]) - _epoch(out[-1][-1]["started"]) <= INVOCATION_GAP_SECONDS:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def measured_cost(sessions: dict[str, dict], run_id: str, q: float = 1.0, *, want_bias: str | None = "any",
                  dataset: str = "dev") -> dict:
    """Deviation 6: c(run) = sum over the run's invocations of (last part end - first part start) / 3,600, times q,
    divided by the outputs written. An invocation is one session's generate records of the run (both T4 parts) on
    `dataset` with status ok (a failed or killed invocation wrote nothing and is left out; INTERFACES reading 57);
    model load is inside the span, as in L652. With want_bias other than "any", only records that ran with that
    logit_bias_sha256 count (row 6: "measured on DEV under row 3"). `sessions` maps a session id to its file."""
    spans, outputs, used = 0.0, 0, []
    for sid, doc in sorted(sessions.items()):
        recs = [r for r in doc.get("records", []) if r.get("kind") == "generate" and r.get("run_id") == run_id
                and r.get("status") == "ok" and isinstance(r.get("result"), dict) and r.get("dataset") == dataset
                and (want_bias == "any" or record_bias(r) == want_bias)]
        for inv in invocations(recs):
            span = max(_epoch(r["finished"]) for r in inv) - min(_epoch(r["started"]) for r in inv)
            n = sum(int(r["result"].get("written", 0)) for r in inv)
            if n <= 0:
                continue
            spans += span
            outputs += n
            used.append({"session_id": sid, "parts": sorted(r.get("part") for r in inv),
                         "span_seconds": round(span, 1), "outputs": n, "started": min(r["started"] for r in inv),
                         "finished": max(r["finished"] for r in inv)})
    if outputs == 0:
        raise ValueError(f"no finished {dataset} generate records of {run_id}"
                         f"{'' if want_bias == 'any' else f' with logit_bias {want_bias}'} in sessions {sorted(sessions)}")
    return {"run_id": run_id, "c": q * spans / 3600.0 / outputs, "q": q, "outputs": outputs,
            "span_hours": spans / 3600.0, "invocations": used}


def costs_for(runs, c_student: float, c_b0: float, c_b0z: float) -> dict[str, float]:
    """c per checkpoint: B0 and B0z their own; every student N1k-s0's (deviation 6, as L656)."""
    out = {}
    for r in runs:
        g = C.get_run(r).group
        out[r] = {"B0": c_b0, "B0z": c_b0z, "student": c_student}.get(g)
        if out[r] is None:
            raise ValueError(f"{r} ({g}) is not a core-k checkpoint of §5.7")
    return out


def hours_measured(k: int, costs: dict[str, float], n: int = N_PROBLEMS) -> float:
    """H(k) = sum over checkpoints of n x k x c (deviation 6)."""
    return sum(n * k * c for c in costs.values())


def choose_measured(budget_hours: float, costs: dict[str, float], share: float = SHARE, h_exists: bool = True) -> dict:
    """Deviation 6. The largest k in {8, 4, 2, 1} with H(k) <= share x budget over every core and control
    checkpoint. If none: k = 1 and §9.4 steps 2-5 (C.CUT_ORDER) are applied in order, recomputing H(1) over the
    remaining checkpoints after each step, until H(1) fits; if it still does not after step 5, step 7 (MATH-250).
    Each cut is then logged as its own deviation row with these numbers (L1030). Returns the walk."""
    limit = share * budget_hours
    order = [r for r in C.CUT_ORDER if h_exists or r != C.H_SLOT]
    runs = {r: c for r, c in costs.items() if h_exists or r != C.H_SLOT}
    table = {k: hours_measured(k, runs) for k in C.K_CHOICES}
    fits = [k for k in C.K_CHOICES if table[k] <= limit]
    out = {"limit_hours": limit, "budget_hours": budget_hours, "share": share, "H_all": table, "steps": []}
    if fits:
        return {**out, "k": max(fits), "cuts": [], "subset": "all", "H": table[max(fits)]}
    cuts = []
    for r in order:
        if r not in runs:
            continue
        runs = {x: c for x, c in runs.items() if x != r}
        cuts.append(r)
        h1 = hours_measured(1, runs)
        out["steps"].append({"cut": r, "H1": h1})
        if h1 <= limit:
            return {**out, "k": 1, "cuts": cuts, "subset": "all", "H": h1}
    h250 = hours_measured(1, runs, N_MATH250)
    out["steps"].append({"step7": "math250", "H1": h250})
    if h250 <= limit:
        return {**out, "k": 1, "cuts": cuts, "subset": "math250", "H": h250}
    return {**out, "k": None, "cuts": cuts, "subset": "math250", "H": h250,
            "infeasible": "even k = 1 on MATH-250 after every §9.4 cut exceeds the limit"}

def recompute_measured(k_current: int, budget_hours: float, costs: dict[str, float], cuts=(), subset: str = "all",
                       share: float = SHARE) -> dict:
    """Deviation 6's L656 recompute: after N1k-s0's first MATH-500 generation, the students' c comes from that
    generation (measured_cost on math500) and B0 / B0z keep their pilot c. H(k) runs over the checkpoints not
    declared cut, on the declared subset (500 or 250 problems). k is lowered iff the rule then gives a smaller k,
    never raised; None if not even k = 1 fits (then §9.4 continues, each step logged)."""
    if k_current not in C.K_CHOICES:
        raise ValueError(f"k_current must be one of {C.K_CHOICES}")
    n = N_MATH250 if subset == "math250" else N_PROBLEMS
    runs = {r: c for r, c in costs.items() if r not in set(cuts)}
    table = {k: hours_measured(k, runs, n) for k in C.K_CHOICES}
    fits = [k for k in C.K_CHOICES if table[k] <= share * budget_hours]
    k_rule = max(fits) if fits else None
    k = None if k_rule is None else min(k_rule, k_current)
    return {"k_current": k_current, "k_rule": k_rule, "k": k, "lowered": k is not None and k < k_current,
            "H": table, "runs": sorted(runs), "subset": subset, "limit_hours": share * budget_hours}

# ---------------------------------------------------------------- inputs from files


def mean_target_length(rows: list[dict], tok) -> float:
    """§5.7 L-bar before any student: the mean training-target length in tokens, i.e. reasoning + "\\n</think>\\n\\n"
    + content without EOS (the §6.3 target), tokenized like training (C.T.train_text, C.encode)."""
    if not rows:
        raise ValueError("no rows")
    return statistics.fmean(len(C.encode(tok, C.T.train_text(r["problem"], r["reasoning_content"], r["content"])[1]))
                            for r in rows)


def check_train_file(path: Path, hashes_path: Path = C.HASHES) -> None:
    """The file's sha256 must equal manifests/hashes.json files["data/train/<name>"] when that entry exists."""
    entry = C.load_hashes(hashes_path).get("files", {}).get(f"data/train/{Path(path).name}")
    if entry and C.sha256_file(path) != entry["sha256"]:
        raise ValueError(f"{path}: sha256 differs from manifests/hashes.json")


def dev_mean_length(rows: list[dict], dev_ids) -> tuple[float, int]:
    """Mean n_gen_tokens over raw DEV rows of the given problems (score-free). Returns (mean, n outputs)."""
    ids = set(dev_ids)
    lens = [r["n_gen_tokens"] for r in rows if r["unique_id"] in ids]
    if not lens:
        raise ValueError("no DEV rows for these problems")
    return statistics.fmean(lens), len(lens)


def load_r(path: Path) -> dict:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return r_from_parts(doc.get("parts") or {})


def report(k, table, budget, share, q, extra: dict) -> str:
    lines = [f"budget {budget:g} quota h, share {share:g} -> limit {share * budget:.2f} h; q = {q:g} quota h per session h"]
    lines += [f"  H({kk}) = {table[kk]:8.2f} h  {'fits' if table[kk] <= share * budget else 'too much'}"
              for kk in C.K_CHOICES]
    lines.append(f"chosen k = {k}" if k is not None else "no k in {8,4,2,1} fits: apply the §9.4 cut order")
    return "\n".join(lines) + "\n" + json.dumps({"k": k, "H": table, **extra}, indent=2, default=str)

# ---------------------------------------------------------------- CLI


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lb = sub.add_parser("lbar", help="mean N1k target length (tokens)")
    lb.add_argument("--train", type=Path, default=C.DATA / "train" / "N1k.jsonl")
    lb.add_argument("--hashes", type=Path, default=C.HASHES)
    ld = sub.add_parser("lbar-dev", help="mean n_gen_tokens of a run's DEV outputs on the first 50 DEV problems")
    ld.add_argument("--run", required=True, choices=["B0", "B0z"])
    ld.add_argument("--n", type=int, default=N_DEV_LENGTH)
    ld.add_argument("--data-root", type=Path, default=C.DATA)
    ld.add_argument("--hashes", type=Path, default=C.HASHES)
    ld.add_argument("--results-root", type=Path, default=C.RESULTS)
    ch = sub.add_parser("choose", help="choose k (§5.7)")
    rc = sub.add_parser("recompute", help="recompute after N1k-s0 (§5.7 Lowering k)")
    for p in (ch, rc):
        p.add_argument("--budget-hours", type=float, required=True, help="quota hours in docs/decisions.md")
        p.add_argument("--lbar-b0", type=float, required=True)
        p.add_argument("--lbar-b0z", type=float, required=True)
        p.add_argument("--quota-per-session-hour", type=float, default=DEFAULT_Q)
        p.add_argument("--runs", nargs="+", default=list(C.SINGLE_PASS_RUNS),
                       help="core and control checkpoints (default: all 12; a declared cut removes one)")
    ch.add_argument("--lbar-student", type=float, required=True)
    ch.add_argument("--r", type=float, help="aggregate tokens/s; or --r-json")
    ch.add_argument("--r-json", type=Path, help="results/sessions/<sid>-R.json from measure_r.py")
    rc.add_argument("--k-current", type=int, required=True)
    rc.add_argument("--n1k-quota-hours", type=float, required=True, help="quota hours N1k-s0's generation used")
    rc.add_argument("--k-used", type=int, help="analyse N1k-s0 rows with sample_idx < k-used (default k-current)")
    rc.add_argument("--results-root", type=Path, default=C.RESULTS)
    cm = sub.add_parser("choose-measured", help="deviation 6: k from measured quota hours per sample")
    cm.add_argument("--budget-hours", type=float, required=True, help="decisions.md: 120 (share 0.6 -> 72 h)")
    cm.add_argument("--session", type=Path, action="append", required=True,
                    help="results/sessions/<id>.json holding the pilot's B0, B0z and N1k-s0 generate records")
    cm.add_argument("--quota-per-session-hour", type=float, default=1.0, help="decisions.md 2026-11-20: q = 1")
    cm.add_argument("--setup-1", action="store_true",
                    help="deviation 5's exit only: use records that ran WITHOUT the bias (setup 1)")
    cm.add_argument("--manifests", type=Path, default=C.MANIFESTS, help="for the H rule (hard_stats.json)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "lbar":
            check_train_file(a.train, a.hashes)
            rows = C.read_jsonl(a.train)
            L = mean_target_length(rows, C.load_tokenizer("base"))
            print(json.dumps({"train": str(a.train), "rows": len(rows), "lbar_student": L,
                              "min_tokens = max_tokens for measure_r.py": round(L)}, indent=2))
        elif a.cmd == "lbar-dev":
            dev = C.load_problems("dev", a.data_root, a.hashes)
            mean, n = dev_mean_length(C.read_raw(a.run, "dev", a.results_root), [p.unique_id for p in dev[:a.n]])
            print(json.dumps({"run": a.run, "dev_problems": a.n, "outputs": n, "lbar": mean}, indent=2))
        elif a.cmd == "choose-measured":
            sessions = {}
            for p in a.session:
                doc = json.loads(Path(p).read_text(encoding="utf-8"))
                sid = doc.get("session_id") or Path(p).stem
                if sid in sessions:
                    raise ValueError(f"two session files with id {sid!r}: give every Kaggle version its own session id")
                sessions[sid] = doc
            q = a.quota_per_session_hour
            meas = {r: measured_cost(sessions, r, q, want_bias=None if a.setup_1 else
                                     C.logit_bias_sha256_for(C.get_run(r).group))
                    for r in ("B0", "B0z", "N1k-s0")}                 # row 6: students use N1k-s0's c
            costs = costs_for(C.SINGLE_PASS_RUNS, meas["N1k-s0"]["c"], meas["B0"]["c"], meas["B0z"]["c"])
            res = choose_measured(a.budget_hours, costs, h_exists=C.h_exists(C.h_rule_output(a.manifests)))
            print(json.dumps({**res, "setup": "setup 1 (no bias)" if a.setup_1 else "row 3 (bias)",
                              "measured": meas, "costs": costs}, indent=2, default=str))
        elif a.cmd == "choose":
            if (a.r is None) == (a.r_json is None):
                raise ValueError("give exactly one of --r and --r-json")
            r = a.r if a.r is not None else load_r(a.r_json)["R"]
            lbars = lbars_for(a.runs, a.lbar_student, a.lbar_b0, a.lbar_b0z)
            k, table = choose_k(a.budget_hours, lbars, r, a.quota_per_session_hour)
            print(report(k, table, a.budget_hours, SHARE, a.quota_per_session_hour,
                         {"R": r, "lbars": lbars, "runs": a.runs}))
        else:
            k_used = a.k_used or a.k_current
            rows = [r for r in C.read_raw("N1k-s0", "math500", a.results_root) if r["sample_idx"] < k_used]
            out = recompute(a.k_current, a.budget_hours, [r["n_gen_tokens"] for r in rows], a.n1k_quota_hours,
                            a.lbar_b0, a.lbar_b0z, a.runs, a.quota_per_session_hour)
            print(report(out["k"], out["H"], a.budget_hours, SHARE, a.quota_per_session_hour, out))
    except ValueError as e:
        sys.exit(f"k_rule.py: {e}")


if __name__ == "__main__":
    main()
