"""Exploratory statistics of the thinking-budget follow-up (docs/followup-budget-forcing.md, written after the single
scoring pass). Nothing here changes a P1-P5 verdict; every number is exploratory, post hoc and unadjusted.

  python analysis/budget_forcing.py [--results-root results] [--data-root data] [--hashes manifests/hashes.json]
                                    [--out-dir results/summary] [--replicate-root results-bfrep]

Reads only `results/scores/` (plus the pinned MATH-500 file for the problem order, and the score files of the
replicate root, below) and writes `results/summary/budget_forcing.json` and `.md`. It refuses to run before the single scoring pass, and every row must
carry the single pass's pre-registration commit and one logit bias (the guards of analysis/stats.py's run()).
analysis/stats.py and its outputs are not touched; its helpers are imported, so the bootstrap and sign-flip matrices
are the pinned ones (§7.2, §7.3).

Three sections:
- "cascade" (computable from the single-pass scores alone): for each of the ten students R, a per-problem score that
  is R's `correct` when R's output stopped by itself (finish_reason "stop"), else the fallback model's `correct` on
  the same problem; fallback B0, and B0z as a second variant. Reported: the accuracies, how many problems fell back,
  the fallback's and R's correct counts on them, D(cascade, R) and D(cascade, fallback) with the 95% percentile
  interval, the sign-flip p and the CLT SE. It is a combination of two models: it says how much the unfinished
  outputs cost, not that the student is better.
- "budget forcing", for every derived run <R>@bf<B> with a score file (none before the bonus pass): accuracy; the
  forced rows (rows whose session is none of R's sessions); the 2x2 transitions of the forced rows against R's rows;
  the shares of forced rows that stopped, hit the cap, or have a \\boxed{}; D(R@bfB, R) and D(R@bfB, B0); and per grid
  student the accuracy at B = 1,024 / 2,048 / 4,096 / none. Every kept row (R's session) must score exactly as R's
  row of that problem, `correct` and `correct_strict`, or the script stops and names the run.
- "replicates" (plan section 5, deviation row 20): N300-s1@bf4096 and N3k-s0@bf4096 were generated twice by accident.
  The copy under the results root is the derived run in everything above. The other copy lives in a results root of
  its own, the replicate root (default: `results-bfrep` next to the results root), and is composed, checked and
  scored there with the same tools (`--results-root results-bfrep --source-root results`). For each of the two runs
  whose replicate has a score file: the accuracy of each copy, the difference, the forced problems on which the two
  copies' `correct` differs (and in which direction), and the forced problems whose two score rows agree on every
  output field (OUTPUT_FIELDS). The copies are never averaged, and the replicate enters nothing else.
  Both copies were requested with seed 0, so the replicate is not an independent draw: the copies differ only where
  the two sessions' arithmetic differed (the engine non-determinism of protocol section 5.9).

All runs are read at sample 0 (k = 1), whatever k the single pass used.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from analysis import stats as S  # noqa: E402

FALLBACKS = (S.B0, S.B0Z)
K = 1                                     # sample 0 of every run
LABEL_CASCADE = "exploratory, post hoc; a combination of two models"
LABEL_BF = "exploratory, post hoc"
LABEL_REP = "exploratory, post hoc; a second copy with the same seed, not an independent draw; never averaged"
OUT_STEM = "budget_forcing"
# deviation row 20, addition of 2026-12-03 20:21 ET: the two derived runs that were generated twice
REPLICATE_RUNS = ("N300-s1@bf4096", "N3k-s0@bf4096")
REPLICATE_DIR = "results-bfrep"           # the replicate root: a folder of this name next to the results root
# what a score row says about the output itself (no process field: session, timestamp, commits, device)
OUTPUT_FIELDS = ("n_gen_tokens", "finish_reason", "stop_reason", "extracted_answer", "parse_status", "correct",
                 "correct_strict", "boxed", "think_closed", "n_reasoning_tokens", "n_reflection", "n_reflection_li",
                 "n_retok_tokens", "rep4")

# ---------------------------------------------------------------- loading and guards


def load(results_root: Path) -> tuple[dict, dict[str, list[dict]], dict[str, list[dict]]]:
    """(single_pass.json, rows of B0, B0z and the scored students, rows of the scored derived runs), after the guards
    of stats.run: the single pass ran, every row carries its pre-registration commit, one logit bias over every
    base-model run. A student the single pass declared cut is left out."""
    results_root = Path(results_root)
    sp_path = C.single_pass_marker(results_root)
    if not sp_path.exists():
        raise ValueError(f"{sp_path} not found: this analysis runs after the single MATH-500 scoring pass (§8)")
    sp = json.loads(sp_path.read_text(encoding="utf-8"))
    cut = set(sp.get("cut", []))
    rows = {r: S.load_score_rows(C.score_path(r, "math500", results_root), r, "math500")
            for r in (*FALLBACKS, *C.BF_SOURCES) if r not in cut}
    derived = {rid: S.load_score_rows(C.score_path(rid, "math500", results_root), rid, "math500")
               for rid in C.bf_run_ids() if C.score_path(rid, "math500", results_root).exists()}
    S.check_one_bias({**rows, **derived})
    pre = sorted({str(x.get("prereg_commit")) for rr in [*rows.values(), *derived.values()] for x in rr})
    if not sp.get("prereg_commit") or pre != [sp["prereg_commit"]]:
        raise ValueError(f"guard (i), §8: every MATH-500 score row must carry the single pass's pre-registration "
                         f"commit {sp.get('prereg_commit')}; found {pre}")
    return sp, rows, derived


def sample0(rows: list[dict]) -> dict[str, dict]:
    """A run's sample-0 rows by unique_id."""
    return {r["unique_id"]: r for r in rows if r["sample_idx"] == 0}


def counts(rows: list[dict], ids: list[str], field: str = "correct") -> np.ndarray:
    return S.per_problem_counts(rows, ids, K, field)

# ---------------------------------------------------------------- the cascade


def cascade_rows(student_rows: list[dict], fallback_rows: list[dict], name: str) -> list[dict]:
    """Per problem (sample 0): the student's `correct` if its output stopped by itself, else the fallback's."""
    fb = sample0(fallback_rows)
    out = []
    for u, r in sample0(student_rows).items():
        if u not in fb:
            raise ValueError(f"{name}: the fallback has no sample-0 row of {u}")
        c = r["correct"] if r["finish_reason"] == "stop" else fb[u]["correct"]
        out.append({"run_id": name, "unique_id": u, "sample_idx": 0, "correct": c})
    return out


def _contrast(sc: S.Scores, a: str, b: str, sample: dict) -> dict:
    return S.summarize(sc, S.D(a, b), sample0=sample)


def cascade_one(student: str, fallback: str, rows: dict[str, list[dict]], ids: list[str], idx, signs) -> dict:
    """The cascade of one student with one fallback model."""
    name = f"cascade({student}, {fallback})"
    st, fb = sample0(rows[student]), sample0(rows[fallback])
    cnt = {student: counts(rows[student], ids), fallback: counts(rows[fallback], ids),
           name: counts(cascade_rows(rows[student], rows[fallback], name), ids)}
    sc = S.Scores(cnt, {r: K for r in cnt}, idx, signs)
    fell = [u for u in ids if st[u]["finish_reason"] != "stop"]
    return {"label": LABEL_CASCADE, "student": student, "fallback": fallback,
            "acc": {"student": sc.acc(student), "fallback": sc.acc(fallback), "cascade": sc.acc(name)},
            "n_fell_back": len(fell), "fallback_correct_on_them": sum(fb[u]["correct"] for u in fell),
            "student_correct_on_them": sum(st[u]["correct"] for u in fell),
            "D_cascade_student": _contrast(sc, name, student, cnt),
            "D_cascade_fallback": _contrast(sc, name, fallback, cnt)}


def cascade_section(rows: dict[str, list[dict]], ids: list[str], idx, signs) -> dict:
    return {"label": LABEL_CASCADE,
            "rule": "per problem, sample 0: the student's correct if its finish_reason is stop, else the fallback's",
            "by_fallback": {fb: {s: cascade_one(s, fb, rows, ids, idx, signs) for s in C.BF_SOURCES if s in rows}
                            for fb in FALLBACKS if fb in rows}}

# ---------------------------------------------------------------- budget forcing


def split_forced(derived_rows: list[dict], source_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(forced, kept) sample-0 rows of a derived run: forced rows come from a session that is none of R's sessions
    (eval/budget_force.py compose refuses a forced row from R's session)."""
    sessions = {r["session_id"] for r in source_rows}
    rows = list(sample0(derived_rows).values())
    return [r for r in rows if r["session_id"] not in sessions], [r for r in rows if r["session_id"] in sessions]


def identity_errors(kept: list[dict], source_rows: list[dict]) -> list[str]:
    """Kept rows are copies of R's rows graded again under the new id: the unique_ids of those that do not score
    exactly as R's row did (`correct` and `correct_strict`), or that R has no row for."""
    src = sample0(source_rows)
    return [r["unique_id"] for r in kept if r["unique_id"] not in src
            or (r["correct"], r["correct_strict"]) != (src[r["unique_id"]]["correct"],
                                                       src[r["unique_id"]]["correct_strict"])]


def transitions(forced: list[dict], source_rows: list[dict]) -> dict[str, int]:
    """2x2 of the forced rows: R's score on the problem -> the derived run's."""
    src = sample0(source_rows)
    name = {0: "wrong", 1: "correct"}
    n = Counter(f"{name[src[r['unique_id']]['correct']]}->{name[r['correct']]}" for r in forced)
    return {f"{a}->{b}": n[f"{a}->{b}"] for a in ("wrong", "correct") for b in ("wrong", "correct")}


def derived_one(run_id: str, rows: dict[str, list[dict]], derived: dict[str, list[dict]], ids: list[str],
                idx, signs) -> dict:
    source, budget = C.bf_parse(run_id)
    if source not in rows:
        raise ValueError(f"{run_id}: its source {source} has no score rows (cut?)")
    forced, kept = split_forced(derived[run_id], rows[source])
    bad = identity_errors(kept, rows[source])
    if bad:
        raise ValueError(f"{run_id}: {len(bad)} kept rows score differently from {source}'s rows of the same problem "
                         f"(e.g. {bad[:3]}): a copied output must be graded the same; stopping")
    cnt = {run_id: counts(derived[run_id], ids), source: counts(rows[source], ids), S.B0: counts(rows[S.B0], ids)}
    sc = S.Scores(cnt, {r: K for r in cnt}, idx, signs)
    nf = len(forced)
    share = lambda f: (sum(map(f, forced)) / nf) if nf else None     # noqa: E731
    return {"label": LABEL_BF, "source": source, "budget": budget, "acc": sc.acc(run_id), "acc_source": sc.acc(source),
            "n_forced": nf, "n_kept": len(kept), "forced_sessions": sorted({r["session_id"] for r in forced}),
            "transitions": transitions(forced, rows[source]),
            "forced_share_stop": share(lambda r: r["finish_reason"] == "stop"),
            "forced_share_length": share(lambda r: r["finish_reason"] == "length"),
            "forced_share_boxed": share(lambda r: bool(r["boxed"])),
            "D_vs_source": _contrast(sc, run_id, source, cnt), "D_vs_B0": _contrast(sc, run_id, S.B0, cnt)}


def budget_section(rows: dict[str, list[dict]], derived: dict[str, list[dict]], ids: list[str], idx, signs) -> dict:
    runs = {rid: derived_one(rid, rows, derived, ids, idx, signs) for rid in C.bf_run_ids() if rid in derived}
    grid = {}
    for s in C.BF_GRID_SOURCES:
        if s not in rows:
            continue
        acc = {str(b): (runs[C.bf_run_id(s, b)]["acc"] if C.bf_run_id(s, b) in runs else None)
               for b in sorted(C.BF_BUDGETS)}
        grid[s] = {**acc, "none": S.Scores({s: counts(rows[s], ids)}, {s: K}, idx).acc(s)}
    return {"label": LABEL_BF, "scored": sorted(runs, key=C.bf_run_ids().index),
            "not_scored": [r for r in C.bf_run_ids() if r not in runs], "runs": runs, "grid_accuracy": grid}

# ---------------------------------------------------------------- replicates (plan section 5, row 20)


def default_replicate_root(results_root: Path) -> Path:
    return Path(results_root).parent / REPLICATE_DIR


def _shown(path: Path) -> str:
    """A path as the summary records it: relative to the repo root where it is inside it (no machine path)."""
    path = Path(path)
    return path.relative_to(C.ROOT).as_posix() if path.is_absolute() and path.is_relative_to(C.ROOT) else str(path)


def load_replicates(results_root: Path, replicate_root: Path, sp: dict, rows: dict[str, list[dict]],
                    derived: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """Score rows of the replicate copies in the replicate root, by run id ({} when it holds none). Guards:
    - a score file of a derived run id other than REPLICATE_RUNS is refused (row 20 names two replicates);
    - the replicate root's scores/single_pass.json and scores/<R>.jsonl, which compose and the bonus pass read
      there, must be byte-identical to the results root's, so both copies were derived from the same scored rows;
    - every row carries the single pass's pre-registration commit and the one logit bias of the analysis."""
    results_root, replicate_root = Path(results_root), Path(replicate_root)
    if replicate_root.resolve() == results_root.resolve():
        raise ValueError(f"the replicate root {replicate_root} is the results root: a replicate lives in a root of "
                         f"its own")
    sdir = replicate_root / "scores"
    stray = sorted(p.stem for p in sdir.glob("*.jsonl")
                   if C.bf_parse(p.stem) is not None and p.stem not in REPLICATE_RUNS) if sdir.is_dir() else []
    if stray:
        raise ValueError(f"{sdir} holds score files of {stray}: only {', '.join(REPLICATE_RUNS)} have a replicate "
                         f"(deviation row 20); another one needs a logged deviation")
    bias = S.check_one_bias({**rows, **derived})
    out = {}
    for rid in REPLICATE_RUNS:
        path = C.score_path(rid, "math500", replicate_root)
        if not path.exists():
            continue
        source, _ = C.bf_parse(rid)
        for main, copy in ((C.single_pass_marker(results_root), C.single_pass_marker(replicate_root)),
                           (C.score_path(source, "math500", results_root),
                            C.score_path(source, "math500", replicate_root))):
            if not copy.exists():
                raise ValueError(f"{copy} not found: the replicate root needs a byte copy of {main} (compose and "
                                 f"the bonus pass read it there)")
            if not main.exists() or C.sha256_file(copy) != C.sha256_file(main):
                raise ValueError(f"{copy} is not a byte copy of {main}: the replicate of {rid} was not derived from "
                                 f"the rows the single pass scored")
        rr = S.load_score_rows(path, rid, "math500")
        got = {r.get("logit_bias_sha256") for r in rr}
        if got != {bias}:
            raise ValueError(f"{path}: rows decoded with logit_bias {sorted(map(str, got))}, the analysis has "
                             f"{bias} (deviation 3)")
        pre = sorted({str(r.get("prereg_commit")) for r in rr})
        if pre != [sp["prereg_commit"]]:
            raise ValueError(f"{path}: guard (i), every MATH-500 score row must carry the single pass's "
                             f"pre-registration commit {sp['prereg_commit']}; found {pre}")
        out[rid] = rr
    return out


def replicate_one(run_id: str, rows: dict[str, list[dict]], derived: dict[str, list[dict]],
                  replicates: dict[str, list[dict]], ids: list[str], idx) -> dict:
    """The two copies of one derived run, side by side. "derived" is the copy under the results root."""
    source, budget = C.bf_parse(run_id)
    if run_id not in derived:
        return {"label": LABEL_REP, "source": source, "budget": budget, "compared": False,
                "why_not": f"{run_id} has no score file under the results root yet; a replicate is reported next to "
                           f"its derived run only"}
    if source not in rows:
        raise ValueError(f"{run_id}: its source {source} has no score rows (cut?)")
    copies = {"derived": derived[run_id], "replicate": replicates[run_id]}
    forced = {}
    for name, rr in copies.items():
        f, kept = split_forced(rr, rows[source])
        bad = identity_errors(kept, rows[source])
        if bad:
            raise ValueError(f"{run_id} ({name} copy): {len(bad)} kept rows score differently from {source}'s rows of "
                             f"the same problem (e.g. {bad[:3]}): a copied output must be graded the same; stopping")
        forced[name] = {r["unique_id"]: r for r in f}
    d, r = forced["derived"], forced["replicate"]
    if set(d) != set(r):
        odd = sorted(set(d) ^ set(r))
        raise ValueError(f"{run_id}: the two copies force different problems ({len(odd)} in one copy only, e.g. "
                         f"{odd[:3]}): they are not two copies of one derived run")
    if not d:
        raise ValueError(f"{run_id}: no forced row in either copy; there is nothing to compare")
    if all(d[u]["timestamp"] == r[u]["timestamp"] for u in d):
        raise ValueError(f"{run_id}: every forced row has the same timestamp in both copies: the replicate root "
                         f"holds the derived run's own rows, not a second generation")
    cnt = {name: counts(rr, ids) for name, rr in copies.items()}
    sc = S.Scores(cnt, {name: K for name in cnt}, idx)
    order = [u for u in ids if u in d]
    differ = [u for u in order if d[u]["correct"] != r[u]["correct"]]
    span = lambda f: [min(x["timestamp"] for x in f.values()), max(x["timestamp"] for x in f.values())]  # noqa: E731
    return {"label": LABEL_REP, "source": source, "budget": budget, "compared": True,
            "acc": {name: sc.acc(name) for name in cnt},
            "difference_replicate_minus_derived": sc.acc("replicate") - sc.acc("derived"),
            "n_forced": len(order),
            "forced_correct": {name: sum(f[u]["correct"] for u in order) for name, f in forced.items()},
            "n_forced_scores_differ": len(differ),
            "derived_correct_replicate_wrong": sum(d[u]["correct"] == 1 for u in differ),
            "derived_wrong_replicate_correct": sum(r[u]["correct"] == 1 for u in differ),
            "n_forced_same_output_fields": sum(all(d[u][f] == r[u][f] for f in OUTPUT_FIELDS) for u in order),
            "forced_sessions": {name: sorted({x["session_id"] for x in f.values()}) for name, f in forced.items()},
            "forced_timestamps": {name: span(f) for name, f in forced.items()},
            "score_commits": {name: sorted({x["score_commit"] for x in rr}) for name, rr in copies.items()}}


def replicate_section(rows: dict[str, list[dict]], derived: dict[str, list[dict]],
                      replicates: dict[str, list[dict]], ids: list[str], idx, replicate_root: Path) -> dict:
    return {"label": LABEL_REP, "replicate_root": _shown(replicate_root), "planned": list(REPLICATE_RUNS),
            "output_fields": list(OUTPUT_FIELDS),
            "rule": "the copy under the results root is the derived run; the copy under the replicate root is "
                    "reported next to it and enters nothing else; the copies are not averaged (plan section 5, "
                    "deviation row 20). Both copies were requested with seed 0.",
            "runs": {rid: replicate_one(rid, rows, derived, replicates, ids, idx)
                     for rid in REPLICATE_RUNS if rid in replicates},
            "no_replicate_score_file": [rid for rid in REPLICATE_RUNS if rid not in replicates]}

# ---------------------------------------------------------------- the CLI


def run(results_root: Path, data_root: Path, hashes: Path, *, out_dir: Path | None = None,
        ids: list[str] | None = None, replicate_root: Path | None = None) -> dict:
    """Load, analyse, write budget_forcing.json and .md under `out_dir` (default results/summary). `ids` (tests only)
    replaces the problem order read from the pinned MATH-500 file. `replicate_root`: the results root of the
    replicate copies (default: REPLICATE_DIR next to the results root)."""
    sp, rows, derived = load(results_root)
    replicate_root = Path(replicate_root) if replicate_root else default_replicate_root(results_root)
    replicates = load_replicates(results_root, replicate_root, sp, rows, derived)
    if ids is None:
        ids = [p.unique_id for p in C.load_problems("math500", data_root, hashes, check_sha=True)]
    idx, signs = S.bootstrap_indices(len(ids)), S.flip_signs(len(ids))
    shas = {"bootstrap": S.check_pinned("bootstrap", idx), "signflip": S.check_pinned("signflip", signs)}
    res = {"label": "exploratory, post hoc, unadjusted; nothing here changes a P1-P5 verdict",
           "plan": "docs/followup-budget-forcing.md", "n": len(ids), "k": K,
           "cascade": cascade_section(rows, ids, idx, signs),
           "budget_forcing": budget_section(rows, derived, ids, idx, signs),
           "replicates": replicate_section(rows, derived, replicates, ids, idx, replicate_root)}
    res["meta"] = {"run_ids": sorted(rows) + sorted(derived),
                   "score_commits": {r: sorted({x["score_commit"] for x in rr}) for r, rr in {**rows, **derived}.items()},
                   "replicate_run_ids": sorted(replicates),
                   "prereg_commit": sp["prereg_commit"], "single_pass_score_commit": sp.get("score_commit"),
                   "single_pass_k": sp.get("k"), "cut": sorted(sp.get("cut", [])), "analysis_commit": C.git_commit(),
                   "numpy": np.__version__, "matrix_sha256": shas,
                   "bootstrap": f"numpy.random.default_rng({S.BOOT_SEED}).integers(0, n, size=({S.N_BOOT}, n))",
                   "signflip": f"numpy.random.default_rng({S.FLIP_SEED}).integers(0, 2, size=({S.N_FLIP}, n)) * 2 - 1"}
    out_dir = Path(out_dir) if out_dir else C.summary_dir(results_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    C.write_json(out_dir / f"{OUT_STEM}.json", S._jsonable(res))
    (out_dir / f"{OUT_STEM}.md").write_text(render_markdown(res), encoding="utf-8")
    return res


def _ci(s: dict) -> str:
    return f"{S._pts(s['D'])} [{S._pts(s['ci95'][0])}, {S._pts(s['ci95'][1])}]"


def render_markdown(res: dict) -> str:
    meta = res.get("meta", {})
    L = ["# Budget forcing and the cascade (exploratory, post hoc)", "",
         "**Nothing here changes a P1–P5 verdict.** The follow-up (docs/followup-budget-forcing.md) was planned after "
         "the single scoring pass. Every number below is exploratory, post hoc and unadjusted. Points are percentage "
         f"points; every run is read at sample 0 (k = {res['k']}), n = {res['n']}.", ""]
    for key in ("run_ids", "prereg_commit", "single_pass_score_commit", "analysis_commit", "numpy", "matrix_sha256"):
        if key in meta:
            L.append(f"- **{key}**: `{meta[key]}`")
    L += ["", "## The cascade (no new generation)", "", f"*{LABEL_CASCADE}.* Per problem: the student's score when its "
          "output stopped by itself (finish_reason stop), else the fallback model's score on the same problem. It says "
          "how much the unfinished outputs cost, not that the student is better.", ""]
    for fb, table in res["cascade"]["by_fallback"].items():
        L += [f"### Fallback {fb}", "",
              f"| Student | Acc student | Acc {fb} | Acc cascade | fell back | {fb} correct on them | student correct "
              f"on them | D(cascade, student) [95% CI] | p sign-flip | SE | D(cascade, {fb}) [95% CI] | p sign-flip | SE |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for s, c in table.items():
            a, b = c["D_cascade_student"], c["D_cascade_fallback"]
            L.append(f"| {s} | {S._pts(c['acc']['student'])} | {S._pts(c['acc']['fallback'])} | "
                     f"{S._pts(c['acc']['cascade'])} | {c['n_fell_back']} | {c['fallback_correct_on_them']} | "
                     f"{c['student_correct_on_them']} | {_ci(a)} | {S._p(a.get('p_signflip'))} | {S._pts(a['se_clt'])} | "
                     f"{_ci(b)} | {S._p(b.get('p_signflip'))} | {S._pts(b['se_clt'])} |")
        L.append("")
    bf = res["budget_forcing"]
    L += ["## Budget forcing", "", f"*{LABEL_BF}.* Forced rows are the rows whose session is none of the source's "
          "sessions; every kept row was checked to score as the source's row did.", ""]
    if not bf["runs"]:
        L += ["No derived run <R>@bf<B> has a score file yet (results/scores/<R>@bf<B>.jsonl): this section is "
              "filled in after the bonus pass.", ""]
        return "\n".join(L + _replicates_md(res))
    L += ["| Run | Acc | Acc source | forced | wrong→wrong | wrong→correct | correct→wrong | correct→correct | stop | "
          "length | boxed | D(run, source) [95% CI] | p | D(run, B0) [95% CI] | p |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, d in bf["runs"].items():
        t = d["transitions"]
        L.append(f"| {rid} | {S._pts(d['acc'])} | {S._pts(d['acc_source'])} | {d['n_forced']} | {t['wrong->wrong']} | "
                 f"{t['wrong->correct']} | {t['correct->wrong']} | {t['correct->correct']} | "
                 f"{S._pts(d['forced_share_stop'])} | {S._pts(d['forced_share_length'])} | "
                 f"{S._pts(d['forced_share_boxed'])} | {_ci(d['D_vs_source'])} | {S._p(d['D_vs_source'].get('p_signflip'))} | "
                 f"{_ci(d['D_vs_B0'])} | {S._p(d['D_vs_B0'].get('p_signflip'))} |")
    L += ["", f"Not scored yet: {', '.join(bf['not_scored']) or 'none'}.", "", "### Accuracy against the budget (grid students)",
          "", "| Student | B = 1,024 | B = 2,048 | B = 4,096 | none |", "|---|---|---|---|---|"]
    for s, a in bf["grid_accuracy"].items():
        L.append(f"| {s} | {S._pts(a['1024'])} | {S._pts(a['2048'])} | {S._pts(a['4096'])} | {S._pts(a['none'])} |")
    L.append("")
    return "\n".join(L + _replicates_md(res))


def _replicates_md(res: dict) -> list[str]:
    rp = res.get("replicates")
    if rp is None:
        return []
    L = ["### Replicates (two runs were generated twice)", "",
         f"*{LABEL_REP}.* {', '.join(rp['planned'])} were generated twice by accident (deviation row 20). The copy "
         "under the results root is the derived run in every table above. The second copy (replicate root "
         f"`{Path(rp['replicate_root']).name}/`) is shown here and nowhere else. Both copies were requested with "
         "seed 0, so they differ only where the two sessions' arithmetic differed; \"same output fields\" counts the "
         "forced problems whose two score rows agree on every output field (token counts, finish reason, extracted "
         "answer, markers).", ""]
    done = {rid: d for rid, d in rp["runs"].items() if d["compared"]}
    if done:
        L += ["| Run | Acc derived | Acc replicate | replicate − derived | forced | forced correct (derived) | forced "
              "correct (replicate) | scores differ | derived correct, replicate wrong | derived wrong, replicate "
              "correct | same output fields |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for rid, d in done.items():
            L.append(f"| {rid} | {S._pts(d['acc']['derived'])} | {S._pts(d['acc']['replicate'])} | "
                     f"{S._pts(d['difference_replicate_minus_derived'])} | {d['n_forced']} | "
                     f"{d['forced_correct']['derived']} | {d['forced_correct']['replicate']} | "
                     f"{d['n_forced_scores_differ']} | {d['derived_correct_replicate_wrong']} | "
                     f"{d['derived_wrong_replicate_correct']} | {d['n_forced_same_output_fields']} |")
        L.append("")
        for rid, d in done.items():
            t, s = d["forced_timestamps"], d["forced_sessions"]
            L.append(f"- {rid}: forced rows of the derived run from {t['derived'][0]} to {t['derived'][1]} (session "
                     f"{', '.join(s['derived'])}); of the replicate from {t['replicate'][0]} to {t['replicate'][1]} "
                     f"(session {', '.join(s['replicate'])}).")
        L.append("")
    for rid, d in rp["runs"].items():
        if not d["compared"]:
            L += [f"- {rid}: not compared. {d['why_not']}.", ""]
    if rp["no_replicate_score_file"]:
        L += [f"No replicate score file yet for {', '.join(rp['no_replicate_score_file'])} "
              f"(`{Path(rp['replicate_root']).name}/scores/<run>.jsonl`).", ""]
    return L


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Exploratory statistics of the thinking-budget follow-up "
                                             "(docs/followup-budget-forcing.md) on results/scores/.")
    ap.add_argument("--results-root", type=Path, default=C.RESULTS)
    ap.add_argument("--data-root", type=Path, default=C.DATA)
    ap.add_argument("--hashes", type=Path, default=C.HASHES)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: <results-root>/summary")
    ap.add_argument("--replicate-root", type=Path, default=None,
                    help=f"results root of the replicate copies; default: {REPLICATE_DIR} next to --results-root")
    a = ap.parse_args(argv)
    try:
        res = run(a.results_root, a.data_root, a.hashes, out_dir=a.out_dir, replicate_root=a.replicate_root)
    except ValueError as e:
        sys.exit(str(e))
    print(f"cascade: {sum(len(t) for t in res['cascade']['by_fallback'].values())} student x fallback rows; "
          f"budget forcing: {len(res['budget_forcing']['runs'])} derived runs scored; "
          f"replicates compared: {sum(d['compared'] for d in res['replicates']['runs'].values())}")


if __name__ == "__main__":
    main()
