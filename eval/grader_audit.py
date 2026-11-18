#!/usr/bin/env python
"""Blinded hand audit of the grader (protocol §5.6 step 6). Run after the single scoring pass (§8).

  python eval/grader_audit.py draw   [--runs RUN ...] [--n-correct 50] [--n-wrong 50] [--seed 3705:grader-audit]
  python eval/grader_audit.py report [--verdicts results/audit/verdicts_yihan.jsonl results/audit/verdicts_emily.jsonl]
  common flags: [--results-root results] [--data-root data] [--hashes manifests/hashes.json]
                [--sheet results/raw/audit/grader_audit_sheet.md] [--key results/raw/grader_audit_key.json]

draw   Draws 50 outputs the grader scored correct and 50 it scored wrong, stratified across runs: each stratum is
       split as evenly as possible over the runs (a run with too few outputs gives its share to the others), then
       drawn uniformly within each run. Only samples with sample_idx < k count (k from results/scores/
       single_pass.json). The runs default to the core and control runs scored in the single pass.
       Writes the blind sheet (problem, gold answer, output text; random order; no run id, model or grader
       verdict) and, separately, the unblinding key. Both are gitignored by default, because the sheet holds raw
       outputs and MATH-500 text (CLAUDE.md rule 9). It refuses to overwrite an existing key.
report Opens the key only when both verdict files exist and agree on every item (§5.6 step 6: "settle
       disagreements before unblinding"), then writes the grader's error rate to results/audit/grader_audit_report.json.

Verdict files: one JSON object per line, {"item": <int>, "verdict": "correct" | "wrong"}, optionally "note".
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

N_CORRECT = 50
N_WRONG = 50
SEED = "3705:grader-audit"              # random.Random(str) hashes the string with SHA-512: same draw everywhere
VERDICTS = ("correct", "wrong")


def default_paths(results_root: Path) -> dict:
    """Sheet and key under results/raw/ (gitignored: raw outputs and MATH-500 text); verdicts and the report,
    which hold only item numbers and counts, under results/audit/."""
    r = Path(results_root)
    return {"sheet": r / "raw" / "audit" / "grader_audit_sheet.md", "key": r / "raw" / "grader_audit_key.json",
            "verdicts": [r / "audit" / "verdicts_yihan.jsonl", r / "audit" / "verdicts_emily.jsonl"],
            "out": r / "audit" / "grader_audit_report.json"}

# ---------------------------------------------------------------- drawing


def allocate(n: int, available: dict[str, int], order: list[str]) -> dict[str, int]:
    """Split n draws over runs as evenly as possible (earlier runs in `order` take the remainder); a run never
    gets more than it has, and its shortfall goes to the others. Raises if fewer than n are available."""
    quota = {r: 0 for r in order}
    open_runs = [r for r in order if available.get(r, 0) > 0]
    left = n
    while left > 0 and open_runs:
        share, extra = divmod(left, len(open_runs))
        for i, r in enumerate(open_runs):
            quota[r] += min(share + (1 if i < extra else 0), available[r] - quota[r])
        left = n - sum(quota.values())
        open_runs = [r for r in open_runs if quota[r] < available[r]]
    if left > 0:
        raise ValueError(f"only {n - left} outputs available for a stratum of {n}")
    return quota


def draw_items(rows_by_run: dict[str, list[dict]], runs: list[str], k: int, n_correct: int, n_wrong: int,
               seed: str) -> tuple[list[dict], dict]:
    """The audit sample: n_correct rows with correct = 1 and n_wrong with correct = 0 (primary rule), stratified
    across runs, in a seeded random order. Returns (score rows, allocation)."""
    rng = random.Random(seed)
    picked, allocation = [], {}
    for name, want, n in (("correct", 1, n_correct), ("wrong", 0, n_wrong)):
        pools = {r: [x for x in rows_by_run[r] if x["sample_idx"] < k and x["correct"] == want] for r in runs}
        alloc = allocate(n, {r: len(v) for r, v in pools.items()}, runs)
        allocation[name] = alloc
        for r in runs:
            picked += rng.sample(pools[r], alloc[r])
    rng.shuffle(picked)
    return picked, allocation


def fence(text: str) -> str:
    """A backtick fence longer than any backtick run inside the text."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def block(text: str) -> str:
    f = fence(text)
    return f"{f}text\n{text}\n{f}"


def sheet_text(items: list[dict], verdict_paths) -> str:
    """The blind sheet: per item only the problem, the gold answer and the output text (§5.6 step 6)."""
    head = [
        "# Grader audit sheet (protocol §5.6 step 6)",
        "",
        f"{len(items)} graded outputs in random order. The run, the model and the grader's verdict are hidden.",
        "For each item, decide whether the output's final answer is correct, i.e. mathematically equal to the",
        "gold answer. The final answer is the one the scoring rules look at (§5.6): the last complete",
        "`\\boxed{...}` after the last `</think>`, or in the whole output when there is no `</think>`. An output",
        "with no complete `\\boxed{...}` there is wrong. Write down anything unusual in a note.",
        "",
        "Record one JSON line per item, for example `{\"item\": 1, \"verdict\": \"correct\"}`, with verdict",
        "`correct` or `wrong` and an optional `\"note\"`, in:",
        "",
        *[f"- `{p}`" for p in verdict_paths],
        "",
        "Check all items on your own first. Then settle every disagreement together and update both files so they",
        "agree, before anyone runs `python eval/grader_audit.py report`, which opens the key.",
        "",
    ]
    body = []
    for it in items:
        body += ["---", "", f"## Item {it['item']}", "", "**Problem**", "", block(it["problem"]), "",
                 "**Gold answer**", "", block(it["answer"]), "", "**Output**", "", block(it["output_text"]), ""]
    return "\n".join(head + body)


def load_problems(data_root: Path, hashes: Path) -> list[C.Problem]:
    return C.load_problems("math500", data_root=data_root, hashes_path=hashes)


def draw(a: argparse.Namespace) -> int:
    root = Path(a.results_root)
    marker = C.single_pass_marker(root)
    if not marker.exists():
        raise ValueError("the grader audit runs after the single scoring pass (§5.6 step 6, §8); "
                         f"{marker} does not exist")
    if Path(a.key).exists():
        raise ValueError(f"{a.key} already exists; the audit sample is drawn once")
    sp = json.loads(marker.read_text(encoding="utf-8"))
    runs, k = list(a.runs or sp["runs"]), int(sp["k"])
    for r in runs:
        if r == "Ref@8k":
            raise ValueError("Ref@8k has no raw text of its own; audit Ref instead")
    rows_by_run, text, sources = {}, {}, {}
    for r in runs:
        path = C.score_path(r, "math500", root)
        if not path.exists():
            raise ValueError(f"{r}: no score file {path}")
        rows_by_run[r] = C.read_jsonl(path)
        sources[r] = {"path": path.relative_to(root).as_posix(), "sha256": C.sha256_file(path)}
        for x in C.read_raw(r, "math500", root):
            text[(r, x["unique_id"], x["sample_idx"])] = x["output_text"]
    picked, allocation = draw_items(rows_by_run, runs, k, a.n_correct, a.n_wrong, a.seed)
    problems = {p.unique_id: p for p in load_problems(a.data_root, a.hashes)}
    items, key_items = [], []
    for n, x in enumerate(picked, 1):
        t = text.get((x["run_id"], x["unique_id"], x["sample_idx"]))
        if t is None:
            raise ValueError(f"no raw output for {x['run_id']} {x['unique_id']} sample {x['sample_idx']}")
        p = problems[x["unique_id"]]
        items.append({"item": n, "problem": p.problem, "answer": p.answer, "output_text": t})
        key_items.append({"item": n, **{f: x[f] for f in ("run_id", "unique_id", "sample_idx", "correct",
                                                            "correct_strict", "parse_status", "extracted_answer",
                                                            "score_commit")}})
    sheet = sheet_text(items, a.verdicts)
    Path(a.sheet).parent.mkdir(parents=True, exist_ok=True)
    Path(a.sheet).write_text(sheet, encoding="utf-8", newline="\n")
    C.write_json(a.key, {"seed": a.seed, "k": k, "runs": runs, "n_correct": a.n_correct, "n_wrong": a.n_wrong,
                         "allocation": allocation, "items": key_items, "score_files": sources,
                         "single_pass": sp, "sheet_sha256": C.sha256_file(a.sheet), "timestamp": C.utc_now()})
    print(f"drew {len(items)} outputs ({a.n_correct} scored correct, {a.n_wrong} scored wrong) from {len(runs)} runs; "
          f"sheet {a.sheet}; key {a.key} (do not open it before both verdict files are done)", flush=True)
    return 0

# ---------------------------------------------------------------- unblinding


def read_verdicts(path: Path) -> dict[int, str]:
    """{item: verdict} from one checker's JSONL file."""
    out: dict[int, str] = {}
    for n, r in enumerate(C.read_jsonl(path), 1):
        item, verdict = r.get("item"), r.get("verdict")
        if not isinstance(item, int) or isinstance(item, bool) or verdict not in VERDICTS:
            raise ValueError(f"{path} line {n}: need {{\"item\": int, \"verdict\": \"correct\" | \"wrong\"}}, got {r}")
        if item in out:
            raise ValueError(f"{path}: item {item} appears twice")
        out[item] = verdict
    return out


def agreed_verdicts(paths) -> dict[int, str]:
    """Both checkers' verdicts, required to cover the same items and to agree on every one."""
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise ValueError(f"the key is opened only after both verdict files exist (§5.6 step 6); missing {missing}")
    a, b = (read_verdicts(Path(p)) for p in paths)
    if set(a) != set(b):
        raise ValueError(f"the verdict files cover different items: {sorted(set(a) ^ set(b))[:20]}")
    differ = sorted(i for i in a if a[i] != b[i])
    if differ:
        raise ValueError(f"settle these disagreements before unblinding (§5.6 step 6): items {differ}")
    return a


def audit_report(verdicts: dict[int, str], key: dict) -> dict:
    """The grader's error rate (§5.6 step 6): the share of audited outputs where the primary score disagrees with
    the checkers, split into false accepts (scored correct, judged wrong) and false rejects (scored wrong, judged
    correct), by run and by parse_status."""
    items = {it["item"]: it for it in key["items"]}
    if set(items) != set(verdicts):
        raise ValueError(f"the verdicts do not cover the key's items: {sorted(set(items) ^ set(verdicts))[:20]}")
    errors = [it for i, it in sorted(items.items()) if (verdicts[i] == "correct") != (it["correct"] == 1)]
    n_acc = sum(it["correct"] == 1 for it in items.values())
    n_rej = len(items) - n_acc
    fa = [it for it in errors if it["correct"] == 1]
    fr = [it for it in errors if it["correct"] == 0]
    return {"n": len(items), "errors": len(errors), "error_rate": len(errors) / len(items) if items else None,
            "false_accepts": len(fa), "false_accept_rate": len(fa) / n_acc if n_acc else None,
            "false_rejects": len(fr), "false_reject_rate": len(fr) / n_rej if n_rej else None,
            "errors_by_run": dict(sorted(Counter(it["run_id"] for it in errors).items())),
            "errors_by_parse_status": dict(sorted(Counter(it["parse_status"] for it in errors).items())),
            "error_items": errors}


def report(a: argparse.Namespace) -> int:
    verdicts = agreed_verdicts(a.verdicts)
    key = json.loads(Path(a.key).read_text(encoding="utf-8"))
    rep = {**audit_report(verdicts, key), "verdict_files": [str(p) for p in a.verdicts],
           "verdict_sha256": [C.sha256_file(p) for p in a.verdicts], "key_sha256": C.sha256_file(a.key),
           "runs": key["runs"], "k": key["k"], "score_files": key["score_files"], "timestamp": C.utc_now()}
    C.write_json(a.out, rep)
    print(f"grader error rate {rep['errors']}/{rep['n']} = {rep['error_rate']:.3f}; false accepts "
          f"{rep['false_accepts']}, false rejects {rep['false_rejects']} -> {a.out}", flush=True)
    return 0

# ---------------------------------------------------------------- CLI


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("draw", "report"))
    ap.add_argument("--runs", nargs="+", help="draw: runs to stratify over (default: the single pass's runs)")
    ap.add_argument("--n-correct", type=int, default=N_CORRECT)
    ap.add_argument("--n-wrong", type=int, default=N_WRONG)
    ap.add_argument("--seed", default=SEED)
    ap.add_argument("--results-root", type=Path, default=C.RESULTS)
    ap.add_argument("--data-root", type=Path, default=C.DATA)
    ap.add_argument("--hashes", type=Path, default=C.HASHES)
    ap.add_argument("--sheet", type=Path, help="default: <results-root>/raw/audit/grader_audit_sheet.md")
    ap.add_argument("--key", type=Path, help="default: <results-root>/raw/grader_audit_key.json")
    ap.add_argument("--verdicts", type=Path, nargs=2,
                    help="default: <results-root>/audit/verdicts_yihan.jsonl <results-root>/audit/verdicts_emily.jsonl")
    ap.add_argument("--out", type=Path, help="report: default <results-root>/audit/grader_audit_report.json")
    a = ap.parse_args(argv)
    for name, value in default_paths(a.results_root).items():
        if getattr(a, name) is None:
            setattr(a, name, value)
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    try:
        return draw(a) if a.command == "draw" else report(a)
    except ValueError as e:
        sys.exit(f"grader_audit.py: {e}")


if __name__ == "__main__":
    sys.exit(main())
