#!/usr/bin/env python
"""§3.3 steps 1-4 and 6: problem-level decontamination against MATH-500 (and the GSM8K test set).

Checks every distinct COT problem (not only the eligible ones), so the blocklist does not depend on the
length or answer filters:
  13g    shares a word 13-gram with a benchmark problem
  8g     shares a word 8-gram
  fuzzy  normalised Indel similarity >= 0.75 on the normalised text

Writes manifests/blocklist.jsonl (ids only) and data/pool/decontam_counts.json. One line per blocked
problem: `checks` and `matched` are the flat lists, `hits` says which check matched which benchmark item
(MATH-500 `unique_id`, or `gsm8k-test/<row>`). Lines flagged by the hand audit (check "audit", added by
prep/audit.py) are kept.

  python prep/decontam.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

FUZZY_MIN = 0.75
# Measured on all 89,406 COT problems in the research phase (docs/research/ngram8_report.txt) [W]:
# (n, benchmark) -> (benchmark items too short, benchmark items hit, COT problems hit, COT rows hit)
EXPECT = {(13, "MATH-500"): (51, 10, 30, 98), (8, "MATH-500"): (13, 102, 654, 2110),
          (13, "GSM8K"): (0, 0, 0, 0), (8, "GSM8K"): (0, 2, 2, 7)}


def load_benchmarks() -> dict[str, list[tuple[str, str]]]:
    import pyarrow.parquet as pq
    assert C.sha256_file(C.RAW / "math500-test.jsonl") == C.MATH500_SHA256
    math = [(m["unique_id"], m["problem"]) for m in C.read_jsonl(C.RAW / "math500-test.jsonl")]
    assert len(math) == 500
    gsm = pq.read_table(C.RAW / "gsm8k-main-test.parquet")["question"].to_pylist()
    assert len(gsm) == 1319
    return {"MATH-500": math, "GSM8K": [(f"gsm8k-test/{i}", q) for i, q in enumerate(gsm)]}


def ngram_index(items: list[tuple[str, str]], n: int):
    """{n-gram: {benchmark id}} and the number of benchmark items shorter than n words."""
    idx, short = defaultdict(set), 0
    for bid, text in items:
        t = C.norm_tokens(text)
        short += len(t) < n
        for i in range(len(t) - n + 1):
            idx[tuple(t[i:i + n])].add(bid)
    return idx, short


def ngram_hits(tokens: list[str], idx, n: int) -> set[str]:
    hit: set[str] = set()
    for i in range(len(tokens) - n + 1):
        b = idx.get(tuple(tokens[i:i + n]))
        if b:
            hit |= b
    return hit


def fuzzy_hits(train_norm: list[str], bench: list[tuple[str, str]], chunk: int = 10_000) -> dict[int, set[str]]:
    import numpy as np
    from rapidfuzz import process
    from rapidfuzz.distance import Indel
    bench_norm = [C.norm_text(t) for _, t in bench]
    out: dict[int, set[str]] = defaultdict(set)
    for a in range(0, len(train_norm), chunk):
        S = process.cdist(train_norm[a:a + chunk], bench_norm, scorer=Indel.normalized_similarity,
                          score_cutoff=FUZZY_MIN, dtype=np.float64, workers=-1)
        for i, j in zip(*np.nonzero(S >= FUZZY_MIN)):
            out[a + int(i)].add(bench[int(j)][0])
    return out


def main() -> None:
    import pyarrow.parquet as pq
    probs = pq.read_table(C.POOL / "problems.parquet").to_pylist()
    tokens = [C.norm_tokens(p["problem"]) for p in probs]
    benches = load_benchmarks()
    flagged: dict[str, dict[str, set]] = {}        # problem_id -> {check: {benchmark ids}}
    counts: dict = {"n_cot_problems": len(probs)}
    ok = True

    def flag(k: int, check: str, ids: set[str]):
        flagged.setdefault(probs[k]["problem_id"], {}).setdefault(check, set()).update(ids)

    for bname, items in benches.items():
        for n in (13, 8):
            idx, short = ngram_index(items, n)
            hit_items, hit_k = set(), []
            for k, t in enumerate(tokens):
                h = ngram_hits(t, idx, n)
                if h:
                    hit_items |= h
                    hit_k.append(k)
                    flag(k, f"{n}g", h)
            rows = sum(probs[k]["n_rows"] for k in hit_k)
            got = (short, len(hit_items), len(hit_k), rows)
            counts[f"{bname}/{n}g"] = {"benchmark_items_too_short": short, "benchmark_items_hit": len(hit_items),
                                       "cot_problems_hit": len(hit_k), "cot_rows_hit": rows,
                                       "by_source": dict(Counter(probs[k]["source"] for k in hit_k))}
            same = got == EXPECT[(n, bname)]
            ok &= same
            print(f"{bname} {n}-gram: too short {short}, items hit {len(hit_items)}, problems {len(hit_k)}, rows {rows}"
                  f"  [{'matches' if same else 'DIFFERS FROM'} the research-phase count {EXPECT[(n, bname)]}]", flush=True)
        fz = fuzzy_hits([" ".join(t) for t in tokens], items)
        for k, ids in fz.items():
            flag(k, "fuzzy", ids)
        only = [k for k in fz if not any(C.benchmark_of(i) == bname for c in ("13g", "8g")
                                         for i in flagged[probs[k]["problem_id"]].get(c, ()))]
        counts[f"{bname}/fuzzy"] = {"threshold": FUZZY_MIN, "cot_problems_hit": len(fz),
                                    "benchmark_items_hit": len(set().union(*fz.values())) if fz else 0,
                                    "cot_problems_hit_by_fuzzy_only": len(only),
                                    "by_source": dict(Counter(probs[k]["source"] for k in fz))}
        print(f"{bname} fuzzy >= {FUZZY_MIN}: problems {len(fz)} ({len(only)} not already caught by an n-gram)", flush=True)

    src = {p["problem_id"]: p["source"] for p in probs}
    path = C.MANIFESTS / "blocklist.jsonl"
    audit = [r for r in C.read_jsonl(path) if "audit" in r["checks"]] if path.exists() else []
    for r in audit:                      # keep the hand-audit verdicts across reruns
        flagged.setdefault(r["problem_id"], {}).setdefault("audit", set()).update(r["hits"]["audit"])
        src.setdefault(r["problem_id"], r["source"])
    lines = {pid: {"problem_id": pid, "source": src[pid], "checks": sorted(e),
                   "matched": sorted(set().union(*e.values())),
                   "hits": {c: sorted(ids) for c, ids in sorted(e.items())}} for pid, e in flagged.items()}
    C.write_jsonl(path, [lines[k] for k in sorted(lines)])
    counts["blocklist_size"] = len(lines)
    counts["blocklist_by_check"] = C.checks_by_benchmark(lines.values())
    counts["research_phase_counts_reproduced"] = bool(ok)
    C.write_json(C.POOL / "decontam_counts.json", counts)
    print(f"blocklist: {len(lines)} problems -> {path}")
    if not ok:
        sys.exit("n-gram counts differ from the research-phase measurement; look before using the blocklist")


if __name__ == "__main__":
    main()
