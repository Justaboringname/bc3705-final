#!/usr/bin/env python
"""§3.2 steps 7-11: eligible problems -> blocklist -> fixed order -> DEV, exemplars, reserve, nested subsets.

Reads data/pool/ (build_pool.py) and manifests/blocklist.jsonl (decontam.py, audit.py). Writes the
id-only manifests of §3.6:

  manifests/train_order.jsonl                 ranks 1-3,100 (N100, N300, N1k, N3k are prefixes; N100-d1 = 3,001-3,100)
  manifests/dev.jsonl, manifests/exemplars.jsonl
  manifests/reserve_smoke300.jsonl            the first 300 reserve-pool problems in the fixed order
  manifests/reserve_longest240.jsonl          the 240 longest reserve-pool examples, longest first (§4.5)
  manifests/pool_counts.json                  row and problem counts after every step, by source

No dataset text is written here; prep/materialize.py builds the data files from these manifests.

  python prep/make_subsets.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

FIELDS = ["rank", "problem_id", "uuid", "source", "n_tokens"]
LENGTH_BINS = [(0, 1024), (1024, 2048), (2048, 3072), (3072, C.MAX_LEN + 1)]


def by_source(rows) -> dict:
    """{"rows": n, "problems": n, per source} for an iterable of dicts with source and problem_id."""
    rows = list(rows)
    out = {"rows": len(rows), "problems": len({r["problem_id"] for r in rows})}
    for s in sorted({r["source"] for r in rows}):
        sub = [r for r in rows if r["source"] == s]
        out[s] = {"rows": len(sub), "problems": len({r["problem_id"] for r in sub})}
    return out


def length_summary(ns: list[int]) -> dict:
    import numpy as np
    a = np.array(sorted(ns))
    q = lambda p: int(np.percentile(a, p, method="nearest"))
    return {"n": len(a), "min": int(a[0]), "p10": q(10), "p50": q(50), "p90": q(90), "max": int(a[-1]),
            "mean": round(float(a.mean()), 1)}


def length_by_source(rows: list[dict]) -> dict:
    out = {"all": length_summary([r["n_tokens"] for r in rows])}
    for s in sorted({r["source"] for r in rows}):
        out[s] = length_summary([r["n_tokens"] for r in rows if r["source"] == s])
    return out


def subset_summary(rows: list[dict]) -> dict:
    return {"n": len(rows), "source": dict(Counter(r["source"] for r in rows)),
            "n_tokens": length_summary([r["n_tokens"] for r in rows])}


def load_chosen_text(uuids: set[str], columns: list[str]) -> dict[str, dict]:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import pyarrow as pa
    out = {}
    want = pa.array(sorted(uuids))
    for part in sorted((C.POOL / "parts").glob("*.parquet")):
        t = pq.read_table(part, columns=["uuid", *columns])
        t = t.filter(pc.is_in(t["uuid"], value_set=want))
        for r in t.to_pylist():
            out[r["uuid"]] = r
    assert len(out) == len(uuids), (len(out), len(uuids))
    return out


def main() -> None:
    import pyarrow.parquet as pq
    meta = pq.read_table(C.POOL / "cot_meta.parquet").to_pylist()
    ver = {r["uuid"]: r for r in pq.read_table(C.POOL / "verify.parquet").to_pylist()}
    counts: dict = {"pins": {"dataset_rev": C.DATASET_REV, "tokenizer_rev": C.TOKENIZER_REV,
                             "math500_rev": C.MATH500_REV, "gsm8k_rev": C.GSM8K_REV, "max_len": C.MAX_LEN}}

    counts["step2_cot"] = by_source(meta)
    counts["step2_cot"]["exactly_one_boxed_in_content_rows"] = sum(r["n_boxed"] == 1 for r in meta)
    step5 = [r for r in meta if r["n_tokens"] <= C.MAX_LEN]
    counts["step5_length"] = by_source(step5)
    counts["step5_length"]["share_of_cot_rows"] = round(len(step5) / len(meta), 6)
    counts["step5_length"]["template_check_failures"] = sum(r["template_ok"] is False for r in step5)
    step5 = [r for r in step5 if r["template_ok"]]
    counts["step5_length"]["n_tokens"] = length_by_source(step5)
    assert {r["uuid"] for r in step5} <= set(ver), "run build_pool.py verify after scan"
    one_box = [r for r in step5 if ver[r["uuid"]]["single_box"]]
    counts["step6_one_boxed"] = by_source(one_box)
    step6 = [r for r in one_box if ver[r["uuid"]]["verify_ok"]]
    counts["step6_answer_filter"] = by_source(step6)
    counts["step6_answer_filter"]["pass_rate_of_length_eligible_rows"] = {
        s: round(sum(r["source"] == s for r in step6) / max(1, sum(r["source"] == s for r in step5)), 6)
        for s in sorted({r["source"] for r in step5})} | {"all": round(len(step6) / len(step5), 6)}
    counts["step6_answer_filter"]["n_tokens"] = length_by_source(step6)      # §10: length mix after the filter
    passed = {r["uuid"] for r in step6}
    counts["step6_answer_filter"]["pass_rate_by_n_tokens_bin"] = {
        f"{lo}-{hi - 1}": round(sum(r["uuid"] in passed for r in b) / len(b), 6)
        for lo, hi in LENGTH_BINS if (b := [r for r in step5 if lo <= r["n_tokens"] < hi])}
    st = Counter(ver[r["uuid"]]["status"] for r in step5)
    counts["step6_answer_filter"]["math_verify_status"] = dict(st)
    counts["step6_answer_filter"]["rows_at_or_over_5s"] = sum(ver[r["uuid"]]["secs"] >= 5.0 for r in step5)

    # step 7: a problem is eligible if at least one of its rows survives steps 5 and 6
    rows_by_pid: dict[str, list[dict]] = {}
    for r in step6:
        rows_by_pid.setdefault(r["problem_id"], []).append(r)
    counts["step7_eligible_problems"] = by_source(step6)
    all_rows_by_pid = Counter(r["problem_id"] for r in meta)
    len_rows_by_pid = Counter(r["problem_id"] for r in step5)
    counts["step7_eligible_problems"]["problems_with_all_solutions_length_eligible"] = sum(
        len_rows_by_pid[p] == all_rows_by_pid[p] for p in rows_by_pid)

    # step 8: decontamination at problem level, before any sampling
    block = {r["problem_id"]: r for r in C.read_jsonl(C.MANIFESTS / "blocklist.jsonl")}
    hit = [p for p in rows_by_pid if p in block]
    counts["step8_decontamination"] = {
        "blocklist_size_all_cot_problems": len(block),
        "blocklist_by_check": C.checks_by_benchmark(block.values()),
        "eligible_problems_blocked": len(hit),
        "eligible_problems_blocked_by_check": C.checks_by_benchmark(block[p] for p in hit),
        "eligible_problems_blocked_by_source": dict(Counter(block[p]["source"] for p in hit)),
        "checks_on_all_cot_problems": json.loads((C.POOL / "decontam_counts.json").read_text()),
    }
    for p in hit:
        del rows_by_pid[p]
    pool_rows = [r for rs in rows_by_pid.values() for r in rs]
    counts["step8_pool_after_decontamination"] = by_source(pool_rows)

    # step 9: fixed order of problems; one solution per problem, a seeded uniform choice among eligible rows
    order = sorted(rows_by_pid, key=C.order_key)
    chosen = [min(rows_by_pid[p], key=lambda r: C.order_key(r["uuid"])) for p in order]
    M = len(order)
    assert M >= C.MIN_ELIGIBLE, f"only {M} eligible problems; gate 1a needs {C.MIN_ELIGIBLE}"
    ranked = [{"rank": k + 1, "problem_id": r["problem_id"], "uuid": r["uuid"], "source": r["source"],
               "n_tokens": r["n_tokens"]} for k, r in enumerate(chosen)]
    counts["step9_fixed_order"] = {"problems": M, "chosen_solutions": subset_summary(ranked)}

    # step 10: reserve the tail. DEV = the last 200 problems.
    dev = ranked[M - C.N_DEV:]
    # B0 exemplars: scanning backwards from just before DEV, the first 16 that meet the rules of §3.2.1
    tok = C.load_tokenizer()
    ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    exemplars, k, scanned = [], M - C.N_DEV - 1, 0
    while len(exemplars) < C.N_EXEMPLARS:
        assert k >= C.LAST_USED_RANK, "ran out of problems while looking for exemplars"
        lo = max(C.LAST_USED_RANK, k - 255)
        text = load_chosen_text({r["uuid"] for r in ranked[lo:k + 1]}, ["problem", "content"])
        for r in reversed(ranked[lo:k + 1]):
            scanned += 1
            t = text[r["uuid"]]
            n_p, n_c = ntok(t["problem"]), ntok(t["content"])
            if (n_p <= C.EXEMPLAR_MAX_PROBLEM_TOK and n_c <= C.EXEMPLAR_MAX_CONTENT_TOK
                    and C.single_boxed(t["content"]) is not None):
                exemplars.append({**r, "exemplar_set": f"E{len(exemplars) // (C.N_EXEMPLARS // C.EXEMPLAR_SETS)}",
                                  "n_problem_tokens": n_p, "n_content_tokens": n_c})
                if len(exemplars) == C.N_EXEMPLARS:
                    break
        k = lo - 1
    ex_ranks = {r["rank"] for r in exemplars}
    train_order = ranked[:C.LAST_USED_RANK]
    reserve = [r for r in ranked[C.LAST_USED_RANK:M - C.N_DEV] if r["rank"] not in ex_ranks]
    assert min(ex_ranks) > C.LAST_USED_RANK and max(ex_ranks) <= M - C.N_DEV
    assert len(train_order) + len(reserve) + len(exemplars) + len(dev) == M
    smoke = reserve[:300]
    longest = sorted(reserve, key=lambda r: (-r["n_tokens"], r["rank"]))[:240]
    counts["step10_reserved"] = {"dev": subset_summary(dev), "exemplars": subset_summary(exemplars),
                                 "exemplar_candidates_scanned": scanned,
                                 "reserve_pool": subset_summary(reserve),
                                 "reserve_smoke300": subset_summary(smoke),
                                 "reserve_longest240": subset_summary(longest)}
    # step 11: training subsets are rank prefixes
    counts["step11_subsets"] = {name: subset_summary(ranked[a - 1:b]) for name, (a, b) in C.SUBSETS.items()}

    C.write_jsonl(C.MANIFESTS / "train_order.jsonl", [{f: r[f] for f in FIELDS} for r in train_order])
    C.write_jsonl(C.MANIFESTS / "dev.jsonl", [{f: r[f] for f in FIELDS} for r in dev])
    C.write_jsonl(C.MANIFESTS / "exemplars.jsonl", exemplars)
    C.write_jsonl(C.MANIFESTS / "reserve_smoke300.jsonl", [{f: r[f] for f in FIELDS} for r in smoke])
    C.write_jsonl(C.MANIFESTS / "reserve_longest240.jsonl", [{f: r[f] for f in FIELDS} for r in longest])
    C.write_json(C.MANIFESTS / "pool_counts.json", counts)
    # the full order stays in data/ (ids only, but large); the audit and the reserve pool read it
    C.write_jsonl(C.POOL / "order_all.jsonl", ranked)
    print(f"eligible problems after decontamination: {M:,} (gate 1a needs {C.MIN_ELIGIBLE:,})")
    print(f"blocked eligible problems: {len(hit)}; exemplars found after scanning {scanned} candidates")
    for name in C.SUBSETS:
        s = counts["step11_subsets"][name]
        print(f"  {name:8s} n={s['n']:5d}  source {s['source']}  tokens p50 {s['n_tokens']['p50']} mean {s['n_tokens']['mean']}")


if __name__ == "__main__":
    main()
