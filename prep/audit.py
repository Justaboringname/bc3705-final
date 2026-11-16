#!/usr/bin/env python
"""§3.3 step 5: paraphrase audit of the problems that are actually used (N3k, N100-d1, DEV, exemplars).

  python prep/audit.py sheet     # nearest MATH-500 problem for every used problem; the pairs to hand-check
  python prep/audit.py apply     # after both raters filled in their verdicts: block the confirmed pairs

Pass 1 is the 50 highest-scoring pairs. Each later pass (after a regeneration) is every newly entered
problem whose score exceeds the 50th pair's score of pass 1. The audit stops when a pass confirms no leak.

  data/audit/pass<k>.md                    the pairs with their text, for the raters (gitignored)
  manifests/audit_pass<k>_yihan.jsonl      one line per pair; each rater sets "same" to true or false
  manifests/audit_pass<k>_emily.jsonl      in their own file, without looking at the other's
  manifests/audit_pairs.jsonl              ids, scores and, after `apply`, both verdicts (no text)

"same" is true when solving one problem gives the other's answer. A pair is blocked if either rater says true.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

PAIRS = C.MANIFESTS / "audit_pairs.jsonl"
RATERS = ("yihan", "emily")
TOP = 50


def rater_file(k_pass: int, rater: str) -> Path:
    return C.MANIFESTS / f"audit_pass{k_pass}_{rater}.jsonl"


def used_manifest_rows() -> list[dict]:
    rows = []
    for f, name in (("train_order.jsonl", "train"), ("dev.jsonl", "DEV"), ("exemplars.jsonl", "exemplar")):
        rows += [{**r, "set": name} for r in C.read_jsonl(C.MANIFESTS / f)]
    return rows


def confirmed(pairs: list[dict]) -> list[dict]:
    return [r for r in pairs if r["same_yihan"] or r["same_emily"]]


def sheet() -> None:
    import numpy as np
    import pyarrow.parquet as pq
    from sklearn.feature_extraction.text import TfidfVectorizer
    from make_subsets import load_chosen_text

    used = used_manifest_rows()
    old = C.read_jsonl(PAIRS) if PAIRS.exists() else []
    if any(r["same_yihan"] is None or r["same_emily"] is None for r in old):
        sys.exit("an earlier pass still lacks verdicts: fill in the two rater files, then run `python prep/audit.py apply`")
    stale = {r["problem_id"] for r in confirmed(old)} & {r["problem_id"] for r in used}
    if stale:
        sys.exit(f"{len(stale)} confirmed leaks are still in the manifests: run `python prep/make_subsets.py` first")

    pool_ids = [r["problem_id"] for r in C.read_jsonl(C.POOL / "order_all.jsonl")]
    # Fit once (§3.3 step 5): problems blocked by an earlier audit pass stay in the fit corpus, so the
    # scores of every pass are comparable with the pass-1 threshold.
    pool_ids += sorted({r["problem_id"] for r in confirmed(old)} - set(pool_ids))
    text = {r["problem_id"]: r["problem"] for r in pq.read_table(C.POOL / "problems.parquet",
                                                                 columns=["problem_id", "problem"]).to_pylist()}
    math = C.read_jsonl(C.RAW / "math500-test.jsonl")
    vec = TfidfVectorizer(analyzer="char", ngram_range=(5, 5)).fit([text[p] for p in pool_ids] + [m["problem"] for m in math])
    U = vec.transform([text[r["problem_id"]] for r in used])
    B = vec.transform([m["problem"] for m in math])
    S = (U @ B.T).toarray()                       # rows are L2-normalised, so this is the cosine similarity
    best = S.argmax(axis=1)
    score = [round(float(x), 6) for x in S.max(axis=1)]
    ranked = sorted(range(len(used)), key=lambda i: (-score[i], used[i]["problem_id"]))

    if not old:
        k_pass, pick = 1, ranked[:TOP]
    else:
        k_pass = max(r["pass"] for r in old) + 1
        threshold = sorted((r["score"] for r in old if r["pass"] == 1), reverse=True)[TOP - 1]
        seen = {r["problem_id"] for r in old}
        pick = [i for i in ranked if used[i]["problem_id"] not in seen and score[i] > threshold]
        if not pick:
            print(f"pass {k_pass} is empty: no newly entered problem scores above {threshold:.6f}. "
                  f"The audit is complete; the manifests can be frozen.")
            return
    new = [{"pass": k_pass, "n": n, "problem_id": used[i]["problem_id"], "uuid": used[i]["uuid"], "set": used[i]["set"],
            "rank": used[i]["rank"], "source": used[i]["source"], "math500_id": math[int(best[i])]["unique_id"],
            "score": score[i], "same_yihan": None, "same_emily": None} for n, i in enumerate(pick, 1)]
    C.write_jsonl(PAIRS, old + new)
    for rater in RATERS:
        C.write_jsonl(rater_file(k_pass, rater), [{"n": r["n"], "problem_id": r["problem_id"],
                                                   "math500_id": r["math500_id"], "same": None} for r in new])

    sol = load_chosen_text({r["uuid"] for r in new}, ["expected_answer"])
    by_id = {m["unique_id"]: m for m in math}
    out = [f"# Paraphrase audit, pass {k_pass}: {len(new)} pairs\n",
           "Same problem = solving one gives the other's answer. Each rater sets `same` to true or false in their own file, "
           f"`manifests/audit_pass{k_pass}_<name>.jsonl`, without looking at the other's.\n"]
    for r in new:
        m = by_id[r["math500_id"]]
        out += [f"\n---\n\n## {r['n']}. score {r['score']:.4f} | {r['set']} rank {r['rank']} | {r['source']}\n",
                f"`problem_id` {r['problem_id']}\n", f"**Training problem** (`{r['uuid']}`)\n", text[r["problem_id"]],
                f"\n*Reference answer:* {sol[r['uuid']]['expected_answer']}\n",
                f"**MATH-500** `{m['unique_id']}` (level {m['level']}, {m['subject']})\n", m["problem"],
                f"\n*Answer:* {m['answer']}\n"]
    path = C.DATA / "audit" / f"pass{k_pass}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"pass {k_pass}: {len(new)} pairs, scores {new[0]['score']:.4f} to {new[-1]['score']:.4f} -> {path}")
    print(f"score distribution over the {len(used)} used problems: "
          f"max {max(score):.4f}, p99 {np.percentile(score, 99):.4f}, p50 {np.percentile(score, 50):.4f}")
    print("verdict files: " + ", ".join(str(rater_file(k_pass, r).relative_to(C.ROOT)) for r in RATERS))


def apply() -> None:
    pairs = C.read_jsonl(PAIRS)
    last = max(r["pass"] for r in pairs)
    for rater in RATERS:                                         # merge the two rater files of the latest pass
        path = rater_file(last, rater)
        got = {(v["problem_id"], v["math500_id"]): v["same"] for v in C.read_jsonl(path)} if path.exists() else {}
        todo = [r for r in pairs if r["pass"] == last]
        missing = [r["n"] for r in todo if not isinstance(got.get((r["problem_id"], r["math500_id"])), bool)]
        if missing:
            sys.exit(f"{path.name}: {len(missing)} pairs have no true/false verdict yet (first: n={missing[0]}); nothing was changed")
        for r in todo:
            r[f"same_{rater}"] = got[(r["problem_id"], r["math500_id"])]
    C.write_jsonl(PAIRS, pairs)

    block = {r["problem_id"]: r for r in C.read_jsonl(C.MANIFESTS / "blocklist.jsonl")}
    added = 0
    for r in confirmed(pairs):
        e = block.setdefault(r["problem_id"], {"problem_id": r["problem_id"], "source": r["source"],
                                               "checks": [], "matched": [], "hits": {}})
        added += "audit" not in e["checks"]
        e["checks"] = sorted(set(e["checks"]) | {"audit"})
        e["matched"] = sorted(set(e["matched"]) | {r["math500_id"]})
        e["hits"]["audit"] = sorted(set(e["hits"].get("audit", [])) | {r["math500_id"]})
    C.write_jsonl(C.MANIFESTS / "blocklist.jsonl", [block[k] for k in sorted(block)])
    n_last = sum(r["pass"] == last for r in confirmed(pairs))
    both = sum(bool(r["same_yihan"]) != bool(r["same_emily"]) for r in pairs if r["pass"] == last)
    print(f"pass {last}: {n_last} confirmed pairs ({both} where the raters disagreed); {added} problems newly blocked")
    if n_last:
        print("Regenerate, then audit the newly entered problems:\n"
              "  python prep/make_subsets.py && python prep/audit.py sheet")
    else:
        print(f"pass {last} confirmed no leak. The audit is complete: run `python prep/materialize.py`, then freeze the manifests.")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("sheet", "apply"):
        sys.exit(__doc__)
    sheet() if sys.argv[1] == "sheet" else apply()
