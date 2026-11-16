#!/usr/bin/env python
"""§3.2 steps 11, 13 and 14: build every data file from the id manifests, then hash it.

  python prep/materialize.py                  # Yihan's Mac: text from data/pool/, writes manifests/hashes.json
  python prep/materialize.py --from shards --check
                                              # any other machine: text straight from the pinned shards
                                              # (python prep/download.py first); compares with hashes.json

Built files (data/ is gitignored; dataset text never goes into git):
  data/train/{N100,N300,N1k,N3k,N100-d1}.jsonl   rows in rank order
  data/train/C1k.jsonl, data/train/S1k.jsonl     the corrupted and the shuffled copy of N1k (§3.4, §3.5)
  data/dev/DEV.jsonl
  data/exemplars/exemplars.jsonl, data/exemplars/b0_prefix_E{0..3}.txt
  data/reserve/smoke300.jsonl, data/reserve/longest240.jsonl

Every row is re-tokenized and checked against its manifest line before anything is written.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import unicodedata
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import corrupt as K

ROW_KEYS = ["rank", "uuid", "problem_id", "source", "license", "url", "user_url", "username",
            "problem", "reasoning_content", "content", "expected_answer", "n_tokens"]
MANIFEST_FILES = ["train_order.jsonl", "dev.jsonl", "exemplars.jsonl", "reserve_smoke300.jsonl",
                  "reserve_longest240.jsonl", "blocklist.jsonl"]


def rows_from_pool(uuids: set[str]) -> dict[str, dict]:
    from make_subsets import load_chosen_text
    return load_chosen_text(uuids, ["problem_id", "source", "license", "url", "user_url", "username",
                                    "problem", "expected_answer", "reasoning_content", "content"])


def rows_from_shards(uuids: set[str]) -> dict[str, dict]:
    import pyarrow.parquet as pq
    from build_pool import cot_rows
    out: dict[str, dict] = {}
    for s in C.COT_SHARDS:
        pf = pq.ParquetFile(C.RAW / "nemotron" / C.shard_name(s))
        row0 = 0
        for rg in range(pf.metadata.num_row_groups):
            ids = pf.read_row_group(rg, columns=["uuid"])["uuid"].to_pylist()
            if uuids.intersection(ids):
                for _, rec in cot_rows(pf, rg, row0):
                    if rec["uuid"] in uuids:
                        out[rec["uuid"]] = rec
            row0 += len(ids)
        print(f"  shard {s}: {len(out)}/{len(uuids)} rows found", flush=True)
    assert len(out) == len(uuids), f"{len(uuids) - len(out)} manifest rows are missing from the shards"
    return out


class Checker:
    """Re-tokenizes rows and repeats the checks the trainer makes (training/train_common.py::encode_example)."""

    def __init__(self):
        self.tok = C.load_tokenizer()
        self.tok.model_max_length = 10 ** 9

    def ids(self, s: str) -> list[int]:
        return self.tok(s, add_special_tokens=False)["input_ids"]

    def n_tokens(self, problem: str, reasoning: str, content: str) -> int:
        prompt, target = C.train_text(problem, reasoning, content)
        p, t = self.ids(prompt), self.ids(target)
        assert p[-2:] == C.THINK_OPEN_IDS and 151667 not in t and t.count(151668) == 1
        assert C.EOS_ID not in p and C.EOS_ID not in t
        return len(p) + len(t) + 1


def data_row(m: dict, rec: dict, chk: Checker) -> dict:
    assert rec["problem_id"] == m["problem_id"] == C.problem_id(rec["problem"]), m["uuid"]
    assert rec["source"] == m["source"], m["uuid"]
    n = chk.n_tokens(rec["problem"], rec["reasoning_content"], rec["content"])
    assert n == m["n_tokens"] <= C.MAX_LEN, f"{m['uuid']}: {n} tokens, manifest says {m['n_tokens']}"
    assert C.single_boxed(rec["content"]) is not None, m["uuid"]
    row = {**rec, "rank": m["rank"], "n_tokens": n}
    return {k: row[k] for k in ROW_KEYS}


def reference_impl():
    """docs/research/corrupt_ref.py, the script that produced Appendix B, if it is in the checkout."""
    path = C.ROOT / "docs" / "research" / "corrupt_ref.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("corrupt_ref", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def has_other_digits(s: str) -> bool:
    """Decimal digits outside ASCII 0-9 (the reference regex would match them; the protocol says ASCII)."""
    return any(not ch.isascii() and unicodedata.category(ch) == "Nd" for ch in s)


def make_c1k(n1k: list[dict], chk: Checker):
    ref = reference_impl()
    rows, stats, ref_diff = [], [], 0
    for r in n1k:
        rc, ct, m, k = K.corrupt(r["uuid"], r["reasoning_content"], r["content"])
        st = K.corruption_stats(r["reasoning_content"], r["content"], rc, ct, m, k)
        b0, b1 = C.last_boxed_span(r["content"]), C.last_boxed_span(ct)
        assert b0 == b1 and r["content"][b0[0]:b0[1]] == ct[b1[0]:b1[1]], f"{r['uuid']}: final box changed"
        assert st["numbers_changed"] == k == math.ceil(m / 2), r["uuid"]
        n = chk.n_tokens(r["problem"], rc, ct)
        assert n == r["n_tokens"], f"{r['uuid']}: C1k has {n} tokens, N1k has {r['n_tokens']}"
        if ref is not None and ref.corrupt(r["uuid"], r["reasoning_content"], r["content"])[:2] != (rc, ct):
            ref_diff += 1
        rows.append({**r, "reasoning_content": rc, "content": ct})
        stats.append({"uuid": r["uuid"], **st, "token_delta": n - r["n_tokens"],
                      "non_ascii_digits": has_other_digits(r["reasoning_content"] + r["content"])})
    import numpy as np
    ms = np.array([s["m"] for s in stats])
    share = np.array([s["digits_changed"] / s["digits"] if s["digits"] else 0.0 for s in stats])
    pct = lambda a, p: float(np.percentile(a, p))
    summary = {"n": len(stats), "numbers_per_example_p10_p50_p90": [pct(ms, 10), pct(ms, 50), pct(ms, 90)],
               "examples_with_no_numbers": int((ms == 0).sum()), "examples_with_fewer_than_10_numbers": int((ms < 10).sum()),
               "share_of_digit_chars_changed_p10_p50_p90": [round(pct(share, p), 4) for p in (10, 50, 90)],
               "final_box_identical": len(stats), "token_length_changed": sum(s["token_delta"] != 0 for s in stats),
               "examples_with_non_ascii_digits": sum(s["non_ascii_digits"] for s in stats),
               "differs_from_reference_script": ref_diff if ref is not None else None}
    return rows, {"summary": summary, "examples": stats}


def make_s1k(n1k: list[dict], chk: Checker):
    ref = reference_impl()
    rows, stats, ref_diff = [], [], 0
    for r in n1k:
        rc, n_par, changed = K.shuffle_steps(r["uuid"], r["reasoning_content"])
        assert sorted(rc.split("\n\n")) == sorted(r["reasoning_content"].split("\n\n")), r["uuid"]
        n = chk.n_tokens(r["problem"], rc, r["content"])
        if ref is not None and ref.shuffle_steps(r["uuid"], r["reasoning_content"])[0] != rc:
            ref_diff += 1
        rows.append({**r, "reasoning_content": rc, "n_tokens": n})
        stats.append({"uuid": r["uuid"], "paragraphs": n_par, "permuted": bool(changed),
                      "text_changed": rc != r["reasoning_content"], "token_delta": n - r["n_tokens"]})
    import numpy as np
    ps = np.array([s["paragraphs"] for s in stats])
    over = [r["uuid"] for r in rows if r["n_tokens"] > C.MAX_LEN]
    summary = {"n": len(stats), "paragraphs_p10_p50_p90": [float(np.percentile(ps, p)) for p in (10, 50, 90)],
               "examples_with_fewer_than_4_paragraphs": int((ps < 4).sum()),
               "examples_permuted": sum(s["permuted"] for s in stats),
               "examples_permuted_but_text_identical": sum(s["permuted"] and not s["text_changed"] for s in stats),
               "token_length_changed": sum(s["token_delta"] != 0 for s in stats),
               "max_abs_token_delta": max(abs(s["token_delta"]) for s in stats),
               "examples_over_max_len": over, "differs_from_reference_script": ref_diff if ref is not None else None}
    return rows, {"summary": summary, "examples": stats}


def b0_prefix(blocks: list[dict]) -> str:
    """Appendix A.2: the four exemplar blocks joined by a blank line, ready for the test block."""
    return "".join(f"Problem:\n{b['problem']}{C.INSTR}\n\nSolution:\n{b['content']}\n\n" for b in blocks)


def prep_version() -> dict:
    import hashlib
    h = hashlib.sha256()
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(p.name.encode() + b"\0" + p.read_bytes() + b"\0")
    git = lambda *a: subprocess.run(["git", "-C", str(C.ROOT), *a], capture_output=True, text=True).stdout.strip()
    # `commit` identifies the code only if prep/ was committed before this run (uncommitted_changes_in_prep false).
    # `prep_tree` is git's tree hash of prep/ at that commit; it survives a rebase or a squash merge.
    return {"commit": git("rev-parse", "HEAD") or None, "prep_tree": git("rev-parse", "-q", "--verify", "HEAD:prep") or None,
            "uncommitted_changes_in_prep": bool(git("status", "--porcelain", "prep")),
            "prep_py_sha256": h.hexdigest()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", choices=["pool", "shards"], default="pool")
    ap.add_argument("--check", action="store_true", help="compare with manifests/hashes.json instead of writing it")
    a = ap.parse_args()

    man = {f: C.read_jsonl(C.MANIFESTS / f) for f in MANIFEST_FILES if f != "blocklist.jsonl"}
    order, dev, ex = man["train_order.jsonl"], man["dev.jsonl"], man["exemplars.jsonl"]
    smoke, longest = man["reserve_smoke300.jsonl"], man["reserve_longest240.jsonl"]
    assert [r["rank"] for r in order] == list(range(1, C.LAST_USED_RANK + 1))
    assert len(dev) == C.N_DEV and len(ex) == C.N_EXEMPLARS
    used = {r["uuid"] for r in order} | {r["uuid"] for r in dev} | {r["uuid"] for r in ex}
    assert len(used) == C.MIN_ELIGIBLE, "train order, DEV and exemplars overlap"
    used_pids = {r["problem_id"] for r in order + dev + ex}
    assert len(used_pids) == C.MIN_ELIGIBLE
    block = {r["problem_id"] for r in C.read_jsonl(C.MANIFESTS / "blocklist.jsonl")}
    every = order + dev + ex + smoke + longest
    assert not block & {r["problem_id"] for r in every}, "a blocked problem is in a manifest"
    assert not used_pids & {r["problem_id"] for r in smoke + longest}, "the reserve pool overlaps a reported set"

    need = {r["uuid"] for r in every}
    print(f"loading {len(need):,} rows from {a.src}…", flush=True)
    recs = rows_from_pool(need) if a.src == "pool" else rows_from_shards(need)
    chk = Checker()
    row = {u: None for u in need}
    for m in every:
        if row[m["uuid"]] is None:
            row[m["uuid"]] = data_row(m, recs[m["uuid"]], chk)
    rows = lambda ms: [row[m["uuid"]] for m in ms]

    files: dict[str, list[dict] | str] = {}
    for name, (lo, hi) in C.SUBSETS.items():
        files[f"data/train/{name}.jsonl"] = rows(order[lo - 1:hi])
    n1k = files["data/train/N1k.jsonl"]
    assert [r["uuid"] for r in files["data/train/N100.jsonl"]] == [r["uuid"] for r in n1k[:100]]   # nesting
    c1k, c1k_stats = make_c1k(n1k, chk)
    s1k, s1k_stats = make_s1k(n1k, chk)
    assert [r["uuid"] for r in c1k] == [r["uuid"] for r in s1k] == [r["uuid"] for r in n1k]        # paired orders (§4.7)
    files["data/train/C1k.jsonl"], files["data/train/S1k.jsonl"] = c1k, s1k
    files["data/dev/DEV.jsonl"] = rows(dev)
    ex_rows = [{**row[m["uuid"]], "exemplar_set": m["exemplar_set"], "n_problem_tokens": m["n_problem_tokens"],
                "n_content_tokens": m["n_content_tokens"]} for m in ex]
    for r in ex_rows:
        assert len(chk.ids(r["problem"])) == r["n_problem_tokens"] <= C.EXEMPLAR_MAX_PROBLEM_TOK
        assert len(chk.ids(r["content"])) == r["n_content_tokens"] <= C.EXEMPLAR_MAX_CONTENT_TOK
    files["data/exemplars/exemplars.jsonl"] = ex_rows
    for e in range(C.EXEMPLAR_SETS):
        blocks = [r for r in ex_rows if r["exemplar_set"] == f"E{e}"]
        assert len(blocks) == C.N_EXEMPLARS // C.EXEMPLAR_SETS
        files[f"data/exemplars/b0_prefix_E{e}.txt"] = b0_prefix(blocks)
    files["data/reserve/smoke300.jsonl"] = rows(smoke)
    files["data/reserve/longest240.jsonl"] = rows(longest)
    if s1k_stats["summary"]["examples_over_max_len"]:
        print(f"WARNING: {len(s1k_stats['summary']['examples_over_max_len'])} S1k examples exceed {C.MAX_LEN} tokens "
              f"after the shuffle; S1k (bonus) cannot be trained as it is.")

    hashes: dict[str, dict] = {}
    for rel, content in files.items():
        path = C.ROOT / rel
        if isinstance(content, str):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf-8"))
            hashes[rel] = {"sha256": C.sha256_file(path)}
        else:
            C.write_jsonl(path, content)
            hashes[rel] = {"sha256": C.sha256_file(path), "rows": len(content),
                           "source": dict(Counter(r["source"] for r in content))}
        print(f"  {rel:42s} {hashes[rel].get('rows', ''):>5}  {hashes[rel]['sha256'][:16]}…")

    if a.check:
        want = json.loads((C.MANIFESTS / "hashes.json").read_text())
        # every file built here must be in hashes.json with the same sha256; entries for files built
        # elsewhere (the eval line's `eval_files`) are not this script's to check
        bad = [rel for rel in hashes if want["files"].get(rel, {}).get("sha256") != hashes[rel]["sha256"]]
        bad += [rel for rel in want["files"] if rel not in hashes]
        if bad:
            sys.exit("sha256 MISMATCH against manifests/hashes.json (do not train): " + ", ".join(bad))
        print(f"all {len(hashes)} files match manifests/hashes.json")
        return

    C.write_json(C.MANIFESTS / "c1k_stats.json", c1k_stats)
    C.write_json(C.MANIFESTS / "s1k_stats.json", s1k_stats)
    import numpy, tokenizers, transformers
    inputs = json.loads((C.POOL / "inputs.json").read_text()) if (C.POOL / "inputs.json").exists() else None
    old_path = C.MANIFESTS / "hashes.json"
    eval_files = json.loads(old_path.read_text()).get("eval_files", {}) if old_path.exists() else {}
    prep = prep_version()
    if prep["uncommitted_changes_in_prep"]:
        print("WARNING: prep/ has uncommitted changes, so hashes.json cannot name the commit that built these files. "
              "Before the pre-registration commit: commit prep/, rerun this script, then commit manifests/.")
    C.write_json(old_path, {
        "files": hashes,
        "eval_files": eval_files,          # written by the eval line (the 500 rendered B0m prompts, §4.1); kept as it is
        "manifests": {f: C.sha256_file(C.MANIFESTS / f) for f in MANIFEST_FILES},
        "manifest_sha256": C.sha256_file(C.MANIFESTS / "train_order.jsonl"),   # for configs/runs/*.yaml
        "inputs": inputs,
        "prep": prep,
        "versions": {"numpy": numpy.__version__, "tokenizers": tokenizers.__version__,
                     "transformers": transformers.__version__},
        "pending": [] if eval_files else ["the 500 rendered B0m prompts (eval line, §4.1), under eval_files"],
    })
    print("C1k:", c1k_stats["summary"])
    print("S1k:", s1k_stats["summary"])
    print(f"wrote manifests/hashes.json, c1k_stats.json, s1k_stats.json")


if __name__ == "__main__":
    main()
