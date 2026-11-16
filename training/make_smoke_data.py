#!/usr/bin/env python
"""Provisional SMOKE data for the week-1 training tests, before Yihan's pool exists.

SUPERSEDED (2026-11-16): use data/reserve/smoke300.jsonl and longest240.jsonl from
prep/materialize.py (see training/README.md). Kept only as a fallback.

SMOKE ONLY. These rows are NOT decontaminated and NOT answer-filtered. Never use
them for a reported run, and never score anything trained on them on MATH-500
(protocol §8, "Smoke tests"). Once the pool is built, the official memory test
reruns on the 240 longest reserve-pool examples (§4.5) and the end-to-end smoke
run uses reserve-pool problems (§12).

Reads COT rows from one shard of nvidia/Nemotron-SFT-Math-v4 at the pinned
revision, keeps one solution per problem that fits in 4,096 tokens under the
Appendix A.1 template, and writes:
  data/smoke/smoke<N>.jsonl       N problems in a seeded order (label, loss, speed, resume tests)
  data/smoke/longest<K>.jsonl     the K longest eligible ones, longest first (provisional memory test)

Usage (train env, repo root):
  python training/make_smoke_data.py --n 300 --longest 240 --scan 4000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import train_common as C

DATASET = "nvidia/Nemotron-SFT-Math-v4"
DATASET_REV = "84d42ad0cb960f07f951b9baa9ed2b46a5a18c66"
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0, help="COT rows are in shards 0-7")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--longest", type=int, default=240)
    ap.add_argument("--scan", type=int, default=4000, help="stop after this many eligible problems")
    ap.add_argument("--out", default="data/smoke")
    a = ap.parse_args()
    if not 0 <= a.shard <= 7:
        sys.exit("COT rows live only in shards 0-7")

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(C.BASE_MODEL, revision=C.BASE_REVISION)
    C.check_tokenizer(tok)

    fname = f"data/train-{a.shard:05d}-of-00012.parquet"
    print(f"downloading {fname} @ {DATASET_REV[:10]} (~0.5 GB, cached in HF_HOME)…", flush=True)
    path = hf_hub_download(DATASET, fname, repo_type="dataset", revision=DATASET_REV)
    pf = pq.ParquetFile(path)

    seen, rows, n_cot, n_long = set(), [], 0, 0
    for rg in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(rg, columns=["uuid", "problem", "subset", "messages"])
        for uid, prob, sub, msgs in zip(*(t[c].to_pylist() for c in ("uuid", "problem", "subset", "messages")), strict=True):
            if sub != "cot":
                continue
            n_cot += 1
            if [m["role"] for m in msgs] != ["user", "assistant"] or any(m.get("tool_calls") for m in msgs):
                continue
            if msgs[0]["content"] != prob + SUFFIX:
                continue
            pid = hashlib.sha256(prob.encode()).hexdigest()
            if pid in seen:
                continue
            row = {"uuid": uid, "problem_id": pid, "problem": prob,
                   "reasoning_content": msgs[1].get("reasoning_content") or "",
                   "content": msgs[1].get("content") or ""}
            if not row["reasoning_content"]:
                continue
            try:
                enc = C.encode_example(tok, row)
            except ValueError:
                n_long += 1
                continue
            seen.add(pid)
            row["n_tokens"] = len(enc["input_ids"])
            rows.append(row)
        print(f"row group {rg}: {n_cot} COT rows, {len(rows)} eligible problems, {n_long} too long", flush=True)
        if len(rows) >= a.scan:
            break

    if len(rows) < max(a.n, a.longest):
        sys.exit(f"only {len(rows)} eligible problems; raise --scan or use another --shard")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    order = sorted(rows, key=lambda r: hashlib.sha256(f"smoke:{r['uuid']}".encode()).hexdigest())
    longest = sorted(rows, key=lambda r: -r["n_tokens"])[: a.longest]
    for name, subset in ((f"smoke{a.n}.jsonl", order[: a.n]), (f"longest{a.longest}.jsonl", longest)):
        p = out / name
        with open(p, "w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        toks = sorted(r["n_tokens"] for r in subset)
        print(f"wrote {p}: {len(subset)} rows, tokens min {toks[0]} / median {toks[len(toks)//2]} / max {toks[-1]}, "
              f"sha256 {C.sha256_file(p)[:16]}…")
    print("SMOKE ONLY: not decontaminated, not answer-filtered. Never score on MATH-500.")


if __name__ == "__main__":
    main()
