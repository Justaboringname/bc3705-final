#!/usr/bin/env python
"""§3.2 steps 2-7: COT rows -> template -> length filter -> answer filter -> problem ids.

  python prep/build_pool.py scan      # steps 2-5, 7: every COT row tokenized exactly (about 11 GB of text)
  python prep/build_pool.py verify    # step 6: Math-Verify on the length-eligible rows
  python prep/build_pool.py all

Writes to data/pool/ (gitignored):
  cot_meta.parquet     one line per COT row: ids, token count, \\boxed count, flags (no text)
  problems.parquet     one line per distinct problem string (decontamination input, §3.3)
  parts/*.parquet      text of the rows that pass the length filter
  verify.parquet       answer-filter result per length-eligible row
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import shutil
import sys
import time
from collections import Counter
from multiprocessing.connection import wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

READ_COLS = ["uuid", "problem", "expected_answer", "messages", "source", "license", "url", "user_url", "username"]
TEXT_FIELDS = ["uuid", "problem_id", "shard", "row_in_shard", "source", "license", "url", "user_url", "username",
               "problem", "expected_answer", "reasoning_content", "content", "n_tokens", "n_prompt"]
TOK_BATCH = 16      # rows per tokenizer call; keeps the id lists of long traces small
PARTS = C.POOL / "parts"

_tok = None


def _init_scan():
    global _tok
    os.environ["TOKENIZERS_PARALLELISM"] = "false"   # parallelism comes from the process pool
    import logging
    logging.getLogger("transformers").setLevel(logging.ERROR)
    _tok = C.load_tokenizer()                        # runs the §3.2 step 3 assertions
    _tok.model_max_length = 10 ** 9                  # we only count; nothing is truncated


def cot_rows(pf, rg: int, row0: int):
    """Yield (row_in_shard, record) for the COT rows of one row group, with the step-2 assertions."""
    import pyarrow.compute as pc
    subset = pf.read_row_group(rg, columns=["subset"])["subset"]
    mask = pc.equal(subset, "cot")
    idx = [i for i, m in enumerate(mask.to_pylist()) if m]
    if not idx:
        return
    t = pf.read_row_group(rg, columns=READ_COLS).filter(mask)
    cols = {c: t[c].to_pylist() for c in READ_COLS}
    for k, i in enumerate(idx):
        msgs = cols["messages"][k]
        uid, prob = cols["uuid"][k], cols["problem"][k]
        assert [m["role"] for m in msgs] == ["user", "assistant"], f"{uid}: roles"
        assert not any(m.get("tool_calls") for m in msgs), f"{uid}: tool calls"
        assert msgs[0]["content"] == prob + C.INSTR, f"{uid}: user turn is not problem + instruction"
        rc, ct = msgs[1]["reasoning_content"], msgs[1]["content"]
        assert rc and ct is not None, f"{uid}: empty reasoning or content"
        yield row0 + i, {
            "uuid": uid, "problem_id": C.problem_id(prob), "source": cols["source"][k],
            "license": cols["license"][k], "url": cols["url"][k], "user_url": cols["user_url"][k],
            "username": cols["username"][k], "problem": prob, "expected_answer": cols["expected_answer"][k],
            "reasoning_content": rc, "content": ct,
        }


def _scan_rg(task):
    import pyarrow as pa
    import pyarrow.parquet as pq
    shard, rg, row0 = task
    pf = pq.ParquetFile(C.RAW / "nemotron" / C.shard_name(shard))
    recs = list(cot_rows(pf, rg, row0))
    meta, text_rows, problems = [], [], {}
    enc = lambda xs: _tok(xs, add_special_tokens=False)["input_ids"]
    for b in range(0, len(recs), TOK_BATCH):
        batch = recs[b:b + TOK_BATCH]
        pairs = [C.train_text(r["problem"], r["reasoning_content"], r["content"]) for _, r in batch]
        p_ids, t_ids = enc([p for p, _ in pairs]), enc([t for _, t in pairs])   # tokenized separately (§3.2 step 3)
        for (row, r), p, t in zip(batch, p_ids, t_ids, strict=True):
            n = len(p) + len(t) + 1                                             # + EOS
            ok_len = n <= C.MAX_LEN
            # what the trainer's encode_example() asserts; the data has no literal tags [D], so expect 0 failures
            tmpl = (p[-2:] == C.THINK_OPEN_IDS and 151667 not in t and t.count(151668) == 1
                    and C.EOS_ID not in p and C.EOS_ID not in t) if ok_len else None
            ct = r["content"]
            meta.append((r["uuid"], r["problem_id"], r["source"], shard, row, n, len(p),
                         len(r["reasoning_content"]), len(ct), ct.count("\\boxed"),
                         C.single_boxed(ct) is not None, tmpl))
            problems.setdefault(r["problem_id"], (r["problem"], r["source"]))
            if ok_len:
                text_rows.append({**r, "shard": shard, "row_in_shard": row, "n_tokens": n, "n_prompt": len(p)})
    if text_rows:
        tbl = pa.Table.from_pylist([{k: r[k] for k in TEXT_FIELDS} for r in text_rows])
        pq.write_table(tbl, PARTS / f"eligible-{shard:02d}-{rg:02d}.parquet")
    return shard, rg, meta, problems


def scan(workers: int) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    if PARTS.exists():
        shutil.rmtree(PARTS)
    PARTS.mkdir(parents=True)
    tasks = []
    for s in C.COT_SHARDS:
        md = pq.ParquetFile(C.RAW / "nemotron" / C.shard_name(s)).metadata
        row0 = 0
        for rg in range(md.num_row_groups):
            tasks.append((s, rg, row0))
            row0 += md.row_group(rg).num_rows
    t0, meta, problems, n_rows_by_pid = time.time(), [], {}, Counter()
    with mp.get_context("spawn").Pool(workers, initializer=_init_scan) as pool:
        for k, (s, rg, m, probs) in enumerate(pool.imap_unordered(_scan_rg, tasks), 1):
            meta.extend(m)
            for pid, v in probs.items():
                if pid in problems:
                    assert problems[pid][0] == v[0], f"sha256 collision on {pid}"
                else:
                    problems[pid] = v
            print(f"[{k:3d}/{len(tasks)}] shard {s} rg {rg:2d}: {len(m):5d} COT rows  ({time.time() - t0:.0f}s)", flush=True)
    meta.sort(key=lambda r: (r[3], r[4]))                       # shard, row: independent of worker timing
    names = ["uuid", "problem_id", "source", "shard", "row_in_shard", "n_tokens", "n_prompt",
             "rc_chars", "ct_chars", "n_boxed", "single_box", "template_ok"]
    tbl = pa.Table.from_arrays([pa.array([r[i] for r in meta]) for i in range(len(names))], names=names)
    pq.write_table(tbl, C.POOL / "cot_meta.parquet")
    for r in meta:
        n_rows_by_pid[r[1]] += 1
    by_source = Counter(r[2] for r in meta)
    assert len(meta) == C.EXPECT_COT_ROWS, len(meta)            # step 2: 285,516 rows
    assert dict(by_source) == C.EXPECT_COT_BY_SOURCE, by_source
    assert len({r[0] for r in meta}) == len(meta), "duplicate uuid"
    src_by_pid = {}
    for r in meta:                                              # a problem string never spans two sources
        assert src_by_pid.setdefault(r[1], r[2]) == r[2], f"problem {r[1]} has two sources"
    pids = sorted(problems)
    pq.write_table(pa.table({"problem_id": pids, "problem": [problems[p][0] for p in pids],
                             "source": [problems[p][1] for p in pids],
                             "n_rows": [n_rows_by_pid[p] for p in pids]}), C.POOL / "problems.parquet")
    n_len = sum(r[5] <= C.MAX_LEN for r in meta)
    print(f"scan done in {time.time() - t0:.0f}s: {len(meta):,} COT rows, {len(pids):,} problems, "
          f"{n_len:,} rows <= {C.MAX_LEN} tokens ({n_len / len(meta):.2%}); "
          f"template failures among them: {sum(r[11] is False for r in meta)}")


# ---------------------------------------------------------------- step 6: Math-Verify

HARD_TIMEOUT = 60.0   # seconds per row; Math-Verify's own 5 s alarms cannot interrupt C-level big-number work


def _verify_worker(conn):
    import logging
    logging.disable(logging.CRITICAL)
    from math_verify import parse, verify
    while True:
        item = conn.recv()
        if item is None:
            return
        i, gold, boxed = item
        t = time.time()
        try:
            ok, status = bool(verify(parse(gold), parse(boxed))), "ok"      # gold first, as in §5.6 step 3
        except Exception as e:                                             # noqa: BLE001
            ok, status = False, f"error:{type(e).__name__}"
        conn.send((i, ok, status, time.time() - t))


def run_verify(items: list[tuple[str, str]], workers: int) -> list[tuple[bool, str, float]]:
    """verify(parse(gold), parse(boxed)) for every (gold, boxed), each in the main thread of a worker process.
    A worker stuck for HARD_TIMEOUT seconds is killed and its row counts as a fail (a timeout is a fail, §3.2)."""
    ctx = mp.get_context("spawn")
    out: list = [None] * len(items)
    nxt, done, t0 = 0, 0, time.time()

    def spawn():
        parent, child = ctx.Pipe()
        p = ctx.Process(target=_verify_worker, args=(child,), daemon=True)
        p.start()
        child.close()
        return {"p": p, "conn": parent, "item": None, "t": 0.0}

    def feed(w):
        nonlocal nxt
        if nxt >= len(items):
            w["item"] = None
            return
        for attempt in range(3):
            try:
                w["item"], w["t"] = nxt, time.time()
                w["conn"].send((nxt, *items[nxt]))
                break
            except (BrokenPipeError, OSError):          # the worker died between two rows: replace it and resend
                w["p"].kill()
                w.update(spawn())
        else:
            raise RuntimeError("could not hand a row to a fresh Math-Verify worker three times in a row")
        nxt += 1

    pool = [spawn() for _ in range(workers)]
    for w in pool:
        feed(w)
    while done < len(items):
        busy = [w for w in pool if w["item"] is not None]
        for conn in wait([w["conn"] for w in busy], timeout=1.0):
            w = next(x for x in busy if x["conn"] is conn)
            try:
                i, ok, status, secs = conn.recv()
            except EOFError:                                                # the worker died (e.g. out of memory)
                i, ok, status, secs = w["item"], False, "worker_died", time.time() - w["t"]
                w["p"].kill()
                pool[pool.index(w)] = w = spawn()
            out[i] = (ok, status, secs)
            done += 1
            feed(w)
            if done % 5000 == 0:
                print(f"  verified {done:,}/{len(items):,}  ({time.time() - t0:.0f}s)", flush=True)
        now = time.time()
        for k, w in enumerate(pool):
            if w["item"] is not None and now - w["t"] > HARD_TIMEOUT:
                w["p"].kill()
                out[w["item"]] = (False, "hard_timeout", now - w["t"])
                done += 1
                pool[k] = spawn()
                feed(pool[k])
    for w in pool:
        try:
            w["conn"].send(None)
        except (BrokenPipeError, OSError):
            pass
    return out


def verify_stage(workers: int) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = []
    for part in sorted(PARTS.glob("*.parquet")):
        t = pq.read_table(part, columns=["uuid", "source", "expected_answer", "content"]).to_pylist()
        rows.extend(t)
    rows.sort(key=lambda r: r["uuid"])
    boxed = [C.single_boxed(r["content"]) for r in rows]
    todo = [k for k, b in enumerate(boxed) if b is not None]
    print(f"{len(rows):,} length-eligible rows; {len(todo):,} have exactly one balanced \\boxed{{}}; "
          f"running Math-Verify with {workers} workers", flush=True)
    res = run_verify([(C.wrap_gold(rows[k]["expected_answer"]), boxed[k]) for k in todo], workers)
    ok, status, secs = [False] * len(rows), ["no_single_box"] * len(rows), [0.0] * len(rows)
    for k, (o, s, sec) in zip(todo, res, strict=True):
        ok[k], status[k], secs[k] = o, s, sec
    pq.write_table(pa.table({"uuid": [r["uuid"] for r in rows], "source": [r["source"] for r in rows],
                             "single_box": [b is not None for b in boxed], "verify_ok": ok,
                             "status": status, "secs": secs}), C.POOL / "verify.parquet")
    st = Counter(status)
    slow = sum(s >= 5.0 for s in secs)
    print(f"verify done: pass {sum(ok):,}/{len(rows):,} = {sum(ok) / len(rows):.3%}; status {dict(st)}; "
          f"rows that took >= 5 s (Math-Verify timeouts, counted as fails unless they passed): {slow}")
    for src in sorted({r["source"] for r in rows}):
        a = [o for o, r in zip(ok, rows) if r["source"] == src]
        print(f"  {src}: {sum(a):,}/{len(a):,} = {sum(a) / len(a):.3%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["scan", "verify", "all"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    a = ap.parse_args()
    C.POOL.mkdir(parents=True, exist_ok=True)
    if a.stage in ("scan", "all"):
        scan(a.workers)
    if a.stage in ("verify", "all"):
        verify_stage(a.workers)
