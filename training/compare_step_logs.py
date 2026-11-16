#!/usr/bin/env python
"""Compare two step_log.jsonl files written by train_lora.py.

Resume test (§4.9): uuids of steps 21-30 identical, losses within 1% (relative):
  python training/compare_step_logs.py A/step_log.jsonl B/step_log.jsonl --steps 21-30 --loss-tol 0.01

Order identities (§4.7), uuids only:
  N1k-s0 vs C1k-s0, all steps:   ... --steps 1-375
  N1k-s0 vs E1-s0, epoch 1:      ... --steps 1-125
Exit code 0 = pass, 1 = fail.
"""
import argparse
import json
import sys


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[r["step"]] = r   # a resumed run appends; the last record of a step wins
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--steps", required=True, help="inclusive range, e.g. 21-30")
    ap.add_argument("--loss-tol", type=float, help="max relative loss difference; omit to compare uuids only")
    args = ap.parse_args()
    lo, hi = map(int, args.steps.split("-"))
    A, B = load(args.a), load(args.b)
    ok = True
    for s in range(lo, hi + 1):
        ra, rb = A.get(s), B.get(s)
        if ra is None or rb is None:
            print(f"step {s}: missing in {'A' if ra is None else 'B'}")
            ok = False
            continue
        if ra.get("uuids") != rb.get("uuids"):
            print(f"step {s}: uuids differ")
            ok = False
        if args.loss_tol is not None:
            la, lb = ra.get("loss"), rb.get("loss")
            rel = abs(la - lb) / abs(la) if la else float("inf")
            flag = "" if rel <= args.loss_tol else "  <-- over tolerance"
            print(f"step {s}: loss {la:.5f} vs {lb:.5f}  rel {rel:.4%}{flag}")
            ok &= rel <= args.loss_tol
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
