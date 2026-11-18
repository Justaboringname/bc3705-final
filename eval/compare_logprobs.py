#!/usr/bin/env python
"""Compare two per-token log-prob files and apply the LoRA parity rule (protocol §5.8, §5.3).

  # §5.8 dtype check: (a) vLLM fp16 on a T4 against (b) transformers fp32 on the Mac, 50 DEV targets
  python eval/compare_logprobs.py results/raw/logprobs/vllm-base-fp16.jsonl results/raw/logprobs/ref-base-fp32.jsonl \\
      --out results/summary/logprobs/dtype-base.json

  # §5.3 parity test: the served adapter against the fp32 PEFT reference, 20 DEV targets
  python eval/compare_logprobs.py results/raw/logprobs/vllm-random-r64-fp16.jsonl \\
      results/raw/logprobs/ref-random-r64-fp32.jsonl \\
      --base-ref results/summary/logprobs/dtype-base.json \\
      --bare-a results/raw/logprobs/vllm-base-fp16.jsonl --bare-b results/raw/logprobs/ref-base-fp32.jsonl \\
      --out results/summary/logprobs/parity-random-r64.json

A is the serving path (vLLM), B the fp32 reference. Both must cover the same first-N DEV rows (one may be a
longer prefix: the 20 parity targets are the first 20 of the 50, INTERFACES.md section 4.1) with identical
n_prompt and target_ids and the same model; the pair must carry the same adapter.

Reported (§5.8): the non-finite count of each side, and the max and mean |Δ log-prob| of A against B, pooled over
every target token. Non-finite tokens are counted and left out of the means. Under "rule_5_8a" the non-finite
count of the vLLM fp16 side is flagged, because any non-finite value there triggers the fp32 fallback.

Parity (§5.3), with --base-ref (the §5.8 base summary written by this script, 50 DEV targets) and the two
bare-base files. It always uses the first 20 DEV targets, also when A and B hold 50 (the N1k-s0 repeat):
  tolerance  = 2 x the base fp16-vs-fp32 mean |Δ| of --base-ref
  pass iff   no non-finite value in A or B,
             mean |Δ|(A, B) <= tolerance,
         and |mean log-prob(B) - mean log-prob(bare B)| > tolerance       (the adapter moves the fp32 reference)
The same shift on the serving side, |mean log-prob(A) - mean log-prob(bare A)|, is reported next to it but does
not decide (Protocol question in the aux report). Means are pooled over the target tokens of the compared rows.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import logprob_ref as LR  # noqa: E402

TOLERANCE_FACTOR = 2.0            # §5.3: "<= 2x the base model's fp16-vs-fp32 value from §5.8"

# ---------------------------------------------------------------- reading and alignment


def read_logprobs(path: Path) -> list[dict]:
    """Rows of a log-prob file, checked: the keys of LR.ROW_KEYS in order, one model, one adapter, one dtype,
    one engine, unique uuids, and one log-prob per target id."""
    rows = C.read_jsonl(path)
    if not rows:
        raise ValueError(f"{path}: no rows")
    for r in rows:
        if tuple(r) != LR.ROW_KEYS:
            raise ValueError(f"{path}: row keys {tuple(r)}, expected {LR.ROW_KEYS}")
        if len(r["logprobs"]) != len(r["target_ids"]) or not r["target_ids"]:
            raise ValueError(f"{path} {r['uuid']}: {len(r['logprobs'])} log-probs for {len(r['target_ids'])} targets")
    for key in ("model", "adapter_sha256", "dtype", "engine"):
        vals = {r[key] for r in rows}
        if len(vals) != 1:
            raise ValueError(f"{path}: rows disagree on {key}: {sorted(map(str, vals))}")
    if len({r["uuid"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate uuids")
    return rows


def meta(rows: list[dict]) -> dict:
    """What a file evaluated (all rows agree, see read_logprobs)."""
    r = rows[0]
    return {k: r[k] for k in ("model", "adapter_sha256", "dtype", "engine", "device")}


def align(a: list[dict], b: list[dict]) -> tuple[list[dict], list[dict]]:
    """The common rows of two files: the shorter uuid list must be a prefix of the longer (both are first-N DEV
    rows), and every common row must have the same n_prompt and target_ids. Returns the rows of each file,
    cut to the shorter length, in file order."""
    n = min(len(a), len(b))
    ua, ub = [r["uuid"] for r in a], [r["uuid"] for r in b]
    if ua[:n] != ub[:n]:
        raise ValueError("the two files do not cover the same first-N DEV rows in the same order")
    for ra, rb in zip(a[:n], b[:n]):
        if ra["n_prompt"] != rb["n_prompt"] or ra["target_ids"] != rb["target_ids"]:
            raise ValueError(f"{ra['uuid']}: n_prompt or target_ids differ between the files")
    return a[:n], b[:n]


def select(rows: list[dict], like: list[dict], what: str) -> list[dict]:
    """The rows of `rows` with the uuids of `like`, in that order, checked for identical targets."""
    by_id = {r["uuid"]: r for r in rows}
    out = []
    for r in like:
        s = by_id.get(r["uuid"])
        if s is None:
            raise ValueError(f"{what} has no row for {r['uuid']}")
        if s["n_prompt"] != r["n_prompt"] or s["target_ids"] != r["target_ids"]:
            raise ValueError(f"{what} {r['uuid']}: n_prompt or target_ids differ")
        out.append(s)
    return out

# ---------------------------------------------------------------- statistics


def nonfinite(rows: list[dict]) -> int:
    return sum(not math.isfinite(v) for r in rows for v in r["logprobs"])


def mean_logprob(rows: list[dict]) -> float | None:
    """Mean log-prob pooled over every target token; None if any value is non-finite."""
    vals = [v for r in rows for v in r["logprobs"]]
    if not vals or any(not math.isfinite(v) for v in vals):
        return None
    return math.fsum(vals) / len(vals)


def diff_stats(a: list[dict], b: list[dict]) -> dict:
    """§5.8: |Δ| = |lp_A - lp_B| per target token of aligned rows. Mean and max are pooled over the tokens where
    both values are finite; the rest are counted. Also the per-example mean and max, for diagnosis."""
    absd, per_ex, worst = [], [], (-1.0, None, None)
    skipped = 0
    for ra, rb in zip(a, b):
        ex = []
        for t, (x, y) in enumerate(zip(ra["logprobs"], rb["logprobs"])):
            if not (math.isfinite(x) and math.isfinite(y)):
                skipped += 1
                continue
            d = abs(x - y)
            ex.append(d)
            if d > worst[0]:
                worst = (d, ra["uuid"], t)
        absd += ex
        per_ex.append({"uuid": ra["uuid"], "n_tokens": len(ra["logprobs"]),
                       "mean_abs_diff": math.fsum(ex) / len(ex) if ex else None, "max_abs_diff": max(ex, default=None)})
    return {"n_examples": len(a), "n_tokens": sum(len(r["logprobs"]) for r in a),
            "n_tokens_compared": len(absd), "n_tokens_nonfinite_pair": skipped,
            "mean_abs_diff": math.fsum(absd) / len(absd) if absd else None,
            "max_abs_diff": worst[0] if absd else None,
            "max_abs_diff_at": {"uuid": worst[1], "t": worst[2]} if absd else None,
            "per_example": per_ex}


def rule_5_8a(meta_a: dict, meta_b: dict, nf_a: int, nf_b: int) -> dict | None:
    """§5.8 rule (a): T4 fp16 is kept unless the vLLM fp16 side has any non-finite log-prob. Reported for the
    side whose engine is vLLM in float16; None when neither side is."""
    for side, m, nf in (("a", meta_a, nf_a), ("b", meta_b, nf_b)):
        if str(m["engine"]).startswith("vllm") and m["dtype"] == "float16":
            return {"side": side, "nonfinite": nf, "fallback_triggered": nf > 0}
    return None


def compare(a: list[dict], b: list[dict]) -> dict:
    """The §5.8 comparison of two files (A against B) after alignment."""
    ma, mb = meta(a), meta(b)
    if ma["model"] != mb["model"]:
        raise ValueError(f"different models: {ma['model']} vs {mb['model']}")
    if ma["adapter_sha256"] != mb["adapter_sha256"]:
        raise ValueError(f"different adapters: {ma['adapter_sha256']} vs {mb['adapter_sha256']}")
    a2, b2 = align(a, b)
    nf_a, nf_b = nonfinite(a2), nonfinite(b2)
    return {"model": ma["model"], "adapter_sha256": ma["adapter_sha256"],
            "a": {**ma, "n_rows_in_file": len(a), "nonfinite": nf_a, "mean_logprob": mean_logprob(a2)},
            "b": {**mb, "n_rows_in_file": len(b), "nonfinite": nf_b, "mean_logprob": mean_logprob(b2)},
            "uuids": [r["uuid"] for r in a2],
            "rule_5_8a": rule_5_8a(ma, mb, nf_a, nf_b),
            **diff_stats(a2, b2)}


def check_base_summary(base: dict) -> float:
    """--base-ref must be the §5.8 base comparison: no adapter, 50 DEV targets, fp16 against fp32, a finite
    mean |Δ|. Returns that mean |Δ|, the base model's fp16-vs-fp32 value."""
    if base.get("adapter_sha256") is not None:
        raise ValueError("--base-ref compares an adapter, not the bare base (§5.8)")
    if base.get("n_examples") != LR.N_DTYPE_CHECK:
        raise ValueError(f"--base-ref covers {base.get('n_examples')} DEV targets; §5.8 uses {LR.N_DTYPE_CHECK}")
    if {base["a"]["dtype"], base["b"]["dtype"]} != {"float16", "float32"}:
        raise ValueError(f"--base-ref is not fp16 vs fp32: {base['a']['dtype']} vs {base['b']['dtype']}")
    if base["a"]["nonfinite"] or base["b"]["nonfinite"] or base.get("mean_abs_diff") is None:
        raise ValueError("--base-ref has non-finite log-probs; its fp16-vs-fp32 value is undefined")
    return float(base["mean_abs_diff"])


def bare_shift(adapted: list[dict], bare: list[dict], what: str) -> dict:
    """|mean log-prob(adapted) - mean log-prob(bare base)| over the same targets, same engine and dtype."""
    ma, mb = meta(adapted), meta(bare)
    if mb["adapter_sha256"] is not None:
        raise ValueError(f"{what} is not the bare base (it has an adapter)")
    if mb["model"] != ma["model"] or mb["dtype"] != ma["dtype"] or \
            str(mb["engine"]).split("==")[0] != str(ma["engine"]).split("==")[0]:
        raise ValueError(f"{what} ({mb['engine']}, {mb['dtype']}) is not the same stack as the adapter file "
                         f"({ma['engine']}, {ma['dtype']})")
    base = select(bare, adapted, what)
    m_ad, m_bare = mean_logprob(adapted), mean_logprob(base)
    shift = None if m_ad is None or m_bare is None else abs(m_ad - m_bare)
    return {"engine": mb["engine"], "dtype": mb["dtype"], "mean_logprob_adapter": m_ad,
            "mean_logprob_bare": m_bare, "abs_shift": shift}


def parity(cmp: dict, a: list[dict], b: list[dict], base_value: float, bare_a: list[dict],
           bare_b: list[dict]) -> dict:
    """§5.3 pass rule (see the module docstring). `a`, `b` are the aligned rows behind `cmp`."""
    if cmp["adapter_sha256"] is None:
        raise ValueError("the parity test compares an adapter; both files have none")
    tol = TOLERANCE_FACTOR * base_value
    served, ref = bare_shift(a, bare_a, "--bare-a"), bare_shift(b, bare_b, "--bare-b")
    finite = cmp["a"]["nonfinite"] == 0 and cmp["b"]["nonfinite"] == 0
    close = finite and cmp["mean_abs_diff"] is not None and cmp["mean_abs_diff"] <= tol
    moves = ref["abs_shift"] is not None and ref["abs_shift"] > tol
    return {"n_examples": len(a), "base_fp16_vs_fp32_mean_abs_diff": base_value, "tolerance": tol,
            "mean_abs_diff": cmp["mean_abs_diff"], "all_finite": finite, "within_tolerance": close,
            "adapter_shift_reference": ref, "adapter_shift_served": served, "moves_beyond_tolerance": moves,
            "deciding_shift": "reference (B against --bare-b)", "pass": bool(close and moves)}


def run_parity(a: list[dict], b: list[dict], base: dict, bare_a: list[dict], bare_b: list[dict]) -> dict:
    """The §5.3 parity test on the first 20 DEV targets (N_PARITY), even when A and B hold more rows (e.g. the
    50-row §5.8 repeat with the N1k-s0 adapter). Returns the comparison of those 20 rows plus the "parity" block."""
    a2, b2 = align(a, b)
    if len(a2) < LR.N_PARITY:
        raise ValueError(f"the parity test uses {LR.N_PARITY} DEV targets; the files share only {len(a2)}")
    a2, b2 = a2[:LR.N_PARITY], b2[:LR.N_PARITY]
    cmp = compare(a2, b2)
    return {**cmp, "parity": parity(cmp, a2, b2, check_base_summary(base), bare_a, bare_b)}

# ---------------------------------------------------------------- CLI


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    return str(p.relative_to(C.ROOT)) if p.is_relative_to(C.ROOT) else str(p)


def _json_safe(x):
    """NaN and inf become None in the summary (strict JSON); the raw files keep them."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_json_safe(v) for v in x]
    return x


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path, help="log-prob file of the serving path (vLLM)")
    ap.add_argument("b", type=Path, help="log-prob file of the fp32 reference (transformers)")
    ap.add_argument("--base-ref", type=Path, help="§5.8 base summary JSON (written by this script): turns on parity")
    ap.add_argument("--bare-a", type=Path, help="bare-base log-probs on A's stack (parity)")
    ap.add_argument("--bare-b", type=Path, help="bare-base log-probs on B's stack (parity)")
    ap.add_argument("--out", type=Path, help="default: results/summary/logprobs/<A>-vs-<B>.json")
    ap.add_argument("--results-root", type=Path, default=C.RESULTS)
    a = ap.parse_args(argv)
    out = a.out or C.summary_dir(a.results_root) / "logprobs" / f"{a.a.stem}-vs-{a.b.stem}.json"
    try:
        ra, rb = read_logprobs(a.a), read_logprobs(a.b)
        if a.base_ref:
            if not (a.bare_a and a.bare_b):
                raise ValueError("parity needs --bare-a and --bare-b")
            base = json.loads(Path(a.base_ref).read_text(encoding="utf-8"))
            cmp = run_parity(ra, rb, base, read_logprobs(a.bare_a), read_logprobs(a.bare_b))
            cmp["parity"].update(base_ref=_rel(a.base_ref), bare_a=_rel(a.bare_a), bare_b=_rel(a.bare_b))
        elif a.bare_a or a.bare_b:
            raise ValueError("--bare-a / --bare-b are only used with --base-ref")
        else:
            cmp = compare(ra, rb)
        summary = {"kind": "parity" if a.base_ref else "compare", "a_path": _rel(a.a), "b_path": _rel(a.b), **cmp}
    except ValueError as e:
        sys.exit(f"compare_logprobs: {e}")
    summary.update(eval_commit=C.git_commit(), timestamp=C.utc_now())
    C.write_json(out, _json_safe(summary))
    brief = {k: summary[k] for k in ("kind", "n_examples", "n_tokens", "mean_abs_diff", "max_abs_diff")}
    brief["nonfinite"] = {"a": summary["a"]["nonfinite"], "b": summary["b"]["nonfinite"]}
    if "parity" in summary:
        brief["parity_pass"] = summary["parity"]["pass"]
    print(json.dumps({"out": str(out), **_json_safe(brief)}))


if __name__ == "__main__":
    main()
