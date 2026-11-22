#!/usr/bin/env python
"""Deviation 4 (docs/deviations.md): the DEV pilot's mechanics tests for the deviation-3 tie-merge bias.

  # Kaggle T4, one process (P0, close-point probe; N1k-s0 adapter; writes results/raw/close_probe/<tag>/):
  python eval/close_probe.py run --tag p0-a0 --adapter-dir DIR [--attempt 0]
  # anywhere: M2 + M3 from P0's files; M2 + M4 from P1's raw DEV rows (its own results root); T_C from a logprob file
  python eval/close_probe.py check-p0 --dir results/raw/close_probe/p0-a0
  python eval/close_probe.py check-p1 --results-root results/raw/row3
  python eval/close_probe.py tc --logprobs results/raw/logprobs/vllm-N1k-s0-fp16.jsonl

P0 (row 4). The first 50 DEV targets, tokenized as in training (C.T.encode_example). Each prefix is the prompt ids
plus target_ids up to, not including, the index of 151668: the teacher-forced close position. Per prefix (prefix-major,
so the prefix KV is cached; detokenize off):
- one request alone with full-vocabulary raw log-probs (logprobs = -1, engine built with max_logprobs = -1; with the
  default logprobs_mode raw_logprobs they come before logit_bias, temperature and top-k/top-p), seed
  1,000,000 + 10,000 a + i. Alone, because V2 sizes a batch's log-prob output by its widest request;
- then one generate call of 100 draws per arm, with and without the bias, max_tokens = 1, logprobs = 0 (the drawn
  token's own raw log-prob, from its own pass), seed 10,000 (a + 1) + 5,000 [arm = no bias] + 100 i + j: no seed
  repeats in an attempt (vLLM V2 keys a request's Gumbel noise by its seed and position);
- the expected probabilities, on the same GPU: vLLM's own apply_top_k_top_p (the Triton kernel the V2 sampler uses for
  seeded requests: exactly k kept, ties by index) on (raw log-probs + b) / T, then a softmax. Each gets an interval
  [lo, hi] that holds for any per-token noise up to delta = 0.05 nats on the raw log-probs (prob_interval: the kept
  set's extremes decided per token at its two extreme perturbations, then the weights moved by e^(+-delta/T)).

M3 (check-p0), with the bias: (i) other ids of C are drawn no more often than the replica allows (in practice 0);
(ii) the pooled count of 151668 is not below the 0.05th percentile of its Poisson-binomial distribution at the lo
ends, nor above the 99.95th at the hi ends; (iii) the same per prefix with a two-sided binomial at alpha = 0.01 / 50.
Negative control: the no-bias arm's modal token, the same tests. Delta check: every draw's own raw log-prob is within
delta of the full-log-prob request's value for that token (else the interval is not valid: a mechanics failure).
Completeness: exactly 50 prefixes x 2 arms x 100 draws with the declared seeds, the N1k-s0 adapter, this checkout's
tie class and bias, the V2 runner with Triton, and raw_logprobs.npy as written. M2 (P0 part): every with-bias draw
carries the manifest's logit_bias_sha256, every no-bias draw null. (i) is one-sided at 0.001 against the replica's
own mass on the other ids of C. A failed negative control fails M3.
M4 (check-p1): (a) every output whose ids contain 151668 has as many "</think>" in its text; (b) no other id of C
appears; (c) at least one N1k-s0 output contains 151668. M2 (P1 part): every P1 row's logit_bias_sha256 (from the
request the engine submitted) equals the manifest's. P1 covers DEV 1-50: N1k-s0 at k = 1 (or 4), B0z and B0 at k = 4.
Everything else check-p0 / check-p1 print is reported, never a trigger (protocol L1013).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import logprob_ref as LR  # noqa: E402

N_PREFIXES = 50                 # row 4: the first 50 DEV targets
N_DRAWS = 100                   # row 4: per arm and prefix
ARMS = ("bias", "nobias")
DELTA = 0.05                    # row 4: tolerance on raw log-probs (nats) between the replica's pass and the draws'
ALPHA_POOLED = 0.001            # (ii): central 99.9%
ALPHA_FAMILY = 0.01             # (iii): two-sided, Bonferroni over the prefixes
P1_RUNS = ("N1k-s0", "B0z", "B0")
P1_SAMPLES = {"N1k-s0": ({0}, {0, 1, 2, 3}), "B0z": ({0, 1, 2, 3},), "B0": ({0, 1, 2, 3},)}
PROBE_DIR = Path("raw") / "close_probe"
STUDENT = "N1k-s0"

# ---------------------------------------------------------------- seeds and requests (pure)


def draw_seed(attempt: int, arm: str, prefix: int, draw: int) -> int:
    """Seed of draw j of prefix i in one arm of attempt a: 10,000 (a + 1) + 5,000 [no bias] + 100 i + j (row 4)."""
    if arm not in ARMS or not (0 <= prefix < N_PREFIXES and 0 <= draw < N_DRAWS and attempt >= 0):
        raise ValueError(f"need an arm in {ARMS}, 0 <= prefix < {N_PREFIXES}, 0 <= draw < {N_DRAWS}, attempt >= 0; "
                         f"got {arm!r}, {prefix}, {draw}, {attempt}")
    return 10_000 * (attempt + 1) + 5_000 * ARMS.index(arm) + 100 * prefix + draw


def logits_seed(attempt: int, prefix: int) -> int:
    """Seed of the full-log-prob request of a prefix; outside every draw block."""
    return 1_000_000 + 10_000 * attempt + prefix


def close_prefixes(examples: list[dict]) -> list[dict]:
    """{uuid, prefix_ids, close_index, prev_id} per example ({uuid, ids, n_prompt} from LR.encode_rows): the prompt
    plus the target up to, not including, its one 151668."""
    out = []
    for ex in examples:
        ids, n_prompt = list(ex["ids"]), ex["n_prompt"]
        target = ids[n_prompt:]
        if target.count(C.THINK_CLOSE_ID) != 1:
            raise ValueError(f"{ex['uuid']}: the target holds {target.count(C.THINK_CLOSE_ID)} ids 151668, expected 1")
        at = n_prompt + target.index(C.THINK_CLOSE_ID)
        out.append({"uuid": ex["uuid"], "prefix_ids": ids[:at], "close_index": at, "prev_id": ids[at - 1]})
    return out


def probe_sampling(seed: int, bias: dict | None, logprobs: int | None = None) -> dict:
    """SamplingParams keyword arguments of one P0 request: the §5.3 sampler, max_tokens 1, the bias or none, and
    logprobs (-1: the whole vocabulary; 0: the drawn token only). detokenize is off: P0 reads ids only, and a
    full-vocabulary log-prob row would otherwise be detokenized id by id."""
    kw = {**C.SAMPLING, "n": 1, "seed": seed, "max_tokens": 1, "detokenize": False}
    if bias:
        kw["logit_bias"] = dict(bias)
    if logprobs is not None:
        kw["logprobs"] = logprobs
    return kw

# ---------------------------------------------------------------- the replica (numpy reference; vLLM's on Kaggle)


def np_top_k_top_p(logits, k: int, p: float):
    """Numpy copy of what vLLM 0.33.0's Triton top-k/top-p kernel does on one row (topk_topp_triton.py; the kernel
    apply_top_k_top_p dispatches to whenever Triton is present, which the V2 sampler uses for seeded requests): keep
    exactly k tokens, ties at the k-th value broken by index (lowest first), then drop the lowest-probability tokens
    whose ascending cumulative probability is <= 1 - p (the largest is always kept). The kernel finds its pivots by
    bisection (at most 18 steps), so it can differ from this copy for logits within about 1e-4 of a pivot; the
    Kaggle run uses vLLM's own function, this copy is the cross-check and what the tests use."""
    import numpy as np
    x = np.array(logits, dtype=np.float64)
    n = len(x)
    out = np.full_like(x, -np.inf)
    fin = np.isfinite(x)
    idx = np.nonzero(fin)[0]
    if len(idx) == 0:
        return out
    order = idx[np.lexsort((idx, -x[idx]))]            # descending value, then ascending index
    keep = order[:min(k, len(order))] if k < n else order
    vals = x[keep]
    m = vals.max()
    probs = np.exp(vals - m)
    probs /= probs.sum()
    asc = np.argsort(probs, kind="stable")              # ascending probability
    cum = np.cumsum(probs[asc])
    drop = cum <= 1 - p
    drop[-1] = False
    kept = keep[asc[~drop]]
    out[kept] = x[kept]
    return out


def np_top_k_top_p_ties(logits, k: int, p: float):
    """vLLM 0.33.0's PyTorch reference (apply_top_k_top_p_pytorch, topk_topp_sampler.py L524-562): like
    np_top_k_top_p, but every token tied with the k-th value survives top-k. It is used only when Triton is absent;
    check-p0 requires the Triton path (see deviation 3 on why the one-entry bias needs exactly-k ties)."""
    import numpy as np
    x = np.array(logits, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    s = x[order]
    if k < len(s):
        kth = s[len(s) - k]
        s = np.where(s < kth, -np.inf, s)
    m = s.max()
    e = np.exp(s - m)
    probs = e / e.sum()
    cum = np.cumsum(probs)
    drop = cum <= 1 - p
    drop[-1] = False
    s = np.where(drop, -np.inf, s)
    out = np.full_like(x, -np.inf)
    out[order] = s
    return out


def softmax(x):
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    m = np.max(x[np.isfinite(x)])
    e = np.where(np.isfinite(x), np.exp(x - m), 0.0)
    return e / e.sum()


def tempered(raw_logprobs, bias: dict | None, temperature: float = C.SAMPLING["temperature"]):
    """(raw log-probs + bias) / T, the logits top-k/top-p sees (V2 order: bias, temperature, min_p = 0, top-k/p)."""
    import numpy as np
    x = np.array(raw_logprobs, dtype=np.float64)
    for t, b in (bias or {}).items():
        x[int(t)] += float(b)
    return x / temperature


def replica_probs(raw_logprobs, bias: dict | None, temperature: float = C.SAMPLING["temperature"],
                  top_k: int = C.SAMPLING["top_k"], top_p: float = C.SAMPLING["top_p"], topk_topp=None):
    """The sampling distribution of one request: (raw log-probs + bias) / T, top-k/top-p, softmax. `topk_topp(x,
    k, p)` returns masked logits; default np_top_k_top_p."""
    x = tempered(raw_logprobs, bias, temperature)
    return softmax((topk_topp or np_top_k_top_p)(x, top_k, top_p))


def prob_interval(raw_logprobs, bias: dict | None, target: int, delta: float = DELTA, topk_topp=None) -> tuple:
    """(lo, p, hi) for one token, conservative for any per-token noise of at most delta on the raw log-probs (row 4).
    With s = delta / T, every tempered weight w_j can move by a factor in [e^-s, e^s]. For each token that could
    enter the top k, membership of the kept set is decided at its two extreme perturbations (exact for top-k/top-p,
    which are monotone in them): favourable = it and every lower token +s, every higher or tied token -s;
    unfavourable = the reverse. K_max = tokens kept at their favourable extreme, K_min = kept at their unfavourable
    one; every kept set the noise can produce lies between them. Then
      hi = w_t e^s / (w_t e^s + sum_{K_min - t} w_j e^-s)   if t can be kept, else 0;
      lo = w_t e^-s / (w_t e^-s + sum_{K_max - t} w_j e^s)  if t is always kept, else 0."""
    import numpy as np
    f = topk_topp or np_top_k_top_p
    k, pp, T = C.SAMPLING["top_k"], C.SAMPLING["top_p"], C.SAMPLING["temperature"]
    x = tempered(raw_logprobs, bias)
    fin = np.isfinite(x)
    s = delta / T
    p = float(softmax(f(x, k, pp))[target])
    order = np.argsort(-np.where(fin, x, -np.inf), kind="stable")
    kth = x[order[min(k, int(fin.sum())) - 1]]
    cand = np.nonzero(fin & (x + 2 * s >= kth))[0]
    if target not in set(cand.tolist()):
        cand = np.append(cand, target)

    def kept_at(j: int, favourable: bool) -> bool:
        y = x.copy()
        lower = x < x[j]                       # strictly lower: tied tokens count as higher (worst case for j)
        sign = 1.0 if favourable else -1.0
        y[lower] += sign * s
        y[~lower] -= sign * s
        y[j] = x[j] + sign * s
        return bool(np.isfinite(f(y, k, pp))[j])

    # tokens with the same tempered value behave alike: decide once per distinct value
    vals = np.round(x[cand], 12)
    k_max, k_min = set(), set()
    for v in np.unique(vals):
        members = cand[vals == v]
        rep = int(target) if target in set(members.tolist()) else int(members[0])
        fav, unfav = kept_at(rep, True), kept_at(rep, False)
        if fav:
            k_max.update(int(m) for m in members)
        if unfav:
            k_min.update(int(m) for m in members)
    if target not in k_max:                    # its own extremes, if it shares a value with others
        if kept_at(int(target), True):
            k_max.add(int(target))
    if target in k_min and not kept_at(int(target), False):
        k_min.discard(int(target))
    m = np.max(x[fin])
    w = lambda ids: np.exp(x[list(ids)] - m) if ids else np.array([0.0])
    wt = float(np.exp(x[target] - m))
    others_min = [j for j in k_min if j != target]
    others_max = [j for j in k_max if j != target]
    hi = (wt * math.exp(s) / (wt * math.exp(s) + float(w(others_min).sum()) * math.exp(-s))) if target in k_max else 0.0
    lo = (wt * math.exp(-s) / (wt * math.exp(-s) + float(w(others_max).sum()) * math.exp(s))) if target in k_min else 0.0
    return min(lo, p), p, max(hi, p)


def expected_entry(raw_logprobs, bias: dict, c_ids, topk_topp=None, delta: float = DELTA) -> dict:
    """What check-p0 needs from one prefix: the close probability with the bias (and its interval), under T ln|C|
    (reported), the mass on the other ids of C with the bias, and the no-bias arm's modal token (and its interval)."""
    import numpy as np
    pb = replica_probs(raw_logprobs, bias, topk_topp=topk_topp)
    pn = replica_probs(raw_logprobs, None, topk_topp=topk_topp)
    tln = {t: C.SAMPLING["temperature"] * b for t, b in bias.items()}
    pt = replica_probs(raw_logprobs, tln, topk_topp=topk_topp)
    others = [i for i in c_ids if i != C.THINK_CLOSE_ID]
    modal = int(np.argmax(pn))
    c_lo, _, c_hi = prob_interval(raw_logprobs, bias, C.THINK_CLOSE_ID, delta, topk_topp)
    m_lo, _, m_hi = prob_interval(raw_logprobs, None, modal, delta, topk_topp)
    return {"p_close_bias": float(pb[C.THINK_CLOSE_ID]), "p_close_bias_lo": c_lo, "p_close_bias_hi": c_hi,
            "p_other_c_bias": float(pb[others].sum()) if others else 0.0,
            "p_close_nobias": float(pn[C.THINK_CLOSE_ID]), "p_c_nobias": float(pn[list(c_ids)].sum()),
            "modal_nobias": modal, "p_modal_nobias": float(pn[modal]), "p_modal_nobias_lo": m_lo,
            "p_modal_nobias_hi": m_hi, "p_close_t_ln_c": float(pt[C.THINK_CLOSE_ID]), "n_kept_bias": int((pb > 0).sum())}

# ---------------------------------------------------------------- statistics (pure, exact)


def binom_pmf(n: int, p: float):
    """Binomial(n, p) pmf over 0..n, exact via lgamma (n is at most a few hundred here)."""
    import numpy as np
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}")
    if p in (0.0, 1.0):
        out = np.zeros(n + 1)
        out[0 if p == 0.0 else n] = 1.0
        return out
    k = np.arange(n + 1)
    lg = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in k])
    return np.exp(lg + k * math.log(p) + (n - k) * math.log1p(-p))


def poisson_binomial_pmf(trials):
    """pmf of a sum of independent Binomial(n_i, p_i), trials = [(n_i, p_i), ...], by convolution."""
    import numpy as np
    pmf = np.array([1.0])
    for n, p in trials:
        pmf = np.convolve(pmf, binom_pmf(n, p))
    return pmf / pmf.sum()


def tail_le(pmf, observed: int) -> float:
    import numpy as np
    return float(np.cumsum(pmf)[min(observed, len(pmf) - 1)]) if observed >= 0 else 0.0


def tail_ge(pmf, observed: int) -> float:
    import numpy as np
    if observed <= 0:
        return 1.0
    if observed >= len(pmf):
        return 0.0
    return float(1.0 - np.cumsum(pmf)[observed - 1])


def central_ok(pmf, observed: int, alpha: float) -> dict:
    """Two-sided check against one distribution: P(X <= obs) >= alpha / 2 and P(X >= obs) >= alpha / 2."""
    import numpy as np
    lo, hi = tail_le(pmf, observed), tail_ge(pmf, observed)
    mean = float((np.arange(len(pmf)) * pmf).sum())
    return {"observed": int(observed), "expected": mean, "p_le": lo, "p_ge": hi,
            "ok": lo >= alpha / 2 and hi >= alpha / 2}


def interval_ok(trials_lo, trials_hi, observed: int, alpha: float) -> dict:
    """Two-sided check against an interval of distributions (row 4's delta tolerance): the count is too low only if
    it is in the lower alpha/2 tail even at the lo probabilities, too high only if it is in the upper alpha/2 tail
    even at the hi ones; any p in [lo, hi] that explains the count passes it."""
    pmf_hi, pmf_lo = poisson_binomial_pmf(trials_hi), poisson_binomial_pmf(trials_lo)
    p_le, p_ge = tail_le(pmf_lo, observed), tail_ge(pmf_hi, observed)
    import numpy as np
    mean = lambda pmf: float((np.arange(len(pmf)) * pmf).sum())
    return {"observed": int(observed), "expected_lo": mean(pmf_lo), "expected_hi": mean(pmf_hi), "p_le_at_lo": p_le,
            "p_ge_at_hi": p_ge, "ok": p_le >= alpha / 2 and p_ge >= alpha / 2}


def completeness_errors(draws: list[dict], expected: dict, attempt: int, n_prefixes: int = N_PREFIXES,
                        n_draws: int = N_DRAWS) -> list[str]:
    """Row 4: exactly n_prefixes x 2 arms x n_draws draws, each once, with the declared seeds, and an expected
    entry for every prefix."""
    errs = []
    want = {(i, arm, j) for i in range(n_prefixes) for arm in ARMS for j in range(n_draws)}
    got = [(d["prefix"], d["arm"], d["draw"]) for d in draws]
    if len(got) != len(set(got)):
        errs.append("a (prefix, arm, draw) appears twice")
    if set(got) != want:
        errs.append(f"draws are not the full {n_prefixes} x 2 x {n_draws} grid ({len(set(got) & want)} of {len(want)} "
                    f"present, {len(set(got) - want)} unexpected)")
    bad_seed = [d for d in draws if (d["prefix"], d["arm"], d["draw"]) in want
                and d["seed"] != draw_seed(attempt, d["arm"], d["prefix"], d["draw"])]
    if bad_seed:
        errs.append(f"{len(bad_seed)} draws do not use the declared seed of attempt {attempt}")
    if set(expected) != {str(i) for i in range(n_prefixes)}:
        errs.append("expected.json does not hold exactly one entry per prefix")
    return errs


def m3(draws: list[dict], expected: dict, c_ids, manifest_sha: str | None, *, attempt: int = 0,
       n_prefixes: int = N_PREFIXES, n_draws: int = N_DRAWS, delta: float = DELTA) -> dict:
    """Row 4's M3, the P0 part of M2, the completeness and the delta checks, from P0's draws and expected values."""
    errs = completeness_errors(draws, expected, attempt, n_prefixes, n_draws)
    if errs:
        return {"pass": False, "errors": errs}
    c_other = set(c_ids) - {C.THINK_CLOSE_ID}
    prefixes = list(range(n_prefixes))
    by = {(i, arm): [d for d in draws if d["prefix"] == i and d["arm"] == arm] for i in prefixes for arm in ARMS}
    rep = {}
    bad_sha = [d for d in draws if d["logit_bias_sha256"] != (manifest_sha if d["arm"] == "bias" else None)]
    if bad_sha:
        errs.append(f"M2: {len(bad_sha)} draws carry the wrong logit_bias_sha256")
    deltas = [abs(d["delta_logprob"]) for d in draws if d.get("delta_logprob") is not None]
    rep["delta"] = {"max_abs": max(deltas) if deltas else None, "n": len(deltas), "tolerance": delta}
    if len(deltas) != len(draws):
        errs.append(f"delta check: {len(draws) - len(deltas)} draws carry no own log-prob")
    elif max(deltas) > delta:
        errs.append(f"delta check: a draw's own raw log-prob differs by {max(deltas):.4f} > {delta} from the "
                    f"replica's pass, so the intervals do not hold (a mechanics failure; investigate)")
    other = sum(d["token_id"] in c_other for d in draws if d["arm"] == "bias")
    pmf_other = poisson_binomial_pmf([(n_draws, min(1.0, expected[str(i)]["p_other_c_bias"])) for i in prefixes])
    rep["i_other_c_drawn"] = {"observed": other, "p_ge": tail_ge(pmf_other, other)}
    if tail_ge(pmf_other, other) < ALPHA_POOLED:
        errs.append(f"M3 (i): {other} with-bias draws are other ids of C, more than the replica allows")
    alpha_prefix = ALPHA_FAMILY / n_prefixes
    for arm, tok_of, key, label in (
            ("bias", lambda i: C.THINK_CLOSE_ID, "p_close_bias", "close (with bias)"),
            ("nobias", lambda i: expected[str(i)]["modal_nobias"], "p_modal_nobias",
             "negative control (no bias, modal token)")):
        counts = {i: sum(d["token_id"] == tok_of(i) for d in by[(i, arm)]) for i in prefixes}
        lo = {i: expected[str(i)][key + "_lo"] for i in prefixes}
        hi = {i: expected[str(i)][key + "_hi"] for i in prefixes}
        pooled = interval_ok([(n_draws, lo[i]) for i in prefixes], [(n_draws, hi[i]) for i in prefixes],
                             sum(counts.values()), ALPHA_POOLED)
        per = {i: interval_ok([(n_draws, lo[i])], [(n_draws, hi[i])], counts[i], alpha_prefix) for i in prefixes}
        out_of = sorted(i for i, v in per.items() if not v["ok"])
        rep[arm] = {"what": label, "pooled": pooled, "prefixes_outside": out_of, "alpha_prefix": alpha_prefix}
        if not pooled["ok"]:
            errs.append(f"M3 (ii) {label}: pooled count {pooled['observed']} outside the central 99.9% "
                        f"(expected {pooled['expected_lo']:.1f}-{pooled['expected_hi']:.1f})")
        if out_of:
            errs.append(f"M3 (iii) {label}: prefixes {out_of} outside their binomial interval")
    nb = [d for d in draws if d["arm"] == "nobias"]
    bb = [d for d in draws if d["arm"] == "bias"]
    rep["reported"] = {
        "nobias_c_ids_drawn": sum(d["token_id"] in set(c_ids) for d in nb),
        "pooled_close_rate_bias": sum(d["token_id"] == C.THINK_CLOSE_ID for d in bb) / len(bb),
        "predicted_pooled_close_rate_bias": statistics.fmean(expected[str(i)]["p_close_bias"] for i in prefixes),
        "predicted_pooled_close_rate_t_ln_c": statistics.fmean(expected[str(i)]["p_close_t_ln_c"] for i in prefixes),
        "median_predicted_close_bias": statistics.median(expected[str(i)]["p_close_bias"] for i in prefixes)}
    return {"pass": not errs, "errors": errs, "prefixes": n_prefixes, **rep}

# ---------------------------------------------------------------- P1 (M2 rest, M4) and T_C (pure)


def p1_coverage_errors(rows_by_run: dict[str, list[dict]], dev_ids: list[str]) -> list[str]:
    """P1 covers DEV 1-50 exactly: N1k-s0 at samples {0} or {0, 1, 2, 3}; B0z and B0 at {0, 1, 2, 3}."""
    errs = []
    for run_id in P1_RUNS:
        rows = rows_by_run.get(run_id) or []
        keys = [(r["unique_id"], r["sample_idx"]) for r in rows]
        ok = any(set(keys) == {(u, j) for u in dev_ids for j in s} and len(keys) == len(set(keys))
                 for s in P1_SAMPLES[run_id])
        if not ok:
            errs.append(f"P1 {run_id}: rows are not DEV 1-{len(dev_ids)} at samples "
                        f"{' or '.join(str(sorted(s)) for s in P1_SAMPLES[run_id])}")
    return errs


def m4(rows_by_run: dict[str, list[dict]], c_ids, manifest_sha: str | None, dev_ids: list[str] | None = None) -> dict:
    """Row 4's M4 on P1's raw DEV rows, plus the P1 part of M2 and, with dev_ids, P1's coverage."""
    c_other = set(c_ids) - {C.THINK_CLOSE_ID}
    errs = p1_coverage_errors(rows_by_run, dev_ids) if dev_ids is not None else []
    rep = {}
    for run_id, rows in rows_by_run.items():
        rows = [C.with_legacy_nulls(r) for r in rows]
        sha_bad = [r for r in rows if r["logit_bias_sha256"] != manifest_sha]
        mismatch = [r for r in rows if r["output_token_ids"].count(C.THINK_CLOSE_ID)
                    != r["output_text"].count("</think>") and C.THINK_CLOSE_ID in r["output_token_ids"]]
        other = [r for r in rows if c_other & set(r["output_token_ids"])]
        closed = sum(C.THINK_CLOSE_ID in r["output_token_ids"] for r in rows)
        rep[run_id] = {"outputs": len(rows), "closed": closed, "sha_mismatch": len(sha_bad),
                       "ids_text_mismatch": len(mismatch), "other_c_outputs": len(other),
                       "hit_limit": sum(r["finish_reason"] == "length" for r in rows),
                       "mean_len": statistics.fmean(r["n_gen_tokens"] for r in rows) if rows else None,
                       "median_len": statistics.median(r["n_gen_tokens"] for r in rows) if rows else None}
        if sha_bad:
            errs.append(f"M2 {run_id}: {len(sha_bad)} rows with logit_bias_sha256 != manifest")
        if mismatch:
            errs.append(f"M4 (a) {run_id}: {len(mismatch)} outputs whose 151668 count differs from '</think>' count")
        if other:
            errs.append(f"M4 (b) {run_id}: {len(other)} outputs contain another id of C")
    student = rep.get(STUDENT)
    if not student or student["closed"] == 0:
        errs.append("M4 (c): no N1k-s0 output contains 151668 (the bias is not active after the first step?)")
    return {"pass": not errs, "errors": errs, "runs": rep}


def tc_from_logprobs(rows: list[dict], n_class: int) -> dict:
    """T_C (row 3, reported): |C| x p(151668) at the gold close position of each teacher-forced target, from a
    results/raw/logprobs/<tag>.jsonl file (logprob_vllm.py or logprob_ref.py)."""
    vals = []
    for r in rows:
        tgt = r["target_ids"]
        if tgt.count(C.THINK_CLOSE_ID) != 1:
            raise ValueError(f"{r['uuid']}: target holds {tgt.count(C.THINK_CLOSE_ID)} ids 151668")
        vals.append(n_class * math.exp(r["logprobs"][tgt.index(C.THINK_CLOSE_ID)]))
    if len(vals) != N_PREFIXES:
        raise ValueError(f"{len(vals)} logprob rows; T_C is defined on DEV targets 1-{N_PREFIXES} (row 3)")
    return {"n": len(vals), "T_C_median": statistics.median(vals), "min": min(vals), "max": max(vals),
            "below_0.5": sum(v < 0.5 for v in vals), "adapter_sha256": rows[0].get("adapter_sha256"),
            "dtype": rows[0].get("dtype"), "engine": rows[0].get("engine")}

# ---------------------------------------------------------------- the P0 loop (engine-agnostic) and its Kaggle run


def probe_loop(prefixes: list[dict], *, attempt: int, n_draws: int, bias: dict, c_ids, vocab: int, generate_prefix,
               topk_topp=None, delta: float = DELTA, log=print):
    """P0's loop. Per prefix, generate_prefix(prefix_ids, [kw, ...]) runs every request of that prefix in ONE engine
    call and returns, per request, {token_id, logit_bias_sha256 (of the submitted object), seed, token_logprob (raw,
    of the drawn token, from that request's own pass), full (raw log-probs {id: lp} or None)}. Request 0 is the
    full-log-prob request. Returns (draws, expected, raw log-probs [n_prefixes, vocab])."""
    import numpy as np
    if len(prefixes) > N_PREFIXES or not 1 <= n_draws <= N_DRAWS:
        raise ValueError(f"at most {N_PREFIXES} prefixes and 1..{N_DRAWS} draws")
    draws, expected = [], {}
    raw_all = np.full((len(prefixes), vocab), -np.inf, dtype=np.float32)
    for i, pf in enumerate(prefixes):
        kws = [probe_sampling(logits_seed(attempt, i), None, logprobs=-1)]
        arms = [None]
        for arm in ARMS:
            for j in range(n_draws):
                kws.append(probe_sampling(draw_seed(attempt, arm, i, j), bias if arm == "bias" else None, logprobs=0))
                arms.append((arm, j))
        got = generate_prefix(pf["prefix_ids"], kws)
        if len(got) != len(kws):
            raise ValueError(f"prefix {i}: {len(got)} results for {len(kws)} requests")
        full = got[0].get("full")
        if not full:
            raise ValueError(f"prefix {i}: the full-log-prob request returned no log-probs")
        for tid, v in full.items():
            raw_all[i, int(tid)] = float(v)
        for aj, kw, g in zip(arms[1:], kws[1:], got[1:]):
            arm, j = aj
            if g["seed"] != kw["seed"]:
                raise ValueError(f"prefix {i} {arm} draw {j}: the engine ran seed {g['seed']}, not {kw['seed']}")
            tok = int(g["token_id"])
            own = g.get("token_logprob")
            ref = float(raw_all[i, tok])
            draws.append({"prefix": i, "uuid": pf["uuid"], "arm": arm, "draw": j, "seed": g["seed"], "token_id": tok,
                          "logit_bias_sha256": g["logit_bias_sha256"], "token_logprob": own,
                          "delta_logprob": None if own is None or not math.isfinite(ref) else float(own) - ref})
        ex = expected_entry(raw_all[i], bias, c_ids, topk_topp=topk_topp, delta=delta)
        # the numpy cross-check is redone by check-p0 on the Mac from raw_logprobs.npy, not on Kaggle quota
        expected[str(i)] = {**ex, "uuid": pf["uuid"], "close_index": pf["close_index"], "prev_id": pf["prev_id"],
                            "n_logprob_entries": len(full)}
        drawn = sum(d["token_id"] == C.THINK_CLOSE_ID for d in draws if d["prefix"] == i and d["arm"] == "bias")
        log(f"P0 prefix {i + 1}/{len(prefixes)}: expected close {ex['p_close_bias']:.3f} "
            f"[{ex['p_close_bias_lo']:.3f}, {ex['p_close_bias_hi']:.3f}], drawn {drawn}/{n_draws}", flush=True)
    return draws, expected, raw_all


def sibling_attempts(parent: Path, exclude: Path | None = None) -> dict[int, str]:
    """{attempt: dir name} of the P0 directories next to each other (their meta.json)."""
    out = {}
    for d in sorted(Path(parent).glob("*/meta.json")):
        if exclude is not None and d.parent.resolve() == Path(exclude).resolve():
            continue
        out[json.loads(d.read_text()).get("attempt")] = d.parent.name
    return out


def run_probe(a) -> dict:
    """P0 on one T4. Writes draws.jsonl, expected.json, raw_logprobs.npy and meta.json under
    <results>/raw/close_probe/<tag>/."""
    parent = Path(a.results_root) / PROBE_DIR
    out_dir = parent / a.tag
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"{out_dir} is not empty: one directory per attempt")
    used = sibling_attempts(parent) if parent.exists() else {}
    if a.attempt in used:
        raise ValueError(f"attempt {a.attempt} already ran ({used[a.attempt]}): a re-run uses the next attempt number")
    from eval import engines as E
    from eval import logprob_vllm as LV
    entry = C.think_tie_entry(*C.model_for("student"))
    bias = C.logit_bias_for("student")
    if not bias:
        raise ValueError("no bias for the base (singleton class or a withdrawn rule): there is nothing to probe")
    want_sha = C.expected_adapter_sha256(C.get_run(STUDENT))
    sha = LR.adapter_sha256(a.adapter_dir, want_sha)                  # the N1k-s0 adapter of its run config
    prefixes = close_prefixes(LR.encode_rows(C.load_tokenizer("base"),
                                             LR.dev_rows(N_PREFIXES, a.data_root, a.hashes)))
    tee = E.install_stdout_tee()
    os.environ.update(C.ENGINE_ENV)
    import numpy as np
    import torch
    import vllm
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.lora.request import LoRARequest
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p

    kw_llm = {**LV.engine_kwargs("half", True, a.gpu_memory_utilization, enforce_eager=a.enforce_eager),
              "max_logprobs": -1}
    llm = LLM(**kw_llm)
    C.check_base_tokenizer(llm.get_tokenizer())
    lora = LoRARequest("adapter", 1, str(a.adapter_dir))
    vocab = llm.llm_engine.model_config.get_vocab_size()
    dev = torch.device("cuda")
    k_t = torch.tensor([C.SAMPLING["top_k"]], dtype=torch.int32, device=dev)
    p_t = torch.tensor([C.SAMPLING["top_p"]], dtype=torch.float32, device=dev)

    def vllm_topk_topp(x, k, p):
        t = torch.tensor(np.asarray(x, dtype=np.float32), device=dev).unsqueeze(0)
        return apply_top_k_top_p(t, k_t, p_t, has_topp_only_rows=False)[0].double().cpu().numpy()

    def generate_prefix(prefix_ids, kws):
        sps = [SamplingParams(**kw) for kw in kws]          # one object per request
        prompt = TokensPrompt(prompt_token_ids=prefix_ids)
        # the full-log-prob request runs alone: V2 sizes the log-prob output of a whole batch by its widest request,
        # so batching it with the draws would give every draw a full-vocabulary row. The draws then hit its cached
        # prefix; the delta check bounds the difference between the two batch layouts.
        outs = (llm.generate([prompt], sps[:1], use_tqdm=False, lora_request=lora)
                + llm.generate([prompt] * (len(sps) - 1), sps[1:], use_tqdm=False, lora_request=lora))
        res = []
        for sp, o in zip(sps, outs):
            c = o.outputs[0]
            tok = int(c.token_ids[0])
            lp0 = c.logprobs[0] if c.logprobs else {}
            v = lp0.get(tok)
            res.append({"token_id": tok, "logit_bias_sha256": C.bias_sha256(getattr(sp, "logit_bias", None)),
                        "seed": sp.seed, "token_logprob": None if v is None else float(getattr(v, "logprob", v)),
                        "full": ({int(t): float(getattr(x, "logprob", x)) for t, x in lp0.items()}
                                 if sp.logprobs == -1 else None)})
        return res

    draws, expected, raw_all = probe_loop(prefixes, attempt=a.attempt, n_draws=N_DRAWS, bias=bias, c_ids=entry["ids"],
                                          vocab=vocab, generate_prefix=generate_prefix, topk_topp=vllm_topk_topp)
    out_dir.mkdir(parents=True, exist_ok=True)
    C.write_jsonl(out_dir / "draws.jsonl", draws)
    (out_dir / "expected.json").write_text(json.dumps(expected, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    np.save(out_dir / "raw_logprobs.npy", raw_all)
    from vllm.triton_utils import HAS_TRITON
    sched = llm.llm_engine.vllm_config.scheduler_config
    info = {"tag": a.tag, "attempt": a.attempt, "n_prefixes": len(prefixes), "draws_per_arm": N_DRAWS,
            "has_triton": bool(HAS_TRITON), "max_num_seqs": getattr(sched, "max_num_seqs", None),
            "max_num_batched_tokens": getattr(sched, "max_num_batched_tokens", None),
            "raw_logprobs_sha256": C.sha256_file(out_dir / "raw_logprobs.npy"),
            "delta": DELTA, "adapter_sha256": sha, "bias": {str(k): v for k, v in bias.items()},
            "logit_bias_sha256": C.logit_bias_sha256_for("student"), "ids_sha256": entry["ids_sha256"],
            "manifest_sha256": C.sha256_file(C.THINK_TIE), "manifest_status": C.think_tie_status(),
            "engine": f"vllm=={vllm.__version__}", "device": torch.cuda.get_device_name(0), "llm_kwargs": kw_llm,
            "vocab_size": vocab, "model_runner": E.model_runner(tee.kept),
            "seeds": "draw 10000(a+1)+5000[nobias]+100i+j; full log-probs 1000000+10000a+i", "finished": C.utc_now()}
    (out_dir / "meta.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return info


def check_p0_dir(d: Path) -> dict:
    """check-p0: meta.json says what ran (the declared 50 x 100, the N1k-s0 adapter, the manifest now in use, a
    unique attempt number), then M2 / M3 on its files."""
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    errs = []
    if meta.get("n_prefixes") != N_PREFIXES or meta.get("draws_per_arm") != N_DRAWS or meta.get("delta") != DELTA:
        errs.append(f"meta: {meta.get('n_prefixes')} prefixes x {meta.get('draws_per_arm')} draws, delta "
                    f"{meta.get('delta')}; row 4 declares {N_PREFIXES} x {N_DRAWS}, delta {DELTA}")
    if meta.get("adapter_sha256") != C.expected_adapter_sha256(C.get_run(STUDENT)):
        errs.append("meta: the adapter is not N1k-s0's (configs/runs/N1k-s0.yaml)")
    entry_now = C.think_tie_entry(*C.model_for("student"))
    if meta.get("ids_sha256") != entry_now["ids_sha256"] or meta.get("logit_bias_sha256") != entry_now["logit_bias_sha256"]:
        errs.append("meta: P0 ran with another tie class or bias than this checkout's manifest entry")
    if meta.get("model_runner") != "V2" or meta.get("has_triton") is not True:
        errs.append(f"meta: runner {meta.get('model_runner')!r}, Triton {meta.get('has_triton')!r}; the replica and "
                    f"the one-entry argument assume the V2 runner's Triton top-k/top-p (deviation 3)")
    npy = d / "raw_logprobs.npy"
    if not npy.exists() or C.sha256_file(npy) != meta.get("raw_logprobs_sha256"):
        errs.append("meta: raw_logprobs.npy is missing or not the file the run wrote")
    dup = sibling_attempts(d.parent, exclude=d).get(meta.get("attempt"))
    if dup:
        errs.append(f"meta: attempt {meta.get('attempt')} also ran as {dup}")
    entry = C.think_tie_entry(*C.model_for("student"))
    res = m3(C.read_jsonl(d / "draws.jsonl"), json.loads((d / "expected.json").read_text(encoding="utf-8")),
             entry["ids"], C.logit_bias_sha256_for("student"), attempt=meta.get("attempt", -1))
    res["errors"] = errs + res["errors"]
    res["pass"] = not res["errors"]
    if npy.exists():                                    # reported: the numpy copy of the kernel from the same logits
        import numpy as np
        raw = np.load(npy)
        exp = json.loads((d / "expected.json").read_text(encoding="utf-8"))
        bias = C.logit_bias_for("student") or {C.THINK_CLOSE_ID: 0.0}
        diffs = [abs(expected_entry(raw[i], bias, entry["ids"])["p_close_bias"] - exp[str(i)]["p_close_bias"])
                 for i in range(min(len(raw), len(exp)))]
        res["numpy_vs_kernel_max_abs_diff"] = max(diffs) if diffs else None
    res["meta"] = {k: meta.get(k) for k in ("tag", "attempt", "model_runner", "engine", "device", "finished")}
    return res

# ---------------------------------------------------------------- CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="P0 on a Kaggle T4 (vLLM)")
    r.add_argument("--tag", required=True)
    r.add_argument("--adapter-dir", required=True, type=Path, help="the N1k-s0 adapter (sha256 from its run config)")
    r.add_argument("--attempt", type=int, default=0, help="0, then 1 for the one re-run row 4 allows, ...")
    r.add_argument("--gpu-memory-utilization", type=float)
    r.add_argument("--enforce-eager", action="store_true")
    p0 = sub.add_parser("check-p0", help="M2 / M3 from a P0 directory")
    p0.add_argument("--dir", required=True, type=Path)
    p1 = sub.add_parser("check-p1", help="M2 / M4 and coverage from P1's results root")
    p1.add_argument("--results-root", required=True, type=Path)
    tc = sub.add_parser("tc", help="T_C from a teacher-forced logprob file")
    tc.add_argument("--logprobs", required=True, type=Path)
    for p in (r, p1):
        p.add_argument("--data-root", type=Path, default=C.DATA)
        p.add_argument("--hashes", type=Path, default=C.HASHES)
    r.add_argument("--results-root", type=Path, default=C.RESULTS)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "run":
            print(json.dumps(run_probe(a), indent=2))
            res = check_p0_dir(Path(a.results_root) / PROBE_DIR / a.tag)
        elif a.cmd == "check-p0":
            res = check_p0_dir(a.dir)
        elif a.cmd == "check-p1":
            entry = C.think_tie_entry(*C.model_for("student"))
            dev_ids = [p.unique_id for p in C.load_problems("dev", a.data_root, a.hashes)[:N_PREFIXES]]
            rows = {r: C.read_raw(r, "dev", a.results_root) for r in P1_RUNS}
            res = m4(rows, entry["ids"], C.logit_bias_sha256_for("student"), dev_ids)
        else:
            entry = C.think_tie_entry(*C.model_for("student"))
            res = tc_from_logprobs(C.read_jsonl(a.logprobs), entry["n_class"])
        print(json.dumps(res, indent=2))
        return 0 if res.get("pass", True) else 1
    except ValueError as e:
        sys.exit(f"close_probe.py: {e}")


if __name__ == "__main__":
    sys.exit(main())
