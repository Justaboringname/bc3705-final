"""Pre-registered statistical analysis of the MATH-500 scores (protocol §1.4, §6.1, §6.4, §7.1-7.10, §9.4 step 7).

Reads only `results/scores/` and `results/summary/teacher_markers.json` (§11 step 4), plus the pinned MATH-500
file for the problem order, levels and subjects, and `manifests/hard_stats.json` for which H run exists (change 25).
Writes every table to `results/summary/`:

  python analysis/stats.py [--k K] [--subset {all,math250}] [--results-root results] [--data-root data]
                           [--hashes manifests/hashes.json] [--manifests manifests] [--teacher PATH] [--out-dir DIR]

It refuses to run before the single scoring pass (`results/scores/single_pass.json`, §8), and takes the cut runs,
k and the subset from that file (`--k` and `--subset` must agree with it).

Bit-exactness ("scoring and statistics are bit-exact", §11):
- Everything a verdict depends on is computed with integers. A per-problem score is a count of correct samples
  c(r, i) out of k (§6.1). A contrast is an integer combination of counts with one common denominator. So the
  sign-flip ties, the TOST tail counts, the signs of D, the 0.8 accuracy crossing and the "0 or opposite sign"
  rule of §6.4 are exact. Floats appear only in reported values, CLT SEs, the normal tails of the seed-inflated
  check (§7.6) and the style markers.
- The two random matrices are drawn once each, from a fresh generator, and shared by every run, contrast and
  marker:
    bootstrap  numpy.random.default_rng(3705).integers(0, n, size=(10_000, n))          (§7.2)
    sign-flip  numpy.random.default_rng(3706).integers(0, 2, size=(10_000, n)) * 2 - 1  (§7.3)
  Their sha256 values (int64 little-endian bytes) are pinned below for numpy 2.4.6, the version in
  prep/requirements-prep.lock (§3.6). A different stream stops the CLI.
- Percentile intervals use `numpy.percentile(..., method="linear")`, numpy's default.

Choices the protocol leaves open are listed in the stats builder's report ("Protocol questions") and marked
"Protocol question" in the docstrings below.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

# ---------------------------------------------------------------- constants (§7.2-7.8, §6.4)

N_BOOT = 10_000                 # §7.2
BOOT_SEED = 3705                # §7.2
N_FLIP = 10_000                 # §7.3
FLIP_SEED = 3706                # §7.3
ALPHA = 0.05                    # §7.4 family-wise
HOLM_M = 4                      # §7.4, fixed
FAMILY = ("P1", "P2", "P4", "P5")
PERCENTILE_METHOD = "linear"
CI95 = (2.5, 97.5)              # percentiles of the 95% interval
CI90 = (5.0, 95.0)              # §7.8 "no difference" statements
Z975 = NormalDist().inv_cdf(0.975)
Z80 = NormalDist().inv_cdf(0.80)
MDD_FACTOR = Z975 + Z80         # 2.8016: α = 0.05 two-sided, power 0.8, Miller Eq. 10 as in §5.7 and §7.5

P3_MARKERS = ("length", "reflection_rate")                      # §6.2: the two markers in P3
DESCRIPTIVE_MARKERS = ("length", "reflection_rate", "hit_limit", "boxed", "think_closed", "rep4", "reflection_rate_li")
# read on finish_reason == "stop" outputs only: the P3 markers (§6.2) and the Li keyword-bank variant of the reflection
# rate, which is reported next to R1 the same way (§6.2 "secondary, descriptive variant"; never in P3)
STOP_ONLY_MARKERS = P3_MARKERS + ("reflection_rate_li",)
P3_GRID = (100, 300, 1000)                                      # §6.4
NEVER = 10 ** 9                 # "> 1,000": a marker that never crosses
ACC_CROSS = Fraction(4, 5)      # §6.4: a'(N) >= 0.8
MARKER_BAND = (0.8, 1.2)        # §6.4: m'(N) in [0.8, 1.2]; above 1.2 is "overshoot"
READING_BAND = (0.5, 1.2)       # §7.8 "format before skill"
P3_STABILITY = Fraction(4, 5)   # §7.8: in >= 80% of bootstrap replicates
NO_DIFF_POINTS = 3.0            # §7.8: 90% interval inside ±3 points
SEED_C = {"P2": Fraction(1), "P4": Fraction(2), "P5_u": Fraction(13, 9), "P5_l": Fraction(25, 9)}   # §7.6

QWEN_BASE_MATH = 54.10          # §7.9: Qwen report, "MATH (4-shot, CoT)", prompt unspecified
QWEN_REF_MATH500 = 97.0         # §7.9: Qwen3 report Table 17, Qwen3-4B thinking, its own prompt and 32,768 setup

NUMPY_VALIDATED = "2.4.6"
PINNED_SHA256 = {
    ("bootstrap", 500): "b93f9fd51a1fca7ba06aac63c5185a876ac0f717d2a0220733f603eac63db117",
    ("bootstrap", 250): "1fcd0080d011daff27c238b002238c2a1c10f0a9e947ddf04fc7a33b89a20fad",
    ("bootstrap", 100): "d5816d1d9567f5c6fddbbc45d0b4057d710fa7b51b16e221920429044ac3a573",
    ("signflip", 500): "e619f0c19d4e737e781e84a1b31fdfc180949885e598ddf3c2f70d308bb7a662",
    ("signflip", 250): "3b3ed59b544eb7305cadf110f49efd2cfe78962e46338a2940ab0d6e49bb4ff1",
}

# verdicts (§7.8) and the two non-verdict outcomes
SUPPORTED, REFUTED, INCONCLUSIVE = "supported", "refuted", "inconclusive"
NOT_READ = "not read"           # P3 and P5 when P2 is not supported (§7.4 item 3)
NOT_TESTED = "not tested"       # P4 when E1 is cut (§9.4 step 5); P3 when both markers are dropped (§6.4)
NOT_APPLICABLE = "not applicable"

# ---------------------------------------------------------------- run names (§2)

B0, B0Z = "B0", "B0z"
N100, N100_S1, N100_D1 = "N100-s0", "N100-s1", "N100-d1"
N300, N300_S1 = "N300-s0", "N300-s1"
N1K, E1, C1K, N3K = "N1k-s0", "E1-s0", "C1k-s0", "N3k-s0"
H1K, H300 = C.H_RUNS                                         # change 25: one run, named by its size
H_BASELINE = {H1K: N1K, H300: N300}                          # the random-problem run of the same size
REQUIRED_RUNS = (B0, B0Z, N100, N100_S1, N300, N1K, C1K)   # never cut (§9.4), and B0z (Protocol question 12)
CUTTABLE_RUNS = tuple(C.CUT_ORDER)                           # N100-d1, N300-s1, N3k-s0, H1k-s0 (or H300-s0), E1-s0


def h_run_of(names) -> str:
    """The H run a single pass names (scored or cut): H300-s0 if it appears, else H1k-s0 (change 25)."""
    return H300 if H300 in names else H1K


def cuttable_runs(names, h_rule: str | None = None) -> tuple[str, ...]:
    """CUTTABLE_RUNS with the H place filled by the H run this pass names. When no H run exists (h_rule C.H_NO_RUN:
    fewer than 300 failed problems; C.H_UNDECIDED: the rule was never applied) the place is left out."""
    if not C.h_exists(h_rule):
        return tuple(r for r in CUTTABLE_RUNS if r != C.H_SLOT)
    h = h_run_of(names)
    return tuple(h if r == C.H_SLOT else r for r in CUTTABLE_RUNS)
GRID_S0 = {100: N100, 300: N300, 1000: N1K}
BONUS_RUNS = ("S1k-s0", "N1k-ep1", "N1k-ep2")
REFERENCE_RUNS = ("B0m", "Ref", "Ref@8k")
RERUN = "N1k-s0-rerun"
B0_SAMPLE0 = "B0[sample 0]"     # B0's sample 0 (E0, seed 0) on anchor-100, the "B0-original" of §5.9
N1K_SAMPLE0 = "N1k-s0[sample 0]"

# ---------------------------------------------------------------- the two random matrices (§7.2, §7.3)


def bootstrap_indices(n: int) -> np.ndarray:
    """§7.2: 10,000 vectors of n problem indices drawn with replacement from a fresh
    numpy.random.default_rng(3705), as one (10,000, n) int64 matrix shared by every run, contrast and marker."""
    if n < 1:
        raise ValueError("bootstrap needs at least one problem")
    return np.random.default_rng(BOOT_SEED).integers(0, n, size=(N_BOOT, n))


def flip_signs(n: int) -> np.ndarray:
    """§7.3: the sign of each d(i) flipped independently with probability 1/2, 10,000 times, seed 3706:
    a (10,000, n) matrix of +1 / -1 from a fresh numpy.random.default_rng(3706)."""
    if n < 1:
        raise ValueError("sign-flip needs at least one problem")
    return np.random.default_rng(FLIP_SEED).integers(0, 2, size=(N_FLIP, n)) * 2 - 1


def matrix_sha256(m: np.ndarray) -> str:
    """sha256 of the matrix as little-endian int64 bytes in C order."""
    return hashlib.sha256(np.ascontiguousarray(m, dtype="<i8").tobytes()).hexdigest()


def check_pinned(kind: str, m: np.ndarray) -> str:
    """Raise if a matrix whose sha256 is pinned (n = 500, 250, 100) differs from the pin: a different numpy
    stream would be a different pre-registered statistic (§3.6). Returns the sha256."""
    sha = matrix_sha256(m)
    want = PINNED_SHA256.get((kind, m.shape[1]))
    if want is not None and sha != want:
        raise ValueError(f"{kind} matrix for n = {m.shape[1]} has sha256 {sha}, pinned {want} (validated on numpy "
                         f"{NUMPY_VALIDATED}; this is numpy {np.__version__}). Use the prep lock's numpy (§3.6).")
    return sha

# ---------------------------------------------------------------- per-problem scores (§6.1, §7.1)


def per_problem_counts(rows: list[dict], ids: list[str], k: int, field: str = "correct") -> np.ndarray:
    """c(r, i) = number of correct samples among sample_idx < k for each problem in `ids`, in that order (§6.1:
    s(r, i) = c(r, i) / k). Rows with sample_idx >= k (k lowered after generation, §5.7) and rows of problems
    outside `ids` (MATH-250, §9.4 step 7) are ignored. Every (id, j < k) must have exactly one row.
    `field` is "correct" (primary) or "correct_strict" (§5.6 strict variant)."""
    if not isinstance(k, int) or k < 1:
        raise ValueError(f"k must be a positive int, got {k!r}")
    pos = {u: i for i, u in enumerate(ids)}
    if len(pos) != len(ids):
        raise ValueError("duplicate problem ids")
    counts = np.zeros(len(ids), dtype=np.int64)
    seen: set[tuple[str, int]] = set()
    for r in rows:
        j, u = r["sample_idx"], r["unique_id"]
        if not isinstance(j, int) or isinstance(j, bool) or j < 0:
            raise ValueError(f"bad sample_idx {j!r}")
        if j >= k or u not in pos:
            continue
        if (u, j) in seen:
            raise ValueError(f"{r.get('run_id')}: duplicate row ({u}, {j})")
        seen.add((u, j))
        v = r[field]
        if v not in (0, 1) or isinstance(v, bool):
            raise ValueError(f"{r.get('run_id')}: {field} must be 0 or 1, got {v!r}")
        counts[pos[u]] += v
    if len(seen) != len(ids) * k:
        raise ValueError(f"{rows[0].get('run_id') if rows else '?'}: {len(ids) * k - len(seen)} of "
                         f"{len(ids) * k} (unique_id, sample_idx < {k}) rows missing")
    return counts


def sessions_of(rows: list[dict], ids: list[str], k: int) -> set[str]:
    """The session_ids of the rows that enter the analysis (§5.11)."""
    want = set(ids)
    return {r["session_id"] for r in rows if r["unique_id"] in want and r["sample_idx"] < k}


class Scores:
    """Correct counts c(r, i) of several runs on one problem set, with the shared bootstrap and sign matrices.
    Each run has its own k (core runs share the core k; B0m, Ref, anchors and bonus runs may use k = 1)."""

    def __init__(self, counts: dict[str, np.ndarray], ks: dict[str, int], idx: np.ndarray,
                 signs: np.ndarray | None = None):
        self.n = idx.shape[1]
        for r, c in counts.items():
            if c.shape != (self.n,) or c.dtype != np.int64:
                raise ValueError(f"{r}: counts must be int64 of length {self.n}")
            if ks[r] < 1 or c.min(initial=0) < 0 or c.max(initial=0) > ks[r]:
                raise ValueError(f"{r}: counts outside 0..k")
        if signs is not None and signs.shape[1] != self.n:
            raise ValueError("sign matrix and bootstrap matrix have different n")
        self.counts, self.ks, self.idx, self.signs = counts, ks, idx, signs
        self._boot: dict[str, np.ndarray] = {}

    def has(self, run: str) -> bool:
        return run in self.counts

    def scores(self, run: str) -> np.ndarray:
        """s(r, i) as floats (§6.1)."""
        return self.counts[run] / self.ks[run]

    def acc(self, run: str) -> float:
        """Acc(r) as a proportion (§6.1)."""
        return int(self.counts[run].sum()) / (self.n * self.ks[run])

    def total(self, run: str) -> int:
        return int(self.counts[run].sum())

    def boot_sum(self, run: str) -> np.ndarray:
        """Σ over each bootstrap vector of c(r, i): exact int64, one value per replicate."""
        if run not in self._boot:
            self._boot[run] = self.counts[run][self.idx].sum(axis=1)
        return self._boot[run]

# ---------------------------------------------------------------- contrasts (§7.1-7.3)


@dataclass(frozen=True)
class Contrast:
    """A per-problem linear contrast Σ_r w_r · s(r, i) / q with integer weights. D(A, B) is ((A, 1), (B, -1)), q = 1;
    the P5 contrasts are u = (2 N1k - 3 C1k + B0) / 3 and l = (4 N1k - 3 C1k - B0) / 3 (§7.3)."""
    name: str
    weights: tuple[tuple[str, int], ...]
    q: int = 1


def D(a: str, b: str, name: str | None = None) -> Contrast:
    """D(A, B): the paired accuracy difference A - B (§7.1)."""
    return Contrast(name or f"D({a}, {b})", ((a, 1), (b, -1)))


P5_U = Contrast("u", ((N1K, 2), (C1K, -3), (B0, 1)), 3)
P5_L = Contrast("l", ((N1K, 4), (C1K, -3), (B0, -1)), 3)


def contrast_ints(sc: Scores, c: Contrast) -> tuple[np.ndarray, np.ndarray, int]:
    """(x, bootstrap sums, scale): the contrast value of problem i is x[i] / scale, with x an int64 vector, and
    the bootstrap sums are Σ over each bootstrap vector of x, computed as integer combinations of the per-run
    sums. Runs with different k are put on their least common multiple."""
    L = math.lcm(*(sc.ks[r] for r, _ in c.weights))
    x = np.zeros(sc.n, dtype=np.int64)
    bs = np.zeros(sc.idx.shape[0], dtype=np.int64)
    for r, w in c.weights:
        f = w * (L // sc.ks[r])
        x = x + f * sc.counts[r]
        bs = bs + f * sc.boot_sum(r)
    return x, bs, c.q * L


def clt_se(values: np.ndarray) -> float:
    """§7.2: the CLT standard error sqrt(Var(d) / n), with the sample variance (1 / (n - 1)) as in Miller's
    Eq. 1 and Eq. 7."""
    n = len(values)
    if n < 2:
        return float("nan")
    return math.sqrt(float(np.var(values, ddof=1)) / n)


def correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    """§7.2: the Pearson correlation of s(A, ·) and s(B, ·); None if either is constant."""
    if np.all(a == a[0]) or np.all(b == b[0]):
        return None
    return float(np.corrcoef(a, b)[0, 1])


def signflip_p(x: np.ndarray, signs: np.ndarray) -> tuple[float, int]:
    """§7.3 paired sign-flip test: p = (1 + #{|mean d*| >= |D|}) / 10,001, two-sided. With integer x = scale · d
    the comparison |Σ s_i x_i| >= |Σ x_i| is exact, ties included. Returns (p, count)."""
    stat = signs @ x                       # int64 matmul: exact
    count = int((np.abs(stat) >= abs(int(x.sum()))).sum())
    return (1 + count) / (signs.shape[0] + 1), count


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> dict:
    """§7.3 McNemar (descriptive): the exact two-sided binomial test on the discordant pairs of sample 0,
    p = min(1, 2 · P(X <= min(n10, n01))) with X ~ Bin(n10 + n01, 1/2); p = 1 with no discordant pair."""
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    m = n10 + n01
    if m == 0:
        return {"n10": 0, "n01": 0, "p": 1.0}
    tail = sum(math.comb(m, i) for i in range(min(n10, n01) + 1))
    return {"n10": n10, "n01": n01, "p": float(min(Fraction(1), Fraction(2 * tail, 2 ** m)))}


def mdd(se: float) -> float:
    """Minimum detectable difference (§7.8 wording, §5.7): (z_0.975 + z_0.8) · SE, i.e. α = 0.05 two-sided and
    80% power with the measured paired SE. Protocol question: the α is not stated for the wording rule."""
    return MDD_FACTOR * se


def summarize(sc: Scores, c: Contrast, *, signflip: bool = True,
              sample0: dict[str, np.ndarray] | None = None) -> dict:
    """Miller's Table 5 format (§7.2) for one contrast: D, the 95% (and 90%) percentile intervals of D* from the
    shared bootstrap matrix, the CLT SE, the measured minimum detectable difference, the bootstrap tail counts,
    and for a two-run difference the correlation, the sign-flip p (§7.3) and McNemar on sample 0."""
    x, bs, scale = contrast_ints(sc, c)
    n = sc.n
    total = int(x.sum())
    den = scale * n
    q95 = np.percentile(bs, CI95, method=PERCENTILE_METHOD)
    q90 = np.percentile(bs, CI90, method=PERCENTILE_METHOD)
    se = clt_se(x / scale)
    out = {"contrast": c.name, "runs": [r for r, _ in c.weights], "n": n, "D": total / den,
           "sign": (total > 0) - (total < 0),
           "ci95": [float(q95[0]) / den, float(q95[1]) / den], "ci90": [float(q90[0]) / den, float(q90[1]) / den],
           "ci95_above_0": bool(q95[0] > 0), "ci95_below_0": bool(q95[1] < 0),
           "se_clt": se, "se_boot": float(np.std(bs / den, ddof=1)), "mdd": mdd(se), "n_boot": int(bs.size),
           "boot_ge_0": int((bs >= 0).sum()), "boot_le_0": int((bs <= 0).sum())}
    if signflip and sc.signs is not None:
        out["p_signflip"], out["signflip_count"] = signflip_p(x, sc.signs)
    if c.q == 1 and sorted(w for _, w in c.weights) == [-1, 1]:
        a = next(r for r, w in c.weights if w == 1)
        b = next(r for r, w in c.weights if w == -1)
        out["acc_a"], out["acc_b"] = sc.acc(a), sc.acc(b)
        out["corr"] = correlation(sc.scores(a), sc.scores(b))
        if sample0 is not None and a in sample0 and b in sample0:
            out["mcnemar_sample0"] = mcnemar_exact(sample0[a], sample0[b])
    return out


def tost(u: dict, l: dict) -> dict:
    """§7.3 P5 TOST from the bootstrap tail counts of ū* and l̄* on the shared matrix:
    p_u = (1 + #{ū*_b >= 0}) / 10,001, p_l = (1 + #{l̄*_b <= 0}) / 10,001, p_TOST = max(p_u, p_l)."""
    p_u = (1 + u["boot_ge_0"]) / (u["n_boot"] + 1)
    p_l = (1 + l["boot_le_0"]) / (l["n_boot"] + 1)
    # the refutation read the other way (§7.8: "the same bootstrap tail count read the other way, §7.3"), reported
    # next to the deciding 95% percentile interval of ū; the two can differ only at the knife-edge of about 250 of
    # 10,000 replicates at or below 0 (Protocol question)
    p_u_le_0 = (1 + u["boot_le_0"]) / (u["n_boot"] + 1)
    return {"p_u": p_u, "p_l": p_l, "p_tost": max(p_u, p_l), "count_u_ge_0": u["boot_ge_0"],
            "count_l_le_0": l["boot_le_0"], "count_u_le_0": u["boot_le_0"], "p_u_le_0_descriptive": p_u_le_0,
            "u_ci95_above_0": u["ci95_above_0"]}

# ---------------------------------------------------------------- Holm and the decision table (§7.4, §7.8)


def holm(pvals: dict[str, float | None], m: int = HOLM_M) -> dict[str, float]:
    """§7.4: Holm over {P1, P2, P4, P5} with m = 4 fixed. A contrast that is not tested (None) enters with p = 1.
    p̃_(j) = max over i <= j of min(1, (m - i + 1) · p_(i))."""
    if set(pvals) != set(FAMILY):
        raise ValueError(f"the Holm family is exactly {FAMILY}, got {sorted(pvals)}")
    p = {key: 1.0 if v is None else float(v) for key, v in pvals.items()}
    out, running = {}, 0.0
    for i, key in enumerate(sorted(FAMILY, key=lambda q: (p[q], FAMILY.index(q))), start=1):
        running = max(running, min(1.0, (m - i + 1) * p[key]))
        out[key] = running
    return out


def decide_directional(p_adj: float, sign: int, expected: int) -> str:
    """§7.8 rows P2 and P4 (expected sign +1), and the first part of P1 (expected -1):
    supported if p̃ < 0.05 and D has the expected sign, refuted if p̃ < 0.05 and D has the other sign."""
    if p_adj < ALPHA and sign == expected:
        return SUPPORTED
    if p_adj < ALPHA and sign == -expected:
        return REFUTED
    return INCONCLUSIVE


def decide_p1(p_adj: float, sign_s0: int, replicate_signs: dict[str, int]) -> tuple[str, list[str]]:
    """§7.8 row P1 with the replicate rule of §7.6: a supported or refuted verdict also needs N100-s1 (and N100-d1,
    if run) to have the same sign of D(·, B0). A disagreement makes it inconclusive, labelled "seed-sensitive"
    (N100-s1) or "data-sensitive" (N100-d1). A replicate D of exactly 0 counts as a disagreement (Protocol question)."""
    base = decide_directional(p_adj, sign_s0, -1)
    if base == INCONCLUSIVE:
        return base, []
    bad = [r for r, s in replicate_signs.items() if s != sign_s0]
    if not bad:
        return base, []
    return INCONCLUSIVE, ["seed-sensitive" if r == N100_S1 else "data-sensitive" for r in bad]


def decide_p5(p_tost_adj: float, u_ci_above_0: bool, l_ci_below_0: bool, p2_verdict: str) -> tuple[str, list[str]]:
    """§7.8 row P5, read only if P2 is supported (§7.4 item 3): supported if the Holm-adjusted p_TOST < 0.05;
    refuted if the 95% interval of ū lies entirely above 0 (C1k keeps less than 2/3 of the gain); otherwise
    inconclusive, with "C1k better than N1k by more than G/3 (unexpected)" if the 95% interval of l̄ lies below 0.
    The interval is the §7.2 percentile interval (numpy "linear"), the decision table's own words; the tail count
    (1 + #{ū* <= 0}) / 10,001 is reported next to it (tost()), and the two can disagree only when about 250 of the
    10,000 replicates are at or below 0 (Protocol question)."""
    if p2_verdict != SUPPORTED:
        return NOT_READ, ["no gain to split (P2 not supported)"]
    if p_tost_adj < ALPHA:
        return SUPPORTED, []
    if u_ci_above_0:
        return REFUTED, []
    return INCONCLUSIVE, (["C1k better than N1k by more than G/3 (unexpected)"] if l_ci_below_0 else [])


def decide_p1_reading(p1_verdict: str, m_prime_n100: dict[str, float | None]) -> tuple[str, list[str]]:
    """§7.8 row "format before skill": P1 supported and both P3 markers have m'(N100) in [0.5, 1.2] (§6.4)."""
    if p1_verdict != SUPPORTED:
        return NOT_APPLICABLE, ["P1 not supported"]
    lo, hi = READING_BAND
    if all(v is not None and lo <= v <= hi for v in m_prime_n100.values()):
        return SUPPORTED, []
    return INCONCLUSIVE, ["the markers did not move, or overshot; the dip is reported without this reading "
                          "(under-training is possible, 39 steps)"]


def no_difference_allowed(ci90: list[float]) -> bool:
    """§7.8: a "no difference" statement needs the 90% bootstrap interval of D inside ±3 points (ends included;
    Protocol question) and is labelled exploratory."""
    return -NO_DIFF_POINTS <= 100 * ci90[0] and 100 * ci90[1] <= NO_DIFF_POINTS


def inconclusive_wording(mdd_value: float, n: int) -> str:
    """§7.8 wording of an inconclusive outcome, with the measured minimum detectable difference."""
    return f"not detected; detectable difference ≈ {100 * mdd_value:.1f} points at n = {n}"

# ---------------------------------------------------------------- seed-inflated sensitivity (§7.6)


def sigma2_seed(pairs: list[tuple[float, float]]) -> float:
    """§7.6: σ̂²_seed = max(0, ½ · mean over N of [D(N-s1, N-s0)² - SE²(N-s1, N-s0)]), over the N whose s1 run
    exists (both N100 and N300: about 2 df; N100 alone if N300-s1 is cut: 1 df). D and SE as proportions."""
    if not pairs:
        raise ValueError("σ̂²_seed needs at least the N100 seed pair")
    return max(0.0, 0.5 * sum(d * d - se * se for d, se in pairs) / len(pairs))


def inflated_se(se: float, c: Fraction, s2: float) -> float:
    """§7.6: SE_infl = sqrt(SE² + c · σ̂²_seed)."""
    return math.sqrt(se * se + float(c) * s2)


def normal_two_sided_p(d: float, se: float) -> float:
    """Two-sided normal tail 2 · (1 - Φ(|d| / se)), as erfc(|d| / (se √2))."""
    if se == 0:
        return 0.0 if d != 0 else 1.0
    return math.erfc(abs(d) / (se * math.sqrt(2)))


def normal_upper_tail(z: float) -> float:
    """1 - Φ(z)."""
    return 0.5 * math.erfc(z / math.sqrt(2))


def normal_tost(u: float, se_u: float, l: float, se_l: float) -> dict:
    """TOST with normal tails (§7.6): p_u = Φ(ū / SE_u), p_l = 1 - Φ(l̄ / SE_l), p_TOST = max."""
    def lower(x, se):
        return normal_upper_tail(-x / se) if se > 0 else (1.0 if x >= 0 else 0.0)

    def upper(x, se):
        return normal_upper_tail(x / se) if se > 0 else (1.0 if x <= 0 else 0.0)
    p_u, p_l = lower(u, se_u), upper(l, se_l)
    return {"p_u": p_u, "p_l": p_l, "p_tost": max(p_u, p_l)}

# ---------------------------------------------------------------- style markers on the bootstrap (§6.2, §6.4)


class Markers:
    """Per-problem marker values for several runs on the analysis problem set: vectors[marker][run] has one value
    per problem, NaN where the problem has no defined value (e.g. no stopped output, §6.2). A run value, and each
    bootstrap replicate, is the mean over the defined problems among the (resampled) indices (§6.2 order of
    averaging), using the one shared matrix."""

    def __init__(self, vectors: dict[str, dict[str, np.ndarray]], idx: np.ndarray):
        self.vectors, self.idx = vectors, idx
        self._boot: dict[tuple[str, str], np.ndarray] = {}

    def has(self, marker: str, run: str) -> bool:
        return run in self.vectors.get(marker, {})

    def value(self, marker: str, run: str) -> float:
        """The run value: mean over the problems with a defined value (math.fsum, as markers.run_value)."""
        v = self.vectors[marker][run]
        ok = ~np.isnan(v)
        return math.fsum(v[ok].tolist()) / int(ok.sum()) if ok.any() else float("nan")

    def boot(self, marker: str, run: str) -> np.ndarray:
        key = (marker, run)
        if key not in self._boot:
            v = self.vectors[marker][run]
            ok = ~np.isnan(v)
            sums = np.where(ok, v, 0.0)[self.idx].sum(axis=1)
            cnt = ok[self.idx].sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                self._boot[key] = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)
        return self._boot[key]


def marker_vector(per_problem: dict[str, float | None], ids: list[str]) -> np.ndarray:
    """A length-n vector in problem order from markers.per_problem's {unique_id: value}; NaN where undefined."""
    return np.array([np.nan if per_problem.get(u) is None else float(per_problem[u]) for u in ids], dtype=np.float64)

# ---------------------------------------------------------------- P3 (§6.4, §7.8)


def _crossings(sa, s_grid, ma, m_grid, mt, in_use):
    """Vectorised §6.4 crossing points. sa and s_grid[N] are integer accuracy sums (anchor and grid runs, same k);
    ma[m], m_grid[m][N] are marker run values; mt[m] the teacher value. Accuracy: the smallest N with a'(N) >= 0.8,
    tested exactly as 5 · (S_N - S_a) · sign(G) >= 4 · |G| with G = S_N1k - S_a. Marker: the smallest N with
    m'(N) in [0.8, 1.2]. NEVER where nothing crosses. Returns (acc_cross, marker_cross, G, marker_denominators)."""
    G = s_grid[1000] - sa
    sg = np.sign(G)
    acc = np.full(G.shape, NEVER, dtype=np.int64)
    for N in reversed(P3_GRID):
        ok = (G != 0) & (ACC_CROSS.denominator * (s_grid[N] - sa) * sg >= ACC_CROSS.numerator * np.abs(G))
        acc = np.where(ok, N, acc)
    mcross, dens = {}, {}
    lo, hi = MARKER_BAND
    for m in in_use:
        den = mt[m] - ma[m]
        cr = np.full(G.shape, NEVER, dtype=np.int64)
        with np.errstate(invalid="ignore", divide="ignore"):
            for N in reversed(P3_GRID):
                mp = (m_grid[m][N] - ma[m]) / den
                cr = np.where((den != 0) & (mp >= lo) & (mp <= hi), N, cr)
        mcross[m], dens[m] = cr, den
    return acc, mcross, G, dens


def _orderings(acc, mcross, valid):
    """(style first, accuracy first): every marker in use crosses strictly before accuracy, or accuracy strictly
    before every marker ("> 1,000" counts as later than any grid point)."""
    style = valid.copy()
    accf = valid.copy()
    for cr in mcross.values():
        style &= cr < acc
        accf &= acc < cr
    return style, accf


def decide_p3_anchor(*, valid: bool, style_first: bool, acc_first: bool, tie: bool, boot_style: int,
                     boot_acc: int, n_boot: int, seed_style: bool, seed_acc: bool,
                     invalid_reasons: list[str] | None = None) -> tuple[str, list[str]]:
    """§7.8 row P3 for one anchor. Supported: every marker in use crosses strictly before accuracy at the point
    estimate, in >= 80% of bootstrap replicates, and at the point estimate with N100-s1 and N300-s1 in place of
    their s0 runs. Refuted: the same three conditions with accuracy strictly first. Otherwise inconclusive.
    Protocol question: the point-estimate ordering with the s0 runs is required as well."""
    if not valid:
        return INCONCLUSIVE, list(invalid_reasons or ["a rescaling denominator is 0 in the full sample"])
    need = P3_STABILITY.numerator * n_boot           # count / n_boot >= 4/5  <=>  5 · count >= 4 · n_boot
    if style_first and P3_STABILITY.denominator * boot_style >= need and seed_style:
        return SUPPORTED, []
    if acc_first and P3_STABILITY.denominator * boot_acc >= need and seed_acc:
        return REFUTED, []
    if tie:
        return INCONCLUSIVE, ["tie on the grid"]
    if not style_first and not acc_first:
        return INCONCLUSIVE, ["mixed ordering"]
    reasons = []
    count, seed_ok = (boot_style, seed_style) if style_first else (boot_acc, seed_acc)
    if P3_STABILITY.denominator * count < need:
        reasons.append(f"failed bootstrap stability ({100 * count / n_boot:.1f}% < 80%)")
    if not seed_ok:
        reasons.append("failed seed stability")
    return INCONCLUSIVE, reasons


def p3_point(sc: Scores, mk: Markers, teacher: dict[str, float], anchor: str, grid: dict[int, str],
             in_use: list[str]) -> dict:
    """Full-sample a'(N), m'(N) and crossing points for one anchor and one assignment of runs to the grid.
    Valid unless a rescaling denominator is 0 or undefined (§6.4). A grid run whose marker is undefined (no output
    with finish_reason "stop", §6.2) has an undefined m'(N), which is not in the band, so the marker has not crossed
    at that N and the next grid point is tried (§6.4 read literally; Protocol question); it is listed in
    "undefined_grid"."""
    one = lambda v: np.array([v])  # noqa: E731
    sa, s = one(sc.total(anchor)), {N: one(sc.total(grid[N])) for N in P3_GRID}
    ma = {m: one(mk.value(m, anchor)) for m in in_use}
    mg = {m: {N: one(mk.value(m, grid[N])) for N in P3_GRID} for m in in_use}
    acc, mcross, G, dens = _crossings(sa, s, ma, mg, teacher, in_use)
    invalid = [] if int(G[0]) != 0 else [f"Acc(N1k) - Acc({anchor}) is 0 in the full sample, so a'(N) is undefined"]
    for m in in_use:
        if not np.isfinite(ma[m][0]):
            invalid.append(f"marker {m} is undefined for {anchor} (no stopped output)")
        elif dens[m][0] == 0 or not np.isfinite(dens[m][0]):
            invalid.append(f"m_teacher - m({anchor}) is 0 for {m}, so m'(N) is undefined")
    valid = np.array([not invalid])
    undefined = [f"{m} at N = {N} ({grid[N]}: no stopped output)" for m in in_use for N in P3_GRID
                 if not np.isfinite(mg[m][N][0])]
    style, accf = _orderings(acc, mcross, valid)
    g = int(G[0])
    a_prime = {N: (None if g == 0 else (int(s[N][0]) - int(sa[0])) / g) for N in P3_GRID}
    markers = {}
    for m in in_use:
        den = float(dens[m][0])
        mp = {N: (None if den == 0 or not np.isfinite(den) or not np.isfinite(mg[m][N][0])
                  else (float(mg[m][N][0]) - float(ma[m][0])) / den) for N in P3_GRID}
        markers[m] = {"m_anchor": float(ma[m][0]), "m_teacher": float(teacher[m]),
                      "m": {N: float(mg[m][N][0]) for N in P3_GRID}, "m_prime": mp,
                      "status": {N: _band_status(mp[N]) for N in P3_GRID}, "crossing": int(mcross[m][0])}
    return {"grid": dict(grid), "a_prime": a_prime, "acc_crossing": int(acc[0]), "markers": markers,
            "valid": bool(valid[0]), "invalid_reasons": invalid, "undefined_grid": undefined,
            "style_first": bool(style[0]), "acc_first": bool(accf[0]),
            "tie": any(int(mcross[m][0]) == int(acc[0]) for m in in_use),
            "sign_G": (g > 0) - (g < 0), "sign_den": {m: int(np.sign(dens[m][0])) for m in in_use},
            "saturates": g != 0 and ACC_CROSS.denominator * (int(s[100][0]) - int(sa[0])) * ((g > 0) - (g < 0))
            >= ACC_CROSS.numerator * abs(g)}


def _band_status(mp: float | None) -> str:
    if mp is None:
        return "undefined"
    lo, hi = MARKER_BAND
    return "in band" if lo <= mp <= hi else ("overshoot" if mp > hi else "below")


def p3_boot(sc: Scores, mk: Markers, teacher: dict[str, float], anchor: str, in_use: list[str], full: dict) -> dict:
    """§6.4 and §7.8 bootstrap stability on the shared matrix. A replicate where a denominator (Acc*(N1k) -
    Acc*(anchor), or m_teacher - m*(anchor)) is 0, undefined or of the opposite sign to its full-sample value counts
    as the ordering not holding. A grid marker value that is undefined in a replicate (no stopped output among the
    resampled problems) is not in the band at that N, as in the full sample (p3_point)."""
    sa = sc.boot_sum(anchor)
    s = {N: sc.boot_sum(GRID_S0[N]) for N in P3_GRID}
    ma = {m: mk.boot(m, anchor) for m in in_use}
    mg = {m: {N: mk.boot(m, GRID_S0[N]) for N in P3_GRID} for m in in_use}
    acc, mcross, G, dens = _crossings(sa, s, ma, mg, teacher, in_use)
    valid = np.sign(G) == full["sign_G"]
    for m in in_use:
        with np.errstate(invalid="ignore"):
            valid &= np.isfinite(dens[m]) & (np.sign(dens[m]) == full["sign_den"][m])
    style, accf = _orderings(acc, mcross, valid)
    return {"n_boot": int(G.size), "n_invalid": int((~valid).sum()), "style_first": int(style.sum()),
            "acc_first": int(accf.sum())}


def p3_for_anchor(sc: Scores, mk: Markers, teacher: dict[str, float], anchor: str, *, n300_s1_cut: bool) -> dict:
    """P3 under one anchor (B0, or B0z for the §7.10 anchor check), with the marker-drop rule of §6.4 applied
    against that anchor (Protocol question), the bootstrap, and the seed condition (N100-s1 and N300-s1 in place
    of their s0 runs together; N100-s1 alone if N300-s1 is cut, §7.8)."""
    out: dict = {"anchor": anchor, "drop": {}, "labels": [], "notes": []}
    in_use = []
    for m in P3_MARKERS:
        b = mk.boot(m, anchor)
        fin = b[np.isfinite(b)]
        mt = float(teacher[m])
        if fin.size:
            lo, hi = (float(v) for v in np.percentile(fin, CI95, method=PERCENTILE_METHOD))
            dropped = lo <= mt <= hi
        else:
            lo = hi = float("nan")
            dropped = True
        out["drop"][m] = {"m_anchor": mk.value(m, anchor), "ci95": [lo, hi], "m_teacher": mt, "dropped": dropped,
                          "undefined_replicates": int(b.size - fin.size)}
        if not dropped:
            in_use.append(m)
    out["in_use"] = in_use
    if not in_use:
        out.update(verdict=NOT_TESTED, reasons=["both P3 markers dropped (§6.4)"])
        return out
    if len(in_use) == 1:
        out["labels"].append("one marker")
    seed_grid = {100: N100_S1, 300: N300 if n300_s1_cut else N300_S1, 1000: N1K}
    if n300_s1_cut:
        out["labels"].append("single seed at N300")
    full = p3_point(sc, mk, teacher, anchor, GRID_S0, in_use)
    seed = p3_point(sc, mk, teacher, anchor, seed_grid, in_use)
    boot = p3_boot(sc, mk, teacher, anchor, in_use, full) if full["valid"] else {
        "n_boot": int(sc.idx.shape[0]), "n_invalid": int(sc.idx.shape[0]), "style_first": 0, "acc_first": 0}
    verdict, reasons = decide_p3_anchor(valid=full["valid"], style_first=full["style_first"],
                                        acc_first=full["acc_first"], tie=full["tie"], boot_style=boot["style_first"],
                                        boot_acc=boot["acc_first"], n_boot=boot["n_boot"],
                                        seed_style=seed["style_first"], seed_acc=seed["acc_first"],
                                        invalid_reasons=full["invalid_reasons"])
    for what, pt in (("", full), (" (seed condition)", seed)):
        if pt["undefined_grid"]:
            out["notes"].append(f"undefined m'(N){what}, counted as not crossed at that N (§6.4): "
                                + "; ".join(pt["undefined_grid"]))
    if full["saturates"]:
        out["notes"].append("accuracy saturates at the first grid point; P3 cannot be supported on this grid")
    out.update(full=full, seed=seed, boot=boot, verdict=verdict, reasons=reasons)
    return out


def combine_p3(by_anchor: dict[str, dict], p2_verdict: str) -> dict:
    """§7.8 and §7.10: P3 is supported or refuted only if the verdict is the same with B0 and with B0z as the
    anchor; a difference gives "anchor-dependent" (inconclusive). Both markers dropped under B0: "not tested".
    P3 is read only if P2 is supported (§7.4 item 3)."""
    v0, vz = by_anchor[B0]["verdict"], by_anchor[B0Z]["verdict"]
    labels = list(by_anchor[B0]["labels"])
    notes = list(by_anchor[B0]["notes"]) + [f"with B0z as the anchor: {vz}"]
    reasons = list(by_anchor[B0].get("reasons", []))
    if v0 == NOT_TESTED:
        verdict = NOT_TESTED
    elif v0 == vz:
        verdict = v0
    else:
        verdict = INCONCLUSIVE
        labels.append("anchor-dependent")
    if p2_verdict != SUPPORTED:
        return {"verdict": NOT_READ, "computed_verdict": verdict, "labels": labels, "notes": notes,
                "reasons": ["no gain to split (P2 not supported)"] + reasons}
    return {"verdict": verdict, "labels": labels, "notes": notes, "reasons": reasons}

# ---------------------------------------------------------------- the decisions (§7.4, §7.8)


def decide(sc: Scores, *, cut: set[str], sample0: dict[str, np.ndarray] | None = None,
           mk: Markers | None = None, teacher: dict[str, float] | None = None) -> dict:
    """Every confirmatory decision of §7.8 on one scoring (primary or strict, §7.10): the contrasts, Holm over
    {P1, P2, P4, P5} with m = 4 (a cut E1 enters P4 with p = 1), the P1 replicate rule, P5's TOST, and P3 under
    both anchors when markers are given."""
    con = {"P2": summarize(sc, D(N1K, B0), sample0=sample0), "P1": summarize(sc, D(N100, B0), sample0=sample0)}
    p4_tested = E1 not in cut
    if p4_tested:
        con["P4"] = summarize(sc, D(N1K, E1), sample0=sample0)
    con["P5_D"] = summarize(sc, D(N1K, C1K), sample0=sample0)
    con["P5_u"] = summarize(sc, P5_U, signflip=False)
    con["P5_l"] = summarize(sc, P5_L, signflip=False)
    reps = {N100_S1: summarize(sc, D(N100_S1, B0), sample0=sample0)}
    if N100_D1 not in cut:
        reps[N100_D1] = summarize(sc, D(N100_D1, B0), sample0=sample0)
    t = tost(con["P5_u"], con["P5_l"])
    raw = {"P1": con["P1"]["p_signflip"], "P2": con["P2"]["p_signflip"],
           "P4": con["P4"]["p_signflip"] if p4_tested else None, "P5": t["p_tost"]}
    adj = holm(raw)
    v: dict[str, dict] = {}
    v["P2"] = {"verdict": decide_directional(adj["P2"], con["P2"]["sign"], +1), "labels": [], "notes": []}
    p1, p1_labels = decide_p1(adj["P1"], con["P1"]["sign"], {r: s["sign"] for r, s in reps.items()})
    if N100_D1 in cut:
        p1_labels.append("single data draw")
    v["P1"] = {"verdict": p1, "labels": p1_labels, "notes": []}
    if p4_tested:
        v["P4"] = {"verdict": decide_directional(adj["P4"], con["P4"]["sign"], +1), "labels": [], "notes": []}
    else:
        v["P4"] = {"verdict": NOT_TESTED, "labels": [], "notes": ["E1 cut (§9.4 step 5): P4 enters Holm with p = 1"]}
    p5, p5_notes = decide_p5(adj["P5"], con["P5_u"]["ci95_above_0"], con["P5_l"]["ci95_below_0"],
                             v["P2"]["verdict"])
    v["P5"] = {"verdict": p5, "labels": [], "notes": p5_notes}
    G = con["P2"]["D"]
    out = {"contrasts": con, "replicates": reps, "tost": t, "holm": {"raw": raw, "adjusted": adj},
           "verdicts": v, "retained_share_R": None if G == 0 else (sc.acc(C1K) - sc.acc(B0)) / G}
    if mk is not None and teacher is not None:
        by_anchor = {a: p3_for_anchor(sc, mk, teacher, a, n300_s1_cut=N300_S1 in cut) for a in (B0, B0Z)}
        v["P3"] = combine_p3(by_anchor, v["P2"]["verdict"])
        out["p3"] = by_anchor
        mp100 = {}
        for m in P3_MARKERS:          # §7.8 reading: both P3 markers, B0 anchor, computed as in §6.4
            den = float(teacher[m]) - mk.value(m, B0)
            mp100[m] = None if den == 0 or not np.isfinite(den) else (mk.value(m, N100) - mk.value(m, B0)) / den
        r, notes = decide_p1_reading(p1, mp100)
        dropped = [m for m in P3_MARKERS if by_anchor[B0]["drop"][m]["dropped"]]
        if dropped and r != NOT_APPLICABLE:
            notes.append(f"dropped from P3 under B0 (§6.4): {', '.join(dropped)}; m'(N100) still computed")
        v["P1_reading"] = {"verdict": r, "labels": [], "notes": notes, "m_prime_N100": mp100}
    return out

# ---------------------------------------------------------------- robustness (§7.6, §7.10)


def seed_inflated(primary: dict, sc: Scores, cut: set[str]) -> dict:
    """§7.6 seed-inflated sensitivity: σ̂²_seed from the s1 - s0 pairs, SE_infl = sqrt(SE² + c · σ̂²_seed) with
    c = 1 (P2), 2 (P4), 13/9 (ū) and 25/9 (l̄), normal tails, Holm re-applied with m = 4 using P1's original p.
    A P2, P4 or P5 verdict that changes is "seed-sensitive"."""
    pairs = {"N100": summarize(sc, D(N100_S1, N100), signflip=False)}
    if N300_S1 not in cut:
        pairs["N300"] = summarize(sc, D(N300_S1, N300), signflip=False)
    s2 = sigma2_seed([(p["D"], p["se_clt"]) for p in pairs.values()])
    out = {"sigma2_seed": s2, "df_approx": len(pairs), "pairs": pairs, **_normal_recheck(primary, s2)}
    out["changed"] = [key for key, val in out["verdicts"].items() if val != primary["verdicts"][key]["verdict"]]
    # The same normal-tail recomputation with σ̂²_seed = 0. A change that already appears there comes from the
    # switch from sign-flip / bootstrap tails to normal tails, not from seed noise (Protocol question); the
    # literal "seed-sensitive" label is still applied, with this note next to it.
    zero = _normal_recheck(primary, 0.0)
    out["at_zero_seed_variance"] = zero
    out["method_driven"] = [key for key in out["changed"] if zero["verdicts"][key] != primary["verdicts"][key]["verdict"]]
    return out


def _normal_recheck(primary: dict, s2: float) -> dict:
    """§7.6 recomputation of P2, P4 and P5 with SE_infl = sqrt(SE² + c · s2) and normal tails; Holm with m = 4
    using P1's original sign-flip p."""
    con = primary["contrasts"]
    se2 = inflated_se(con["P2"]["se_clt"], SEED_C["P2"], s2)
    p2 = normal_two_sided_p(con["P2"]["D"], se2)
    p4 = se4 = None
    if "P4" in con:
        se4 = inflated_se(con["P4"]["se_clt"], SEED_C["P4"], s2)
        p4 = normal_two_sided_p(con["P4"]["D"], se4)
    u, l = con["P5_u"], con["P5_l"]
    se_u = inflated_se(u["se_clt"], SEED_C["P5_u"], s2)
    se_l = inflated_se(l["se_clt"], SEED_C["P5_l"], s2)
    nt = normal_tost(u["D"], se_u, l["D"], se_l)
    adj = holm({"P1": primary["holm"]["raw"]["P1"], "P2": p2, "P4": p4, "P5": nt["p_tost"]})
    v2 = decide_directional(adj["P2"], con["P2"]["sign"], +1)
    v4 = decide_directional(adj["P4"], con["P4"]["sign"], +1) if "P4" in con else NOT_TESTED
    v5, _ = decide_p5(adj["P5"], u["D"] - Z975 * se_u > 0, l["D"] + Z975 * se_l < 0, v2)
    return {"se_infl": {"P2": se2, "P4": se4, "P5_u": se_u, "P5_l": se_l},
            "p": {"P2": p2, "P4": p4, "P5_u": nt["p_u"], "P5_l": nt["p_l"], "P5": nt["p_tost"]},
            "holm_adjusted": adj, "verdicts": {"P2": v2, "P4": v4, "P5": v5}}


def anchor_wording(primary: dict, sc: Scores, sample0: dict | None, *, cut=frozenset(), mk: "Markers | None" = None,
                   teacher: dict[str, float] | None = None) -> dict:
    """§7.10 anchor check for P1 and P2: D(N100, B0z) and D(N1k, B0z) "with the same tests, unadjusted". If either
    differs from its B0 version in sign or significance, P1 and P2 are worded relative to the prompt and the
    mechanism wording is not used. Like is compared with like: significance is the unadjusted sign-flip p < 0.05 on
    both sides, so two identical contrasts never differ (Protocol question: the alternative, Holm with the B0z p in
    place of the B0 p, is not used).
    "Every P1, P2 and P3 quantity is also computed with B0z in place of B0 ... and reported next to the primary": so
    also the P1 replicate contrasts D(N100-s1, B0z) and D(N100-d1, B0z) (if not cut) and, with markers, the
    B0z-anchored m'(N100) of the P1 reading. They are reported only and never change the wording rule."""
    z = {"P1": summarize(sc, D(N100, B0Z), sample0=sample0), "P2": summarize(sc, D(N1K, B0Z), sample0=sample0)}
    reps = {r: summarize(sc, D(r, B0Z), sample0=sample0) for r in (N100_S1, N100_D1) if r not in cut and sc.has(r)}
    mp100 = None
    if mk is not None and teacher is not None:
        mp100 = {}
        for m in P3_MARKERS:
            den = float(teacher[m]) - mk.value(m, B0Z)
            mp100[m] = None if den == 0 or not np.isfinite(den) else (mk.value(m, N100) - mk.value(m, B0Z)) / den
    differs = {}
    for key in ("P1", "P2"):
        b = primary["contrasts"][key]
        sig_b0 = b["p_signflip"] < ALPHA
        sig_z = z[key]["p_signflip"] < ALPHA
        differs[key] = b["sign"] != z[key]["sign"] or sig_b0 != sig_z
    return {"b0z": z, "b0z_replicates": reps, "m_prime_N100_b0z": mp100, "differs": differs,
            "prompt_relative": any(differs.values()), "significance": "unadjusted sign-flip p < 0.05 for both anchors"}


def session_drift(anchor_counts: dict[str, np.ndarray], b0_sample0: np.ndarray) -> dict:
    """§5.9: D(B0-session_t, B0-original) on the 100 anchor problems, with its 95% percentile interval, for every
    session. The interval uses the §7.2 rule at n = 100: a fresh default_rng(3705) (Protocol question)."""
    idx = bootstrap_indices(len(b0_sample0))
    sha = check_pinned("bootstrap", idx)
    counts = {B0_SAMPLE0: b0_sample0, **anchor_counts}
    sc = Scores(counts, {r: 1 for r in counts}, idx)
    per = {a: summarize(sc, D(a, B0_SAMPLE0), signflip=False) for a in sorted(anchor_counts)}
    drift = any(s["ci95_above_0"] or s["ci95_below_0"] for s in per.values())
    return {"per_session": per, "drift": drift, "matrix_sha256": sha}


def session_confounded(arms: list[str], sessions: dict[str, set[str]], drift: bool) -> bool:
    """§5.9 / §7.10: with session drift, a contrast is "session-confounded" if its arms' outputs come from more
    than one Kaggle session in total (Protocol question: a run spanning several sessions counts)."""
    if not drift:
        return False
    return len(set().union(*(sessions.get(a, set()) for a in arms))) > 1

# ---------------------------------------------------------------- exploratory (§7.7, §7.9)


def strata(sc: Scores, groups: list, *, contrasts: list[Contrast]) -> dict:
    """§7.7 (exploratory): accuracy of every run and every primary contrast within each level or subject, with
    the CLT SE and n. No per-stratum test and no bootstrap (no pre-registered matrix exists for a stratum)."""
    out = {}
    for g in sorted(set(groups), key=str):
        mask = np.array([x == g for x in groups])
        n = int(mask.sum())
        row = {"n": n, "acc": {}, "contrasts": {}}
        for r in sc.counts:
            s = sc.scores(r)[mask]
            row["acc"][r] = {"acc": float(s.mean()), "se_clt": clt_se(s)}
        for c in contrasts:
            if all(sc.has(r) for r, _ in c.weights):
                x, _, scale = contrast_ints(sc, c)
                d = x[mask] / scale
                row["contrasts"][c.name] = {"D": float(d.mean()), "se_clt": clt_se(d)}
        out[str(g)] = row
    return out


def exemplar_set_accuracy(rows: list[dict], ids: list[str], k: int) -> dict[str, float]:
    """§7.9: B0 accuracy per exemplar set E0-E3 (samples j < k with j mod 4 = e), descriptive."""
    want = set(ids)
    out = {}
    for e in range(4):
        js = [j for j in range(k) if j % 4 == e]
        if not js:
            continue
        per: dict[str, list[int]] = {}
        for r in rows:
            if r["unique_id"] in want and r["sample_idx"] in js:
                per.setdefault(r["unique_id"], []).append(r["correct"])
        out[f"E{e}"] = float(np.mean([np.mean(v) for v in per.values()]))
    return out


REP4_BINS = ((0.0, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 0.7), (0.7, None))   # exploratory bins of 4-gram repetition


def length_profile(rows: list[dict], ids: list[str], k: int) -> dict:
    """§7.9 "Accuracy against output length, hit-limit rate and repetition" (exploratory, per output, samples with
    sample_idx < k): accuracy by n_gen_tokens bin, by finish_reason, and by 4-gram repetition (rep4, §6.2) bin.
    Outputs whose rep4 is undefined (re-tokenized length < 4) are counted apart. The bins are a reporting choice."""
    want = set(ids)
    rs = [r for r in rows if r["unique_id"] in want and r["sample_idx"] < k]
    bins = ((0, 1024), (1024, 2048), (2048, 4096), (4096, 8192), (8192, None))
    acc = lambda sel: {"n": len(sel), "acc": float(np.mean(sel)) if sel else None}   # noqa: E731
    out = {"by_length": {}, "by_finish": {}, "by_rep4": {}, "label": "exploratory (§7.9)"}
    for lo, hi in bins:
        sel = [r["correct"] for r in rs if r["n_gen_tokens"] >= lo and (hi is None or r["n_gen_tokens"] < hi)]
        out["by_length"][f"[{lo}, {hi if hi is not None else 'inf'})"] = acc(sel)
    for fr in C.FINISH_REASONS:
        out["by_finish"][fr] = acc([r["correct"] for r in rs if r["finish_reason"] == fr])
    for lo, hi in REP4_BINS:
        sel = [r["correct"] for r in rs if r.get("rep4") is not None and r["rep4"] >= lo and (hi is None or r["rep4"] < hi)]
        out["by_rep4"][f"[{lo}, {hi if hi is not None else 1.0}" + (")" if hi is not None else "]")] = acc(sel)
    out["by_rep4"]["undefined"] = acc([r["correct"] for r in rs if r.get("rep4") is None])
    return out


def scoring_counts(rows: list[dict], ids: list[str], k: int) -> dict:
    """§5.6 steps 4-5: parse_status counts and the fallback-only correct count (correct = 1, correct_strict = 0)."""
    want = set(ids)
    rs = [r for r in rows if r["unique_id"] in want and r["sample_idx"] < k]
    return {"parse_status": {s: sum(r["parse_status"] == s for r in rs) for s in C.PARSE_STATUSES},
            "fallback_only_correct": sum(r["correct"] == 1 and r["correct_strict"] == 0 for r in rs)}

# ---------------------------------------------------------------- the whole analysis


def run_k(rows: list[dict], ids: list[str], cap: int) -> int:
    """For runs scored at their own k (bonus, B0m, Ref): the largest k' <= cap such that every problem has samples
    0..k'-1 (k' from {8, 4, 2, 1}, §5.7)."""
    have: dict[str, set[int]] = {}
    for r in rows:
        have.setdefault(r["unique_id"], set()).add(r["sample_idx"])
    for kk in C.K_CHOICES:
        if kk <= cap and all(set(range(kk)) <= have.get(u, set()) for u in ids):
            return kk
    raise ValueError(f"{rows[0].get('run_id') if rows else '?'}: sample 0 missing for some problems")


def analyse(ids: list[str], levels: list, subjects: list, rows: dict[str, list[dict]], k: int, *,
            cut: set[str], teacher: dict | None = None, marker_fn=None, anchor_rows: dict[str, list[dict]] | None = None,
            anchor_ids: list[str] | None = None, full500: dict | None = None, dev: dict | None = None,
            late_anchor_rows: dict[str, list[dict]] | None = None, dropped_anchors: list[str] | None = None,
            h_rule: str | None = None) -> dict:
    """The pre-registered analysis on one problem set (all 500, or MATH-250 under §9.4 step 7).
    ids, levels, subjects: the analysis problems in dataset index order (bootstrap column b is ids[b]).
    rows: score rows by run id (the core and control runs not cut, plus any bonus or reference runs).
    cut: the runs declared cut in the single pass. teacher: teacher_markers.json. marker_fn(rows, marker,
    stop_only, k) -> {unique_id: value}: eval/markers.py's per_problem. anchor_rows / anchor_ids: §5.9 session
    anchors and the re-run on anchor-100. full500: {"ids": [...], "rows": rows} for the MATH-250 descriptive
    500-problem accuracies. dev: DEV score rows and ids for the §6.3 sensitivity crossings. late_anchor_rows: anchors
    of sessions after the single pass (bonus), reported only. dropped_anchors: anchors the single pass left out."""
    cut = set(cut)
    named = sorted(r for r in set(rows) | cut if r in C.H_RUNS)          # change 25: one H run, the one the rule gave
    if len(named) > 1 or (named and not C.h_exists(h_rule)) or (h_rule in C.H_RUNS and named not in ([], [h_rule])):
        raise ValueError(f"H runs {named} do not fit the selection rule's output {h_rule!r} (change 25)")
    cuttable = cuttable_runs(set(rows) | cut, h_rule)      # h_rule: C.h_rule_output(), see C.validate_single_pass
    h_run = next((r for r in cuttable if r in C.H_RUNS), None)
    bad_cut = sorted(r for r in cut if r not in cuttable)
    if bad_cut:
        raise ValueError(f"{bad_cut} may not be cut (§9.4)")
    missing = [r for r in REQUIRED_RUNS if r not in rows]
    missing += [r for r in cuttable if r not in cut and r not in rows]
    if missing:
        raise ValueError(f"score rows missing for {missing} (neither scored nor declared cut)")
    n = len(ids)
    idx, signs = bootstrap_indices(n), flip_signs(n)
    shas = {"bootstrap": check_pinned("bootstrap", idx), "signflip": check_pinned("signflip", signs)}
    core = [r for r in REQUIRED_RUNS + cuttable if r not in cut]
    ks = {r: k for r in core}
    for r in rows:
        if r not in ks:
            ks[r] = run_k(rows[r], ids, k if r in BONUS_RUNS else 1)
    counts = {r: per_problem_counts(rows[r], ids, ks[r]) for r in ks}
    strict = {r: per_problem_counts(rows[r], ids, ks[r], "correct_strict") for r in core}
    s0 = {r: per_problem_counts(rows[r], ids, 1) for r in ks}
    s0_strict = {r: per_problem_counts(rows[r], ids, 1, "correct_strict") for r in core}
    sc = Scores(counts, ks, idx, signs)
    sc_strict = Scores(strict, {r: k for r in core}, idx, signs)

    mk = None
    marker_table = {}
    if marker_fn is not None and teacher is not None:
        vec: dict[str, dict[str, np.ndarray]] = {m: {} for m in P3_MARKERS}
        p3_runs = [r for r in (B0, B0Z, N100, N100_S1, N300, N300_S1, N1K, N3K) if r in counts and r in core]
        for m in P3_MARKERS:
            for r in p3_runs:
                vec[m][r] = marker_vector(marker_fn(rows[r], m, True, ks[r]), ids)
        mk = Markers(vec, idx)
        for r in ks:
            marker_table[r] = {}
            for m in DESCRIPTIVE_MARKERS:
                if m == "think_closed" and C.get_run(r).group not in ("B0z", "student"):
                    continue
                stop_only = m in STOP_ONLY_MARKERS
                v = marker_vector(marker_fn(rows[r], m, stop_only, ks[r]), ids)
                ok = ~np.isnan(v)
                marker_table[r][m] = {"value": float(v[ok].mean()) if ok.any() else None, "stop_only": stop_only,
                                      "n_problems": int(ok.sum())}
    teacher_n1k = None if teacher is None else {m: float(teacher["N1k"][m]) for m in P3_MARKERS}

    primary = decide(sc, cut=cut, sample0=s0, mk=mk, teacher=teacher_n1k)
    strict_d = decide(sc_strict, cut=cut, sample0=s0_strict, mk=mk, teacher=teacher_n1k)
    seed = seed_inflated(primary, sc, cut)
    anchor = anchor_wording(primary, sc, s0, cut=cut, mk=mk, teacher=teacher_n1k)
    sessions = {r: sessions_of(rows[r], ids, ks[r]) for r in ks}

    sess = None
    if anchor_rows is not None and anchor_ids is not None:
        anc = {a: per_problem_counts(rr, anchor_ids, 1) for a, rr in anchor_rows.items() if a.startswith(C.ANCHOR_PREFIX)}
        sess = {"per_session": {}, "drift": False, "assessed": True}
        try:
            b0_orig = per_problem_counts(rows[B0], anchor_ids, 1)
        except ValueError as e:           # e.g. B0 generated on MATH-250 only (§9.4 step 7): 48 anchor problems missing
            b0_orig = None
            sess.update(assessed=False, not_assessed_because=f"B0-original is not on every anchor problem: {e}; "
                                                             f"no contrast can be labelled session-confounded")
        if anc and b0_orig is not None:
            sess.update(session_drift(anc, b0_orig))
        covered = {a[len(C.ANCHOR_PREFIX):] for a in anc}
        sess["sessions_without_anchor"] = sorted(set().union(*sessions.values()) - covered)
        if dropped_anchors:
            sess["dropped_anchors"] = sorted(dropped_anchors)
        late = {a: per_problem_counts(rr, anchor_ids, 1) for a, rr in (late_anchor_rows or {}).items()}
        if late and b0_orig is not None:   # reported for every session (§5.9); not part of the drift label
            sess["post_pass_sessions"] = session_drift(late, b0_orig)["per_session"]
        if RERUN in anchor_rows:          # §5.9 byte-identity re-run: accuracy difference only, no decision
            probs = C.rerun_problems(anchor_rows[RERUN], rows[N1K])
            sess["rerun_check"] = {"comparable": not probs, "not_comparable_because": probs}
            try:
                ridx = bootstrap_indices(len(anchor_ids))
                check_pinned("bootstrap", ridx)
                rc = {RERUN: per_problem_counts(anchor_rows[RERUN], anchor_ids, 1),
                      N1K_SAMPLE0: per_problem_counts(rows[N1K], anchor_ids, 1)}
                sess["rerun"] = summarize(Scores(rc, {RERUN: 1, N1K_SAMPLE0: 1}, ridx), D(RERUN, N1K_SAMPLE0),
                                          signflip=False)
            except ValueError as e:       # e.g. N1k-s0 generated on MATH-250 only (§9.4 step 7)
                sess["rerun"] = {"error": str(e)}
    drift = bool(sess and sess["drift"])

    # every run a verdict depends on: P1 also on its replicates through the §7.6 rule
    p1_arms = [N100, B0, N100_S1] + ([N100_D1] if N100_D1 not in cut else [])
    arms = {"P1": p1_arms, "P2": [N1K, B0], "P4": [N1K, E1], "P5": [N1K, C1K, B0],
            "P3": [B0, B0Z, N100, N300, N1K, N100_S1] + ([N300_S1] if N300_S1 not in cut else []),
            "P1_reading": p1_arms}
    verdicts = {}
    for key, pv in primary["verdicts"].items():
        labels, notes = list(pv["labels"]), list(pv["notes"])
        if key in seed["changed"]:
            labels.append("seed-sensitive")
            if key in seed["method_driven"]:
                notes.append("the change already appears with σ̂²_seed = 0 (normal tails instead of the sign-flip "
                             "and bootstrap tails), so it is method-driven, not seed noise")
        if strict_d["verdicts"].get(key, {}).get("verdict") != pv["verdict"]:
            labels.append("extraction-sensitive")
        if key in ("P1", "P2", "P1_reading") and anchor["prompt_relative"]:
            labels.append("prompt-relative wording")
        if all(a in ks for a in arms[key]) and session_confounded(arms[key], sessions, drift):
            labels.append("session-confounded")
        if k == 1 and B0 in arms[key]:
            labels.append("single exemplar set")
        if key in ("P2", "P4", "P5"):          # §7.6 "Single seed elsewhere": one training seed per arm
            notes.append(f"conditional on training seed 0 (§7.6); seed-inflated check: {seed['verdicts'][key]}")
        wording = _wording(key, pv["verdict"], primary, anchor["prompt_relative"])
        verdicts[key] = {**pv, "labels": labels, "notes": notes, "wording": wording,
                         "strict_verdict": strict_d["verdicts"].get(key, {}).get("verdict")}

    # change 25: the H run against the random-problem run of its size, and against B0; descriptive only
    h_pairs = [] if h_run is None else [D(h_run, H_BASELINE[h_run]), D(h_run, B0)]
    explo_pairs = [D(E1, N300), D(N300, B0), D(N3K, N1K), D(N3K, B0)] + h_pairs + \
                  [c for b in BONUS_RUNS for c in (D(b, N1K), D(b, B0))]
    exploratory = {"contrasts": {c.name: summarize(sc, c, sample0=s0) for c in explo_pairs
                                 if all(sc.has(r) for r, _ in c.weights)},
                   "seed_differences": seed["pairs"],
                   "b0_exemplar_sets": exemplar_set_accuracy(rows[B0], ids, k),
                   "qwen_reported": {"B0": sc.acc(B0), "B0m": sc.acc("B0m") if sc.has("B0m") else None,
                                     "qwen_base_math_4shot_cot": QWEN_BASE_MATH,
                                     "label": "MATH (4-shot, CoT), prompt unspecified; not directly comparable"},
                   "ref": {"Ref": sc.acc("Ref") if sc.has("Ref") else None,
                           "Ref@8k": sc.acc("Ref@8k") if sc.has("Ref@8k") else None,
                           "qwen3_report_math500": QWEN_REF_MATH500},
                   "length_profile": {r: length_profile(rows[r], ids, ks[r]) for r in ks},
                   "proposal_p5_wording": _proposal_p5(primary),
                   "strata": {"level": strata(sc, levels, contrasts=[D(N1K, B0, "P2"), D(N100, B0, "P1"),
                                                                     D(N1K, E1, "P4"), D(N1K, C1K, "P5_D")]),
                              "subject": strata(sc, subjects, contrasts=[D(N1K, B0, "P2"), D(N100, B0, "P1"),
                                                                         D(N1K, E1, "P4"), D(N1K, C1K, "P5_D")])}}
    if mk is not None and N3K in counts:
        exploratory["n3k_rescaled"] = _n3k_rescaled(sc, mk, teacher_n1k)
    if dev is not None and marker_fn is not None and teacher is not None:
        exploratory["dev_crossings"] = dev_crossings(dev["rows"], dev["ids"], marker_fn, teacher["dev"])
    accs = {r: {"acc": sc.acc(r), "se_clt": clt_se(sc.scores(r)), "k": ks[r], "sessions": sorted(sessions[r]),
                **scoring_counts(rows[r], ids, ks[r])} for r in ks}
    if full500 is not None:
        for r, rr in full500["rows"].items():
            try:
                c500 = per_problem_counts(rr, full500["ids"], ks.get(r, k))
                accs.setdefault(r, {})["acc_500_descriptive"] = int(c500.sum()) / (len(full500["ids"]) * ks.get(r, k))
            except ValueError:
                accs.setdefault(r, {})["acc_500_descriptive"] = None
    return {"n": n, "k": k, "cut": sorted(cut), "matrices": shas, "accuracy": accs, "markers": marker_table,
            "primary": primary, "strict": strict_d, "seed_inflated": seed, "anchor_b0z": anchor,
            "sessions": sess, "verdicts": verdicts, "exploratory": exploratory}


def _wording(key: str, verdict: str, primary: dict, prompt_relative: bool) -> str:
    """§7.8 and §7.10 wording."""
    con = primary["contrasts"]
    if verdict == INCONCLUSIVE and key in ("P1", "P2", "P4"):
        text = inconclusive_wording(con[key]["mdd"], con[key]["n"])
        if no_difference_allowed(con[key]["ci90"]):
            text += "; the 90% interval of D lies inside ±3 points, so a 'no difference' statement is allowed (exploratory)"
        return text
    if verdict == INCONCLUSIVE and key == "P5":
        return inconclusive_wording(con["P5_D"]["mdd"], con["P5_D"]["n"]) + " (for D(N1k, C1k))"
    if prompt_relative and verdict == SUPPORTED and key == "P1":
        return "N100 is below the 4-shot-prompted base"
    if prompt_relative and verdict == SUPPORTED and key == "P2":
        return "N1k beats the 4-shot-prompted base"
    if prompt_relative and key == "P1_reading":
        return "the mechanism wording ('format before skill') is not used (§7.10)"
    return verdict


def _proposal_p5(primary: dict) -> dict:
    """§7.5: the proposal's P5 wording, for an appendix table only, never a test of P5."""
    d, g = primary["contrasts"]["P5_D"], primary["contrasts"]["P2"]["D"]
    lo, hi = d["ci95"]
    return {"label": "not a test of P5: an interval that includes zero is expected under low power",
            "ci95_D_N1k_C1k": d["ci95"], "interval_includes_0": lo <= 0 <= hi,
            "interval_within_G_over_3": abs(g) > 0 and -abs(g) / 3 <= lo and hi <= abs(g) / 3}


def _n3k_rescaled(sc: Scores, mk: Markers, teacher: dict[str, float]) -> dict:
    """§6.4 and §7.9: a'(N3k) and m'(N3k), descriptive (N3k is not on the P3 grid)."""
    g = sc.total(N1K) - sc.total(B0)
    out = {"a_prime": None if g == 0 else (sc.total(N3K) - sc.total(B0)) / g, "m_prime": {}}
    for m in P3_MARKERS:
        den = teacher[m] - mk.value(m, B0)
        out["m_prime"][m] = None if den == 0 else (mk.value(m, N3K) - mk.value(m, B0)) / den
    return out


def dev_crossings(rows: dict[str, list[dict]], ids: list[str], marker_fn, teacher_dev: dict) -> dict:
    """§6.3 sensitivity (exploratory): the P3 crossing points on DEV, k = 1, with markers rescaled against the
    teacher's DEV solutions. Point estimates only. Anchors B0 and, if present, B0z."""
    need = [B0, N100, N300, N1K]
    if any(r not in rows for r in need):
        return {"available": False, "missing": [r for r in need if r not in rows]}
    runs = [r for r in (B0, B0Z, N100, N300, N1K) if r in rows]
    n = len(ids)
    idx = np.arange(n, dtype=np.int64)[None, :]
    try:
        sc = Scores({r: per_problem_counts(rows[r], ids, 1) for r in runs}, {r: 1 for r in runs}, idx)
    except ValueError as e:                       # exploratory: an incomplete DEV file is reported, not fatal
        return {"available": False, "error": str(e)}
    mk = Markers({m: {r: marker_vector(marker_fn(rows[r], m, True, 1), ids) for r in runs} for m in P3_MARKERS},
                 idx)
    t = {m: float(teacher_dev[m]) for m in P3_MARKERS}
    out = {"available": True}
    for a in (B0, B0Z):
        if a in runs:
            pt = p3_point(sc, mk, t, a, GRID_S0, list(P3_MARKERS))
            out[a] = {"acc_crossing": pt["acc_crossing"], "a_prime": pt["a_prime"],
                      "markers": {m: {"crossing": v["crossing"], "m_prime": v["m_prime"]} for m, v in pt["markers"].items()}}
    return out

# ---------------------------------------------------------------- loading (§11) and the CLI


def load_score_rows(path: Path, run_id: str, dataset: str) -> list[dict]:
    """A score file, every row checked against the §11 schema (C.validate_row) and its run id and dataset."""
    if not Path(path).exists():
        raise ValueError(f"{path} not found: {run_id} is neither scored nor declared cut")
    rows = C.read_jsonl(path)
    for r in rows:
        errs = C.validate_row(r, "score")
        if errs:
            raise ValueError(f"{path}: bad score row: {'; '.join(errs)}")
        if r["run_id"] != run_id or r["dataset"] != dataset:
            raise ValueError(f"{path}: row of {r['run_id']} / {r['dataset']} in the file of {run_id} / {dataset}")
    vals = {r.get("logit_bias_sha256") for r in rows}
    if len(vals) > 1:
        raise ValueError(f"{path}: rows with different logit_bias_sha256 {sorted(map(str, vals))} (deviation 3)")
    return rows


def check_one_bias(rows: dict[str, list[dict]]) -> str | None:
    """Deviation 3: every base-model run in the analysis was decoded with the same logit_bias (Ref is a separate
    checkpoint). Returns that value; raises if two runs differ."""
    vals = {r: rs[0].get("logit_bias_sha256") for r, rs in rows.items() if rs and C.get_run(r).group != "Ref"}
    if len(set(vals.values())) > 1:
        raise ValueError(f"base-model runs decoded with different logit_bias: {vals} (deviation 3)")
    return next(iter(vals.values()), None)


def default_marker_fn(rows, marker, stop_only, k):
    """eval/markers.py's per-problem aggregation (INTERFACES §8.2), imported lazily so the statistics can be
    tested without it."""
    from eval import markers as M
    if tuple(M.P3_MARKERS) != P3_MARKERS:
        raise ValueError(f"markers.P3_MARKERS {M.P3_MARKERS} != {P3_MARKERS} (§6.2)")
    return M.per_problem(rows, marker, stop_only=stop_only, k=k)


def run(results_root: Path, data_root: Path, hashes: Path, *, k: int | None, subset: str | None,
        teacher_path: Path | None, out_dir: Path | None, marker_fn=default_marker_fn,
        manifests: Path | None = None) -> dict:
    """Load everything, analyse and write `stats[-math250].json` and `.md` under `out_dir`."""
    results_root = Path(results_root)
    sp_path = C.single_pass_marker(results_root)
    if not sp_path.exists():
        raise ValueError(f"{sp_path} not found: statistics run after the single MATH-500 scoring pass (§8)")
    sp = json.loads(sp_path.read_text(encoding="utf-8"))
    k = sp["k"] if k is None else k
    if k != sp["k"]:
        raise ValueError(f"--k {k} differs from the single pass's k {sp['k']}")
    subset = sp.get("subset", "all") if subset is None else subset
    if subset != sp.get("subset", "all"):
        raise ValueError(f"--subset {subset} differs from the single pass's subset {sp.get('subset')}")
    cut = set(sp.get("cut", []))
    h_rule = C.h_rule_output(manifests)        # change 25: which H run exists, from manifests/hard_stats.json
    if "h_rule" not in sp:
        raise ValueError(f"{sp_path} has no h_rule: it was not written by this score.py (change 25)")
    if sp["h_rule"] != h_rule or sp.get("h_stats_sha256") != C.h_stats_sha256(manifests):
        raise ValueError(f"single_pass.json was declared with h_rule {sp['h_rule']!r} and {C.H_STATS_NAME} sha256 "
                         f"{sp.get('h_stats_sha256')}, but the file now gives {h_rule!r} and "
                         f"{C.h_stats_sha256(manifests)}: the H list changed after the single pass")
    errs = C.validate_single_pass([r for r in sp["runs"] if C.h_slot(r) in C.SINGLE_PASS_RUNS], cut, subset, k, h_rule)
    if errs:
        raise ValueError("single_pass.json: " + "; ".join(errs))

    problems = C.load_problems("math500", data_root, hashes, check_sha=True)
    sel = problems if subset == "all" else C.select(problems, C.math250_ids(problems))   # index order
    ids = [p.unique_id for p in sel]
    rows: dict[str, list[dict]] = {}
    for r in REQUIRED_RUNS + cuttable_runs(set(sp["runs"]) | cut, h_rule):
        if r in cut:
            continue
        rows[r] = load_score_rows(C.score_path(r, "math500", results_root), r, "math500")
    for r in BONUS_RUNS + REFERENCE_RUNS:
        p = C.score_path(r, "math500", results_root)
        if p.exists():
            rows[r] = load_score_rows(p, r, "math500")
    check_one_bias(rows)
    anchor_ids = C.select(problems, C.anchor_ids(problems))
    # §5.9 anchors and the re-run: the single pass's declaration is authoritative; the files must match it. An anchor
    # or re-run score file the pass did not declare is accepted only from a session after the pass (scored in the
    # bonus pass, C.check_score_allowed); it is reported, and never feeds the drift label of the core contrasts.
    declared = sorted(sp.get("anchors", []))
    found = sorted(p.stem for p in (results_root / "scores").glob(f"{C.ANCHOR_PREFIX}*.jsonl"))
    pass_sessions = set(sp.get("sessions", []))
    late_rows = {a: load_score_rows(C.score_path(a, "math500", results_root), a, "math500")
                 for a in sorted(set(found) - set(declared))}
    bad = sorted(set(declared) - set(found)) + [
        a for a, rr in late_rows.items() if a in sp.get("dropped_anchors", [])
        or {x["session_id"] for x in rr} != {a[len(C.ANCHOR_PREFIX):]} or a[len(C.ANCHOR_PREFIX):] in pass_sessions]
    if bad:
        raise ValueError(f"single_pass.json declares anchors {declared}, but {results_root / 'scores'} holds {found}")
    has_rerun = C.score_path(RERUN, "math500", results_root).exists()
    anchor_rows = {a: load_score_rows(C.score_path(a, "math500", results_root), a, "math500")
                   for a in declared + ([RERUN] if has_rerun else [])}
    if "rerun" in sp and (RERUN in sp["rerun"]) != has_rerun and not (
            has_rerun and not {r["session_id"] for r in anchor_rows[RERUN]} & pass_sessions):
        raise ValueError(f"single_pass.json declares rerun {sp['rerun']}, but {RERUN}.jsonl exists: {has_rerun}")
    # guard (i), §8: every MATH-500 row carries the pre-registration commit the single pass checked with git
    every = [x for rr in list(rows.values()) + list(anchor_rows.values()) + list(late_rows.values()) for x in rr]
    pre = sorted({str(x.get("prereg_commit")) for x in every})
    if not sp.get("prereg_commit") or pre != [sp["prereg_commit"]]:
        raise ValueError(f"guard (i), §8: every MATH-500 score row must carry the single pass's pre-registration "
                         f"commit {sp.get('prereg_commit')}; found {pre}")
    teacher_path = Path(teacher_path) if teacher_path else C.summary_dir(results_root) / "teacher_markers.json"
    if not teacher_path.exists():
        raise ValueError(f"{teacher_path} not found: P3 needs the teacher values (§6.3, markers.py teacher)")
    teacher = json.loads(teacher_path.read_text(encoding="utf-8"))
    for part in ("N1k", "dev"):
        lacking = [m for m in P3_MARKERS if not isinstance((teacher.get(part) or {}).get(m), (int, float))]
        if lacking:
            raise ValueError(f"{teacher_path}: {part} has no value for {lacking} (§6.3)")
    dev = None
    dev_rows = {r: load_score_rows(C.score_path(r, "dev", results_root), r, "dev")
                for r in (B0, B0Z, N100, N300, N1K) if C.score_path(r, "dev", results_root).exists()}
    if dev_rows:
        dev = {"rows": dev_rows, "ids": [p.unique_id for p in C.load_problems("dev", data_root, hashes)]}
    full500 = None
    if subset == "math250":
        full500 = {"ids": [p.unique_id for p in problems], "rows": rows}
    res = analyse(ids, [p.level for p in sel], [p.subject for p in sel], rows, k, cut=cut, teacher=teacher,
                  marker_fn=marker_fn, anchor_rows=anchor_rows, anchor_ids=[p.unique_id for p in anchor_ids],
                  full500=full500, dev=dev, late_anchor_rows=late_rows,
                  dropped_anchors=list(sp.get("dropped_anchors", [])), h_rule=h_rule)
    res["meta"] = {
        "h_rule": h_rule, "h_stats_sha256": C.h_stats_sha256(manifests),
        "protocol": "docs/protocol-distillation.md §1.4, §6.1, §6.4, §7, §9.4",
        "dataset": "math500", "subset": subset, "n": len(ids), "k": k, "cut": sorted(cut),
        "run_ids": sorted(rows) + sorted(anchor_rows) + sorted(late_rows),
        "score_commits": {r: sorted({x["score_commit"] for x in rr})
                          for r, rr in {**rows, **anchor_rows, **late_rows}.items()},
        "prereg_commits": pre,
        "manifest_sha256": C.load_hashes(hashes).get("manifest_sha256"),
        "teacher_markers": {"path": str(teacher_path), "sha256": C.sha256_file(teacher_path)},
        "teacher_descriptive": (teacher.get("descriptive") or {}).get("N1k"),
        "single_pass": sp, "stats_commit": C.git_commit(), "numpy": np.__version__,
        "numpy_validated": NUMPY_VALIDATED,
        "bootstrap": f"numpy.random.default_rng({BOOT_SEED}).integers(0, n, size=({N_BOOT}, n))",
        "signflip": f"numpy.random.default_rng({FLIP_SEED}).integers(0, 2, size=({N_FLIP}, n)) * 2 - 1",
        "matrix_sha256": res["matrices"], "percentile_method": f"numpy.percentile(method='{PERCENTILE_METHOD}')",
        "clt_se": "sqrt(var(ddof=1) / n)"}
    out_dir = Path(out_dir) if out_dir else C.summary_dir(results_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "stats" if subset == "all" else "stats-math250"
    C.write_json(out_dir / f"{stem}.json", _jsonable(res))
    (out_dir / f"{stem}.md").write_text(render_markdown(res), encoding="utf-8")
    return res


def _jsonable(x):
    """NaN and inf become null; numpy scalars become Python numbers; dict keys become strings."""
    if isinstance(x, dict):
        return {str(key): _jsonable(v) for key, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in (sorted(x) if isinstance(x, set) else x)]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    return x

# ---------------------------------------------------------------- Markdown tables


def _pts(x) -> str:
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{100 * x:.1f}"


def _p(x) -> str:
    return "–" if x is None else (f"{x:.4f}" if x >= 1e-4 else f"{x:.1e}")


def _cross(n) -> str:
    return "> 1,000" if n == NEVER else f"{n:,}"


def render_markdown(res: dict) -> str:
    """The summary tables (§7.2 Table 5 format, §7.4, §7.8, §7.10, §6.4, §7.9)."""
    meta = res.get("meta", {})
    L = [f"# Pre-registered statistics ({meta.get('subset', 'all')}, n = {res['n']}, k = {res['k']})", "",
         "Generated by `analysis/stats.py`. Points are percentage points. Every number below traces to the run ids and "
         "commits listed here (§11).", ""]
    for key in ("run_ids", "cut", "prereg_commits", "manifest_sha256", "stats_commit", "numpy", "bootstrap",
                "signflip", "matrix_sha256", "percentile_method", "clt_se"):
        if key in meta:
            L.append(f"- **{key}**: `{meta[key]}`")
    if "score_commits" in meta:
        L.append(f"- **score_commits**: `{meta['score_commits']}`")
    L += ["", "## Verdicts (§7.8)", "", "| Prediction | Verdict | Strict | Labels | Wording / notes |", "|---|---|---|---|---|"]
    for key in ("P2", "P1", "P1_reading", "P4", "P5", "P3"):
        v = res["verdicts"].get(key)
        if v:
            L.append(f"| {key} | {v['verdict']} | {v.get('strict_verdict')} | {', '.join(v['labels']) or '–'} | "
                     f"{'; '.join([v['wording']] + v['notes'] + v.get('reasons', []))} |")
    pr = res["primary"]
    def labels_of(key):
        v = res["verdicts"].get(key)
        return ", ".join(v["labels"]) if v and v["labels"] else "–"
    L += ["", "## Holm family, m = 4 (§7.4)", "",
          "| Prediction | p (unadjusted) | p̃ (Holm) | p̃ seed-inflated | p̃ strict | Labels |", "|---|---|---|---|---|---|"]
    for key in FAMILY:
        L.append(f"| {key} | {_p(pr['holm']['raw'][key])} | {_p(pr['holm']['adjusted'][key])} | "
                 f"{_p(res['seed_inflated']['holm_adjusted'][key])} | {_p(res['strict']['holm']['adjusted'][key])} | "
                 f"{labels_of(key)} |")
    L += ["", "## Contrasts (Miller Table 5 format, §7.2)", "",
          "Unadjusted intervals and p-values are descriptive; the Holm p̃ of the Holm family is shown next to them (§7.4). "
          "On the P5 rows, p̃ is the Holm-adjusted p_TOST.", "",
          "| Contrast | D | 95% CI | SE (CLT) | corr | sign-flip p | p̃ (Holm) | McNemar p (sample 0) | MDD | Labels |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    rows = list(pr["contrasts"].items()) + [(f"replicate {r}", s) for r, s in pr["replicates"].items()] + \
        [(f"B0z anchor {key}", s) for key, s in res["anchor_b0z"]["b0z"].items()] + \
        [(f"B0z anchor, replicate {key}", s) for key, s in res["anchor_b0z"].get("b0z_replicates", {}).items()] + \
        [(f"seed difference {key} (§7.6)", s) for key, s in res["seed_inflated"]["pairs"].items()] + \
        [(f"exploratory {key}", s) for key, s in res["exploratory"]["contrasts"].items()]
    for name, s in rows:
        corr = "–" if s.get("corr") is None else f"{s['corr']:.3f}"
        fam = name.split("_")[0] if name.split("_")[0] in FAMILY else None
        p_adj = _p(pr["holm"]["adjusted"][fam]) if fam else "–"
        name = name if name.endswith(s["contrast"]) else f"{name}: {s['contrast']}"
        L.append(f"| {name} | {_pts(s['D'])} | [{_pts(s['ci95'][0])}, {_pts(s['ci95'][1])}] | "
                 f"{_pts(s['se_clt'])} | {corr} | {_p(s.get('p_signflip'))} | {p_adj} | "
                 f"{_p(s.get('mcnemar_sample0', {}).get('p'))} | {_pts(s['mdd'])} | {labels_of(fam) if fam else '–'} |")
    t = pr["tost"]
    L += ["", "## P5 TOST (§7.3)", "", f"- p_u = {_p(t['p_u'])} (#ū* ≥ 0: {t['count_u_ge_0']}), "
          f"p_l = {_p(t['p_l'])} (#l̄* ≤ 0: {t['count_l_le_0']}), p_TOST = {_p(t['p_tost'])}",
          f"- refutation: 95% interval of ū above 0: {t.get('u_ci95_above_0')} (deciding); the tail count read the "
          f"other way, (1 + #ū* ≤ 0) / 10,001 = {_p(t.get('p_u_le_0_descriptive'))} (#ū* ≤ 0: {t.get('count_u_le_0')})",
          f"- retained share R (descriptive only): {pr['retained_share_R']}"]
    if "p3" in pr:
        L += ["", "## P3 (§6.4, §7.8)", ""]
        for a, p3 in pr["p3"].items():
            L.append(f"### Anchor {a}: {p3['verdict']} {('(' + '; '.join(p3.get('reasons', [])) + ')') if p3.get('reasons') else ''}")
            for m, d in p3["drop"].items():
                L.append(f"- {m}: m(anchor) = {d['m_anchor']:.4g}, 95% CI [{d['ci95'][0]:.4g}, {d['ci95'][1]:.4g}], "
                         f"teacher {d['m_teacher']:.4g}, dropped: {d['dropped']}")
            if "full" in p3:
                f = p3["full"]
                L.append(f"- accuracy: a' = {f['a_prime']}, crossing {_cross(f['acc_crossing'])}")
                for m, md in f["markers"].items():
                    L.append(f"- {m}: m' = {md['m_prime']}, status {md['status']}, crossing {_cross(md['crossing'])}")
                b = p3["boot"]
                L.append(f"- bootstrap: style first {b['style_first']} / {b['n_boot']}, accuracy first {b['acc_first']} / "
                         f"{b['n_boot']}, invalid replicates {b['n_invalid']}")
                L.append(f"- seed condition: style first {p3['seed']['style_first']}, accuracy first {p3['seed']['acc_first']}")
            L.append("")
    s = res["seed_inflated"]
    L += ["## Seed-inflated check (§7.6)", "", f"- σ̂²_seed = {s['sigma2_seed']:.6g} (from {s['df_approx']} pair(s)); "
          f"changed verdicts: {s['changed'] or 'none'}", ""]
    if res.get("sessions"):
        se = res["sessions"]
        L += ["## Session anchors (§5.9)", "", f"- drift detected: {se['drift']}"
              + ("" if se.get("assessed", True) else f" (not assessed: {se.get('not_assessed_because')})")]
        for a, d in se.get("per_session", {}).items():
            L.append(f"- {a}: D = {_pts(d['D'])}, 95% CI [{_pts(d['ci95'][0])}, {_pts(d['ci95'][1])}]")
        for a, d in se.get("post_pass_sessions", {}).items():
            L.append(f"- {a} (after the single pass, reported only): D = {_pts(d['D'])}, "
                     f"95% CI [{_pts(d['ci95'][0])}, {_pts(d['ci95'][1])}]")
        if se.get("dropped_anchors"):
            L.append(f"- anchors left out of the single pass (incomplete): {se['dropped_anchors']}")
        if se.get("sessions_without_anchor"):
            L.append(f"- sessions without an anchor: {se['sessions_without_anchor']}")
        if "rerun" in se:
            d = se["rerun"]
            if "D" in d:
                L.append(f"- re-run N1k-s0 sample 0: D = {_pts(d['D'])}, 95% CI [{_pts(d['ci95'][0])}, "
                         f"{_pts(d['ci95'][1])}]")
            else:
                L.append(f"- re-run N1k-s0 sample 0: {d.get('error')}")
            chk = se.get("rerun_check", {})
            if chk and not chk.get("comparable"):
                L.append(f"- the re-run is not a fresh-session, identical-settings re-run (§5.9): "
                         f"{chk['not_comparable_because']}")
        L.append("")
    s500 = any("acc_500_descriptive" in a for a in res["accuracy"].values())
    L += ["## Accuracy (§6.1)", "", "| Run | Acc | SE | k | fallback-only correct | parse_status |"
          + (" Acc on all 500 (descriptive only, §9.4 step 7) |" if s500 else ""),
          "|---|---|---|---|---|---|" + ("---|" if s500 else "")]
    for r, a in res["accuracy"].items():
        L.append(f"| {r} | {_pts(a.get('acc'))} | {_pts(a.get('se_clt'))} | {a.get('k')} | {a.get('fallback_only_correct')} | "
                 f"{a.get('parse_status')} |" + (f" {_pts(a.get('acc_500_descriptive'))} |" if s500 else ""))
    if res.get("markers"):
        L += ["", "## Style markers (§6.2; length and both reflection rates on stopped outputs only, hit-limit rate "
              "beside them; reflection_rate_li is Li et al.'s keyword bank, descriptive, never in P3)",
              "", "| Run | " + " | ".join(DESCRIPTIVE_MARKERS) + " |", "|---|" + "---|" * len(DESCRIPTIVE_MARKERS)]
        td = meta.get("teacher_descriptive") or {}
        if td:
            L.append(f"| teacher (N1k targets) | – | – | – | – | – | – | "
                     f"{'–' if td.get('reflection_rate_li') is None else format(td['reflection_rate_li'], '.4g')} |")
        for r, ms in res["markers"].items():
            L.append(f"| {r} | " + " | ".join("–" if ms.get(m, {}).get("value") is None else f"{ms[m]['value']:.4g}"
                                             for m in DESCRIPTIVE_MARKERS) + " |")
    ex = res["exploratory"]
    L += ["", "## Exploratory (§7.7, §7.9)", "", "Labelled exploratory: none of these counts as support for any "
          "prediction.", "",
          f"- B0 accuracy per exemplar set: { {e: _pts(v) for e, v in ex['b0_exemplar_sets'].items()} }",
          f"- B0 {_pts(ex['qwen_reported']['B0'])}, B0m {_pts(ex['qwen_reported']['B0m'])}; Qwen report "
          f"{ex['qwen_reported']['qwen_base_math_4shot_cot']} ({ex['qwen_reported']['label']})",
          f"- Ref@32k {_pts(ex['ref']['Ref'])}, Ref@8k {_pts(ex['ref']['Ref@8k'])}; Qwen3 report "
          f"{ex['ref']['qwen3_report_math500']} (its own prompt and 32,768 setup)"]
    if "n3k_rescaled" in ex:
        L.append(f"- N3k: a' = {ex['n3k_rescaled']['a_prime']}, m' = {ex['n3k_rescaled']['m_prime']} (not on the P3 grid)")
    if "dev_crossings" in ex:
        L.append(f"- DEV crossing points (§6.3): `{ex['dev_crossings']}`")
    L += ["", "### Accuracy against output length, hit-limit and repetition (§7.9, exploratory, per output)", ""]
    for r, prof in ex.get("length_profile", {}).items():
        parts = [f"{kind.split('_', 1)[1]}: " + ", ".join(f"{b} {_pts(v['acc'])} (n = {v['n']})"
                                                          for b, v in prof.get(kind, {}).items())
                 for kind in ("by_length", "by_finish", "by_rep4")]
        L.append(f"- {r}: " + "; ".join(parts))
    L.append("")
    for kind, table in res["exploratory"]["strata"].items():
        L += [f"### By {kind}", "", "| Stratum | n | " + " | ".join(next(iter(table.values()))["contrasts"]) + " |",
              "|---|---|" + "---|" * len(next(iter(table.values()))["contrasts"])]
        for g, row in table.items():
            L.append(f"| {g} | {row['n']} | " + " | ".join(f"{_pts(c['D'])} ± {_pts(c['se_clt'])}"
                                                         for c in row["contrasts"].values()) + " |")
        L.append("")
    pw = res["exploratory"]["proposal_p5_wording"]
    L += ["## Appendix: the proposal's P5 wording (§7.5)", "", f"*{pw['label']}*", "",
          f"- 95% CI of D(N1k, C1k): [{_pts(pw['ci95_D_N1k_C1k'][0])}, {_pts(pw['ci95_D_N1k_C1k'][1])}]; includes 0: "
          f"{pw['interval_includes_0']}; within ±G/3: {pw['interval_within_G_over_3']}", ""]
    return "\n".join(L)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Pre-registered statistics (protocol §7) on results/scores/.")
    ap.add_argument("--k", type=int, default=None, help="core k (default: the single pass's k; must agree)")
    ap.add_argument("--subset", choices=("all", "math250"), default=None,
                    help="all 500, or MATH-250 (§9.4 step 7); default: the single pass's subset")
    ap.add_argument("--results-root", type=Path, default=C.RESULTS)
    ap.add_argument("--data-root", type=Path, default=C.DATA)
    ap.add_argument("--hashes", type=Path, default=C.HASHES)
    ap.add_argument("--manifests", type=Path, default=C.MANIFESTS,
                    help="the folder with hard_stats.json, which says which H run exists (change 25)")
    ap.add_argument("--teacher", type=Path, default=None,
                    help="teacher_markers.json (default: <results-root>/summary/teacher_markers.json)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: <results-root>/summary")
    a = ap.parse_args(argv)
    try:
        res = run(a.results_root, a.data_root, a.hashes, k=a.k, subset=a.subset, teacher_path=a.teacher,
                  out_dir=a.out_dir, manifests=a.manifests)
    except ValueError as e:
        sys.exit(str(e))
    for key in ("P2", "P1", "P4", "P5", "P3"):
        v = res["verdicts"].get(key)
        if v:
            print(f"{key}: {v['verdict']}" + (f" [{', '.join(v['labels'])}]" if v["labels"] else ""))


if __name__ == "__main__":
    main()
