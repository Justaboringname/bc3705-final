"""Unit tests for analysis/stats.py (protocol §1.4, §6.1, §6.4, §7.1-7.10, §9.4 step 7).

  python -m pytest -q eval/tests analysis/tests

Validated on numpy 2.4.6 (the version in prep/requirements-prep.lock), Python 3.11.15, macOS arm64.
The bootstrap and sign-flip matrices are pinned by sha256 under that numpy. NumPy guarantees Generator
streams only within one build and may change them in X.Y releases (§3.6), so the pin tests fail, on purpose,
under another numpy: the statistics would no longer be the pre-registered ones.

Synthetic scores only: no model, no MATH-500 generation and no MATH-500 scoring. The end-to-end tests read
the pinned MATH-500 file for ids, levels and subjects only, and skip when the gitignored data/ folder is absent.
"""
import hashlib
import itertools
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from analysis import stats as S  # noqa: E402

NUMPY_VALIDATED = "2.4.6"
HAVE_DATA = (C.DATA / "raw" / "math500-test.jsonl").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="gitignored data/ not present")

N, K = 500, 4
IDS = [f"p{i:03d}" for i in range(N)]
LEVELS = [1 + i % 5 for i in range(N)]
SUBJECTS = [("Algebra", "Geometry", "Number Theory")[i % 3] for i in range(N)]
B0, B0Z, N100, N100_S1, N100_D1 = S.B0, S.B0Z, S.N100, S.N100_S1, S.N100_D1
N300, N300_S1, N1K, E1, C1K, N3K = S.N300, S.N300_S1, S.N1K, S.E1, S.C1K, S.N3K
H1K, H300 = S.H1K, S.H300


@pytest.fixture(autouse=True)
def h_manifests(tmp_path, monkeypatch):
    """manifests/hard_stats.json as the selection rule leaves it with W = 1,500 (H1k-s0), in a tmp folder: S.run
    reads it (change 25), and the tests must not depend on the repository's own file."""
    d = tmp_path / "h-manifests"
    d.mkdir()
    C.write_json(d / C.H_STATS_NAME, {"n_failed": 1500, "run_id": "H1k-s0"})
    monkeypatch.setattr(C, "MANIFESTS", d)
    return d


@pytest.fixture(scope="module")
def mats():
    return S.bootstrap_indices(N), S.flip_signs(N)


def _sc(counts: dict, mats, k: int = K) -> S.Scores:
    idx, signs = mats
    return S.Scores({r: np.asarray(c, dtype=np.int64) for r, c in counts.items()}, {r: k for r in counts}, idx, signs)


def _base(seed: int = 7, k: int = K) -> np.ndarray:
    """B0's correct counts: a latent difficulty per problem, binomial counts out of k (test data only)."""
    rng = np.random.default_rng(seed)
    p = 1 / (1 + np.exp(-rng.normal(-0.5, 1.5, N)))
    return rng.binomial(k, p).astype(np.int64)


def _core(k: int = K, **over) -> dict:
    """Clear-cut counts for every core and control run: P2 supported (N1k = B0 + 2, capped), P1 supported (N100 =
    B0 - 1 and so are its replicates), P4 inconclusive (E1 = N1k, D = 0), P5 supported (C1k = N1k)."""
    b0 = _base(k=k)
    n1k = np.minimum(b0 + 2, k)
    n100 = np.maximum(b0 - 1, 0)
    out = {B0: b0, B0Z: b0.copy(), N100: n100, N100_S1: n100.copy(), N100_D1: n100.copy(),
           N300: b0.copy(), N300_S1: b0.copy(), N1K: n1k, E1: n1k.copy(), C1K: n1k.copy(), N3K: n1k.copy(),
           H1K: n1k.copy()}
    out.update(over)
    return out


def _rows(run: str, counts, k: int = K, ids=IDS, strict=None, session: str = "sA") -> list[dict]:
    """Light score rows for analyse(): sample j of problem i is correct iff j < count[i]."""
    strict = counts if strict is None else strict
    out = []
    for i, u in enumerate(ids):
        for j in range(k):
            c = int(j < counts[i])
            out.append({"run_id": run, "unique_id": u, "sample_idx": j, "correct": c,
                        "correct_strict": int(j < strict[i]), "session_id": session,
                        "exemplar_set": j % 4 if run == B0 else None, "n_gen_tokens": 1000 + 10 * j,
                        "finish_reason": "stop", "parse_status": "ok" if c else "no_box"})
    return out


def _analyse(counts: dict, *, k: int = K, cut=(), strict: dict | None = None, sessions: dict | None = None, **kw):
    rows = {r: _rows(r, c, k, strict=(strict or {}).get(r), session=(sessions or {}).get(r, "sA"))
            for r, c in counts.items() if r not in cut}
    return S.analyse(IDS, LEVELS, SUBJECTS, rows, k, cut=set(cut), **kw)

# ---------------------------------------------------------------- the pinned matrices (§3.6, §7.2, §7.3)


def test_numpy_is_the_validated_version():
    assert np.__version__ == NUMPY_VALIDATED, (
        f"these tests and the pinned matrix hashes were validated on numpy {NUMPY_VALIDATED}; this is "
        f"{np.__version__}. Use prep/requirements-prep.lock (§3.6).")


@pytest.mark.parametrize("n", [500, 250, 100])
def test_bootstrap_matrix_is_the_pinned_one(n):
    m = S.bootstrap_indices(n)
    assert m.shape == (10_000, n) and m.dtype == np.int64
    assert m.min() >= 0 and m.max() < n
    want = S.PINNED_SHA256[("bootstrap", n)]
    assert hashlib.sha256(np.ascontiguousarray(m, dtype="<i8").tobytes()).hexdigest() == want
    # the same as the contract's exact call, drawn from a fresh generator every time
    assert np.array_equal(m, np.random.default_rng(3705).integers(0, n, size=(10_000, n)))
    assert np.array_equal(m, S.bootstrap_indices(n))


def test_bootstrap_matrix_first_row_500():
    assert S.bootstrap_indices(500)[0, :5].tolist() == [296, 134, 345, 240, 435]


@pytest.mark.parametrize("n", [500, 250])
def test_signflip_matrix_is_the_pinned_one(n):
    s = S.flip_signs(n)
    assert s.shape == (10_000, n) and set(np.unique(s).tolist()) == {-1, 1}
    assert S.matrix_sha256(s) == S.PINNED_SHA256[("signflip", n)]
    assert np.array_equal(s, np.random.default_rng(3706).integers(0, 2, size=(10_000, n)) * 2 - 1)


def test_check_pinned_refuses_another_stream():
    m = S.bootstrap_indices(500).copy()
    m[0, 0] = (m[0, 0] + 1) % 500
    with pytest.raises(ValueError, match="pinned"):
        S.check_pinned("bootstrap", m)
    assert S.check_pinned("bootstrap", S.bootstrap_indices(7)) == S.matrix_sha256(S.bootstrap_indices(7))  # unpinned n

# ---------------------------------------------------------------- per-problem scores (§6.1)


def test_per_problem_counts_uses_first_k_samples_and_selected_ids():
    rows = [{"run_id": "x", "unique_id": u, "sample_idx": j, "correct": int(j == 0)} for u in ("a", "b", "c")
            for j in range(4)]
    assert S.per_problem_counts(rows, ["a", "b", "c"], 4).tolist() == [1, 1, 1]
    assert S.per_problem_counts(rows, ["c", "a"], 2).tolist() == [1, 1]          # k lowered (§5.7), subset (§9.4)
    with pytest.raises(ValueError, match="missing"):
        S.per_problem_counts(rows[:-1], ["a", "b", "c"], 4)
    with pytest.raises(ValueError, match="duplicate"):
        S.per_problem_counts(rows + rows[:1], ["a", "b", "c"], 4)
    with pytest.raises(ValueError, match="0 or 1"):
        S.per_problem_counts([{**rows[0], "correct": True}] + rows[1:], ["a", "b", "c"], 4)


def test_run_k_and_mixed_k_contrast(mats):
    rows = [{"unique_id": u, "sample_idx": 0} for u in IDS]
    assert S.run_k(rows, IDS, 8) == 1
    idx, signs = mats
    a = np.full(N, 2, dtype=np.int64)          # k = 4: s = 0.5
    b = np.ones(N, dtype=np.int64)             # k = 1: s = 1
    sc = S.Scores({"a": a, "b": b}, {"a": 4, "b": 1}, idx, signs)
    s = S.summarize(sc, S.D("a", "b"))
    assert s["D"] == -0.5 and s["ci95"] == [-0.5, -0.5] and s["boot_le_0"] == 10_000

# ---------------------------------------------------------------- paired bootstrap, CLT SE, correlation (§7.2)


def test_summary_matches_a_direct_float_computation(mats):
    idx, _ = mats
    a, b = _base(1), _base(2)
    sc = _sc({"A": a, "B": b}, mats)
    s = S.summarize(sc, S.D("A", "B"))
    d = (a - b) / K
    assert s["D"] == pytest.approx(d.mean(), abs=1e-15)
    assert s["se_clt"] == pytest.approx(math.sqrt(d.var(ddof=1) / N), rel=1e-12)   # Miller Eq. 7, 1/(n-1)
    assert s["corr"] == pytest.approx(np.corrcoef(a / K, b / K)[0, 1], rel=1e-12)
    dstar = d[idx].mean(axis=1)
    lo, hi = np.percentile(dstar, [2.5, 97.5])
    assert s["ci95"] == pytest.approx([lo, hi], abs=1e-12)
    assert s["boot_ge_0"] == int(((a - b)[idx].sum(axis=1) >= 0).sum())
    assert s["mdd"] == pytest.approx(2.8015852 * s["se_clt"], rel=1e-6)


def test_correlation_of_a_constant_run_is_none(mats):
    sc = _sc({"A": np.full(N, 4), "B": _base()}, mats)
    assert S.summarize(sc, S.D("A", "B"))["corr"] is None

# ---------------------------------------------------------------- sign-flip test (§7.3)


def test_signflip_count_by_full_enumeration():
    # 5 problems, all 32 sign vectors. Σx = 7; |s·x| >= 7 iff the flipped set F has Σ_F <= 0 or Σ_F >= 7:
    # F in {}, {3}, {1, 3} and their complements, so 6 of 32 (worked by hand).
    x = np.array([3, 1, 2, -1, 2], dtype=np.int64)
    every = np.array(list(itertools.product((-1, 1), repeat=5)), dtype=np.int64)
    p, count = S.signflip_p(x, every)
    assert count == 6 and p == 7 / 33
    # the pinned 10,000 x 5 draw (numpy 2.4.6) approximates the exact 6/32 within Monte Carlo error
    p_mc, c_mc = S.signflip_p(x, S.flip_signs(5))
    assert c_mc == 1849 and p_mc == 1850 / 10_001
    assert abs(c_mc / 10_000 - 6 / 32) < 4 * math.sqrt(6 / 32 * 26 / 32 / 10_000)


def test_signflip_ties_are_exact():
    p, count = S.signflip_p(np.array([1, -1, 1, -1], dtype=np.int64), S.flip_signs(4))   # D = 0: every flip ties
    assert count == 10_000 and p == 1.0
    p, count = S.signflip_p(np.ones(5, dtype=np.int64), S.flip_signs(5))              # only all-equal signs tie
    assert count == 625 and p == 626 / 10_001


def test_signflip_strong_effect_gives_the_minimum_p(mats):
    sc = _sc({"A": np.minimum(_base() + 1, K), "B": _base()}, mats)
    s = S.summarize(sc, S.D("A", "B"))
    assert s["signflip_count"] == 0 and s["p_signflip"] == 1 / 10_001

# ---------------------------------------------------------------- McNemar (§7.3, descriptive)


def test_mcnemar_exact_hand_cases():
    one, zero = np.ones(5, dtype=np.int64), np.zeros(5, dtype=np.int64)
    assert S.mcnemar_exact(np.array([1, 1, 1, 0]), np.array([0, 0, 0, 0])) == {"n10": 3, "n01": 0, "p": 0.25}
    assert S.mcnemar_exact(one, one)["p"] == 1.0
    assert S.mcnemar_exact(np.array([1, 0, 1, 0]), np.array([0, 1, 0, 1]))["p"] == 1.0
    assert S.mcnemar_exact(one, zero)["p"] == 2 / 32


def test_mcnemar_matches_scipy_when_available():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    for _ in range(20):
        a, b = rng.integers(0, 2, 60), rng.integers(0, 2, 60)
        m = S.mcnemar_exact(a, b)
        want = stats.binomtest(m["n10"], m["n10"] + m["n01"], 0.5).pvalue if m["n10"] + m["n01"] else 1.0
        assert m["p"] == pytest.approx(want, rel=1e-12)

# ---------------------------------------------------------------- Holm, m = 4 (§7.4)


def test_holm_hand_examples():
    # sorted P5 .005, P1 .01, P4 .03, P2 .04 -> 4·.005 = .02, 3·.01 = .03, 2·.03 = .06, max(.06, 1·.04) = .06
    assert S.holm({"P1": .01, "P2": .04, "P4": .03, "P5": .005}) == pytest.approx(
        {"P5": .02, "P1": .03, "P4": .06, "P2": .06})
    # E1 cut: P4 enters with p = 1 (§7.4 item 1, §9.4 step 5); m stays 4
    assert S.holm({"P1": .01, "P2": .04, "P4": None, "P5": .005}) == pytest.approx(
        {"P5": .02, "P1": .03, "P2": .08, "P4": 1.0})
    # the running maximum and the cap at 1
    assert S.holm({"P1": .01, "P2": .011, "P4": .012, "P5": .2}) == pytest.approx(
        {"P1": .04, "P2": .04, "P4": .04, "P5": .2})
    assert S.holm({"P1": .3, "P2": .5, "P4": .4, "P5": .6}) == pytest.approx({"P1": 1, "P2": 1, "P4": 1, "P5": 1})
    # P2 with the smallest p is tested at α/4 (§7.4 item 5)
    assert S.holm({"P1": .9, "P2": .0124, "P4": .9, "P5": .9})["P2"] < .05 < \
        S.holm({"P1": .9, "P2": .0126, "P4": .9, "P5": .9})["P2"]
    with pytest.raises(ValueError):
        S.holm({"P1": .1, "P2": .1, "P4": .1})

# ---------------------------------------------------------------- the §7.8 table, rule by rule


@pytest.mark.parametrize("p, sign, want", [
    (0.01, +1, S.SUPPORTED), (0.01, -1, S.REFUTED), (0.2, +1, S.INCONCLUSIVE), (0.01, 0, S.INCONCLUSIVE),
    (0.05, +1, S.INCONCLUSIVE)])
def test_p2_p4_rows(p, sign, want):
    assert S.decide_directional(p, sign, +1) == want


@pytest.mark.parametrize("p, s0, reps, want, labels", [
    (0.01, -1, {N100_S1: -1, N100_D1: -1}, S.SUPPORTED, []),
    (0.01, +1, {N100_S1: +1, N100_D1: +1}, S.REFUTED, []),
    (0.30, -1, {N100_S1: -1}, S.INCONCLUSIVE, []),
    (0.01, -1, {N100_S1: +1}, S.INCONCLUSIVE, ["seed-sensitive"]),
    (0.01, -1, {N100_S1: -1, N100_D1: +1}, S.INCONCLUSIVE, ["data-sensitive"]),
    (0.01, +1, {N100_S1: -1, N100_D1: -1}, S.INCONCLUSIVE, ["seed-sensitive", "data-sensitive"]),
    (0.01, -1, {N100_S1: 0}, S.INCONCLUSIVE, ["seed-sensitive"]),
])
def test_p1_rows_and_replicate_rule(p, s0, reps, want, labels):
    assert S.decide_p1(p, s0, reps) == (want, labels)


@pytest.mark.parametrize("p1, mp, want", [
    (S.SUPPORTED, {"length": 0.5, "reflection_rate": 1.2}, S.SUPPORTED),
    (S.SUPPORTED, {"length": 0.49, "reflection_rate": 1.0}, S.INCONCLUSIVE),       # did not move
    (S.SUPPORTED, {"length": 0.9, "reflection_rate": 1.21}, S.INCONCLUSIVE),       # overshot
    (S.SUPPORTED, {"length": None, "reflection_rate": 1.0}, S.INCONCLUSIVE),
    (S.INCONCLUSIVE, {"length": 1.0, "reflection_rate": 1.0}, S.NOT_APPLICABLE),
])
def test_p1_reading_rows(p1, mp, want):
    assert S.decide_p1_reading(p1, mp)[0] == want


@pytest.mark.parametrize("p, u_above, l_below, p2, want, note", [
    (0.01, False, False, S.SUPPORTED, S.SUPPORTED, None),
    (0.30, True, False, S.SUPPORTED, S.REFUTED, None),
    (0.30, False, False, S.SUPPORTED, S.INCONCLUSIVE, None),
    (0.90, False, True, S.SUPPORTED, S.INCONCLUSIVE, "unexpected"),
    (0.01, False, False, S.INCONCLUSIVE, S.NOT_READ, "no gain to split"),
])
def test_p5_rows(p, u_above, l_below, p2, want, note):
    v, notes = S.decide_p5(p, u_above, l_below, p2)
    assert v == want
    assert (note is None and not notes) or any(note in x for x in notes)


@pytest.mark.parametrize("kw, want, reason", [
    (dict(valid=False), S.INCONCLUSIVE, "denominator is 0"),
    (dict(style_first=True, boot_style=8000), S.SUPPORTED, None),          # exactly 80% passes
    (dict(style_first=True, boot_style=7999), S.INCONCLUSIVE, "failed bootstrap stability"),
    (dict(style_first=True, boot_style=10_000, seed_style=False), S.INCONCLUSIVE, "failed seed stability"),
    (dict(acc_first=True, boot_acc=9000, seed_acc=True), S.REFUTED, None),
    (dict(acc_first=True, boot_acc=9000, seed_acc=False), S.INCONCLUSIVE, "failed seed stability"),
    (dict(acc_first=True, boot_acc=100, seed_acc=True), S.INCONCLUSIVE, "failed bootstrap stability"),
    (dict(tie=True), S.INCONCLUSIVE, "tie on the grid"),
    (dict(), S.INCONCLUSIVE, "mixed ordering"),
])
def test_p3_rows(kw, want, reason):
    args = dict(valid=True, style_first=False, acc_first=False, tie=False, boot_style=0, boot_acc=0, n_boot=10_000,
                seed_style=True, seed_acc=False)
    args.update(kw)
    v, reasons = S.decide_p3_anchor(**args)
    assert v == want
    assert (reason is None and not reasons) or any(reason in r for r in reasons)


def test_combine_p3_anchor_rule_and_gating():
    def a(v, labels=()):
        return {"verdict": v, "labels": list(labels), "notes": [], "reasons": []}
    assert S.combine_p3({B0: a(S.SUPPORTED), B0Z: a(S.SUPPORTED)}, S.SUPPORTED)["verdict"] == S.SUPPORTED
    assert S.combine_p3({B0: a(S.REFUTED), B0Z: a(S.REFUTED)}, S.SUPPORTED)["verdict"] == S.REFUTED
    dep = S.combine_p3({B0: a(S.SUPPORTED), B0Z: a(S.INCONCLUSIVE)}, S.SUPPORTED)
    assert dep["verdict"] == S.INCONCLUSIVE and "anchor-dependent" in dep["labels"]
    assert S.combine_p3({B0: a(S.NOT_TESTED), B0Z: a(S.SUPPORTED)}, S.SUPPORTED)["verdict"] == S.NOT_TESTED
    gated = S.combine_p3({B0: a(S.SUPPORTED), B0Z: a(S.SUPPORTED)}, S.INCONCLUSIVE)
    assert gated["verdict"] == S.NOT_READ and gated["computed_verdict"] == S.SUPPORTED


def test_inconclusive_wording_and_no_difference_rule():
    assert S.inconclusive_wording(0.0512, 500) == "not detected; detectable difference ≈ 5.1 points at n = 500"
    assert S.no_difference_allowed([-0.03, 0.03]) and S.no_difference_allowed([-0.01, 0.029])
    assert not S.no_difference_allowed([-0.031, 0.0]) and not S.no_difference_allowed([0.0, 0.0301])

# ---------------------------------------------------------------- decide() on synthetic runs


def test_decide_clear_cut_scenario(mats):
    d = S.decide(_sc(_core(), mats), cut=set())
    v = {key: x["verdict"] for key, x in d["verdicts"].items()}
    assert v == {"P2": S.SUPPORTED, "P1": S.SUPPORTED, "P4": S.INCONCLUSIVE, "P5": S.SUPPORTED}
    assert d["holm"]["raw"]["P2"] == 1 / 10_001 and d["contrasts"]["P4"]["sign"] == 0
    assert d["retained_share_R"] == pytest.approx(1.0)


def test_decide_p4_cut_enters_holm_with_p_1(mats):
    counts = _core()
    d = S.decide(_sc({r: c for r, c in counts.items() if r != E1}, mats), cut={N100_D1, N300_S1, N3K, H1K, E1})
    assert d["holm"]["raw"]["P4"] is None and d["holm"]["adjusted"]["P4"] == 1.0
    assert d["verdicts"]["P4"]["verdict"] == S.NOT_TESTED
    assert "single data draw" in d["verdicts"]["P1"]["labels"]


def test_p1_refuted_with_replicates(mats):
    b0 = _base()
    up = np.minimum(b0 + 1, K)
    d = S.decide(_sc(_core(**{N100: up, N100_S1: up, N100_D1: up}), mats), cut=set())
    assert d["verdicts"]["P1"]["verdict"] == S.REFUTED


def test_p2_refuted_and_p5_not_read(mats):
    b0 = _base()
    down = np.maximum(b0 - 2, 0)
    d = S.decide(_sc(_core(**{N1K: down, C1K: down, E1: down}), mats), cut=set())
    assert d["verdicts"]["P2"]["verdict"] == S.REFUTED
    assert d["verdicts"]["P5"]["verdict"] == S.NOT_READ


def _mix(mask, a, b):
    return np.where(mask, a, b).astype(np.int64)


@pytest.mark.parametrize("share, want", [(1.0, S.SUPPORTED), (0.5, S.REFUTED), (2 / 3, S.INCONCLUSIVE)])
def test_p5_tost_on_both_sides_of_the_margin(mats, share, want):
    """C1k keeps a share of the gain: all of it (inside ±G/3), half (outside: ū > 0) or about 2/3 (on the edge)."""
    idx, _ = mats
    b0 = _base()
    n1k = np.minimum(b0 + 2, K)
    mask = np.random.default_rng(5).random(N) < share
    c1k = _mix(mask, n1k, b0)
    d = S.decide(_sc(_core(**{C1K: c1k}), mats), cut=set())
    assert d["verdicts"]["P5"]["verdict"] == want
    # tail counts recomputed independently from the shared matrix, in integers
    u = 2 * n1k - 3 * c1k + b0
    l = 4 * n1k - 3 * c1k - b0
    assert d["tost"]["count_u_ge_0"] == int((u[idx].sum(axis=1) >= 0).sum())
    assert d["tost"]["count_l_le_0"] == int((l[idx].sum(axis=1) <= 0).sum())
    assert d["contrasts"]["P5_u"]["D"] == pytest.approx(d["contrasts"]["P5_D"]["D"] - d["contrasts"]["P2"]["D"] / 3)
    assert d["contrasts"]["P5_l"]["D"] == pytest.approx(d["contrasts"]["P5_D"]["D"] + d["contrasts"]["P2"]["D"] / 3)


def test_p5_unexpected_when_c1k_is_far_better(mats):
    d = S.decide(_sc(_core(**{C1K: np.full(N, K, dtype=np.int64)}), mats), cut=set())
    assert d["verdicts"]["P5"]["verdict"] == S.INCONCLUSIVE
    assert any("unexpected" in x for x in d["verdicts"]["P5"]["notes"])
    assert d["contrasts"]["P5_l"]["ci95_below_0"]

# ---------------------------------------------------------------- seed-inflated check (§7.6)


def test_sigma2_seed_by_hand():
    # ½ · mean(0.02² - 0.01², 0.04² - 0.02²) = ½ · (0.0003 + 0.0012) / 2 = 0.000375
    assert S.sigma2_seed([(0.02, 0.01), (0.04, 0.02)]) == pytest.approx(0.000375)
    assert S.sigma2_seed([(0.01, 0.02)]) == 0.0                                    # clamped at 0, 1 df
    assert S.inflated_se(0.02, Fraction(13, 9), 0.000375) == pytest.approx(math.sqrt(0.0004 + 13 / 9 * 0.000375))
    assert S.normal_two_sided_p(1.959963984540054, 1.0) == pytest.approx(0.05)
    t = S.normal_tost(-0.05, 0.02, 0.05, 0.02)
    assert t["p_u"] == pytest.approx(0.00620966532) and t["p_tost"] == pytest.approx(0.00620966532)


def test_seed_sensitive_label():
    """P2 is significant on eval noise alone (D = 2.5 points, p = 1/10,001), but the s1 - s0 difference at N100
    is huge, so the seed-inflated SE removes it."""
    b0 = _base()
    bump = np.random.default_rng(9).random(N) < 0.1
    n1k = np.minimum(b0 + bump, K)
    res = _analyse(_core(**{N1K: n1k, E1: n1k, C1K: n1k, N100_S1: np.minimum(_core()[N100] + 3, K)}))
    assert res["primary"]["verdicts"]["P2"]["verdict"] == S.SUPPORTED
    assert res["seed_inflated"]["verdicts"]["P2"] == S.INCONCLUSIVE
    assert "seed-sensitive" in res["verdicts"]["P2"]["labels"]
    assert res["seed_inflated"]["df_approx"] == 2
    # with σ̂²_seed = 0 the normal-tail recomputation keeps P2: the change is seed noise, not the method
    zero = res["seed_inflated"]["at_zero_seed_variance"]
    se = res["primary"]["contrasts"]["P2"]["se_clt"]
    assert zero["p"]["P2"] == pytest.approx(math.erfc(res["primary"]["contrasts"]["P2"]["D"] / se / math.sqrt(2)))
    assert zero["verdicts"]["P2"] == S.SUPPORTED and res["seed_inflated"]["method_driven"] == []

# ---------------------------------------------------------------- robustness labels (§7.10)


def test_extraction_sensitive_label():
    c = _core()
    res = _analyse(c, strict={N1K: c[B0]})            # under the strict rule N1k = B0
    assert res["verdicts"]["P2"]["verdict"] == S.SUPPORTED
    assert res["strict"]["verdicts"]["P2"]["verdict"] == S.INCONCLUSIVE
    assert "extraction-sensitive" in res["verdicts"]["P2"]["labels"]
    assert "extraction-sensitive" not in res["verdicts"]["P1"]["labels"]


def test_b0z_anchor_gives_prompt_relative_wording():
    c = _core()
    res = _analyse(_core(**{B0Z: c[N1K]}))            # N1k does not beat B0z
    assert res["anchor_b0z"]["differs"]["P2"] and res["anchor_b0z"]["prompt_relative"]
    assert "prompt-relative wording" in res["verdicts"]["P2"]["labels"]
    assert res["verdicts"]["P2"]["wording"] == "N1k beats the 4-shot-prompted base"
    assert "prompt-relative wording" in res["verdicts"]["P1"]["labels"]
    assert "prompt-relative wording" not in _analyse(_core())["verdicts"]["P2"]["labels"]


def test_session_confounded_only_with_drift():
    c = _core()
    aids = IDS[:100]
    pos = {u: i for i, u in enumerate(IDS)}
    b0_s0 = np.array([int(c[B0][pos[u]] > 0) for u in aids])
    same = _rows("B0-anchor-sA", b0_s0, 1, ids=aids)
    shifted = _rows("B0-anchor-sB", np.ones(100, dtype=np.int64), 1, ids=aids, session="sB")
    sessions = {N1K: "sB", E1: "sB", C1K: "sB"}
    quiet = _analyse(c, sessions=sessions, anchor_rows={"B0-anchor-sA": same}, anchor_ids=aids)
    assert not quiet["sessions"]["drift"] and "session-confounded" not in quiet["verdicts"]["P2"]["labels"]
    drift = _analyse(c, sessions=sessions, anchor_rows={"B0-anchor-sA": same, "B0-anchor-sB": shifted},
                     anchor_ids=aids)
    assert drift["sessions"]["drift"]
    assert drift["sessions"]["per_session"]["B0-anchor-sA"]["ci95"] == [0.0, 0.0]
    assert drift["sessions"]["matrix_sha256"] == S.PINNED_SHA256[("bootstrap", 100)]
    assert "session-confounded" in drift["verdicts"]["P2"]["labels"]        # N1k (sB) vs B0 (sA)
    assert "session-confounded" not in drift["verdicts"]["P1"]["labels"]    # both arms in sA
    assert "session-confounded" not in drift["verdicts"]["P4"]["labels"]    # both arms in sB


def test_session_confounded_rule():
    s = {"A": {"x"}, "B": {"x"}, "C": {"x", "y"}}
    assert not S.session_confounded(["A", "B"], s, True)
    assert S.session_confounded(["A", "C"], s, True)
    assert not S.session_confounded(["A", "C"], s, False)


def test_single_exemplar_set_label_at_k_1():
    res = _analyse(_core(k=1), k=1)
    assert "single exemplar set" in res["verdicts"]["P2"]["labels"]
    assert "single exemplar set" not in res["verdicts"]["P4"]["labels"]
    assert res["exploratory"]["b0_exemplar_sets"].keys() == {"E0"}


def test_inconclusive_p4_is_worded_with_the_detectable_difference():
    res = _analyse(_core())
    v = res["verdicts"]["P4"]
    assert v["verdict"] == S.INCONCLUSIVE
    assert v["wording"].startswith("not detected; detectable difference ≈ 0.0 points")   # E1 = N1k exactly
    assert "'no difference' statement is allowed" in v["wording"]


def test_cuts_follow_9_4():
    res = _analyse(_core(), cut=(N100_D1, N300_S1, N3K, H1K, E1))
    assert res["verdicts"]["P4"]["verdict"] == S.NOT_TESTED
    assert res["primary"]["holm"]["adjusted"]["P4"] == 1.0
    assert "single data draw" in res["verdicts"]["P1"]["labels"]
    assert res["seed_inflated"]["df_approx"] == 1
    assert N3K not in res["accuracy"]
    with pytest.raises(ValueError, match="neither scored nor declared cut"):
        _analyse({r: c for r, c in _core().items() if r != E1})
    with pytest.raises(ValueError, match="may not be cut"):
        _analyse(_core(), cut=(N100_S1,))

# ---------------------------------------------------------------- P3 (§6.4, §7.8)

ACC = {B0: 150, B0Z: 140, N100: 165, N100_S1: 160, N300: 200, N300_S1: 205, N1K: 250}
LENGTH = {B0: 1000, B0Z: 1000, N100: 1900, N100_S1: 1900, N300: 2000, N300_S1: 2000, N1K: 2050}
REFL = {B0: 1.0, B0Z: 1.0, N100: 4.6, N100_S1: 4.6, N300: 5.0, N300_S1: 5.0, N1K: 5.1}
TEACHER = {"length": 2000.0, "reflection_rate": 5.0}


def _p3(mats, acc=None, length=None, refl=None, teacher=None):
    """Accuracy: problem i is fully correct (k of k) iff i < ACC[run], so a'(100) = 0.15 and a'(300) = 0.5 under
    B0. Markers: per-problem noise centred to mean 0, so each full-sample run value is exactly the mean given."""
    acc = {**ACC, **(acc or {})}
    length, refl = {**LENGTH, **(length or {})}, {**REFL, **(refl or {})}
    counts = {r: np.where(np.arange(N) < a, K, 0).astype(np.int64) for r, a in acc.items()}
    rng = np.random.default_rng(11)
    vec = {"length": {}, "reflection_rate": {}}
    for r in acc:
        for m, means, sd in (("length", length, 200.0), ("reflection_rate", refl, 0.4)):
            e = rng.normal(0, sd, N)
            vec[m][r] = means[r] + (e - e.mean())
    return _sc(counts, mats), S.Markers(vec, mats[0]), {**TEACHER, **(teacher or {})}


def _p3_verdict(mats, n300_s1_cut=False, **kw):
    sc, mk, t = _p3(mats, **kw)
    by = {a: S.p3_for_anchor(sc, mk, t, a, n300_s1_cut=n300_s1_cut) for a in (B0, B0Z)}
    return by, S.combine_p3(by, S.SUPPORTED)


def test_p3_markers_first_is_supported(mats):
    by, final = _p3_verdict(mats)
    f = by[B0]["full"]
    assert f["a_prime"] == {100: 0.15, 300: 0.5, 1000: 1.0} and f["acc_crossing"] == 1000
    assert f["markers"]["length"]["crossing"] == 100 and f["markers"]["length"]["m_prime"][100] == pytest.approx(0.9)
    assert by[B0]["boot"]["style_first"] == 10_000 and by[B0]["seed"]["style_first"]
    assert final["verdict"] == S.SUPPORTED and final["labels"] == []


def test_p3_overshoot_does_not_count_as_crossed(mats):
    by, final = _p3_verdict(mats, length={N100: 3000, N100_S1: 3000, N300: 2100, N300_S1: 2100})
    md = by[B0]["full"]["markers"]["length"]
    assert md["status"][100] == "overshoot" and md["status"][300] == "in band" and md["crossing"] == 300
    assert final["verdict"] == S.SUPPORTED


def test_p3_markers_never_crossing_is_refuted(mats):
    low_len = {N100: 1200, N100_S1: 1200, N300: 1400, N300_S1: 1400, N1K: 1600}
    low_refl = {N100: 1.8, N100_S1: 1.8, N300: 2.6, N300_S1: 2.6, N1K: 3.4}
    by, final = _p3_verdict(mats, length=low_len, refl=low_refl)
    assert by[B0]["full"]["markers"]["length"]["crossing"] == S.NEVER
    assert by[B0]["boot"]["acc_first"] == 10_000
    assert final["verdict"] == S.REFUTED


def test_p3_mixed_tie_and_seed_failures(mats):
    _, mixed = _p3_verdict(mats, refl={N100: 1.8, N100_S1: 1.8, N300: 2.6, N300_S1: 2.6, N1K: 3.4})
    assert mixed["verdict"] == S.INCONCLUSIVE and "mixed ordering" in mixed["reasons"]
    _, tie = _p3_verdict(mats, refl={N100: 1.8, N100_S1: 1.8, N300: 2.6, N300_S1: 2.6, N1K: 5.0})
    assert "tie on the grid" in tie["reasons"]
    by, seed = _p3_verdict(mats, length={N100_S1: 1200, N300_S1: 1400})
    assert by[B0]["full"]["style_first"] and not by[B0]["seed"]["style_first"]
    assert seed["verdict"] == S.INCONCLUSIVE and "failed seed stability" in seed["reasons"]


def test_p3_bootstrap_stability_below_80_percent(mats):
    by, final = _p3_verdict(mats, length={N100: 1802, N100_S1: 1802, N300: 1500, N300_S1: 1500, N1K: 1500})
    b = by[B0]
    assert b["full"]["markers"]["length"]["m_prime"][100] == pytest.approx(0.802)
    assert b["full"]["style_first"] and b["boot"]["style_first"] < 8000
    assert final["verdict"] == S.INCONCLUSIVE and any("failed bootstrap stability" in r for r in final["reasons"])


def test_p3_dropped_marker_and_not_tested(mats):
    by, final = _p3_verdict(mats, refl={B0: 5.0})          # teacher inside the interval of m(B0)
    assert by[B0]["drop"]["reflection_rate"]["dropped"] and by[B0]["in_use"] == ["length"]
    assert not by[B0Z]["drop"]["reflection_rate"]["dropped"]
    assert final["verdict"] == S.SUPPORTED and final["labels"] == ["one marker"]
    by, final = _p3_verdict(mats, refl={B0: 5.0}, length={B0: 2000})
    assert by[B0]["verdict"] == S.NOT_TESTED and final["verdict"] == S.NOT_TESTED


def test_p3_anchor_dependent(mats):
    by, final = _p3_verdict(mats, length={N300: 2300, N300_S1: 2300, N1K: 2400, B0Z: 1600})
    assert by[B0]["verdict"] == S.SUPPORTED
    assert by[B0Z]["full"]["markers"]["length"]["crossing"] == S.NEVER and by[B0Z]["verdict"] == S.INCONCLUSIVE
    assert final["verdict"] == S.INCONCLUSIVE and "anchor-dependent" in final["labels"]


def test_p3_saturation_and_single_seed_at_n300(mats):
    by, final = _p3_verdict(mats, acc={N100: 240})
    assert by[B0]["full"]["acc_crossing"] == 100 and by[B0]["full"]["saturates"]
    assert final["verdict"] == S.INCONCLUSIVE
    assert "accuracy saturates at the first grid point; P3 cannot be supported on this grid" in final["notes"]
    by, final = _p3_verdict(mats, n300_s1_cut=True)
    assert "single seed at N300" in final["labels"] and by[B0]["seed"]["grid"][300] == N300


def test_accuracy_crossing_is_exact_at_0_8():
    a = lambda *v: np.array(v, dtype=np.int64)  # noqa: E731
    acc, _, _, _ = S._crossings(a(0, 0, 0), {100: a(4, 3, 3), 300: a(4, 3, 4), 1000: a(5, 5, 5)}, {}, {}, {}, [])
    assert acc.tolist() == [100, 1000, 300]               # 4/5 = 0.8 crosses; 3/5 does not


def test_p3_bootstrap_replicates_with_denominators_at_or_across_zero(mats):
    """Accuracy: B0 correct on problems 0-149, N1k on 3-155, so G = 12 (counts) in the full sample but G* <= 0 in
    many replicates. Marker: m_teacher - m*(B0) changes sign across replicates. Those replicates count as the
    ordering not holding (§6.4); the counts are recomputed independently here."""
    idx, _ = mats
    sc, mk, t = _p3(mats)
    b0 = np.where(np.arange(N) < 150, K, 0).astype(np.int64)
    n1k = np.where((np.arange(N) >= 3) & (np.arange(N) < 156), K, 0).astype(np.int64)
    counts = {**sc.counts, B0: b0, N1K: n1k}
    sc = _sc(counts, mats)
    full = S.p3_point(sc, mk, t, B0, S.GRID_S0, ["length"])
    assert full["sign_G"] == 1
    g_star = (n1k - b0)[idx].sum(axis=1)
    boot = S.p3_boot(sc, mk, t, B0, ["length"], full)
    assert boot["n_invalid"] == int((g_star <= 0).sum()) > 0
    assert boot["style_first"] + boot["acc_first"] <= 10_000 - boot["n_invalid"]
    # marker denominator: put m_teacher at the B0 mean plus a hair, so m_teacher - m*(B0) flips sign often
    t2 = {**t, "length": mk.value("length", B0) + 0.5}
    sc0, mk0, _ = _p3(mats)
    full2 = S.p3_point(sc0, mk0, t2, B0, S.GRID_S0, ["length"])
    den_star = t2["length"] - mk0.boot("length", B0)
    boot2 = S.p3_boot(sc0, mk0, t2, B0, ["length"], full2)
    assert boot2["n_invalid"] == int((np.sign(den_star) != full2["sign_den"]["length"]).sum()) > 0


def test_markers_bootstrap_skips_undefined_problems(mats):
    idx, _ = mats
    v = np.where(np.arange(N) % 2 == 0, 10.0, np.nan)
    v[1] = 20.0
    mk = S.Markers({"length": {"r": v}}, idx)
    assert mk.value("length", "r") == pytest.approx((250 * 10 + 20) / 251)
    ok = ~np.isnan(v)
    want = np.where(ok, v, 0)[idx].sum(axis=1) / ok[idx].sum(axis=1)
    assert np.allclose(mk.boot("length", "r"), want)
    assert np.isnan(S.Markers({"length": {"r": np.full(N, np.nan)}}, idx).boot("length", "r")).all()


def test_decide_with_markers_gates_p3_on_p2(mats):
    sc, mk, t = _p3(mats)
    counts = dict(sc.counts)
    counts.update({E1: counts[N1K], C1K: counts[N1K], N100_D1: counts[N100]})
    good = S.decide(_sc(counts, mats), cut=set(), mk=mk, teacher=t)
    assert good["verdicts"]["P2"]["verdict"] == S.SUPPORTED and good["verdicts"]["P3"]["verdict"] == S.SUPPORTED
    assert "P1_reading" in good["verdicts"]
    flat = {**counts, N1K: counts[B0], E1: counts[B0], C1K: counts[B0]}
    bad = S.decide(_sc(flat, mats), cut=set(), mk=mk, teacher=t)
    assert bad["verdicts"]["P3"]["verdict"] == S.NOT_READ

# ---------------------------------------------------------------- exploratory (§7.7, §7.9)


def test_strata_and_exemplar_sets():
    res = _analyse(_core())
    lv = res["exploratory"]["strata"]["level"]
    assert sorted(lv) == ["1", "2", "3", "4", "5"] and sum(x["n"] for x in lv.values()) == N
    assert "P2" in lv["1"]["contrasts"] and set(res["exploratory"]["b0_exemplar_sets"]) == {"E0", "E1", "E2", "E3"}
    assert res["exploratory"]["proposal_p5_wording"]["label"].startswith("not a test of P5")
    assert {"D(E1-s0, N300-s0)", "D(N300-s0, B0)", "D(N3k-s0, N1k-s0)", "D(N3k-s0, B0)",
            "D(H1k-s0, N1k-s0)", "D(H1k-s0, B0)"} <= set(res["exploratory"]["contrasts"])


def test_h_run_is_one_place_under_two_names():
    """Change 25: H1k-s0 if at least 1,000 problems qualify, else H300-s0, which is compared with N300-s0. Either
    way the run is descriptive: it is in no verdict and not in the Holm family."""
    base = _analyse(_core())
    c = _core()
    c[H300] = c.pop(H1K)
    res = _analyse(c)
    ex = set(res["exploratory"]["contrasts"])
    assert {"D(H300-s0, N300-s0)", "D(H300-s0, B0)"} <= ex and not any("H1k" in name for name in ex)
    assert H300 in res["accuracy"] and H1K not in res["accuracy"]
    assert res["verdicts"] == base["verdicts"] and res["primary"]["holm"] == base["primary"]["holm"]
    cut = _analyse({r: v for r, v in _core().items() if r != H1K}, cut=(N100_D1, N300_S1, N3K, H1K))
    assert H1K not in cut["accuracy"] and not any("H1k" in name for name in cut["exploratory"]["contrasts"])
    cut300 = _analyse({r: v for r, v in _core().items() if r != H1K}, cut=(N100_D1, N300_S1, N3K, H300))
    assert cut300["verdicts"] == cut["verdicts"]
    with pytest.raises(ValueError, match="neither scored nor declared cut"):
        _analyse({r: v for r, v in _core().items() if r != H1K})
    assert S.cuttable_runs({B0, H300}) == (N100_D1, N300_S1, N3K, H300, E1)
    assert S.cuttable_runs({B0}) == S.CUTTABLE_RUNS == (N100_D1, N300_S1, N3K, H1K, E1)

# ---------------------------------------------------------------- end to end through the CLI path


def _fake_marker_fn(rows, marker, stop_only, k):
    """A test stand-in with the contract of eval/markers.py::per_problem (INTERFACES §8.2)."""
    per: dict[str, list[float]] = {}
    for r in rows:
        if r["sample_idx"] >= k or (stop_only and r["finish_reason"] != "stop"):
            continue
        if marker == "length":
            v = r["n_gen_tokens"]
        elif marker == "reflection_rate":
            v = None if r["n_retok_tokens"] == 0 else 1000 * r["n_reflection"] / r["n_retok_tokens"]
        elif marker == "reflection_rate_li":
            v = None if r["n_retok_tokens"] == 0 else 1000 * r["n_reflection_li"] / r["n_retok_tokens"]
        elif marker == "hit_limit":
            v = float(r["finish_reason"] == "length")
        elif marker == "rep4":
            v = r["rep4"]
        else:
            v = float(r[marker])
        if v is not None:
            per.setdefault(r["unique_id"], []).append(v)
    return {u: float(np.mean(v)) for u, v in per.items()}


def _lb(run):
    """Deviation 3's logit_bias_sha256 of a run's rows: the base's bias for base-model groups; Ref (no entry in the
    committed manifest yet, expected singleton) none."""
    g = C.get_run(run).group
    return None if g == "Ref" else C.logit_bias_sha256_for(g)


def _score_row(run, p, j, correct, *, session="sA", n_gen=1000, n_refl=2):
    group = C.get_run(run).group
    return {"run_id": run, "group": group, "dataset": "math500", "unique_id": p.unique_id, "level": p.level,
            "subject": p.subject, "sample_idx": j, "sample_seed": j, "exemplar_set": j % 4 if group == "B0" else None,
            "prompt_sha256": "0" * 64, "n_prompt_tokens": 100, "n_gen_tokens": n_gen, "finish_reason": "stop",
            "stop_reason": None, "model_sha": C.BASE_REVISION, "adapter_path": None, "adapter_sha256": None,
            "engine": "fake", "dtype": "float16", "gpu": "none", "part": p.index % 2, "max_tokens": 8192,
            "max_model_len": 12288, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "logit_bias_sha256": _lb(run), "session_id": session,
            "prereg_commit": "a" * 40, "eval_commit": "b" * 40, "timestamp": "2026-11-29T00:00:00Z",
            "extracted_answer": "1" if correct else None, "gold_answer": "$1$",
            "parse_status": "ok" if correct else "no_box", "correct": correct, "correct_strict": correct,
            "boxed": bool(correct), "think_closed": True, "n_reasoning_tokens": 10, "n_reflection": n_refl,
            "n_reflection_li": n_refl + 1, "n_retok_tokens": 1000, "rep4": 0.1, "score_commit": "c" * 40}


def _write_results(tmp_path, problems, *, k, cut=(), subset="all", h_run=H1K):
    """Synthetic single-pass results under tmp_path/results (never under the repo's results/). h_run: the H run of
    this pass (H1k-s0, H300-s0, or None when there is none). single_pass.json records what the h_manifests fixture's
    hard_stats.json says at this moment, as score.py does."""
    root = tmp_path / "results"
    rng = np.random.default_rng(21)
    theta = rng.normal(0, 1.5, len(problems))
    shift = {B0: -0.8, B0Z: -0.9, N100: -1.2, N100_S1: -1.2, N100_D1: -1.2, N300: -0.2, N300_S1: -0.2,
             N1K: 1.0, E1: 0.9, C1K: 0.95, N3K: 1.2, H1K: 1.1, H300: 0.1}
    length = {B0: 600, B0Z: 3000, N100: 1900, N100_S1: 1900, N100_D1: 1900, N300: 2000, N300_S1: 2000,
              N1K: 2050, E1: 2000, C1K: 2050, N3K: 2100, H1K: 2300, H300: 2300}
    refl = {B0: 1, B0Z: 3, N100: 5, N100_S1: 5, N100_D1: 5, N300: 5, N300_S1: 5, N1K: 5, E1: 5, C1K: 5, N3K: 5, H1K: 5, H300: 5}
    runs = [h_run if r == H1K else r for r in S.REQUIRED_RUNS + S.CUTTABLE_RUNS if not (r == H1K and h_run is None)]
    for run in runs:
        if run in cut:
            continue
        p_ok = 1 / (1 + np.exp(-(theta + shift[run])))
        rows = [_score_row(run, p, j, int(rng.random() < p_ok[i]), n_gen=int(length[run] + rng.normal(0, 150)),
                           n_refl=refl[run]) for i, p in enumerate(problems) for j in range(k)]
        C.write_jsonl(C.score_path(run, "math500", root), rows)
    anchors = C.select(problems, C.anchor_ids(problems))
    b0 = {(r["unique_id"]): r["correct"] for r in C.read_jsonl(C.score_path(B0, "math500", root)) if r["sample_idx"] == 0}
    C.write_jsonl(C.score_path("B0-anchor-sA", "math500", root),
                  [_score_row("B0-anchor-sA", p, 0, b0[p.unique_id]) for p in anchors])
    declared = [h_run if r == H1K else r for r in C.SINGLE_PASS_RUNS if not (r == H1K and h_run is None)]
    C.write_json(C.single_pass_marker(root), {"runs": [r for r in declared if r not in cut], "cut": list(cut),
                                              "h_rule": C.h_rule_output(), "h_stats_sha256": C.h_stats_sha256(),
                                              "anchors": ["B0-anchor-sA"], "rerun": [], "dropped_anchors": [],
                                              "k": k, "subset": subset, "prereg_commit": "a" * 40, "sessions": ["sA"],
                                              "score_commit": "c" * 40, "timestamp": "2026-11-29T00:00:00Z"})
    C.write_json(C.summary_dir(root) / "teacher_markers.json",
                 {"N1k": {"length": 2000.0, "reflection_rate": 5.0, "rep4": 0.1, "boxed": 1.0, "think_closed": 1.0,
                          "n": 1000}, "dev": {"length": 2000.0, "reflection_rate": 5.0, "rep4": 0.1, "boxed": 1.0,
                                              "think_closed": 1.0, "n": 200}})
    return root


def test_dev_crossings_point_estimates():
    """§6.3 sensitivity: DEV at k = 1, markers rescaled against the teacher's DEV values; point estimates only."""
    ids = [f"d{i}" for i in range(200)]

    class P:
        level = subject = None

    def rows(run, n_ok, length):
        out = []
        for i, u in enumerate(ids):
            P.unique_id, P.index = u, i
            r = _score_row(run, P, 0, int(i < n_ok), n_gen=length, n_refl=5)
            out.append({**r, "dataset": "dev"})
        return out
    dev = {B0: rows(B0, 50, 600), N100: rows(N100, 55, 1900), N300: rows(N300, 70, 2000), N1K: rows(N1K, 100, 2000)}
    out = S.dev_crossings(dev, ids, _fake_marker_fn, {"length": 2000.0, "reflection_rate": 5.0})
    assert out["available"] and out[B0]["acc_crossing"] == 1000 and out[B0]["a_prime"][300] == pytest.approx(0.4)
    assert out[B0]["markers"]["length"]["crossing"] == 100
    assert S.dev_crossings({B0: dev[B0]}, ids, _fake_marker_fn, {})["available"] is False
    assert S.dev_crossings({**dev, N300: dev[N300][:-1]}, ids, _fake_marker_fn,
                           {"length": 2000.0, "reflection_rate": 5.0})["available"] is False


def test_jsonable_turns_nan_into_null():
    assert S._jsonable({1: float("nan"), "a": [np.int64(3), np.float64(0.5), {2}]}) == {"1": None, "a": [3, 0.5, [2]]}


def test_synthetic_score_rows_pass_the_schema():
    class P:
        unique_id, level, subject, index = "test/x.json", 3, "Algebra", 0
    assert C.validate_row(_score_row(N1K, P, 0, 1), "score") == []


@needs_data
def test_end_to_end_all_500(tmp_path):
    problems = C.load_problems("math500")
    root = _write_results(tmp_path, problems, k=2)
    out = tmp_path / "summary"
    res = S.run(root, C.DATA, C.HASHES, k=2, subset=None, teacher_path=None, out_dir=out,
                marker_fn=_fake_marker_fn)
    assert res["n"] == 500 and res["matrices"]["bootstrap"] == S.PINNED_SHA256[("bootstrap", 500)]
    assert set(res["verdicts"]) == {"P1", "P2", "P4", "P5", "P3", "P1_reading"}
    assert res["verdicts"]["P2"]["verdict"] == S.SUPPORTED
    assert res["sessions"]["drift"] is False and res["sessions"]["sessions_without_anchor"] == []
    lv = res["exploratory"]["strata"]["level"]
    assert {g: x["n"] for g, x in lv.items()} == {"1": 43, "2": 90, "3": 105, "4": 128, "5": 134}   # §5.1
    saved = json.loads((out / "stats.json").read_text())
    assert saved["meta"]["k"] == 2 and saved["meta"]["manifest_sha256"] == C.load_hashes()["manifest_sha256"]
    assert saved["meta"]["prereg_commits"] == ["a" * 40] and saved["meta"]["numpy"] == np.__version__
    md = (out / "stats.md").read_text()
    assert "# Pre-registered statistics" in md and "| P2 | " in md
    with pytest.raises(ValueError, match="differs from the single pass"):
        S.run(root, C.DATA, C.HASHES, k=4, subset=None, teacher_path=None, out_dir=out, marker_fn=_fake_marker_fn)
    # an anchor file the single pass did not declare is refused (§5.9)
    extra = C.score_path("B0-anchor-sZ", "math500", root)
    C.write_jsonl(extra, [{**r, "run_id": "B0-anchor-sZ"} for r in C.read_jsonl(C.score_path("B0-anchor-sA", "math500", root))])
    with pytest.raises(ValueError, match="declares anchors"):
        S.run(root, C.DATA, C.HASHES, k=2, subset=None, teacher_path=None, out_dir=out, marker_fn=_fake_marker_fn)


@needs_data
def test_end_to_end_with_h300_and_with_no_h_run(tmp_path, h_manifests):
    """Change 25: the statistics name the H run that manifests/hard_stats.json gives. H300-s0 is compared with
    N300-s0; with fewer than 300 failed problems, or a selection pass that never finished, there is no H run and
    no other run is affected. A hard_stats.json that changed after the single pass is refused."""
    problems = C.load_problems("math500")
    kw = dict(k=2, subset=None, teacher_path=None, marker_fn=_fake_marker_fn)
    stats_file = h_manifests / C.H_STATS_NAME
    root_a = _write_results(tmp_path / "a", problems, k=2)                      # the fixture's manifest: H1k-s0
    base = S.run(root_a, C.DATA, C.HASHES, out_dir=tmp_path / "sa", **kw)
    assert {"D(H1k-s0, N1k-s0)", "D(H1k-s0, B0)"} <= set(base["exploratory"]["contrasts"])
    assert base["meta"]["h_rule"] == H1K and base["meta"]["h_stats_sha256"] == C.sha256_file(stats_file)
    C.write_json(stats_file, {"n_failed": 1600, "run_id": H1K})                # the same run id, another list
    with pytest.raises(ValueError, match="H list changed"):
        S.run(root_a, C.DATA, C.HASHES, out_dir=tmp_path / "sa", **kw)
    marker = json.loads(C.single_pass_marker(root_a).read_text())
    C.write_json(C.single_pass_marker(root_a), {x: v for x, v in marker.items() if x != "h_rule"})
    with pytest.raises(ValueError, match="no h_rule"):                          # a marker score.py did not write
        S.run(root_a, C.DATA, C.HASHES, out_dir=tmp_path / "sa", **kw)

    C.write_json(stats_file, {"n_failed": 600, "run_id": H300})
    res = S.run(_write_results(tmp_path / "b", problems, k=2, h_run=H300), C.DATA, C.HASHES, out_dir=tmp_path / "sb", **kw)
    ex = set(res["exploratory"]["contrasts"])
    assert {"D(H300-s0, N300-s0)", "D(H300-s0, B0)"} <= ex and not any("H1k" in c for c in ex)
    assert H300 in res["accuracy"] and res["verdicts"] == base["verdicts"] and res["meta"]["h_rule"] == H300
    with pytest.raises(ValueError, match="gave H300-s0"):                       # a pass that named H1k-s0 instead
        S.run(_write_results(tmp_path / "c", problems, k=2), C.DATA, C.HASHES, out_dir=tmp_path / "sc", **kw)

    C.write_json(stats_file, {"n_failed": 150, "run_id": None})
    none = S.run(_write_results(tmp_path / "d", problems, k=2, h_run=None), C.DATA, C.HASHES, out_dir=tmp_path / "sd", **kw)
    assert not any("H1k" in c or "H300" in c for c in none["exploratory"]["contrasts"])
    assert H1K not in none["accuracy"] and N3K in none["accuracy"] and none["meta"]["h_rule"] == C.H_NO_RUN
    # (E1's synthetic rows come later in _write_results' random stream, so only the shape is compared here;
    # test_analyse_without_an_h_run checks on fixed counts that no verdict moves)
    assert set(none["verdicts"]) == set(base["verdicts"]) and none["verdicts"]["P2"]["verdict"] == S.SUPPORTED
    assert none["meta"]["cut"] == []
    with pytest.raises(ValueError, match="no H run"):                           # a pass that scored an H run anyway
        S.run(_write_results(tmp_path / "e", problems, k=2), C.DATA, C.HASHES, out_dir=tmp_path / "se", **kw)

    stats_file.unlink()                                                         # the selection pass never finished
    with pytest.raises(ValueError, match="not been applied"):
        S.run(_write_results(tmp_path / "f", problems, k=2), C.DATA, C.HASHES, out_dir=tmp_path / "sf", **kw)
    und = S.run(_write_results(tmp_path / "g", problems, k=2, h_run=None), C.DATA, C.HASHES, out_dir=tmp_path / "sg", **kw)
    assert und["meta"]["h_rule"] == C.H_UNDECIDED and und["meta"]["h_stats_sha256"] is None
    assert H1K not in und["accuracy"] and N3K in und["accuracy"] and und["meta"]["cut"] == []
    with pytest.raises(ValueError, match="not been applied"):                   # and it is not declared as a cut
        S.run(_write_results(tmp_path / "h", problems, k=2, cut=(N100_D1, N300_S1, N3K, H1K)), C.DATA, C.HASHES,
              out_dir=tmp_path / "sh", **kw)


def test_analyse_without_an_h_run():
    c = {r: v for r, v in _core().items() if r != H1K}
    res = _analyse(c, h_rule=C.H_NO_RUN)
    assert res["verdicts"] == _analyse(_core())["verdicts"] and N3K in res["accuracy"]
    assert not any("H1k" in name or "H300" in name for name in res["exploratory"]["contrasts"])
    for h_rule in (C.H_NO_RUN, C.H_UNDECIDED):
        assert _analyse(c, h_rule=h_rule)["verdicts"] == res["verdicts"]
        with pytest.raises(ValueError, match="do not fit"):                     # an H run named where none exists
            _analyse(c, cut=(N100_D1, N300_S1, N3K, H1K), h_rule=h_rule)
        with pytest.raises(ValueError, match="do not fit"):
            _analyse(_core(), h_rule=h_rule)
        assert S.cuttable_runs({B0}, h_rule) == (N100_D1, N300_S1, N3K, E1)
    # the library entry point checks the names too: both H runs at once, or the one the rule did not give
    both = {**_core(), H300: _core()[H1K]}
    for h_rule in (None, H1K, H300):
        with pytest.raises(ValueError, match="do not fit"):
            _analyse(both, h_rule=h_rule)
    with pytest.raises(ValueError, match="do not fit"):
        _analyse(_core(), h_rule=H300)
    assert _analyse(_core(), h_rule=H1K)["verdicts"] == _analyse(_core())["verdicts"]


@needs_data
def test_end_to_end_math250_with_every_cut(tmp_path):
    problems = C.load_problems("math500")
    cut = (N100_D1, N300_S1, N3K, H1K, E1)
    root = _write_results(tmp_path, problems, k=1, cut=cut, subset="math250")
    res = S.run(root, C.DATA, C.HASHES, k=None, subset=None, teacher_path=None, out_dir=tmp_path / "s",
                marker_fn=_fake_marker_fn)
    assert res["n"] == 250 and res["matrices"]["bootstrap"] == S.PINNED_SHA256[("bootstrap", 250)]
    assert res["matrices"]["signflip"] == S.PINNED_SHA256[("signflip", 250)]
    assert res["verdicts"]["P4"]["verdict"] == S.NOT_TESTED and res["primary"]["holm"]["raw"]["P4"] is None
    assert "single data draw" in res["verdicts"]["P1"]["labels"]
    assert "single exemplar set" in res["verdicts"]["P2"]["labels"]
    if res["verdicts"]["P3"]["verdict"] != S.NOT_READ:
        assert "single seed at N300" in res["verdicts"]["P3"]["labels"]
    assert res["accuracy"][B0]["acc_500_descriptive"] is not None                # §9.4 step 7: descriptive only
    want = [p.unique_id for p in C.select(problems, C.math250_ids(problems))]  # dataset index order
    assert {g: x["n"] for g, x in res["exploratory"]["strata"]["level"].items()} == \
        {str(lv): n for lv, n in C.MATH250_PER_LEVEL.items()}
    assert len(want) == 250 and (tmp_path / "s" / "stats-math250.json").exists()


def test_run_refuses_before_the_single_pass(tmp_path):
    with pytest.raises(ValueError, match="single MATH-500 scoring pass"):
        S.run(tmp_path, C.DATA, C.HASHES, k=4, subset=None, teacher_path=None, out_dir=tmp_path)


def test_real_markers_module_agrees_with_the_contract():
    """eval/markers.py (the markers builder's file) behind default_marker_fn, on full score rows."""
    M = pytest.importorskip("eval.markers")
    assert tuple(M.P3_MARKERS) == S.P3_MARKERS

    class P:
        unique_id, level, subject, index = "test/x.json", 3, "Algebra", 0
    rows = [_score_row(N1K, P, j, 1, n_gen=1000 + 100 * j, n_refl=j) for j in range(3)]
    rows[2]["finish_reason"] = "length"
    for m in S.DESCRIPTIVE_MARKERS:
        stop_only = m in S.STOP_ONLY_MARKERS
        assert S.default_marker_fn(rows, m, stop_only, 3) == pytest.approx(_fake_marker_fn(rows, m, stop_only, 3))
    assert S.default_marker_fn(rows, "length", True, 3) == {"test/x.json": 1050.0}


@needs_data
def test_end_to_end_with_the_real_markers_module(tmp_path):
    pytest.importorskip("eval.markers")
    problems = C.load_problems("math500")
    root = _write_results(tmp_path, problems, k=1)
    res = S.run(root, C.DATA, C.HASHES, k=1, subset=None, teacher_path=None, out_dir=tmp_path / "s")
    fake = S.run(root, C.DATA, C.HASHES, k=1, subset=None, teacher_path=None, out_dir=tmp_path / "f",
                 marker_fn=_fake_marker_fn)
    assert res["verdicts"]["P3"]["verdict"] == fake["verdicts"]["P3"]["verdict"]
    assert res["markers"][N1K]["length"]["value"] == pytest.approx(fake["markers"][N1K]["length"]["value"])

# ---------------------------------------------------------------- review findings (2026-11-18)


def test_anchor_check_compares_unadjusted_with_unadjusted(mats):
    """§7.10 "with the same tests, unadjusted", review finding: B0's Holm p̃ was compared with B0z's unadjusted p, so a
    B0z identical to B0 "differed in significance" whenever P2's raw p was below 0.05 and its p̃ was not, and P1 and P2
    got the prompt-relative wording."""
    b0 = _base()
    n1k = np.clip(b0 + np.random.default_rng(18).choice([-1, 0, 1], N, p=[0.30, 0.38, 0.32]), 0, K).astype(np.int64)
    c = _core(**{N1K: n1k, E1: n1k, C1K: n1k, N3K: n1k})          # B0z == B0 in _core
    sc = _sc(c, mats)
    prim = S.decide(sc, cut=set())
    raw, adj = prim["holm"]["raw"]["P2"], prim["holm"]["adjusted"]["P2"]
    assert 0.0125 < raw < 0.05 <= adj and prim["contrasts"]["P2"]["D"] > 0       # the knife-edge of the finding
    aw = S.anchor_wording(prim, sc, None)
    assert aw["b0z"]["P2"]["p_signflip"] == raw
    assert aw["differs"] == {"P1": False, "P2": False} and aw["prompt_relative"] is False
    res = _analyse(c)
    assert "prompt-relative wording" not in res["verdicts"]["P1"]["labels"]


@needs_data
def test_run_refuses_math250_before_steps_2_to_6(tmp_path):
    """§9.4 step 7, review finding: stats.run took the subset from single_pass.json without checking the cut order."""
    problems = C.load_problems("math500")           # ids, levels and subjects only
    root = _write_results(tmp_path, problems, k=4, cut=(), subset="math250")
    with pytest.raises(ValueError, match="step 7"):
        S.run(root, C.DATA, C.HASHES, k=None, subset=None, teacher_path=None, out_dir=tmp_path / "s",
              marker_fn=_fake_marker_fn)


@needs_data
def test_math250_with_b0_on_250_problems_reports_drift_as_not_assessed(tmp_path):
    """§5.9 with §9.4 step 7, review finding: 48 anchor problems lie outside MATH-250, so with B0 generated on the 250
    problems only, session_drift raised and stats.run produced nothing."""
    problems = C.load_problems("math500")           # ids, levels and subjects only
    cut = (N100_D1, N300_S1, N3K, H1K, E1)
    root = _write_results(tmp_path, problems, k=1, cut=cut, subset="math250")
    keep = set(C.math250_ids(problems))
    p = C.score_path(B0, "math500", root)
    C.write_jsonl(p, [r for r in C.read_jsonl(p) if r["unique_id"] in keep])
    assert len(set(C.anchor_ids(problems)) - keep) > 0
    res = S.run(root, C.DATA, C.HASHES, k=None, subset=None, teacher_path=None, out_dir=tmp_path / "s",
                marker_fn=_fake_marker_fn)
    assert res["n"] == 250 and res["sessions"]["assessed"] is False and res["sessions"]["drift"] is False
    assert "not assessed" in (tmp_path / "s" / "stats-math250.md").read_text()


@needs_data
def test_run_refuses_rows_without_the_single_pass_prereg_commit(tmp_path):
    """Guard (i), review finding: stats.py only listed the prereg_commit values."""
    problems = C.load_problems("math500")           # ids, levels and subjects only
    root = _write_results(tmp_path, problems, k=1)
    p = C.score_path(N300, "math500", root)
    C.write_jsonl(p, [{**r, "prereg_commit": "f" * 40} for r in C.read_jsonl(p)])
    with pytest.raises(ValueError, match="pre-registration"):
        S.run(root, C.DATA, C.HASHES, k=None, subset=None, teacher_path=None, out_dir=tmp_path / "s",
              marker_fn=_fake_marker_fn)


@needs_data
def test_post_pass_anchor_is_reported_but_not_in_the_drift_label(tmp_path):
    """§5.9 for every session: an anchor scored in the bonus pass (a session after the single pass) is reported;
    one whose rows come from a single-pass session is refused."""
    problems = C.load_problems("math500")           # ids, levels and subjects only
    root = _write_results(tmp_path, problems, k=1)
    src = C.read_jsonl(C.score_path("B0-anchor-sA", "math500", root))
    C.write_jsonl(C.score_path("B0-anchor-sL", "math500", root),
                  [{**r, "run_id": "B0-anchor-sL", "session_id": "sL", "correct": 1, "correct_strict": 1} for r in src])
    res = S.run(root, C.DATA, C.HASHES, k=None, subset=None, teacher_path=None, out_dir=tmp_path / "s",
                marker_fn=_fake_marker_fn)
    assert "B0-anchor-sL" in res["sessions"]["post_pass_sessions"] and res["sessions"]["drift"] is False
    assert "B0-anchor-sL" not in res["sessions"]["per_session"]


def test_p1_replicates_count_for_the_session_label():
    """§7.10 session drift, review finding: P1's verdict uses N100-s1 and N100-d1, but only N100 and B0 were checked."""
    c = _core()
    aids = IDS[:100]
    pos = {u: i for i, u in enumerate(IDS)}
    b0_s0 = np.array([int(c[B0][pos[u]] > 0) for u in aids])
    anchors = {"B0-anchor-sA": _rows("B0-anchor-sA", b0_s0, 1, ids=aids),
               "B0-anchor-sB": _rows("B0-anchor-sB", np.ones(100, dtype=np.int64), 1, ids=aids, session="sB")}
    res = _analyse(c, sessions={N100_S1: "sB"}, anchor_rows=anchors, anchor_ids=aids)
    assert res["sessions"]["drift"]
    assert "session-confounded" in res["verdicts"]["P1"]["labels"]
    assert "session-confounded" not in res["verdicts"]["P2"]["labels"]



def test_p3_grid_run_without_a_stopped_output_is_not_crossed_there(mats):
    """§6.4, review finding: one grid run with no stopped output made the whole P3 invalid, with the false reason "a
    rescaling denominator is 0". An undefined m'(N100) is now "not in the band at N100"."""
    sc, mk, t = _p3(mats, length={N300: 2000, N300_S1: 2000})
    mk.vectors["length"][N100] = np.full(N, np.nan)                 # N100: every output hit the limit
    mk._boot.clear()
    full = S.p3_point(sc, mk, t, B0, S.GRID_S0, ["length"])
    assert full["valid"] and full["invalid_reasons"] == []
    assert full["markers"]["length"]["status"][100] == "undefined" and full["markers"]["length"]["crossing"] == 300
    assert full["undefined_grid"] == ["length at N = 100 (N100-s0: no stopped output)"]
    out = S.p3_for_anchor(sc, mk, t, B0, n300_s1_cut=False)
    assert "a rescaling denominator is 0 in the full sample" not in out.get("reasons", [])
    assert any("counted as not crossed" in n for n in out["notes"])
    zero_g = {**sc.counts, N1K: sc.counts[B0]}
    bad = S.p3_point(_sc(zero_g, mats), mk, t, B0, S.GRID_S0, ["length"])
    assert not bad["valid"] and "a'(N) is undefined" in bad["invalid_reasons"][0]


def test_b0z_quantities_of_p1_are_reported(mats):
    """§7.10, review finding: only D(N100, B0z) and D(N1k, B0z) were computed under B0z."""
    sc, mk, t = _p3(mats)
    counts = {**sc.counts, E1: sc.counts[N1K], C1K: sc.counts[N1K], N100_D1: sc.counts[N100]}
    s = _sc(counts, mats)
    prim = S.decide(s, cut=set(), mk=mk, teacher=t)
    aw = S.anchor_wording(prim, s, None, cut=set(), mk=mk, teacher=t)
    assert set(aw["b0z_replicates"]) == {N100_S1, N100_D1}
    assert aw["b0z_replicates"][N100_S1]["contrast"] == f"D({N100_S1}, {B0Z})"
    want = (mk.value("length", N100) - mk.value("length", B0Z)) / (t["length"] - mk.value("length", B0Z))
    assert aw["m_prime_N100_b0z"]["length"] == pytest.approx(want)
    assert set(S.anchor_wording(prim, s, None, cut={N100_D1})["b0z_replicates"]) == {N100_S1}


def test_single_seed_verdicts_are_stated_as_conditional():
    """§7.6 "Single seed elsewhere", review finding: no "conditional on training seed 0" statement was produced."""
    res = _analyse(_core())
    for key in ("P2", "P4", "P5"):
        assert any(n.startswith("conditional on training seed 0 (§7.6); seed-inflated check: ")
                   for n in res["verdicts"][key]["notes"]), key
    assert not any("conditional on training seed" in n for n in res["verdicts"]["P1"]["notes"])
    assert "conditional on training seed 0" in S.render_markdown(res)


def test_p5_refutation_at_the_250_replicate_edge():
    """§7.8 P5 refuted, review finding: the percentile interval and the tail count read the other way disagree
    exactly at 250 of 10,000 replicates at or below 0. The interval decides; the tail count is reported."""
    bs = np.array([-1] * 250 + [1000] * 9750, dtype=np.int64)
    u = {"boot_ge_0": int((bs >= 0).sum()), "boot_le_0": int((bs <= 0).sum()), "n_boot": bs.size,
         "ci95_above_0": bool(np.percentile(bs, 2.5, method="linear") > 0)}
    l = {"boot_ge_0": 0, "boot_le_0": 0, "n_boot": bs.size, "ci95_above_0": False}
    t = S.tost(u, l)
    assert u["ci95_above_0"] and t["u_ci95_above_0"]                       # interval lower end 974.98 > 0
    assert t["p_u_le_0_descriptive"] == pytest.approx(251 / 10_001) and t["count_u_le_0"] == 250   # >= 0.025
    assert S.decide_p5(1.0, t["u_ci95_above_0"], False, S.SUPPORTED)[0] == S.REFUTED


def test_accuracy_against_repetition_is_profiled():
    """§7.9 "Accuracy against output length, hit-limit rate and repetition", review finding: repetition was missing."""
    rows = [{"unique_id": "a", "sample_idx": j, "correct": c, "n_gen_tokens": 100, "finish_reason": "stop", "rep4": r}
            for j, (c, r) in enumerate([(1, 0.05), (0, 0.15), (0, 0.9), (1, None)])]
    prof = S.length_profile(rows, ["a"], 4)
    assert prof["by_rep4"]["[0.0, 0.1)"] == {"n": 1, "acc": 1.0}
    assert prof["by_rep4"]["[0.7, 1.0]"] == {"n": 1, "acc": 0.0}
    assert prof["by_rep4"]["undefined"] == {"n": 1, "acc": 1.0} and prof["label"].startswith("exploratory")
    assert "by_rep4" in _analyse(_core())["exploratory"]["length_profile"][N1K]


def test_li_reflection_variant_is_in_the_marker_table(tmp_path):
    """§6.2 "Li et al.'s longer keyword bank ... secondary, descriptive variant", review finding: it was computed for
    the teacher only. It is now a score-row field and a per-run, stop-only marker; it is not in P3."""
    assert "n_reflection_li" in C.MARKER_FIELDS and "reflection_rate_li" in S.DESCRIPTIVE_MARKERS
    assert "reflection_rate_li" not in S.P3_MARKERS and "reflection_rate_li" in S.STOP_ONLY_MARKERS

    class P:
        unique_id, level, subject, index = "test/x.json", 3, "Algebra", 0
    rows = [_score_row(N1K, P, j, 1, n_refl=2) for j in range(2)]
    rows[1]["finish_reason"] = "length"
    rows[1]["n_reflection_li"] = 99
    got = S.default_marker_fn(rows, "reflection_rate_li", True, 2)
    assert got == {"test/x.json": pytest.approx(3.0)}                       # stop output only: 1000 * 3 / 1000
