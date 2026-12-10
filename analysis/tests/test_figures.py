"""Unit tests for analysis/figures.py (the accuracy-against-N figure of the final report).

  python -m pytest -q analysis/tests/test_figures.py

Synthetic stats dictionaries only: results/summary/stats.json and the score files are not read. The drawing test is
skipped where matplotlib is not installed (it is not in requirements-prep.lock).
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analysis import figures as F  # noqa: E402

ACC = {"B0": 0.70, "B0z": 0.622, "N100-s0": 0.73, "N100-s1": 0.736, "N100-d1": 0.732, "N300-s0": 0.754,
       "N300-s1": 0.752, "N1k-s0": 0.728, "N3k-s0": 0.664, "E1-s0": 0.744, "C1k-s0": 0.466}


def fake_stats(drop=(), k=1, n=500, subset="all", dataset="math500"):
    acc = {r: {"acc": a, "se_clt": 0.02, "k": k} for r, a in ACC.items() if r not in drop}
    return {"accuracy": acc, "k": k, "n": n,
            "meta": {"dataset": dataset, "subset": subset, "stats_commit": "abc", "manifest_sha256": "m1",
                     "score_commits": {r: "def" for r in acc}}}


def test_points_hold_every_run_of_the_figure_and_no_other():
    pts = F.accuracy_points(fake_stats())
    assert [(p["N"], p["run"]) for p in pts["grid"]] == [(100, "N100-s0"), (300, "N300-s0"), (1000, "N1k-s0")]
    assert [(p["N"], p["run"]) for p in pts["extension"]] == [(3000, "N3k-s0")]
    assert [(p["N"], p["run"], p["kind"]) for p in pts["replicates"]] == [
        (100, "N100-s1", "seed"), (300, "N300-s1", "seed"), (100, "N100-d1", "data")]
    assert [(p["N"], p["run"], p["prompt"]) for p in pts["baselines"]] == [(0, "B0", "4-shot"), (0, "B0z", "0-shot")]
    assert "E1-s0" not in pts["run_ids"] and "C1k-s0" not in pts["run_ids"]
    assert pts["not_drawn"] == []
    assert pts["stats_commit"] == "abc" and set(pts["score_commits"]) == set(pts["run_ids"])
    assert pts["manifest_sha256"] == "m1"


def test_interval_is_acc_plus_minus_z_times_the_clt_se_in_points():
    p = F.accuracy_points(fake_stats())["grid"][0]
    assert p["acc"] == pytest.approx(73.0) and p["se"] == pytest.approx(2.0)
    assert F.Z975 == pytest.approx(1.959964, abs=1e-6)
    assert p["lo"] == pytest.approx(73.0 - 1.959964 * 2.0, abs=1e-5)
    assert p["hi"] == pytest.approx(73.0 + 1.959964 * 2.0, abs=1e-5)


def test_cut_control_and_replicates_are_left_out_and_named():
    pts = F.accuracy_points(fake_stats(drop=("N3k-s0", "N100-d1", "N300-s1")))
    assert pts["extension"] == []
    assert [p["run"] for p in pts["replicates"]] == ["N100-s1"]
    assert pts["not_drawn"] == ["N3k-s0", "N300-s1", "N100-d1"]


@pytest.mark.parametrize("run", ["N100-s0", "N300-s0", "N1k-s0", "B0", "B0z"])
def test_a_missing_grid_run_or_anchor_stops_the_figure(run):
    with pytest.raises(SystemExit):
        F.accuracy_points(fake_stats(drop=(run,)))


def test_k_other_than_one_stops_the_figure():
    with pytest.raises(SystemExit):
        F.accuracy_points(fake_stats(k=4))


@pytest.mark.parametrize("kw", [dict(n=250, subset="math250"), dict(n=250), dict(subset="math250"), dict(dataset="dev")])
def test_anything_but_all_500_math500_problems_stops_the_figure(kw):
    with pytest.raises(SystemExit):
        F.accuracy_points(fake_stats(**kw))


@pytest.mark.parametrize("drop", [(), ("N3k-s0", "N100-d1", "N100-s1", "N300-s1")])
def test_main_writes_the_two_images_and_the_record(tmp_path, drop):
    pytest.importorskip("matplotlib")
    stats = tmp_path / "stats.json"
    stats.write_text(json.dumps(fake_stats(drop=drop)))
    F.main(["--stats", str(stats), "--out-dir", str(tmp_path / "fig")])
    for ext in ("pdf", "png"):
        assert (tmp_path / "fig" / f"accuracy_vs_n.{ext}").stat().st_size > 1000
    rec = json.loads((tmp_path / "fig" / "accuracy_vs_n.json").read_text())
    assert rec["k"] == 1 and rec["n"] == 500 and rec["matplotlib"]
    assert len(rec["stats_sha256"]) == 64 and "tracked_files_clean" in rec
    assert [p["acc"] for p in rec["baselines"]] == pytest.approx([70.0, 62.2])
