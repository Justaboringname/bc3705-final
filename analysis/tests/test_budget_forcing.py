"""Unit tests for analysis/budget_forcing.py (docs/followup-budget-forcing.md, exploratory).

  python -m pytest -q analysis/tests/test_budget_forcing.py

Synthetic score rows in tmp folders only: no model, no MATH-500 output and no MATH-500 score file is read. The problem
order is passed in (`ids`), so the gitignored data/ folder is not needed; n = 500, so the pinned bootstrap and
sign-flip matrices of analysis/stats.py are the ones used.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from analysis import budget_forcing as BFA  # noqa: E402

N = 500
IDS = [f"test/p/{i}.json" for i in range(N)]
PRE = "a" * 40
BF_SESSION = "k1205-bf-n1k-s0-v1"


def score_row(run, i, correct, *, finish="stop", session="sA", strict=None, boxed=None, **over):
    group = C.get_run(run).group
    row = {"run_id": run, "group": group, "dataset": "math500", "unique_id": IDS[i], "level": 1 + i % 5,
           "subject": "Algebra", "sample_idx": 0, "sample_seed": 0, "exemplar_set": 0 if group == "B0" else None,
           "prompt_sha256": "0" * 64, "n_prompt_tokens": 100, "n_gen_tokens": 8192 if finish == "length" else 1000,
           "finish_reason": finish, "stop_reason": None, "model_sha": C.BASE_REVISION, "adapter_path": None,
           "adapter_sha256": None, "engine": "vllm==0.33.0", "dtype": "float16", "gpu": "Tesla T4", "part": i % 2,
           "max_tokens": 8192, "max_model_len": 12288, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
           "logit_bias_sha256": C.logit_bias_sha256_for(group), "session_id": session, "prereg_commit": PRE,
           "eval_commit": "b" * 40, "timestamp": "2026-12-02T00:00:00Z",
           "extracted_answer": "1" if correct else None, "gold_answer": "$1$",
           "parse_status": "ok" if correct else "no_box", "correct": correct,
           "correct_strict": correct if strict is None else strict, "boxed": bool(correct) if boxed is None else boxed,
           "think_closed": finish == "stop", "n_reasoning_tokens": 10, "n_reflection": 2, "n_reflection_li": 3,
           "n_retok_tokens": 1000, "rep4": 0.1, "score_commit": "c" * 40}
    row.update(over)
    return row


# The hand-computed world. Every student: correct iff i % 2 == 0; its output hit the cap (finish "length") iff
# i % 5 == 0. N3k-s0 alone never hits the cap. B0: correct iff i % 3 == 0. B0z: correct iff i % 7 == 0.
def student_rows(run):
    capped = (lambda i: False) if run == "N3k-s0" else (lambda i: i % 5 == 0)
    return [score_row(run, i, int(i % 2 == 0), finish="length" if capped(i) else "stop", session=f"s-{run}")
            for i in range(N)]


def write_world(tmp: Path, *, cut=(), derived=None) -> Path:
    root = tmp / "results"
    C.write_jsonl(C.score_path("B0", "math500", root), [score_row("B0", i, int(i % 3 == 0)) for i in range(N)])
    C.write_jsonl(C.score_path("B0z", "math500", root), [score_row("B0z", i, int(i % 7 == 0)) for i in range(N)])
    for s in C.BF_SOURCES:
        if s not in cut:
            C.write_jsonl(C.score_path(s, "math500", root), student_rows(s))
    for rid, rows in (derived or {}).items():
        C.write_jsonl(C.score_path(rid, "math500", root), rows)
    C.write_json(C.single_pass_marker(root), {"runs": [r for r in C.SINGLE_PASS_RUNS if r not in cut],
                                              "cut": list(cut), "k": 1, "subset": "all", "prereg_commit": PRE,
                                              "sessions": ["sA"], "score_commit": "c" * 40})
    return root


def derived_rows(rid, forced_correct):
    """<R>@bf<B> of N1k-s0: the 100 capped outputs (i % 5 == 0) forced in a new session, correct iff
    forced_correct(i), stopped iff i % 10 == 0; every other row a copy of N1k-s0's with run_id replaced."""
    out = []
    for r in student_rows("N1k-s0"):
        i = IDS.index(r["unique_id"])
        if i % 5 == 0:
            c = int(forced_correct(i))
            out.append(score_row(rid, i, c, finish="stop" if i % 10 == 0 else "length", session=BF_SESSION))
        else:
            out.append({**r, "run_id": rid})
    return out


def run(tmp, root):
    return BFA.run(root, None, None, out_dir=tmp / "out", ids=IDS)


def test_cascade_against_a_hand_computation(tmp_path):
    res = run(tmp_path, write_world(tmp_path))
    c = res["cascade"]["by_fallback"]["B0"]["N1k-s0"]
    # cascade = R on the 400 stopped problems (even and not a multiple of 5: 250 - 50 = 200 correct) + B0 on the 100
    # capped ones (multiples of 15: 34 correct) = 234
    assert c["acc"] == {"student": 250 / 500, "fallback": 167 / 500, "cascade": 234 / 500}
    assert (c["n_fell_back"], c["fallback_correct_on_them"], c["student_correct_on_them"]) == (100, 34, 50)
    assert c["D_cascade_student"]["D"] == pytest.approx((234 - 250) / 500)
    assert c["D_cascade_fallback"]["D"] == pytest.approx((234 - 167) / 500)
    for d in (c["D_cascade_student"], c["D_cascade_fallback"]):
        assert d["ci95"][0] <= d["D"] <= d["ci95"][1] and 0 < d["p_signflip"] <= 1 and d["se_clt"] > 0
    z = res["cascade"]["by_fallback"]["B0z"]["N1k-s0"]
    # with B0z: multiples of 35 (15 correct) on the capped problems; B0z 72 correct in all
    assert z["acc"] == {"student": 0.5, "fallback": 72 / 500, "cascade": 215 / 500}
    assert z["D_cascade_student"]["D"] == pytest.approx(-35 / 500)
    assert z["D_cascade_fallback"]["D"] == pytest.approx(143 / 500)
    n3k = res["cascade"]["by_fallback"]["B0"]["N3k-s0"]                     # never capped: the cascade is the student
    assert n3k["n_fell_back"] == 0 and n3k["D_cascade_student"]["D"] == 0 and n3k["acc"]["cascade"] == 0.5
    assert set(res["cascade"]["by_fallback"]["B0"]) == set(C.BF_SOURCES)
    assert res["cascade"]["label"] == "exploratory, post hoc; a combination of two models"
    assert res["meta"]["matrix_sha256"]["bootstrap"] == BFA.S.PINNED_SHA256[("bootstrap", 500)]


def test_empty_budget_forcing_section_and_the_markdown(tmp_path):
    res = run(tmp_path, write_world(tmp_path))
    bf = res["budget_forcing"]
    assert bf["runs"] == {} and bf["scored"] == [] and bf["not_scored"] == C.bf_run_ids()
    assert bf["grid_accuracy"]["N1k-s0"] == {"1024": None, "2048": None, "4096": None, "none": 0.5}
    md = (tmp_path / "out" / "budget_forcing.md").read_text()
    assert md.startswith("# Budget forcing and the cascade (exploratory, post hoc)")
    assert "**Nothing here changes a P1–P5 verdict.**" in md.splitlines()[2]
    assert "No derived run <R>@bf<B> has a score file yet" in md and "### Fallback B0z" in md
    saved = json.loads((tmp_path / "out" / "budget_forcing.json").read_text())
    assert saved["label"].endswith("nothing here changes a P1-P5 verdict") and saved["n"] == 500


def test_budget_forcing_section(tmp_path):
    d4 = derived_rows("N1k-s0@bf4096", lambda i: i % 20 == 0)
    d1 = derived_rows("N1k-s0@bf1024", lambda i: False)
    res = run(tmp_path, write_world(tmp_path, derived={"N1k-s0@bf4096": d4, "N1k-s0@bf1024": d1}))
    bf = res["budget_forcing"]
    assert bf["scored"] == ["N1k-s0@bf4096", "N1k-s0@bf1024"] and len(bf["not_scored"]) == 14
    d = bf["runs"]["N1k-s0@bf4096"]
    # kept: 200 correct (even, not a multiple of 5); forced: 25 correct (multiples of 20) -> 225
    assert (d["acc"], d["acc_source"], d["n_forced"], d["n_kept"]) == (225 / 500, 0.5, 100, 400)
    # forced rows against N1k-s0 (correct there iff i % 10 == 0): 25 stay correct, 25 lose it, none gains, 50 stay wrong
    assert d["transitions"] == {"wrong->wrong": 50, "wrong->correct": 0, "correct->wrong": 25, "correct->correct": 25}
    assert (d["forced_share_stop"], d["forced_share_length"], d["forced_share_boxed"]) == (0.5, 0.5, 0.25)
    assert d["D_vs_source"]["D"] == pytest.approx(-25 / 500) and d["D_vs_B0"]["D"] == pytest.approx(58 / 500)
    assert d["forced_sessions"] == [BF_SESSION] and d["label"] == "exploratory, post hoc"
    assert bf["grid_accuracy"]["N1k-s0"] == {"1024": 0.4, "2048": None, "4096": 0.45, "none": 0.5}
    md = (tmp_path / "out" / "budget_forcing.md").read_text()
    assert "| N1k-s0@bf4096 | 45.0 | 50.0 | 100 | 50 | 0 | 25 | 25 |" in md
    assert "| N1k-s0 | 40.0 | – | 45.0 | 50.0 |" in md


@pytest.mark.parametrize("field", ["correct", "correct_strict"])
def test_identity_check_stops_on_a_kept_row_that_scores_differently(tmp_path, field):
    d4 = derived_rows("N1k-s0@bf4096", lambda i: False)
    k = next(n for n, r in enumerate(d4) if r["session_id"] != BF_SESSION)
    d4[k] = {**d4[k], field: 1 - d4[k][field]}
    if field == "correct":
        d4[k]["correct_strict"] = d4[k]["correct"]
    with pytest.raises(ValueError, match=r"N1k-s0@bf4096: 1 kept rows score differently from N1k-s0"):
        run(tmp_path, write_world(tmp_path, derived={"N1k-s0@bf4096": d4}))


def test_guards_of_stats_run(tmp_path):
    root = write_world(tmp_path)
    C.single_pass_marker(root).unlink()
    with pytest.raises(ValueError, match="after the single MATH-500 scoring pass"):
        run(tmp_path, root)
    d4 = derived_rows("N1k-s0@bf4096", lambda i: False)
    root = write_world(tmp_path / "b", derived={"N1k-s0@bf4096": [{**r, "prereg_commit": "d" * 40} for r in d4]})
    with pytest.raises(ValueError, match="pre-registration commit"):
        run(tmp_path, root)
    root = write_world(tmp_path / "c", derived={"N1k-s0@bf4096": [{**r, "logit_bias_sha256": "e" * 64} for r in d4]})
    with pytest.raises(ValueError, match="different logit_bias"):
        run(tmp_path, root)
    root = write_world(tmp_path / "d", derived={"N1k-s0@bf4096": d4[:-1]})
    with pytest.raises(ValueError, match="missing"):                          # a derived run must be complete
        run(tmp_path, root)


def test_a_cut_student_is_left_out(tmp_path):
    res = run(tmp_path, write_world(tmp_path, cut=("N100-d1",)))
    assert "N100-d1" not in res["cascade"]["by_fallback"]["B0"] and len(res["cascade"]["by_fallback"]["B0"]) == 9
    assert res["meta"]["cut"] == ["N100-d1"]
