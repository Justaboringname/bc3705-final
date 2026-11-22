"""Unit tests for eval/score.py and eval/grader_audit.py (protocol §5.4 Ref@8k, §5.6, §5.8, §5.10, §8, §11).

  python -m pytest -q eval/tests analysis/tests

No model and no MATH-500 output or answer: the MATH-500 flows (guard (ii), the single pass, Ref@8k, the audit) run
on 500 synthetic "math500" problems with toy answers, with a fast fake grader. The DEV flows use real DEV problems
(skipped without the gitignored data/ folder) and real Math-Verify in this process. Markers are faked here
(eval/markers.py has its own tests); the worker pool is tested with real spawned processes.
"""
import contextlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C          # noqa: E402
from eval import extract as X         # noqa: E402
from eval import grader_audit as GA   # noqa: E402
from eval import score as S           # noqa: E402

HAVE_DEV = (C.DATA / "dev" / "DEV.jsonl").exists()
needs_dev = pytest.mark.skipif(not HAVE_DEV, reason="gitignored data/ not present")
SC = "e" * 40
THINK = "\n</think>\n\n"
REAL_VERIFY = S.verify_prereg            # the toy fixture replaces it; one test puts it back

# ---------------------------------------------------------------- helpers


def raw_row(run_id, uid, j, text, ids=None, *, group=None, dataset="dev", level=None, subject=None,
            finish="stop", stop_reason=None, part=0):
    group = group or C.get_run(run_id).group
    ids = list(ids) if ids is not None else [11, 12, 13]
    vals = {"run_id": run_id, "group": group, "dataset": dataset, "unique_id": uid, "level": level, "subject": subject,
            "sample_idx": j, "sample_seed": j, "exemplar_set": C.exemplar_set(group, j), "prompt_sha256": "0" * 64,
            "n_prompt_tokens": 10, "output_text": text, "output_token_ids": ids, "n_gen_tokens": len(ids),
            "finish_reason": finish, "stop_reason": stop_reason, "model_sha": C.model_for(group)[1],
            "adapter_path": None, "adapter_sha256": None,
            "engine": "vllm==0.33.0" if dataset == "math500" else "fake", "dtype": "float16", "gpu": "cpu",
            "part": part, "max_tokens": C.MAX_TOKENS[group], "max_model_len": 12288, "temperature": 0.6,
            "top_p": 0.95, "top_k": 20, "min_p": 0.0, "logit_bias_sha256": C.logit_bias_sha256_for(group),
            "session_id": "s01",
            "prereg_commit": "b" * 40 if dataset == "math500" else None, "eval_commit": "c" * 40,
            "timestamp": "2026-11-20T10:00:00Z"}
    return {f: vals[f] for f in C.RAW_FIELDS}


def write_raw(root, rows, dataset):
    """Split rows into part files by the problem's position parity, like generate.py."""
    by_part = {}
    for r in rows:
        by_part.setdefault(r["part"], []).append(r)
    for part, rs in by_part.items():
        C.append_jsonl(C.raw_path(rs[0]["run_id"], part, dataset, root), rs)


def fake_markers(text, ids):
    close = [n for n, t in enumerate(ids) if t == C.THINK_CLOSE_ID]
    return {"think_closed": bool(close), "n_reasoning_tokens": close[-1] if close else None,
            "n_reflection": text.lower().count("wait"), "n_reflection_li": text.lower().count("but"),
            "n_retok_tokens": len(text.split()), "rep4": None}


def fast_grade(item):
    """A stand-in for Math-Verify on toy integer answers: the boxed text equals the gold without its $...$."""
    if item.mode == "boxed" and item.pred == "\\boxed{}":
        return X.GradeResult("parse_fail", False)
    inner = item.pred[len("\\boxed{"):-1] if item.pred.startswith("\\boxed{") else item.pred
    if item.gold is None:
        return X.GradeResult("ok", False, inner)
    return X.GradeResult("ok", inner == item.gold.strip("$"), inner, True)


def use_grader(monkeypatch, fn, calls=None):
    @contextlib.contextmanager
    def make(workers):
        def g(items):
            if calls is not None:
                calls.append(len(items))
            return [fn(it) for it in items]
        yield g
    monkeypatch.setattr(S, "make_grader", make)


@pytest.fixture
def fakes(monkeypatch):
    """In-process Math-Verify, fake markers, a fake Ref decoder."""
    calls = []
    use_grader(monkeypatch, X.grade, calls)
    monkeypatch.setattr(S, "load_marker_fn", lambda **kw: fake_markers)
    monkeypatch.setattr(S, "load_ref_decode", lambda **kw: (lambda ids: f"decoded {len(ids)} ids"))
    return calls


def toy_math500():
    levels = [1] * 43 + [2] * 90 + [3] * 105 + [4] * 128 + [5] * 134
    return [C.Problem("math500", i, f"test/toy/{i}.json", f"What is {i} + 0?", str(i), "$" + str(i) + "$",
                      levels[i], "Toy") for i in range(500)]


@pytest.fixture(autouse=True)
def h_manifests(tmp_path, monkeypatch):
    """manifests/hard_stats.json as the selection rule leaves it with W = 1,500 (H1k-s0), in a tmp folder: the
    single pass reads it (change 25), and the tests must not depend on the repository's own file."""
    d = tmp_path / "h-manifests"
    d.mkdir()
    C.write_json(d / C.H_STATS_NAME, {"n_failed": 1500, "run_id": "H1k-s0"})
    monkeypatch.setattr(C, "MANIFESTS", d)
    return d


@pytest.fixture
def toy(monkeypatch):
    """Synthetic MATH-500-shaped problems (never the real file), a fast grader, fake markers and decoder."""
    probs = toy_math500()
    monkeypatch.setattr(S, "load_problems", lambda dataset, data_root, hashes: probs)
    monkeypatch.setattr(GA, "load_problems", lambda data_root, hashes: probs)
    use_grader(monkeypatch, fast_grade)
    monkeypatch.setattr(S, "load_marker_fn", lambda **kw: fake_markers)
    monkeypatch.setattr(S, "load_ref_decode", lambda **kw: (lambda ids: f"decoded {len(ids)} ids"))
    monkeypatch.setattr(S, "verify_prereg", fake_verify_prereg)
    return probs


def fake_verify_prereg(sha, eval_commits, repo_root):
    """Stand-in for guard (i)'s git check, which test_common runs read-only on this repository's history."""
    assert C.COMMIT_RE.fullmatch(sha) and all(C.COMMIT_RE.fullmatch(e) for e in eval_commits)
    return {"prereg_commit": sha, "git": "test stand-in", "eval_commits": sorted(eval_commits)}


def toy_text(group, p, right):
    box = f"\\boxed{{{p.answer if right else 'x'}}}"
    return f"work{THINK}{box}" if C.REGION[group] == "after_think" else f"work {box}"


def toy_run(root, run_id, probs, samples=(0,), *, skip=0):
    run = C.get_run(run_id)
    rows = [raw_row(run_id, p.unique_id, j, toy_text(run.group, p, (p.index + j) % 3 != 0), dataset="math500",
                    level=p.level, subject=p.subject, part=p.index % 2)
            for p in probs for j in samples]
    write_raw(root, rows[skip:], "math500")


def score_args(root, *rest):
    return ["--results-root", str(root), "--score-commit", SC, "--workers", "1", *rest]

# ---------------------------------------------------------------- worker pool (§5.6 step 3)


def test_pool_runs_items_in_order():
    with S.WorkerPool(2, fn=abs) as pool:
        assert pool.map([-1, 2, -3, 4, -5]) == [("ok", 1), ("ok", 2), ("ok", 3), ("ok", 4), ("ok", 5)]
        assert pool.map([]) == []
        assert pool.map([-7]) == [("ok", 7)]                    # the same workers serve later calls


def test_pool_kills_a_stuck_worker():
    t = time.time()
    with S.WorkerPool(1, fn=time.sleep, hard_timeout=1.0) as pool:
        assert pool.map([0, 30, 0]) == [("ok", None), ("killed", "hard_timeout"), ("ok", None)]
    assert time.time() - t < 20
    assert S.grade_results([("killed", "hard_timeout")]) == [X.GradeResult("timeout", False, None, None, "hard_timeout")]


def die_once(item):
    """Kills its worker the first time it sees `flag` (a path), returns `value` afterwards (in a fresh worker)."""
    flag, value = item
    if not os.path.exists(flag):
        open(flag, "w").close()
        os._exit(3)
    return value


def test_pool_retries_an_item_once_on_a_fresh_worker(tmp_path):
    with S.WorkerPool(1, fn=die_once) as pool:
        assert pool.map([(str(tmp_path / "f1"), 7), (str(tmp_path / "f2"), 8)]) == [("ok", 7), ("ok", 8)]


def test_a_worker_that_dies_twice_stops_everything():
    """Review finding: a dead worker used to become parse_status "timeout" with correct 0, so a broken environment
    (e.g. a wrapper script without a __main__ guard) could put all-zero accuracies into the single pass."""
    with S.WorkerPool(2, fn=os._exit) as pool:
        with pytest.raises(ValueError, match="died twice"):
            pool.map([3, 3, 3])
    with pytest.raises(ValueError, match="not a Math-Verify outcome"):
        S.grade_results([("ok", X.GradeResult("ok", True)), ("killed", "worker_died")])
    killed = lambda items: [X.GradeResult("timeout", False, None, None, "hard_timeout") for _ in items]  # noqa: E731
    with pytest.raises(ValueError, match="could not grade"):
        S.gold_failures(toy_math500()[:2], killed)


def test_pool_stops_on_an_error_inside_fn():
    with S.WorkerPool(1, fn=int) as pool:
        with pytest.raises(ValueError, match="scoring worker failed"):
            pool.map(["x"])


def test_pool_workers_have_a_fixed_hash_seed():
    before = os.environ.get("PYTHONHASHSEED")
    with S.WorkerPool(1, fn=os.getenv) as pool:
        assert pool.map(["PYTHONHASHSEED"]) == [("ok", "0")]
    assert os.environ.get("PYTHONHASHSEED") == before                     # the parent's environment is restored


def test_pool_runs_math_verify_in_workers():
    items = [X.GradeItem("boxed", "\\boxed{0.5}", "$\\frac{1}{2}$"), X.GradeItem("boxed", "\\boxed{}", "$1$"),
             X.GradeItem("b0m", "Final Answer: The final answer is $10$. I hope it is correct.", "$10$")]
    with S.make_grader(2) as grade:
        res = grade(items)
    assert [(r.status, r.verified) for r in res] == [("ok", True), ("parse_fail", False), ("ok", True)]

# ---------------------------------------------------------------- Ref@8k (§5.4)


def test_ref8k_rows():
    dec = lambda ids: f"<{len(ids)}>"
    long = raw_row("Ref", "u1", 0, "full text \\boxed{1}", ids=range(9000), dataset="math500")
    exact = raw_row("Ref", "u2", 0, "exact", ids=range(8192), dataset="math500", stop_reason=None)
    short = raw_row("Ref", "u3", 0, "short", ids=range(100), dataset="math500", stop_reason=151645)
    a, b, c = (S.ref8k_row(r, dec) for r in (long, exact, short))
    assert (a["output_token_ids"], a["n_gen_tokens"], a["output_text"]) == (list(range(8192)), 8192, "<8192>")
    assert (a["finish_reason"], a["stop_reason"], a["max_tokens"], a["run_id"]) == ("length", None, 8192, "Ref@8k")
    # exactly 8,192 tokens stopped only at token 8,193, so the 8,192-cap sample hit the limit; nothing is cut
    assert (b["finish_reason"], b["output_text"], b["n_gen_tokens"]) == ("length", "exact", 8192)
    assert (c["finish_reason"], c["stop_reason"], c["output_text"], c["n_gen_tokens"]) == ("stop", 151645, "short", 100)
    assert all(C.validate_row(r, "raw") == [] for r in (a, b, c))
    assert long["run_id"] == "Ref" and len(long["output_token_ids"]) == 9000          # the Ref row is untouched
    with pytest.raises(ValueError):
        S.ref8k_row(long, None)


def test_ref_and_ref8k_early_pass(tmp_path, toy):
    rows = [raw_row("Ref", p.unique_id, 0, f"<think>\nhmm{THINK}\\boxed{{{p.answer}}}",
                    ids=range(9000) if p.index < 3 else range(50), dataset="math500", part=p.index % 2,
                    finish="length" if p.index < 3 else "stop", level=p.level, subject=p.subject) for p in toy]
    write_raw(tmp_path, rows, "math500")
    assert S.main(score_args(tmp_path, "--dataset", "math500", "--run", "Ref", "--run", "Ref@8k")) == 0
    ref = C.read_jsonl(C.score_path("Ref", "math500", tmp_path))
    r8 = C.read_jsonl(C.score_path("Ref@8k", "math500", tmp_path))
    assert len(ref) == len(r8) == 500 and all(r["correct"] == 1 for r in ref)
    cut = [r for r in r8 if r["n_gen_tokens"] == 8192]
    assert len(cut) == 3 and all(r["parse_status"] == "no_box" and r["finish_reason"] == "length" for r in cut)
    assert sum(r["correct"] for r in r8) == 497 and {r["max_tokens"] for r in r8} == {8192}
    assert all(C.validate_row(r, "score") == [] for r in ref + r8)

# ---------------------------------------------------------------- reports


def test_run_report_averages_per_problem_and_counts_fallbacks():
    rows = [{"unique_id": "a", "sample_idx": 0, "correct": 1, "correct_strict": 0, "parse_status": "ok", "boxed": True},
            {"unique_id": "a", "sample_idx": 1, "correct": 0, "correct_strict": 0, "parse_status": "no_box", "boxed": False},
            {"unique_id": "b", "sample_idx": 0, "correct": 1, "correct_strict": 1, "parse_status": "ok", "boxed": True},
            {"unique_id": "b", "sample_idx": 1, "correct": 1, "correct_strict": 1, "parse_status": "ok", "boxed": True},
            {"unique_id": "b", "sample_idx": 2, "correct": 0, "correct_strict": 0, "parse_status": "timeout", "boxed": True}]
    rep = S.run_report(rows, k=2)
    assert rep["accuracy"] == pytest.approx(100 * (0.5 + 1.0) / 2)            # per problem, then over problems
    assert rep["accuracy_strict"] == pytest.approx(100 * (0.0 + 1.0) / 2)
    assert rep["parse_status"] == {"ok": 3, "no_box": 1, "unbalanced": 0, "parse_fail": 0, "timeout": 0}
    assert (rep["fallback_only_correct"], rep["n_rows"], rep["n_problems"], rep["boxed"]) == (1, 4, 2, 3)
    assert S.run_report(rows)["parse_status"]["timeout"] == 1                   # no k: every row


def test_health_numbers_are_score_free():
    rows = [raw_row("B0", "a", 0, "cut early", stop_reason="\n\nProblem:"),
            raw_row("B0", "b", 0, "\\boxed{3} then cut", stop_reason="\n\nProblem:"),
            raw_row("B0", "c", 0, "eos", stop_reason=None),
            raw_row("B0", "d", 0, "long", ids=[5] + [0] * 50 + [6], finish="length"),
            raw_row("B0", "e", 0, "almost", ids=[0] * 49 + [1] + [0] * 49)]
    h = S.health_numbers(rows, ["no_box", "ok", "no_box", "no_box", "no_box"], "B0")
    assert h["stop_string_cut_before_box"] == {"count": 1, "share": 0.2}
    assert (h["token0_run_ge50"], h["hit_limit_rate"], h["n_outputs"]) == (1, 0.2, 5)
    assert h["parse_status"] == {"ok": 1, "no_box": 4, "unbalanced": 0, "parse_fail": 0, "timeout": 0}
    assert h["n_gen_tokens"]["max"] == 99
    assert S.health_numbers(rows[:1], ["no_box"], "Ref")["stop_string_cut_before_box"] is None
    assert not {"correct", "correct_strict", "gold_answer", "accuracy"} & set(h)


def test_health_cli_reads_no_gold(tmp_path, monkeypatch):
    use_grader(monkeypatch, X.grade)
    monkeypatch.setattr(S, "load_problems", lambda *a: pytest.fail("health mode must not load problems or golds"))
    monkeypatch.setattr(S, "load_marker_fn", lambda: pytest.fail("health mode computes no markers"))
    rows = [raw_row("B0z", "t1", 0, f"r{THINK}\\boxed{{1}}", dataset="math500", level=1, subject="X"),
            raw_row("B0z", "t2", 0, "r \\boxed{2", dataset="math500", level=1, subject="X", part=1),
            raw_row("B0z", "t3", 0, "r", dataset="math500", level=1, subject="X", stop_reason="\n\nProblem:")]
    write_raw(tmp_path, rows, "math500")
    assert S.main(["--health", "--dataset", "math500", "--run", "B0z", "--results-root", str(tmp_path)]) == 0
    path = C.summary_dir(tmp_path) / "health" / "math500" / "B0z.json"
    h = json.loads(path.read_text())
    assert h["parse_status"] == {"ok": 1, "no_box": 1, "unbalanced": 1, "parse_fail": 0, "timeout": 0}
    assert h["stop_string_cut_before_box"]["count"] == 1
    text = path.read_text()
    assert "correct" not in text and "gold" not in text
    assert not (tmp_path / "scores").exists()

# ---------------------------------------------------------------- guard (ii): blind scoring (§8)


def test_math500_blind_runs_are_refused_before_anything_is_read(tmp_path, toy, monkeypatch):
    monkeypatch.setattr(S, "read_run", lambda *a, **k: pytest.fail("read before the guard"))
    for run in ("B0", "N1k-s0", "B0z", "B0-anchor-s01"):
        with pytest.raises(SystemExit, match="blind"):
            S.main(score_args(tmp_path, "--dataset", "math500", "--run", run))
    with pytest.raises(SystemExit, match="after the single pass"):
        S.main(score_args(tmp_path, "--dataset", "math500", "--bonus-pass", "--run", "S1k-s0"))
    with pytest.raises(SystemExit, match="rejected"):
        S.main(score_args(tmp_path, "--dataset", "math500", "--single-pass", "--k", "1",
                          "--runs", *[r for r in C.SINGLE_PASS_RUNS if r != "N1k-s0"], "--cut", "N1k-s0"))
    with pytest.raises(SystemExit, match="rejected"):
        S.main(score_args(tmp_path, "--dataset", "math500", "--single-pass", "--k", "1", "--runs", "B0"))


@pytest.mark.parametrize("argv,match", [
    (["--dataset", "math500", "--single-pass", "--runs", "B0"], "needs --k"),
    (["--dataset", "dev", "--single-pass", "--k", "1", "--run", "B0"], "MATH-500 passes"),
    (["--dataset", "math500", "--run", "B0m", "--cut", "N100-d1"], "belongs to --single-pass"),
    (["--dataset", "math500", "--run", "B0m", "--subset", "math250"], "belongs to --single-pass"),
    (["--dataset", "dev"], "at least one --run"),
    (["--dataset", "dev", "--run", "Q17-N1k"], "not supported"),
])
def test_bad_flag_combinations(tmp_path, argv, match):
    with pytest.raises(SystemExit, match=match):
        S.main(score_args(tmp_path, *argv))


def test_single_pass_refuses_incomplete_runs_and_writes_nothing(tmp_path, toy):
    for r in C.SINGLE_PASS_RUNS:
        toy_run(tmp_path, r, toy, skip=1 if r == "E1-s0" else 0)
    with pytest.raises(SystemExit, match="nothing was scored") as e:
        S.main(score_args(tmp_path, "--dataset", "math500", "--single-pass", "--k", "1", "--runs", *C.SINGLE_PASS_RUNS))
    assert "E1-s0" in str(e.value) and "1 of 500" in str(e.value)
    assert not (tmp_path / "scores").exists() and not S.declaration_path(tmp_path).exists()
    with pytest.raises(SystemExit, match="nothing was scored"):          # k = 2 needs samples 0 and 1
        S.main(score_args(tmp_path, "--dataset", "math500", "--single-pass", "--k", "2", "--runs", *C.SINGLE_PASS_RUNS))


def test_single_pass_end_to_end(tmp_path, toy):
    for r in C.SINGLE_PASS_RUNS:
        toy_run(tmp_path, r, toy, samples=(0, 1))                    # 2 samples: k = 2
    anchors = C.select(toy, C.anchor_ids(toy))
    toy_run(tmp_path, "B0-anchor-s01", anchors)
    toy_run(tmp_path, "N1k-s0-rerun", anchors)
    argv = score_args(tmp_path, "--dataset", "math500", "--single-pass", "--k", "2", "--runs", *C.SINGLE_PASS_RUNS)
    assert S.main(argv) == 0
    marker = json.loads(C.single_pass_marker(tmp_path).read_text())
    assert marker["runs"] == list(C.SINGLE_PASS_RUNS) and marker["cut"] == [] and marker["k"] == 2
    assert marker["anchors"] == ["B0-anchor-s01"] and marker["rerun"] == ["N1k-s0-rerun"]
    assert marker["subset"] == "all" and marker["score_commit"] == SC
    assert not S.declaration_path(tmp_path).exists()
    for r in (*C.SINGLE_PASS_RUNS, "B0-anchor-s01", "N1k-s0-rerun"):
        rows = C.read_jsonl(C.score_path(r, "math500", tmp_path))
        raw = C.read_raw(r, "math500", tmp_path)
        assert [(x["unique_id"], x["sample_idx"]) for x in rows] == [(x["unique_id"], x["sample_idx"]) for x in raw]
        assert all(C.validate_row(x, "score") == [] for x in rows)
        assert all(x["correct"] == int((int(x["unique_id"].split("/")[-1][:-5]) + x["sample_idx"]) % 3 != 0) for x in rows)
        rep = json.loads(S.report_path(r, "math500", tmp_path).read_text())
        assert rep["score_sha256"] == C.sha256_file(C.score_path(r, "math500", tmp_path)) and rep["k"] == 2
    assert not list((tmp_path / "raw" / "score-partial").rglob("*.jsonl"))
    with pytest.raises(SystemExit, match="already ran"):                    # scored once (§8)
        S.main(argv)
    with pytest.raises(SystemExit, match="no raw rows"):                     # the bonus pass is now allowed
        S.main(score_args(tmp_path, "--dataset", "math500", "--bonus-pass", "--run", "S1k-s0"))


@pytest.mark.parametrize("w, run_id, runs, cut, match", [
    (600, "H300-s0", "h1k", [], "gave H300-s0"),                       # the rule gave H300, the pass names H1k
    (1500, "H1k-s0", "h300", [], "gave H1k-s0"),
    (150, None, "h1k", [], "no H run"),                                # fewer than 300 failed: nothing to name
    (150, None, "none", ["H1k-s0"], "no H run"),                       # ... and it is not a cut either
    (None, None, "h1k", [], "not been applied"),                       # no hard_stats.json at all: no H run
    (None, None, "none", ["H1k-s0"], "not been applied"),              # ... and that is not a cut either
])
def test_single_pass_refuses_an_h_run_the_rule_did_not_give(tmp_path, toy, h_manifests, w, run_id, runs, cut, match):
    if w is None:
        (h_manifests / C.H_STATS_NAME).unlink()
    else:
        C.write_json(h_manifests / C.H_STATS_NAME, {"n_failed": w, "run_id": run_id})
    base = [r for r in C.SINGLE_PASS_RUNS if r != "H1k-s0"]
    listed = base + {"h1k": ["H1k-s0"], "h300": ["H300-s0"], "none": []}[runs]
    for r in listed:
        toy_run(tmp_path, r, toy)
    with pytest.raises(SystemExit, match=match):
        S.main(score_args(tmp_path, "--dataset", "math500", "--single-pass", "--k", "1", "--runs", *listed,
                          *(["--cut", *cut] if cut else [])))
    assert not C.single_pass_marker(tmp_path).exists() and not list((tmp_path / "scores").glob("*.jsonl"))


@pytest.mark.parametrize("w, run_id, h_run", [(600, "H300-s0", "H300-s0"), (150, None, None), (None, None, None)])
def test_single_pass_with_h300_and_with_no_h_run(tmp_path, toy, h_manifests, w, run_id, h_run):
    if w is None:
        (h_manifests / C.H_STATS_NAME).unlink()                          # the selection pass never finished
    else:
        C.write_json(h_manifests / C.H_STATS_NAME, {"n_failed": w, "run_id": run_id})
    listed = [r for r in C.SINGLE_PASS_RUNS if r != "H1k-s0"] + ([h_run] if h_run else [])
    for r in listed:
        toy_run(tmp_path, r, toy)
    assert S.main(score_args(tmp_path, "--dataset", "math500", "--single-pass", "--k", "1", "--runs", *listed)) == 0
    marker = json.loads(C.single_pass_marker(tmp_path).read_text())
    assert marker["h_rule"] == (h_run or (C.H_UNDECIDED if w is None else C.H_NO_RUN))
    assert marker["h_stats_sha256"] == C.h_stats_sha256(h_manifests) and (marker["h_stats_sha256"] is None) == (w is None)
    assert marker["cut"] == [] and set(marker["runs"]) == set(listed)
    assert C.score_path("N3k-s0", "math500", tmp_path).exists()         # N3k is untouched by a missing H run
    assert C.score_path("H1k-s0", "math500", tmp_path).exists() is False


def test_single_pass_with_declared_cuts_and_math250(tmp_path, toy):
    cut = list(C.CUT_ORDER)                     # §9.4 step 7 comes after steps 2-6: every cuttable run, k = 1
    runs = [r for r in C.SINGLE_PASS_RUNS if r not in cut]
    sub = C.select(toy, C.math250_ids(toy))
    for r in runs:
        toy_run(tmp_path, r, sub if r != "B0" else toy)            # B0 generated on all 500 before step 7
    for bad_cut, k in ((cut[:2], "1"), (cut, "2")):
        with pytest.raises(SystemExit, match="step 7"):
            S.main(score_args(tmp_path, "--dataset", "math500", "--single-pass", "--k", k, "--runs",
                              *[r for r in C.SINGLE_PASS_RUNS if r not in bad_cut], "--cut", *bad_cut,
                              "--subset", "math250"))
    assert not C.single_pass_marker(tmp_path).exists() and not (tmp_path / "scores").exists()
    assert S.main(score_args(tmp_path, "--dataset", "math500", "--single-pass", "--k", "1", "--runs", *runs,
                             "--cut", *cut, "--subset", "math250")) == 0
    marker = json.loads(C.single_pass_marker(tmp_path).read_text())
    assert (marker["cut"], marker["subset"], marker["anchors"]) == (cut, "math250", [])
    assert marker["prereg_commit"] == "b" * 40 and marker["prereg"]["git"] == "test stand-in"
    assert len(C.read_jsonl(C.score_path("B0", "math500", tmp_path))) == 500
    # review finding: the per-run report averaged over all 500 problems present; it counts MATH-250 only
    rep = json.loads(S.report_path("B0", "math500", tmp_path).read_text())
    want = 100 * sum((p.index % 3 != 0) for p in sub) / 250
    assert (rep["subset"], rep["n_required_problems"], rep["n_problems"]) == ("math250", 250, 250)
    assert rep["accuracy"] == pytest.approx(want)
    assert rep["accuracy_all_rows_descriptive"] == pytest.approx(100 * sum(p.index % 3 != 0 for p in toy) / 500)
    assert "accuracy_all_rows_descriptive" not in json.loads(S.report_path("B0z", "math500", tmp_path).read_text())


def test_required_sets(toy):
    ids, samples = S.required_set(C.get_run("B0-anchor-s9"), toy, 4, "all")
    assert (len(ids), samples) == (100, [0])
    ids, samples = S.required_set(C.get_run("N1k-s0"), toy, 4, "math250")
    assert (len(ids), samples) == (250, [0, 1, 2, 3])
    assert len(S.required_set(C.get_run("Ref@8k"), toy, 1, "all")[0]) == 500
    with pytest.raises(ValueError):
        S.required_set(C.get_run("B0m"), toy, 4, "all")


def test_interrupted_single_pass_resumes_only_with_the_same_declaration(tmp_path, toy):
    for r in C.SINGLE_PASS_RUNS:
        toy_run(tmp_path, r, toy)
    C.write_json(S.declaration_path(tmp_path), {"runs": ["something else"]})
    with pytest.raises(SystemExit, match="declared"):
        S.main(score_args(tmp_path, "--dataset", "math500", "--single-pass", "--k", "1", "--runs", *C.SINGLE_PASS_RUNS))
    assert not C.single_pass_marker(tmp_path).exists()


def test_anchor_discovery(tmp_path):
    for name in ("B0-anchor-s01.part-0.jsonl", "B0-anchor-s02.part-1.jsonl", "B0-anchor-bad id.part-0.jsonl",
                 "B0.part-0.jsonl"):
        (tmp_path / "raw").mkdir(exist_ok=True)
        (tmp_path / "raw" / name).write_text("")
    assert S.anchor_runs(tmp_path) == ["B0-anchor-s01", "B0-anchor-s02"]

# ---------------------------------------------------------------- DEV scoring (§5.10), real Math-Verify


@pytest.fixture(scope="module")
def dev6():
    if not HAVE_DEV:
        pytest.skip("gitignored data/ not present")
    return C.load_problems("dev")[:6]


def dev_rows(probs, run_id="B0z"):
    """Toy outputs on real DEV problems: the teacher's write-up after </think> (correct), the same without
    </think> (fallback), a wrong box, no box, a cut-off box, an empty box."""
    kinds = [lambda p: "reasoning" + THINK + p.content,
             lambda p: "reasoning without a close tag\n" + p.content,
             lambda p: "r" + THINK + "\\boxed{999999}",
             lambda p: "r" + THINK + "no box",
             lambda p: "r" + THINK + "\\boxed{12",
             lambda p: "r" + THINK + "\\boxed{}"]
    return [raw_row(run_id, p.unique_id, 0, kinds[n % 6](p), part=p.index % 2) for n, p in enumerate(probs)]


@needs_dev
def test_dev_scoring_end_to_end(tmp_path, fakes, dev6):
    write_raw(tmp_path, dev_rows(dev6), "dev")
    assert S.main(score_args(tmp_path, "--dataset", "dev", "--run", "B0z")) == 0
    rows = C.read_jsonl(C.score_path("B0z", "dev", tmp_path))
    raw = C.read_raw("B0z", "dev", tmp_path)
    assert [r["unique_id"] for r in rows] == [r["unique_id"] for r in raw]          # raw-row order: part 0, part 1
    assert [r["part"] for r in rows] == sorted(r["part"] for r in rows)
    assert all(C.validate_row(r, "score") == [] for r in rows)
    assert not {"output_text", "output_token_ids"} & set(rows[0])
    by = {r["unique_id"]: r for r in rows}
    got = [(by[p.unique_id]["parse_status"], by[p.unique_id]["correct"], by[p.unique_id]["correct_strict"]) for p in dev6]
    assert got == [("ok", 1, 1), ("ok", 1, 0), ("ok", 0, 0), ("no_box", 0, 0), ("unbalanced", 0, 0), ("parse_fail", 0, 0)]
    assert all(by[p.unique_id]["gold_answer"] == p.gold for p in dev6)
    assert by[dev6[0].unique_id]["score_commit"] == SC
    rep = json.loads(S.report_path("B0z", "dev", tmp_path).read_text())
    assert rep["fallback_only_correct"] == 1 and rep["parse_status"]["parse_fail"] == 1
    assert rep["accuracy"] == pytest.approx(100 * 2 / 6) and rep["gold_parse_failures"] == []


@needs_dev
def test_dev_k_requires_a_complete_run(tmp_path, fakes, dev6):
    write_raw(tmp_path, dev_rows(dev6), "dev")
    with pytest.raises(SystemExit, match="nothing was scored"):
        S.main(score_args(tmp_path, "--dataset", "dev", "--run", "B0z", "--k", "1"))
    assert not C.score_path("B0z", "dev", tmp_path).exists()


@needs_dev
def test_rows_of_another_dataset_or_run_are_refused(tmp_path, fakes, dev6):
    rows = dev_rows(dev6)
    rows[2]["dataset"], rows[2]["prereg_commit"] = "math500", "b" * 40
    write_raw(tmp_path, rows, "dev")
    with pytest.raises(SystemExit, match="dataset 'math500'"):
        S.main(score_args(tmp_path, "--dataset", "dev", "--run", "B0z"))
    assert S.check_raw_rows(dev_rows(dev6, "B0"), "B0z", "dev", {p.unique_id for p in dev6})
    assert S.check_raw_rows([], "B0z", "dev", set()) == ["B0z: no raw rows under results/raw for dataset dev"]


@needs_dev
def test_resume_after_a_crash_gives_the_same_bytes(tmp_path, monkeypatch, fakes, dev6):
    monkeypatch.setattr(S, "CHUNK", 2)
    fresh, crash = tmp_path / "fresh", tmp_path / "crash"
    for root in (fresh, crash):
        write_raw(root, dev_rows(dev6), "dev")
    assert S.main(score_args(fresh, "--dataset", "dev", "--run", "B0z")) == 0

    n_calls = []

    def crashing(item):
        return X.grade(item)

    @contextlib.contextmanager
    def make(workers):
        def g(items):
            n_calls.append(len(items))
            if len(n_calls) == 3:                    # gold check, chunk 1, then a crash in chunk 2
                raise RuntimeError("session killed")
            return [crashing(it) for it in items]
        yield g
    monkeypatch.setattr(S, "make_grader", make)
    with pytest.raises(RuntimeError):
        S.main(score_args(crash, "--dataset", "dev", "--run", "B0z"))
    ppath = S.partial_path("B0z", "dev", crash)
    assert len(C.read_jsonl(ppath)) == 2 and not C.score_path("B0z", "dev", crash).exists()

    calls = []
    use_grader(monkeypatch, X.grade, calls)
    assert S.main(score_args(crash, "--dataset", "dev", "--run", "B0z")) == 0
    # 4 rows left in raw order: unbalanced, fallback, no box, empty box; only 2 need a Math-Verify call
    assert sum(calls[1:]) == 2
    assert C.score_path("B0z", "dev", crash).read_bytes() == C.score_path("B0z", "dev", fresh).read_bytes()
    assert not ppath.exists()


@needs_dev
def test_stale_partial_rows_are_rescored(tmp_path, monkeypatch, fakes, dev6):
    rows = dev_rows(dev6)
    write_raw(tmp_path, rows, "dev")
    ppath = S.partial_path("B0z", "dev", tmp_path)
    stale = {**{f: rows[0][f] for f in S.RAW_COPIED}, "session_id": "older-session", "score_commit": SC}
    C.append_jsonl(ppath, [stale])
    assert S.load_partial(ppath, {(r["unique_id"], r["sample_idx"]): r for r in rows}, SC) is None
    assert S.main(score_args(tmp_path, "--dataset", "dev", "--run", "B0z")) == 0
    assert C.read_jsonl(C.score_path("B0z", "dev", tmp_path))[0]["session_id"] == "s01"


@needs_dev
def test_scoring_is_deterministic(tmp_path, fakes, dev6):
    outs = []
    for name in ("a", "b"):
        write_raw(tmp_path / name, dev_rows(dev6, "N1k-s0"), "dev")
        assert S.main(score_args(tmp_path / name, "--dataset", "dev", "--run", "N1k-s0")) == 0
        outs.append(C.score_path("N1k-s0", "dev", tmp_path / name).read_bytes())
    assert outs[0] == outs[1]


def test_real_markers_plug_in_when_available():
    pytest.importorskip("eval.markers", reason="eval/markers.py is another builder's file")
    try:
        fn = S.load_marker_fn()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"pinned base tokenizer not available: {e}")
    ids = [785, 4226, 151668, 271, 1124, 79075, 90, 20, 92]
    assert set(fn("The answer</think>\n\n\\boxed{5}", ids)) == set(C.MARKER_FIELDS)

# ---------------------------------------------------------------- grader audit (§5.6 step 6)


AUDIT_RUNS = ["B0", "N1k-s0", "C1k-s0"]


def audit_setup(root, probs, n_correct_per_run=(40, 40, 40)):
    """Minimal score rows and raw texts for three runs: problem i is correct for the first n of its run."""
    for run, n_ok in zip(AUDIT_RUNS, n_correct_per_run):
        score, raw = [], []
        for p in probs[:80]:
            for j in (0, 1):
                ok = int(p.index < n_ok // 2 or (j == 0 and p.index < n_ok))
                score.append({"run_id": run, "unique_id": p.unique_id, "sample_idx": j, "correct": ok,
                              "correct_strict": ok, "parse_status": "ok" if ok else "no_box",
                              "extracted_answer": p.answer if ok else None, "score_commit": SC})
                raw.append({"run_id": run, "unique_id": p.unique_id, "sample_idx": j, "part": p.index % 2,
                            "output_text": f"toy output {p.index}/{j} ```code``` \\boxed{{{p.answer}}}"})
        C.write_jsonl(C.score_path(run, "math500", root), score)
        write_raw(root, raw, "math500")
    C.write_json(C.single_pass_marker(root), {"runs": AUDIT_RUNS, "cut": [], "anchors": [], "rerun": [], "k": 1,
                                              "subset": "all", "score_commit": SC, "timestamp": "x"})


def audit_args(root, *rest):
    return ["--results-root", str(root), *rest]


def test_allocate():
    assert GA.allocate(50, {"a": 100, "b": 100, "c": 100}, ["a", "b", "c"]) == {"a": 17, "b": 17, "c": 16}
    assert GA.allocate(50, {"a": 5, "b": 100, "c": 100}, ["a", "b", "c"]) == {"a": 5, "b": 23, "c": 22}
    assert GA.allocate(3, {"a": 0, "b": 1, "c": 9}, ["a", "b", "c"]) == {"a": 0, "b": 1, "c": 2}
    with pytest.raises(ValueError, match="only 7"):
        GA.allocate(10, {"a": 3, "b": 4}, ["a", "b"])


def test_audit_draw_is_blind_stratified_and_deterministic(tmp_path, toy):
    audit_setup(tmp_path, toy, (40, 40, 6))
    assert GA.main(audit_args(tmp_path, "draw")) == 0
    paths = GA.default_paths(tmp_path)
    key = json.loads(paths["key"].read_text())
    sheet = paths["sheet"].read_text()
    items = key["items"]
    assert [it["item"] for it in items] == list(range(1, 101))
    assert Counter(it["correct"] for it in items) == {1: 50, 0: 50}
    assert key["allocation"]["correct"] == {"B0": 22, "N1k-s0": 22, "C1k-s0": 6}       # C1k has only 6 correct
    assert key["allocation"]["wrong"] == {"B0": 17, "N1k-s0": 17, "C1k-s0": 16}
    assert all(it["sample_idx"] < key["k"] for it in items)
    for word in (*AUDIT_RUNS, "run_id", "correct_strict", "parse_status", "extracted_answer", SC):
        assert word not in sheet
    assert sheet.count("## Item ") == 100 and "````text" in sheet           # a fence longer than ``` in the text
    first = next(p for p in toy if p.unique_id == items[0]["unique_id"])
    assert sheet.index(first.problem) < sheet.index("## Item 2")
    assert str(paths["sheet"]).startswith(str(tmp_path / "raw"))               # gitignored: raw outputs inside
    with pytest.raises(SystemExit, match="drawn once"):
        GA.main(audit_args(tmp_path, "draw"))
    GA.main(audit_args(tmp_path, "draw", "--key", str(tmp_path / "k2.json"), "--sheet", str(tmp_path / "s2.md")))
    assert json.loads((tmp_path / "k2.json").read_text())["items"] == items
    assert (tmp_path / "s2.md").read_text() == sheet


def test_audit_needs_the_single_pass(tmp_path, toy):
    with pytest.raises(SystemExit, match="after the single scoring pass"):
        GA.main(audit_args(tmp_path, "draw"))


def test_audit_report_unblinds_only_agreed_verdicts(tmp_path, toy):
    audit_setup(tmp_path, toy)
    GA.main(audit_args(tmp_path, "draw"))
    paths = GA.default_paths(tmp_path)
    with pytest.raises(SystemExit, match="both verdict files"):
        GA.main(audit_args(tmp_path, "report"))
    key = json.loads(paths["key"].read_text())
    truth = {it["item"]: "correct" if it["correct"] else "wrong" for it in key["items"]}
    truth[1] = "wrong" if truth[1] == "correct" else "correct"                  # three grader errors
    truth[2] = "wrong" if truth[2] == "correct" else "correct"
    truth[3] = "wrong" if truth[3] == "correct" else "correct"
    yihan, emily = paths["verdicts"]
    C.write_jsonl(yihan, [{"item": i, "verdict": v} for i, v in truth.items()])
    C.write_jsonl(emily, [{"item": i, "verdict": v if i != 50 else ("wrong" if v == "correct" else "correct")}
                          for i, v in truth.items()])
    with pytest.raises(SystemExit, match=r"disagreements .*\[50\]"):
        GA.main(audit_args(tmp_path, "report"))
    C.write_jsonl(emily, [{"item": i, "verdict": v, "note": "ok"} for i, v in truth.items()])
    assert GA.main(audit_args(tmp_path, "report")) == 0
    rep = json.loads(paths["out"].read_text())
    flipped = [key["items"][n] for n in range(3)]
    assert (rep["n"], rep["errors"], rep["error_rate"]) == (100, 3, 0.03)
    assert rep["false_accepts"] == sum(it["correct"] == 1 for it in flipped)
    assert rep["false_rejects"] == sum(it["correct"] == 0 for it in flipped)
    assert [e["item"] for e in rep["error_items"]] == [1, 2, 3]


def test_verdict_file_format(tmp_path):
    p = tmp_path / "v.jsonl"
    C.write_jsonl(p, [{"item": 1, "verdict": "maybe"}])
    with pytest.raises(ValueError, match="verdict"):
        GA.read_verdicts(p)
    C.write_jsonl(p, [{"item": 1, "verdict": "wrong"}, {"item": 1, "verdict": "wrong"}])
    with pytest.raises(ValueError, match="twice"):
        GA.read_verdicts(p)

# ---------------------------------------------------------------- review findings (2026-11-18)


def all_runs_raw(root, probs, samples=(0,), **over):
    for r in C.SINGLE_PASS_RUNS:
        toy_run(root, r, probs, samples)
    if over:
        for p in C.raw_paths(over.pop("run"), "math500", root):
            C.write_jsonl(p, [{**x, **over} for x in C.read_jsonl(p)])


def single(root, *rest):
    return S.main(score_args(root, "--dataset", "math500", "--single-pass", "--k", "1", "--runs", *C.SINGLE_PASS_RUNS,
                             *rest))


def test_single_pass_refuses_rows_with_another_prereg_commit(tmp_path, toy):
    """Guard (i), review finding: score.py never checked that MATH-500 rows share one, real pre-registration commit."""
    all_runs_raw(tmp_path, toy, run="C1k-s0", prereg_commit="f" * 40)
    with pytest.raises(SystemExit, match="one and the same prereg_commit"):
        single(tmp_path)
    assert not (tmp_path / "scores").exists()


def test_single_pass_runs_the_real_guard_i_check(tmp_path, toy, monkeypatch):
    """With the real check (no stand-in), a checkout without the dated predictions file refuses the pass."""
    monkeypatch.setattr(S, "verify_prereg", REAL_VERIFY)
    all_runs_raw(tmp_path, toy)
    with pytest.raises(SystemExit, match="distillation.md"):
        single(tmp_path, "--repo-root", str(tmp_path))
    assert not (tmp_path / "scores").exists() and not C.single_pass_marker(tmp_path).exists()



def test_single_pass_refuses_rows_of_a_debug_engine(tmp_path, toy):
    """Guard (iii), review finding: MATH-500 rows of a fake or hf engine were scored."""
    all_runs_raw(tmp_path, toy, run="B0z", engine="fake")
    with pytest.raises(SystemExit, match="only the real engine"):
        single(tmp_path)


def test_incomplete_anchor_is_dropped_explicitly_and_recorded(tmp_path, toy):
    """§5.9 / §5.11, review finding: an anchor left incomplete by a failed process blocked the single pass for good."""
    all_runs_raw(tmp_path, toy)
    anchors = C.select(toy, C.anchor_ids(toy))
    toy_run(tmp_path, "B0-anchor-s02", anchors)
    toy_run(tmp_path, "B0-anchor-s03", anchors, skip=49)                     # 51 of 100 rows
    with pytest.raises(SystemExit, match="B0-anchor-s03"):
        single(tmp_path)
    with pytest.raises(SystemExit, match="complete anchor is scored"):
        single(tmp_path, "--drop-anchor", "s02")
    with pytest.raises(SystemExit, match="belongs to --single-pass"):
        S.main(score_args(tmp_path, "--dataset", "math500", "--run", "B0m", "--drop-anchor", "s03"))
    assert single(tmp_path, "--drop-anchor", "s03") == 0
    marker = json.loads(C.single_pass_marker(tmp_path).read_text())
    assert marker["anchors"] == ["B0-anchor-s02"] and marker["dropped_anchors"] == ["B0-anchor-s03"]
    assert not C.score_path("B0-anchor-s03", "math500", tmp_path).exists()
    assert C.raw_paths("B0-anchor-s03", "math500", tmp_path)                 # nothing deleted (§8)


def test_bonus_pass_scores_an_anchor_of_a_later_session(tmp_path, toy):
    """§5.9 "for every session", review finding: anchors generated after the single pass could never be scored."""
    all_runs_raw(tmp_path, toy)
    assert single(tmp_path) == 0
    anchors = C.select(toy, C.anchor_ids(toy))
    late = [raw_row("B0-anchor-s09", p.unique_id, 0, toy_text("B0", p, True), dataset="math500", level=p.level,
                    subject=p.subject, part=p.index % 2) for p in anchors]
    write_raw(tmp_path, [{**r, "session_id": "s09"} for r in late], "math500")
    assert S.main(score_args(tmp_path, "--dataset", "math500", "--bonus-pass", "--run", "B0-anchor-s09")) == 0
    toy_run(tmp_path, "B0-anchor-s01", anchors)                            # s01 is a session of the single pass
    with pytest.raises(SystemExit, match="not bonus runs"):
        S.main(score_args(tmp_path, "--dataset", "math500", "--bonus-pass", "--run", "B0-anchor-s01"))


def test_rerun_report_labels_a_rerun_from_the_same_session(tmp_path, toy):
    """§5.9, review finding: a re-run from N1k-s0's own session, or with another dtype, was reported as if fine."""
    all_runs_raw(tmp_path, toy)
    toy_run(tmp_path, "N1k-s0-rerun", C.select(toy, C.anchor_ids(toy)))      # same session s01 as N1k-s0
    assert single(tmp_path) == 0
    chk = json.loads(S.report_path("N1k-s0-rerun", "math500", tmp_path).read_text())["rerun_check"]
    assert chk["comparable"] is False and any("fresh session" in e for e in chk["not_comparable_because"])


def test_box_fallback_is_counted_in_the_report(tmp_path, toy):
    """§5.6 step 2, review finding: an escaped brace in the final box made the matcher fall back to an earlier box
    with status ok, invisible in the parse_status counts."""
    all_runs_raw(tmp_path, toy)
    p = C.raw_path("N1k-s0", 0, "math500", tmp_path)
    rows = C.read_jsonl(p)
    rows[0]["output_text"] += " \\boxed{\\left\\{ x>0 \\right.}"
    C.write_jsonl(p, rows)
    assert single(tmp_path) == 0
    assert json.loads(S.report_path("N1k-s0", "math500", tmp_path).read_text())["box_fallback"] == 1
    assert json.loads(S.report_path("C1k-s0", "math500", tmp_path).read_text())["box_fallback"] == 0


def test_local_files_only_reaches_both_tokenizer_loaders(tmp_path, toy, monkeypatch):
    """Review finding: score.py loaded both tokenizers online (one run stalled 239 s on an HTTP 429)."""
    seen = []
    monkeypatch.setattr(S, "load_marker_fn", lambda **kw: seen.append(("markers", kw)) or fake_markers)
    monkeypatch.setattr(S, "load_ref_decode", lambda **kw: seen.append(("ref", kw)) or (lambda ids: "x"))
    rows = [raw_row("Ref", q.unique_id, 0, f"r{THINK}\\boxed{{{q.answer}}}", ids=range(9000) if q.index == 0 else (1,),
                    dataset="math500", level=q.level, subject=q.subject, part=q.index % 2) for q in toy]
    write_raw(tmp_path, rows, "math500")
    assert S.main(score_args(tmp_path, "--dataset", "math500", "--run", "Ref@8k", "--local-files-only")) == 0
    assert ("markers", {"local_files_only": True}) in seen and ("ref", {"local_files_only": True}) in seen
