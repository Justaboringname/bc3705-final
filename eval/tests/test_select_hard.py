"""Unit tests for the H1k selection (protocol change 25): the "n3k" dataset, the selection run B0-sel, the guards
around it, eval/select_hard.py, and the one place H1k-s0 / H300-s0 fill in the single pass.

  python -m pytest -q eval/tests analysis/tests

No model and no real output: the flows run on 3,000 synthetic N3k-shaped rows under tmp_path, with a fast fake
grader. Tests that read the real data/train/N3k.jsonl skip without the gitignored data/ folder.
"""
import contextlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C          # noqa: E402
from eval import extract as X         # noqa: E402
from eval import generate as G        # noqa: E402
from eval import prompts as PR        # noqa: E402
from eval import score as S           # noqa: E402
from eval import select_hard as H     # noqa: E402

HAVE_N3K = (C.DATA / "train" / "N3k.jsonl").exists()
SC = "e" * 40
SEL = C.get_run("B0-sel")

# ---------------------------------------------------------------- toy data


def toy_n3k_rows(n=C.N_N3K):
    return [{"rank": i + 1, "uuid": f"toy_{i:05d}", "problem_id": f"{i:064x}",
             "source": "AoPS" if i % 7 == 0 else "Math StackExchange", "license": "toy", "url": "", "user_url": "",
             "username": "", "problem": f"What is {i} + 0?", "reasoning_content": f"It is {i}.",
             "content": f"\\boxed{{{i}}}", "expected_answer": str(i), "n_tokens": 1000 + (i * 37) % 2000}
            for i in range(n)]


def toy_root(tmp_path, n=C.N_N3K):
    """A data root, a manifests folder and a hashes.json that describe 3,000 toy N3k problems."""
    data, manifests = tmp_path / "data", tmp_path / "manifests"
    rows = toy_n3k_rows(n)
    C.write_jsonl(data / "train" / "N3k.jsonl", rows)
    manifests.mkdir(parents=True, exist_ok=True)
    order = [{f: r[f] for f in H.ORDER_FIELDS} for r in rows]
    order += [{"rank": n + i + 1, "problem_id": f"{n + i:064x}", "uuid": f"toy_d1_{i}", "source": "AoPS", "n_tokens": 9}
              for i in range(100)]
    C.write_jsonl(manifests / "train_order.jsonl", order)
    hashes = manifests / "hashes.json"
    toy_prompt_hash = C.group_prompt_hash(["0" * 64] * n)            # raw_row() below writes prompt_sha256 "0" * 64
    C.write_json(hashes, {"files": {"data/train/N3k.jsonl": {"sha256": C.sha256_file(data / "train" / "N3k.jsonl"),
                                                              "rows": n}},
                          "eval_files": {"prompt_ids": {"n3k": {"B0/E0": toy_prompt_hash, "B0/E1": toy_prompt_hash}}}})
    return data, manifests, hashes, rows


def raw_row(uid, j, text, *, engine="vllm==0.33.0", run_id="B0-sel", dataset="n3k", part=0, finish="stop"):
    vals = {"run_id": run_id, "group": "B0", "dataset": dataset, "unique_id": uid, "level": None, "subject": None,
            "sample_idx": j, "sample_seed": j, "exemplar_set": j % 4, "prompt_sha256": "0" * 64,
            "n_prompt_tokens": 10, "output_text": text, "output_token_ids": [11, 12, 13], "n_gen_tokens": 3,
            "finish_reason": finish, "stop_reason": None, "model_sha": C.BASE_REVISION, "adapter_path": None,
            "adapter_sha256": None, "engine": engine, "dtype": "float16", "gpu": "Tesla T4", "part": part,
            "max_tokens": 8192, "max_model_len": 12288, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
            "logit_bias_sha256": None, "session_id": "ksel", "prereg_commit": None, "eval_commit": "c" * 40, "timestamp": "2026-11-20T10:00:00Z"}
    return {f: vals[f] for f in C.RAW_FIELDS}


def fast_grade(item):
    inner = item.pred[len("\\boxed{"):-1] if item.pred.startswith("\\boxed{") else item.pred
    if item.gold is None:
        return X.GradeResult("ok", False, inner)
    return X.GradeResult("ok", inner == item.gold.strip("$"), inner, True)


@pytest.fixture
def fakes(monkeypatch):
    @contextlib.contextmanager
    def make(workers):
        yield lambda items: [fast_grade(it) for it in items]
    monkeypatch.setattr(S, "make_grader", make)
    monkeypatch.setattr(S, "load_marker_fn", lambda **kw: (lambda text, ids: {
        "think_closed": False, "n_reasoning_tokens": None, "n_reflection": 0, "n_reflection_li": 0,
        "n_retok_tokens": 3, "rep4": None}))
    # the toy rows carry a made-up eval_commit; the real git check has its own test below
    monkeypatch.setattr(H, "check_eval_commits", lambda commits, root=None: [])


def run_selection_pass(tmp_path, rows, right, **row_kw):
    """Write the raw rows of B0-sel (sample j of problem i is right iff right(i, j)) and score them."""
    raw = []
    for i, r in enumerate(rows):
        for j in (0, 1):
            ans = r["expected_answer"] if right(i, j) else "x"
            text = f"work \\boxed{{{ans}}}" if (i + j) % 11 else "no answer here"     # some outputs have no box
            raw.append(raw_row(r["uuid"], j, text if right(i, j) or (i + j) % 11 else "no answer here",
                               part=i % 2, **row_kw))
    for part in (0, 1):
        C.append_jsonl(C.raw_path("B0-sel", part, "n3k", tmp_path / "results"), [x for x in raw if x["part"] == part])
    return raw


def score_argv(tmp_path, data, hashes, *rest):
    return ["--results-root", str(tmp_path / "results"), "--data-root", str(data), "--hashes", str(hashes),
            "--score-commit", SC, "--workers", "1", "--dataset", "n3k", "--run", "B0-sel", *rest]


def select_argv(tmp_path, data, manifests, hashes, *rest):
    return ["select", "--results-root", str(tmp_path / "results"), "--data-root", str(data),
            "--manifests", str(manifests), "--hashes", str(hashes), *rest]

# ---------------------------------------------------------------- the registry and the guards


def test_selection_run_is_b0_on_two_samples_and_nowhere_else():
    assert SEL.group == "B0" and SEL.priority == "selection" and SEL.fixed_samples == (0, 1)
    assert C.sample_indices(SEL, 2) == [0, 1]
    assert [C.exemplar_set("B0", j) for j in C.sample_indices(SEL, 2)] == [0, 1]      # exemplar sets E0 and E1
    for k in (1, 4, 8):
        with pytest.raises(ValueError, match="always uses samples"):
            C.sample_indices(SEL, k)
    C.check_generate_allowed(SEL, "n3k")
    for run_id, dataset in (("B0-sel", "dev"), ("B0-sel", "math500"), ("B0", "n3k"), ("N1k-s0", "n3k"), ("B0z", "n3k")):
        with pytest.raises(ValueError, match="change 25"):
            C.check_generate_allowed(C.get_run(run_id), dataset)
    C.check_generate_allowed(C.get_run("B0"), "dev")
    C.check_generate_allowed(C.get_run("B0"), "math500")


def test_selection_pass_needs_the_real_engine_and_all_problems():
    C.check_backend("vllm", "n3k")
    for backend in ("fake", "hf-debug"):
        with pytest.raises(ValueError, match="selection pass"):
            C.check_backend(backend, "n3k")
    C.check_backend("fake", "dev")
    probs = [C.Problem("n3k", i, f"u{i}", "q", "1", "$1$", None, None) for i in range(6)]
    assert G.select_problems(SEL, "n3k", probs, "all") == probs
    with pytest.raises(ValueError, match="all 3,000"):
        G.select_problems(SEL, "n3k", probs, "first:3")


def test_selection_pass_is_never_a_math500_score():
    C.check_score_allowed("n3k", ["B0-sel"], "early")                 # training-pool data: scored any time
    assert C.require_prereg_commit("n3k", None) is None               # no MATH-500 problem, no pre-registration guard
    for mode in ("early", "single", "bonus"):
        with pytest.raises(ValueError):
            C.check_score_allowed("math500", ["B0-sel"], mode, single_pass_done=(mode == "bonus"))
    assert "B0-sel" not in C.SINGLE_PASS_RUNS and "B0-sel" not in C.CUT_ORDER
    assert {r for r in C.REGISTRY if C.REGISTRY[r].score_pass == "pool"} == {"B0-sel"}


def test_n3k_paths_and_gold():
    root = Path("/x")
    assert C.raw_path("B0-sel", 1, "n3k", root) == root / "raw" / "n3k" / "B0-sel.part-1.jsonl"
    assert C.score_path("B0-sel", "n3k", root) == root / "raw" / "scores-n3k" / "B0-sel.jsonl"     # gitignored
    assert C.data_file("n3k", Path("d")) == Path("d") / "train" / "N3k.jsonl"
    assert C.gold_answer("n3k", "13") == C.gold_answer("dev", "13") == "$13$"
    assert C.gold_answer("n3k", "\\(x\\)") == "\\(x\\)"
    assert C.POOL_DATASETS == ("dev", "n3k") and set(C.DATASETS) == {"dev", "math500", "n3k"}


def test_load_problems_n3k_checks_sha_count_and_rank_order(tmp_path):
    data, _, hashes, rows = toy_root(tmp_path)
    probs = C.load_problems("n3k", data, hashes)
    assert len(probs) == 3000 and probs[0].dataset == "n3k" and probs[5].unique_id == "toy_00005"
    assert probs[5].gold == "$5$" and probs[5].level is None and probs[5].content == "\\boxed{5}"
    swapped = rows[:10] + [rows[11], rows[10]] + rows[12:]
    C.write_jsonl(data / "train" / "N3k.jsonl", swapped)
    with pytest.raises(ValueError, match="sha256"):
        C.load_problems("n3k", data, hashes)
    with pytest.raises(ValueError, match="rank"):
        C.load_problems("n3k", data, hashes, check_sha=False)
    C.write_jsonl(data / "train" / "N3k.jsonl", rows[:2999])
    with pytest.raises(ValueError, match="expected 3000"):
        C.load_problems("n3k", data, hashes, check_sha=False)


def test_h_runs_fill_one_place_in_the_single_pass():
    assert C.H_RUNS == ("H1k-s0", "H300-s0") and C.H_SLOT == "H1k-s0" and C.H_SIZES == {"H1k-s0": 1000, "H300-s0": 300}
    assert C.get_run("H1k-s0").train_data == "H1k" and C.get_run("H300-s0").train_data == "H300"
    assert C.get_run("H300-s0").priority == "control" and C.get_run("H300-s0").uses_core_k
    assert "H1k-s0" in C.SINGLE_PASS_RUNS and "H300-s0" not in C.SINGLE_PASS_RUNS
    all_runs = list(C.SINGLE_PASS_RUNS)
    with_h300 = ["H300-s0" if r == "H1k-s0" else r for r in all_runs]
    assert C.validate_single_pass(with_h300, []) == []
    C.check_score_allowed("math500", with_h300, "single")
    assert any("one run under two names" in e for e in C.validate_single_pass(all_runs + ["H300-s0"], []))
    assert any("one run under two names" in e
               for e in C.validate_single_pass([r for r in all_runs if r != "H1k-s0"] + ["H300-s0"], ["H1k-s0"]))
    assert C.validate_single_pass([r for r in all_runs if r != "H1k-s0"], [])               # neither scored nor cut
    # §9.4 step 4: N3k is cut first, then the H run, then E1 (step 5)
    for h in C.H_RUNS:
        rest = [r for r in all_runs if r not in ("N100-d1", "N300-s1", "N3k-s0", "H1k-s0")]
        assert C.validate_single_pass(rest, ["N100-d1", "N300-s1", "N3k-s0", h]) == []
        keep_n3k = [r for r in all_runs if r not in ("N100-d1", "N300-s1", "H1k-s0")]
        assert any("order" in e for e in C.validate_single_pass(keep_n3k, ["N100-d1", "N300-s1", h]))
    no_e1 = [r for r in all_runs if r not in ("N100-d1", "N300-s1", "N3k-s0", "E1-s0")]
    assert any("order" in e for e in C.validate_single_pass(no_e1, ["N100-d1", "N300-s1", "N3k-s0", "E1-s0"]))

# ---------------------------------------------------------------- the rule


def test_choose_size():
    assert H.choose_size(3000) == (1000, "H1k-s0") and H.choose_size(1000) == (1000, "H1k-s0")
    assert H.choose_size(999) == (300, "H300-s0") and H.choose_size(300) == (300, "H300-s0")
    assert H.choose_size(299) == (0, None) and H.choose_size(0) == (0, None)
    assert H.BASELINE == {"H1k-s0": "N1k-s0", "H300-s0": "N300-s0"}
    assert H.train_file_name("H1k-s0") == "H1k.jsonl" and H.train_file_name("H300-s0") == "H300.jsonl"


def _score_like(order, right):
    return [{"unique_id": o["uuid"], "sample_idx": j, "correct": int(right(i, j)),
             "parse_status": "ok" if (i + j) % 5 else "no_box", "finish_reason": "stop" if i % 9 else "length"}
            for i, o in enumerate(order) for j in (0, 1)]


def test_a_problem_fails_only_if_both_samples_are_wrong():
    order = [{f: r[f] for f in H.ORDER_FIELDS} for r in toy_n3k_rows(8)]
    table = {0: (0, 0), 1: (1, 0), 2: (0, 1), 3: (1, 1), 4: (0, 0), 5: (0, 0), 6: (1, 1), 7: (0, 0)}
    rows, counts = H.apply_rule(order, _score_like(order, lambda i, j: table[i][j]))
    assert [r["failed"] for r in rows] == [True, False, False, False, True, True, False, True]
    assert [r["b0_correct"] for r in rows[:3]] == [[0, 0], [1, 0], [0, 1]]
    assert counts["n_failed"] == 4 and counts["n_failed_once"] == 2 and counts["b0_accuracy"] == 6 / 16
    assert counts["size"] == 0 and counts["run_id"] is None and not any(r["selected"] for r in rows)


@pytest.mark.parametrize("mod, want_w, want_run, want_size, baseline", [
    (2, 1500, "H1k-s0", 1000, "N1k-s0"), (5, 600, "H300-s0", 300, "N300-s0"), (20, 150, None, 0, None)])
def test_rule_takes_the_first_failed_problems_by_rank(mod, want_w, want_run, want_size, baseline):
    order = [{f: r[f] for f in H.ORDER_FIELDS} for r in toy_n3k_rows()]
    rows, counts = H.apply_rule(order, _score_like(order, lambda i, j: i % mod != 0))
    assert (counts["n_failed"], counts["run_id"], counts["size"], counts["baseline"]) == (want_w, want_run, want_size,
                                                                                         baseline)
    sel = [r["rank"] for r in rows if r["selected"]]
    assert sel == [1 + mod * n for n in range(want_size)]          # the first `size` failed ranks, in rank order
    stats = H.make_stats(rows, counts)
    assert stats["selected"]["rows"] == want_size and stats["all_failed"]["rows"] == want_w
    if want_run:
        assert stats["baseline_set"]["rows"] == want_size and stats["selected"]["last_rank"] == sel[-1]
        assert stats["selected"]["also_in_baseline"] == sum(1 for r in sel if r <= want_size)
        assert sum(stats["selected"]["samples_by_parse_status"].values()) == 2 * want_size
        assert sum(stats["selected"]["source"].values()) == want_size
    else:
        assert stats["baseline_set"] is None and stats["selected"]["last_rank"] is None

def test_a_capped_sample_is_scored_like_any_other():
    """§3.2 step 15 "Scoring": the rule reads `correct` only. A sample cut at the token cap whose last \\boxed{} is
    right scores 1, so its problem is not failed; a capped sample without an answer scores 0 like any wrong one."""
    order = [{f: r[f] for f in H.ORDER_FIELDS} for r in toy_n3k_rows(3)]
    def row(i, j, correct, finish, status):
        return {"unique_id": order[i]["uuid"], "sample_idx": j, "correct": correct, "parse_status": status,
                "finish_reason": finish}
    rows, counts = H.apply_rule(order, [
        row(0, 0, 1, "length", "ok"), row(0, 1, 0, "stop", "ok"),          # capped but right: not failed
        row(1, 0, 0, "length", "no_box"), row(1, 1, 0, "length", "ok"),    # capped twice, never right: failed
        row(2, 0, 0, "stop", "ok"), row(2, 1, 0, "stop", "parse_fail")])
    assert [r["failed"] for r in rows] == [False, True, True] and counts["n_failed"] == 2
    assert rows[0]["b0_finish_reason"] == ["length", "stop"] and rows[1]["b0_parse_status"] == ["no_box", "ok"]


def test_h_rule_output_reads_the_committed_manifest(tmp_path):
    assert C.h_run_for(1000) == "H1k-s0" and C.h_run_for(999) == "H300-s0" and C.h_run_for(299) is None
    assert C.h_rule_output(tmp_path) == C.H_UNDECIDED                   # no hard_stats.json: the rule was not applied
    assert C.h_stats_sha256(tmp_path) is None
    for w, run_id, want in ((1500, "H1k-s0", "H1k-s0"), (1000, "H1k-s0", "H1k-s0"), (600, "H300-s0", "H300-s0"),
                            (150, None, C.H_NO_RUN), (0, None, C.H_NO_RUN)):
        C.write_json(tmp_path / C.H_STATS_NAME, {"n_failed": w, "run_id": run_id})
        assert C.h_rule_output(tmp_path) == want
        assert C.h_stats_sha256(tmp_path) == C.sha256_file(tmp_path / C.H_STATS_NAME)
    for w, run_id in ((1500, "H300-s0"), (600, "H1k-s0"), (150, "H300-s0"), (600, None), ("600", "H300-s0")):
        C.write_json(tmp_path / C.H_STATS_NAME, {"n_failed": w, "run_id": run_id})
        with pytest.raises(ValueError):
            C.h_rule_output(tmp_path)


def test_single_pass_names_the_h_run_the_rule_gave():
    all_runs = list(C.SINGLE_PASS_RUNS)
    with_h300 = ["H300-s0" if r == "H1k-s0" else r for r in all_runs]
    without_h = [r for r in all_runs if r != "H1k-s0"]
    ok = lambda runs, cut, h, **kw: C.validate_single_pass(runs, cut, h_rule=h, **kw)        # noqa: E731
    # the rule gave H1k-s0 or H300-s0: that name, scored or cut in §9.4 order, and never the other one
    assert ok(all_runs, [], "H1k-s0") == [] and ok(with_h300, [], "H300-s0") == []
    assert any("gave H300-s0" in e for e in ok(all_runs, [], "H300-s0"))
    assert any("gave H1k-s0" in e for e in ok(with_h300, [], "H1k-s0"))
    early = ["N100-d1", "N300-s1", "N3k-s0"]
    rest = [r for r in without_h if r not in early]
    assert ok(rest, early + ["H300-s0"], "H300-s0") == []
    assert any("gave H300-s0" in e for e in ok(rest, early + ["H1k-s0"], "H300-s0"))
    # fewer than 300 failed problems: there is no H run, and that is not a cut (N3k stays)
    assert ok(without_h, [], C.H_NO_RUN) == []
    assert ok([r for r in without_h if r not in early + ["E1-s0"]], early + ["E1-s0"], C.H_NO_RUN) == []
    for runs, cut in ((all_runs, []), (with_h300, []), (without_h, ["H1k-s0"]), (rest, early + ["H1k-s0"])):
        assert any("no H run" in e for e in ok(runs, cut, C.H_NO_RUN))
    every = [r for r in C.CUT_ORDER if r != "H1k-s0"]                     # MATH-250 without the H place
    assert ok([r for r in without_h if r not in every], every, C.H_NO_RUN, subset="math250", k=1) == []
    # the rule was never applied (the selection pass did not finish): no H run either, and again not a cut
    assert ok(without_h, [], C.H_UNDECIDED) == []
    assert ok([r for r in without_h if r not in early + ["E1-s0"]], early + ["E1-s0"], C.H_UNDECIDED) == []
    for runs, cut in ((all_runs, []), (with_h300, []), (without_h, ["H1k-s0"]), (rest, early + ["H1k-s0"]),
                      (rest, early + ["H300-s0"])):
        assert any("not been applied" in e for e in ok(runs, cut, C.H_UNDECIDED))
    assert not C.h_exists(C.H_UNDECIDED) and not C.h_exists(C.H_NO_RUN) and C.h_exists("H300-s0") and C.h_exists(None)
    assert any("unknown h_rule" in e for e in ok(all_runs, [], "H100-s0"))
    assert not any("two names" in e for e in C.validate_single_pass(with_h300 + ["H300-s0"], []))     # a duplicate
    C.check_score_allowed("math500", without_h, "single", h_rule=C.H_NO_RUN)
    with pytest.raises(ValueError, match="gave H300-s0"):
        C.check_score_allowed("math500", all_runs, "single", h_rule="H300-s0")


def test_only_the_selection_run_is_scored_on_n3k(tmp_path, fakes):
    for run_id, dataset in (("B0", "n3k"), ("N1k-s0", "n3k"), ("B0-sel", "dev")):
        with pytest.raises(ValueError, match="change 25"):
            C.check_score_allowed(dataset, [run_id], "early")
    data, _, hashes, n3k = toy_root(tmp_path)
    rows = [raw_row(r["uuid"], j, "work \\boxed{1}", run_id="B0") for r in n3k[:5] for j in (0, 1)]
    C.append_jsonl(C.raw_path("B0", 0, "n3k", tmp_path / "results"), rows)
    argv = score_argv(tmp_path, data, hashes)
    argv[argv.index("B0-sel")] = "B0"
    with pytest.raises(SystemExit, match="change 25"):
        S.main(argv)
    assert not C.score_path("B0", "n3k", tmp_path / "results").exists()
    with pytest.raises(SystemExit, match="change 25"):                       # the score-free mode too
        S.main(argv + ["--health"])
    for dataset in ("dev", "math500"):
        with pytest.raises(SystemExit, match="change 25"):
            S.main(["--health", "--dataset", dataset, "--run", "B0-sel", "--results-root", str(tmp_path / "results")])


def test_score_py_scores_a_capped_sample_on_its_last_box(tmp_path, fakes):
    """§3.2 step 15 "Scoring", on score.py itself: finish_reason "length" does not make a sample wrong."""
    data, _, hashes, n3k = toy_root(tmp_path)
    rows = [raw_row(n3k[0]["uuid"], 0, "work \\boxed{0}", finish="length"),      # capped, right
            raw_row(n3k[0]["uuid"], 1, "work that never", finish="length"),      # capped, no answer
            raw_row(n3k[1]["uuid"], 0, "work \\boxed{7}", finish="length"),      # capped, wrong
            raw_row(n3k[1]["uuid"], 1, "work \\boxed{1}")]                       # stopped, right
    C.append_jsonl(C.raw_path("B0-sel", 0, "n3k", tmp_path / "results"), rows)
    assert S.main(score_argv(tmp_path, data, hashes)) == 0
    got = [(r["finish_reason"], r["parse_status"], r["correct"])
           for r in C.read_jsonl(C.score_path("B0-sel", "n3k", tmp_path / "results"))]
    assert got == [("length", "ok", 1), ("length", "no_box", 0), ("length", "ok", 0), ("stop", "ok", 1)]


def test_check_eval_commits_needs_a_commit_that_holds_the_rule():
    """Change 25: the rule is fixed before the pass runs. The first commit of this repository has no
    eval/select_hard.py; a sha that is no commit is refused too."""
    import subprocess
    if not C.is_git_checkout(C.ROOT):
        pytest.skip("not a git checkout")
    first = subprocess.run(["git", "-C", str(C.ROOT), "rev-list", "--max-parents=0", "HEAD"], capture_output=True,
                           text=True).stdout.split()[0]
    real = sys.modules[H.__name__].__dict__["check_eval_commits"]
    assert any("before the rule was committed" in e for e in real([first]))
    assert any("not a commit" in e for e in real(["c" * 40]))
    assert any("not a commit" in e for e in real(["HEAD"]))
    assert any("not a git checkout" in e for e in real([first], Path("/")))


# ---------------------------------------------------------------- the score rows the rule accepts


def test_check_score_rows_refuses_anything_but_the_complete_real_pass(tmp_path, fakes):
    data, manifests, hashes, n3k = toy_root(tmp_path)
    run_selection_pass(tmp_path, n3k, lambda i, j: i % 2 != 0)
    assert S.main(score_argv(tmp_path, data, hashes, "--k", "2")) == 0
    rows = C.read_jsonl(C.score_path("B0-sel", "n3k", tmp_path / "results"))
    uuids = [r["uuid"] for r in n3k]
    assert len(rows) == 6000 and H.check_score_rows(rows, uuids) == []

    def bad(change, match):
        changed = [dict(r) for r in rows]
        change(changed)
        errs = H.check_score_rows(changed, uuids)
        assert errs and any(match in e for e in errs), errs[:3]

    bad(lambda rs: rs[7].update(engine="fake"), "real engine")
    bad(lambda rs: rs[7].update(engine="hf-debug"), "real engine")
    bad(lambda rs: rs.pop(3), "missing")
    bad(lambda rs: rs.append({**rs[0], "sample_idx": 2, "sample_seed": 2, "exemplar_set": 2}), "outside the selection")
    bad(lambda rs: rs.append(dict(rs[0])), "duplicate")
    bad(lambda rs: rs[0].update(unique_id="someone-else"), "outside the selection")
    bad(lambda rs: rs[5].update(run_id="B0"), "run_id")
    bad(lambda rs: rs[5].update(dataset="dev"), "dataset")
    bad(lambda rs: rs[5].update(adapter_sha256="a" * 64), "adapter_sha256")
    bad(lambda rs: rs[5].update(model_sha="1" * 40), "model_sha")
    bad(lambda rs: rs[5].update(max_tokens=4096), "max_tokens")
    bad(lambda rs: rs[5].update(temperature=0.0), "temperature")
    bad(lambda rs: rs[5].update(exemplar_set=3), "exemplar set")
    bad(lambda rs: rs[5].update(sample_seed=7), "seed")
    # one kind of machine for the whole pass (§3.2 step 15): one engine version, one dtype, one GPU model
    bad(lambda rs: [r.update(gpu="NVIDIA GeForce RTX 3060") for r in rs[:3000]], "one kind of machine")
    bad(lambda rs: [r.update(engine="vllm==0.34.0") for r in rs[::3]], "one kind of machine")
    bad(lambda rs: rs[9].update(dtype="float32"), "one kind of machine")
    bad(lambda rs: [r.update(eval_commit="d" * 40) for r in rs[:10]], "one code commit")
    bad(lambda rs: rs[5].update(max_model_len=32768), "max_model_len")
    # with the N3k golds and the committed prompt hashes: scored against this file, made from these prompts
    golds = {r["uuid"]: C.gold_answer("n3k", r["expected_answer"]) for r in n3k}
    pids = C.eval_files(hashes)["prompt_ids"]["n3k"]
    assert H.check_score_rows(rows, uuids, golds, pids) == []
    changed = [dict(r) for r in rows]
    changed[4]["gold_answer"] = "$999$"
    assert any("gold_answer" in e for e in H.check_score_rows(changed, uuids, golds, pids))
    changed = [dict(r) for r in rows]
    changed[4]["prompt_sha256"] = "1" * 64
    assert any("committed B0 prompts" in e for e in H.check_score_rows(changed, uuids, golds, pids))
    assert any("committed B0 prompts" in e for e in H.check_score_rows(rows, uuids, golds, {"B0/E0": pids["B0/E0"]}))
    # score.py's report must describe this score file and list no unparsable gold
    report = H.S_report_path(tmp_path / "results")
    score = C.score_path("B0-sel", "n3k", tmp_path / "results")
    assert H.check_gold_parse(report, score) == []
    rep = json.loads(report.read_text())
    C.write_json(report, {**rep, "gold_parse_failures": [uuids[3]]})
    assert any("could not be parsed" in e for e in H.check_gold_parse(report, score))
    C.write_json(report, {**rep, "score_sha256": "0" * 64})
    assert any("score the pass again" in e for e in H.check_gold_parse(report, score))
    report.unlink()
    assert any("not found" in e for e in H.check_gold_parse(report, score))


def test_score_refuses_a_selection_pass_from_a_debug_engine(tmp_path, fakes):
    data, _, hashes, n3k = toy_root(tmp_path)
    run_selection_pass(tmp_path, n3k[:20], lambda i, j: True, engine="fake")
    with pytest.raises(SystemExit, match="real engine"):
        S.main(score_argv(tmp_path, data, hashes))
    with pytest.raises(SystemExit, match="MATH-500 passes"):
        S.main(score_argv(tmp_path, data, hashes, "--bonus-pass"))

# ---------------------------------------------------------------- end to end: raw -> score -> select -> build


def test_select_end_to_end_writes_manifests_and_a_byte_identical_training_file(tmp_path, fakes, capsys):
    data, manifests, hashes, n3k = toy_root(tmp_path)
    run_selection_pass(tmp_path, n3k, lambda i, j: i % 2 != 0)          # even positions fail twice: W = 1,500
    assert S.main(score_argv(tmp_path, data, hashes, "--k", "2")) == 0
    assert H.main(select_argv(tmp_path, data, manifests, hashes)) == 0            # dry run
    assert "dry run" in capsys.readouterr().out
    assert not (manifests / H.SELECT_NAME).exists() and not (data / "train" / "H1k.jsonl").exists()

    assert H.main(select_argv(tmp_path, data, manifests, hashes, "--write", "--write-hashes", str(hashes))) == 0
    sel = C.read_jsonl(manifests / H.SELECT_NAME)
    stats = json.loads((manifests / H.STATS_NAME).read_text())
    assert len(sel) == 3000 and [r["rank"] for r in sel] == list(range(1, 3001))
    assert set(sel[0]) == {*H.ORDER_FIELDS, "b0_correct", "b0_parse_status", "b0_finish_reason", "failed", "selected"}
    chosen = [r["rank"] for r in sel if r["selected"]]
    assert chosen == list(range(1, 2000, 2)) and stats["n_failed"] == 1500 and stats["run_id"] == "H1k-s0"
    assert stats["size"] == 1000 and stats["baseline"] == "N1k-s0" and stats["selected"]["also_in_baseline"] == 500
    assert stats["train_file"] == "data/train/H1k.jsonl" and stats["provenance"]["engine"] == ["vllm==0.33.0"]
    assert stats["inputs"]["n3k_sha256"] == C.sha256_file(data / "train" / "N3k.jsonl")
    # the training file is the selected lines of N3k.jsonl, unchanged, in rank order
    src = (data / "train" / "N3k.jsonl").read_bytes().split(b"\n")
    out = (data / "train" / "H1k.jsonl").read_bytes()
    assert out == b"\n".join(src[r - 1] for r in chosen) + b"\n"
    assert stats["train_file_sha256"] == C.sha256_file(data / "train" / "H1k.jsonl")
    entry = C.eval_files(hashes)["data/train/H1k.jsonl"]
    assert entry["sha256"] == stats["train_file_sha256"] and entry["rows"] == 1000
    assert C.load_hashes(hashes)["files"]["data/train/N3k.jsonl"]["rows"] == 3000        # untouched
    # no dataset text in the committed manifests (§3.6)
    blob = (manifests / H.SELECT_NAME).read_text() + (manifests / H.STATS_NAME).read_text()
    assert "What is" not in blob and "expected_answer" not in blob

    # the list is made once: either manifest alone blocks a second write
    with pytest.raises(SystemExit, match="made once"):
        H.main(select_argv(tmp_path, data, manifests, hashes, "--write"))
    kept = (manifests / H.SELECT_NAME).read_bytes()
    (manifests / H.SELECT_NAME).unlink()
    with pytest.raises(SystemExit, match="made once"):
        H.main(select_argv(tmp_path, data, manifests, hashes, "--write"))
    (manifests / H.SELECT_NAME).write_bytes(kept)
    # --overwrite (a logged deviation) writes the same list again from the same pass
    assert H.main(select_argv(tmp_path, data, manifests, hashes, "--write", "--overwrite",
                              "--write-hashes", str(hashes))) == 0
    assert (manifests / H.SELECT_NAME).read_bytes() == kept
    assert (data / "train" / "H1k.jsonl").read_bytes() == out

    # another machine rebuilds the file from the committed manifest, without the score rows
    (data / "train" / "H1k.jsonl").unlink()
    capsys.readouterr()
    assert H.main(["build", "--data-root", str(data), "--manifests", str(manifests), "--hashes", str(hashes)]) == 0
    msg = capsys.readouterr().out
    assert "max_steps 375" in msg and "warmup_steps 11" in msg and "n_examples 1000" in msg
    assert (data / "train" / "H1k.jsonl").read_bytes() == out
    # the single pass and the statistics read the rule's output from the same manifest
    assert C.h_rule_output(manifests) == "H1k-s0"
    # a training file that does not match the recorded sha256 is refused
    build = ["build", "--data-root", str(data), "--manifests", str(manifests), "--hashes", str(hashes)]
    stats = json.loads((manifests / H.STATS_NAME).read_text())           # as rewritten by --overwrite
    (data / "train" / "H1k.jsonl").unlink()
    for broken in ({**stats, "train_file_sha256": "0" * 64}, {k: v for k, v in stats.items() if k != "train_file_sha256"}):
        C.write_json(manifests / H.STATS_NAME, broken)
        with pytest.raises(SystemExit, match="nothing written"):
            H.main(build)
        assert not (data / "train" / "H1k.jsonl").exists()               # checked before anything is written
    C.write_json(manifests / H.STATS_NAME, stats)
    # ... and one that disagrees with its hashes.json entry is refused too
    good = C.eval_files(hashes)["data/train/H1k.jsonl"]
    C.update_eval_files(hashes, "data/train/H1k.jsonl", {**good, "sha256": "0" * 64})
    with pytest.raises(SystemExit, match="eval_files"):
        H.main(build)
    C.update_eval_files(hashes, "data/train/H1k.jsonl", good)
    assert H.main(build) == 0 and (data / "train" / "H1k.jsonl").read_bytes() == out
    # a list edited by hand no longer follows the rule, and is refused before anything is built
    sel[0]["selected"], sel[1]["selected"] = False, True
    C.write_jsonl(manifests / H.SELECT_NAME, sel)
    with pytest.raises(SystemExit, match="do not follow the rule"):
        H.main(build)
    sel[0]["selected"], sel[1]["selected"] = True, False
    sel[1]["failed"] = True                                       # rank 2 scored [1, 1]: not failed
    C.write_jsonl(manifests / H.SELECT_NAME, sel)
    with pytest.raises(SystemExit, match="both scores are 0"):
        H.main(build)
    sel[1]["failed"] = False
    C.write_jsonl(manifests / H.SELECT_NAME, sel)
    C.write_json(manifests / H.STATS_NAME, {**stats, "n_failed": 1499})
    with pytest.raises(SystemExit, match="n_failed"):
        H.main(build)


def test_select_falls_back_to_h300_and_then_to_no_run(tmp_path, fakes, capsys):
    data, manifests, hashes, n3k = toy_root(tmp_path)
    run_selection_pass(tmp_path, n3k, lambda i, j: i % 5 != 0)          # W = 600
    assert S.main(score_argv(tmp_path, data, hashes, "--k", "2")) == 0
    assert H.main(select_argv(tmp_path, data, manifests, hashes, "--write")) == 0
    stats = json.loads((manifests / H.STATS_NAME).read_text())
    assert (stats["n_failed"], stats["run_id"], stats["size"], stats["baseline"]) == (600, "H300-s0", 300, "N300-s0")
    assert C.h_rule_output(manifests) == "H300-s0"
    assert stats["train_file"] == "data/train/H300.jsonl" and not (data / "train" / "H1k.jsonl").exists()
    assert len((data / "train" / "H300.jsonl").read_bytes().split(b"\n")) == 301
    capsys.readouterr()
    assert H.main(["build", "--data-root", str(data), "--manifests", str(manifests), "--hashes", str(hashes)]) == 0
    assert "max_steps 114" in capsys.readouterr().out


def test_select_refuses_to_leave_a_list_of_the_other_size_behind(tmp_path, fakes):
    data, manifests, hashes, n3k = toy_root(tmp_path)
    run_selection_pass(tmp_path, n3k, lambda i, j: i % 2 != 0)          # W = 1,500 -> H1k
    assert S.main(score_argv(tmp_path, data, hashes, "--k", "2")) == 0
    (data / "train" / "H300.jsonl").write_text("left over\n")
    with pytest.raises(SystemExit, match="earlier list"):
        H.main(select_argv(tmp_path, data, manifests, hashes, "--write"))
    assert not (manifests / H.SELECT_NAME).exists() and not (data / "train" / "H1k.jsonl").exists()
    (data / "train" / "H300.jsonl").unlink()
    C.update_eval_files(hashes, "data/train/H300.jsonl", {"sha256": "0" * 64, "rows": 300})
    for extra in (["--write-hashes", str(hashes)], []):                 # --hashes is looked at even without the flag
        with pytest.raises(SystemExit, match="earlier list"):
            H.main(select_argv(tmp_path, data, manifests, hashes, "--write", *extra))
        assert not (manifests / H.SELECT_NAME).exists()
    with pytest.raises(SystemExit, match="does not exist"):
        H.main(select_argv(tmp_path, data, manifests, hashes, "--write", "--write-hashes", str(tmp_path / "nope.json")))


def test_select_with_too_few_failed_problems_writes_no_training_file(tmp_path, fakes, capsys):
    data, manifests, hashes, n3k = toy_root(tmp_path)
    run_selection_pass(tmp_path, n3k, lambda i, j: i % 20 != 0)         # W = 150
    assert S.main(score_argv(tmp_path, data, hashes, "--k", "2")) == 0
    assert H.main(select_argv(tmp_path, data, manifests, hashes, "--write")) == 0
    stats = json.loads((manifests / H.STATS_NAME).read_text())
    assert stats["n_failed"] == 150 and stats["run_id"] is None and "train_file" not in stats
    assert C.h_rule_output(manifests) == C.H_NO_RUN
    assert sorted(p.name for p in (data / "train").iterdir()) == ["N3k.jsonl"]
    assert H.main(["build", "--data-root", str(data), "--manifests", str(manifests), "--hashes", str(hashes)]) == 0
    assert "nothing to build" in capsys.readouterr().out


def test_select_refuses_an_incomplete_pass_and_a_changed_n3k_file(tmp_path, fakes):
    data, manifests, hashes, n3k = toy_root(tmp_path)
    with pytest.raises(SystemExit, match="not found"):
        H.main(select_argv(tmp_path, data, manifests, hashes))
    run_selection_pass(tmp_path, n3k[:2990], lambda i, j: False)
    assert S.main(score_argv(tmp_path, data, hashes)) == 0               # scoring without --k checks no completeness
    with pytest.raises(SystemExit, match="missing"):
        H.main(select_argv(tmp_path, data, manifests, hashes, "--write"))
    assert not (manifests / H.SELECT_NAME).exists()
    order = C.read_jsonl(manifests / "train_order.jsonl")
    order[4]["uuid"] = "moved"
    C.write_jsonl(manifests / "train_order.jsonl", order)
    with pytest.raises(SystemExit, match="disagree"):
        H.main(select_argv(tmp_path, data, manifests, hashes))

# ---------------------------------------------------------------- the real files


@pytest.mark.skipif(not HAVE_N3K, reason="gitignored data/ not present")
def test_real_n3k_matches_train_order_and_fits_the_engine():
    probs = C.load_problems("n3k")
    order = C.read_jsonl(C.MANIFESTS / "train_order.jsonl")
    assert H.check_order(order, C.read_jsonl(C.data_file("n3k"))) == []
    assert [p.unique_id for p in probs] == [o["uuid"] for o in order[:3000]]
    try:
        tok = C.load_tokenizer("base")
    except Exception as e:  # offline, or no transformers
        pytest.skip(f"pinned base tokenizer not available: {e}")
    ctx = PR.make_context(["B0"], "n3k", probs, base_tok=tok)
    longest, _ = PR.longest_prompt("B0", probs, ctx, samples=SEL.fixed_samples)
    assert C.max_model_len("B0", longest) == C.MAX_MODEL_LEN            # longest B0 prompt + 8,192 <= 12,288 (§5.3)
    assert PR.check_prompt_hashes(probs, ctx, ["B0"]) == []             # §5.12 item 3, committed in hashes.json
    # generate.py's own preparation on the real file: both GPU halves, samples 0 and 1, raw rows under raw/n3k/
    argv = ["--run", "B0-sel", "--dataset", "n3k", "--k", "2", "--session-id", "ksel", "--eval-commit", "c" * 40]
    plans = [G.prepare(G.build_parser().parse_args(argv + ["--gpu", str(g)]), base_tok=tok)[0] for g in (0, 1)]
    assert [len(p.problems) for p in plans] == [1500, 1500] and all(p.samples == [0, 1] for p in plans)
    assert all(p.max_model_len == C.MAX_MODEL_LEN and p.out_path.parent.name == "n3k" for p in plans)
    one = G.prepare(G.build_parser().parse_args(argv + ["--gpu", "0", "--n-gpus", "1"]), base_tok=tok)[0]
    assert len(one.problems) == 3000                                    # a single-GPU machine takes every problem
    with pytest.raises(ValueError, match="selection pass"):
        G.prepare(G.build_parser().parse_args(argv + ["--gpu", "0", "--backend", "fake"]), base_tok=tok)
    with pytest.raises(ValueError, match="always uses samples"):
        G.prepare(G.build_parser().parse_args(["--run", "B0-sel", "--dataset", "n3k", "--k", "4", "--gpu", "0",
                                               "--session-id", "ksel", "--eval-commit", "c" * 40]), base_tok=tok)
