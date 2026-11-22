"""Unit tests for eval/common.py (protocol §2, §3.1, §5.3-5.5, §5.9, §5.11, §8, §9.4, §11).

  python -m pytest -q eval/tests analysis/tests

No GPU, no model, no MATH-500 generation or scoring. Tests that read data/ (DEV, MATH-500 ids and levels)
are skipped when the gitignored data folder is absent; tests that need the pinned tokenizer are skipped offline.
"""
import hashlib
import importlib.util
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

HAVE_DATA = (C.DATA / "raw" / "math500-test.jsonl").exists() and (C.DATA / "dev" / "DEV.jsonl").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="gitignored data/ not present")


def _prep_common():
    spec = importlib.util.spec_from_file_location("prep_common_for_test", ROOT / "prep" / "common.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def math500():
    if not HAVE_DATA:
        pytest.skip("gitignored data/ not present")
    return C.load_problems("math500")


@pytest.fixture(scope="module")
def dev():
    if not HAVE_DATA:
        pytest.skip("gitignored data/ not present")
    return C.load_problems("dev")

# ---------------------------------------------------------------- pins and settings


def test_pins_match_protocol_3_1():
    assert (C.BASE_MODEL, C.BASE_REVISION) == ("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539")
    assert (C.REF_MODEL, C.REF_REVISION) == ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c")
    assert C.MATH500_REV == "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
    assert C.MATH500_SHA256 == "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"


def test_reuses_training_and_prep_modules():
    # the eval line must not carry its own copy of the template or the gold rule
    assert C.T.__file__ == str(ROOT / "training" / "train_common.py")
    assert C.P.__file__ == str(ROOT / "prep" / "common.py")
    assert "common" not in sys.modules or Path(sys.modules["common"].__file__).parent.name != "eval"


def test_sampling_5_3_and_seeds():
    kw = C.sampling_kwargs("B0", 5)
    # §5.3-5.5, plus deviation 3's one-entry tie-merge bias on </think> for every base-model group
    assert kw == {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
                  "n": 1, "seed": 5, "max_tokens": 8192, "stop": ["\n\nProblem:"], "stop_token_ids": [151643],
                  "logit_bias": {151668: 7.708859601047175}}
    for g in C.GROUPS:
        assert C.sampling_kwargs(g, 3)["seed"] == 3 and C.sampling_kwargs(g, 3)["n"] == 1
    for g in ("B0", "B0z", "B0m", "student"):
        assert C.sampling_kwargs(g, 0)["logit_bias"] == {151668: 7.708859601047175}
    assert "logit_bias" not in C.sampling_kwargs("Ref", 0)        # a singleton class gives no key at all
    with pytest.raises(ValueError):
        C.sampling_kwargs("B0", -1)


@pytest.mark.parametrize("group,max_tokens,stop_ids,stops", [
    ("B0", 8192, [151643], ["\n\nProblem:"]),
    ("B0z", 8192, [151643], ["\n\nProblem:"]),
    ("student", 8192, [151643], ["\n\nProblem:"]),
    ("B0m", 8192, [151643], ["Problem:"]),
    ("Ref", 32768, [151645, 151643], None),
])
def test_stop_rules_5_5_and_max_tokens_5_4(group, max_tokens, stop_ids, stops):
    kw = C.sampling_kwargs(group, 0)
    assert (kw["max_tokens"], kw["stop_token_ids"], kw["stop"]) == (max_tokens, stop_ids, stops)


def test_max_model_len_5_3():
    for g in ("B0", "B0z", "B0m", "student"):
        assert C.max_model_len(g, 4096) == 12288
        with pytest.raises(ValueError):
            C.max_model_len(g, 4097)
    assert C.max_model_len("Ref", 814) == 814 + 32768
    assert C.max_model_len("Ref", 8192) == 40960
    with pytest.raises(ValueError):
        C.max_model_len("Ref", 8193)


def test_engine_constants():
    assert C.ENGINE_KWARGS == {"generation_config": "vllm", "dtype": "half"}
    assert C.ENGINE_ENV == {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    assert C.LORA_KWARGS == {"enable_lora": True, "max_lora_rank": 64, "max_loras": 1}
    assert C.REF_GPU_MEMORY_UTILIZATION == 0.95
    assert C.model_for("Ref") == (C.REF_MODEL, C.REF_REVISION)
    assert all(C.model_for(g) == (C.BASE_MODEL, C.BASE_REVISION) for g in ("B0", "B0z", "B0m", "student"))
    assert [C.tokenizer_kind(g) for g in C.GROUPS] == ["base", "base", "base", "ref", "base"]

# ---------------------------------------------------------------- registry (§2, §9.4)


SECTION_2 = ["B0", "B0z", "B0m", "N100-s0", "N100-s1", "N100-d1", "N300-s0", "N300-s1", "N1k-s0", "E1-s0",
             "C1k-s0", "Ref", "S1k-s0", "N3k-s0", "H1k-s0", "N1k-ep1", "N1k-ep2", "Q17-N300", "Q17-N1k"]


def test_registry_has_every_section_2_run():
    for r in SECTION_2:
        assert C.get_run(r).run_id == r
    assert set(C.REGISTRY) == set(SECTION_2) | {"Ref@8k", "N1k-s0-rerun", "H300-s0", "B0-sel"}


def test_registry_groups_priorities_and_k():
    groups = {r: C.get_run(r).group for r in SECTION_2}
    assert groups["B0"] == "B0" and groups["B0z"] == "B0z" and groups["B0m"] == "B0m" and groups["Ref"] == "Ref"
    assert all(g == "student" for r, g in groups.items() if r not in ("B0", "B0z", "B0m", "Ref"))
    core = {r for r in SECTION_2 if C.get_run(r).priority == "core"}
    assert core == {"B0", "N100-s0", "N300-s0", "N1k-s0", "C1k-s0"}
    control = {r for r in SECTION_2 if C.get_run(r).priority == "control"}
    assert control == {"B0z", "B0m", "N100-s1", "N100-d1", "N300-s1", "E1-s0", "N3k-s0", "H1k-s0"}
    core_k = {r for r in SECTION_2 if C.get_run(r).uses_core_k}
    assert core_k == (core | control) - {"B0m"}                       # B0m and Ref: k = 1 (§2)
    never = {r for r in SECTION_2 if C.get_run(r).never_cut}
    assert never == {"B0", "N100-s0", "N100-s1", "N300-s0", "N1k-s0", "C1k-s0"}   # §9.4 "Never cut"
    assert {r for r in C.REGISTRY if C.REGISTRY[r].score_pass == "early"} == {"B0m", "Ref", "Ref@8k"}
    assert C.SINGLE_PASS_RUNS == ("B0", "B0z", "N100-s0", "N100-s1", "N100-d1", "N300-s0", "N300-s1",
                                  "N1k-s0", "E1-s0", "C1k-s0", "N3k-s0", "H1k-s0")
    assert C.CUT_ORDER == ("N100-d1", "N300-s1", "N3k-s0", "H1k-s0", "E1-s0")       # §9.4 steps 2-5


def test_registry_students_point_at_data_and_configs():
    assert C.get_run("E1-s0").train_data == "N1k" and C.get_run("C1k-s0").train_data == "C1k"
    assert C.get_run("N100-s1").train_seed == 1 and C.get_run("N100-d1").train_data == "N100-d1"
    assert C.get_run("N1k-ep2").config == "configs/runs/N1k-s0.yaml" and C.get_run("N1k-ep2").adapter_epoch == 2
    assert C.get_run("N3k-s0").config == "configs/runs/N3k-s0.yaml"
    assert not C.get_run("Q17-N1k").supported


def test_anchor_and_rerun_runs():
    a = C.get_run(C.anchor_run_id("s07"))
    assert (a.run_id, a.group, a.priority, a.problems, a.only_sample) == ("B0-anchor-s07", "B0", "anchor", "anchor100", 0)
    assert C.sample_indices(a, 4) == [0]
    r = C.get_run("N1k-s0-rerun")
    assert (r.group, r.problems, r.only_sample, r.score_pass) == ("student", "anchor100", 0, "single")
    with pytest.raises(ValueError):
        C.anchor_run_id("bad id/..")
    with pytest.raises(ValueError):
        C.get_run("GSM8K-B0")
    with pytest.raises(ValueError):
        C.get_run("N2k-s0")


def test_sample_indices_and_exemplar_sets():
    assert C.sample_indices(C.get_run("N1k-s0"), 4) == [0, 1, 2, 3]
    assert C.sample_indices(C.get_run("Ref"), 1) == [0]
    with pytest.raises(ValueError):
        C.sample_indices(C.get_run("Ref"), 4)
    with pytest.raises(ValueError):
        C.sample_indices(C.get_run("B0"), 3)
    assert [C.exemplar_set("B0", j) for j in range(8)] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert C.exemplar_set("B0z", 2) is None

# ---------------------------------------------------------------- guards (§8, §5.10)


def test_guard_i_prereg_commit():
    sha = "a" * 40
    assert C.require_prereg_commit("math500", sha) == sha
    for bad in (None, "", "abc123", "A" * 40, "g" * 40):
        with pytest.raises(ValueError, match="prereg"):
            C.require_prereg_commit("math500", bad)
    assert C.require_prereg_commit("dev", None) is None


def test_guard_iii_debug_backends_refuse_math500():
    C.check_backend("vllm", "math500")
    for b in ("fake", "hf", "echo"):
        C.check_backend(b, "dev")
        with pytest.raises(ValueError, match="debug backend"):
            C.check_backend(b, "math500")


def test_generate_refuses_derived_and_unsupported_runs():
    with pytest.raises(ValueError):
        C.check_generate_allowed(C.get_run("Ref@8k"), "math500")
    with pytest.raises(ValueError):
        C.check_generate_allowed(C.get_run("Q17-N300"), "dev")
    with pytest.raises(ValueError):
        C.check_generate_allowed(C.get_run("B0-anchor-s1"), "dev")
    C.check_generate_allowed(C.get_run("N1k-s0"), "dev")


def test_guard_ii_early_scoring_only_b0m_and_ref():
    C.check_score_allowed("math500", ["B0m", "Ref", "Ref@8k"], "early")
    for r in ("B0", "N1k-s0", "B0z", "S1k-s0", "B0-anchor-s1"):
        with pytest.raises(ValueError, match="blind"):
            C.check_score_allowed("math500", [r], "early")
    C.check_score_allowed("dev", ["N1k-s0", "B0"], "early")       # DEV may be scored any time (§5.10)


def test_guard_ii_single_pass_declaration():
    all_runs = list(C.SINGLE_PASS_RUNS)
    assert C.validate_single_pass(all_runs, []) == []
    C.check_score_allowed("math500", all_runs + ["B0-anchor-s1", "N1k-s0-rerun"], "single")
    # a missing run, a never-cut run cut, cuts out of §9.4 order, B0z cut
    assert C.validate_single_pass([r for r in all_runs if r != "E1-s0"], [])
    assert C.validate_single_pass([r for r in all_runs if r != "N100-s1"], ["N100-s1"])
    assert C.validate_single_pass([r for r in all_runs if r != "E1-s0"], ["E1-s0"])
    assert C.validate_single_pass([r for r in all_runs if r != "B0z"], ["B0z"])
    ok_cut = ["N100-d1", "N300-s1"]
    assert C.validate_single_pass([r for r in all_runs if r not in ok_cut], ok_cut) == []
    with pytest.raises(ValueError, match="rejected"):
        C.check_score_allowed("math500", all_runs[:-1], "single")
    with pytest.raises(ValueError, match="not part"):
        C.check_score_allowed("math500", all_runs + ["Ref"], "single")
    with pytest.raises(ValueError, match="already ran"):
        C.check_score_allowed("math500", all_runs, "single", single_pass_done=True)


def test_math250_is_the_last_step_of_the_cut_order():
    """§9.4 step 7, review finding: --subset math250 used to be accepted with no cut and k = 4, which puts every
    verdict on 250 problems for good (the single pass runs once)."""
    all_runs = list(C.SINGLE_PASS_RUNS)
    errs = C.validate_single_pass(all_runs, [], "math250", 4)
    assert any("not declared cut" in e for e in errs) and any("k = 4" in e for e in errs)
    some = ["N100-d1", "N300-s1"]
    assert any("not declared cut" in e for e in C.validate_single_pass([r for r in all_runs if r not in some], some,
                                                                         "math250", 1))
    every = list(C.CUT_ORDER)
    rest = [r for r in all_runs if r not in every]
    assert C.validate_single_pass(rest, every, "math250", 1) == []
    assert any("k = 2" in e for e in C.validate_single_pass(rest, every, "math250", 2))
    assert C.validate_single_pass(rest, every, "all", 4) == []                  # the cuts alone are fine on all 500
    assert C.validate_single_pass(all_runs, [], "half")
    with pytest.raises(ValueError, match="step 7"):
        C.check_score_allowed("math500", all_runs, "single", subset="math250", k=4)
    C.check_score_allowed("math500", rest, "single", cut=every, subset="math250", k=1)


def test_guard_ii_bonus_pass_after_single():
    with pytest.raises(ValueError, match="after the single pass"):
        C.check_score_allowed("math500", ["S1k-s0"], "bonus")
    C.check_score_allowed("math500", ["S1k-s0", "N1k-ep1"], "bonus", single_pass_done=True)
    with pytest.raises(ValueError, match="not bonus"):
        C.check_score_allowed("math500", ["N1k-s0"], "bonus", single_pass_done=True)


def test_bonus_pass_scores_anchors_and_a_rerun_made_after_the_single_pass():
    """§5.9 "report D ... for every session", review finding: the anchor of a session after the single pass could
    never be scored. It may be in the bonus pass; an anchor the single pass scored or dropped may not."""
    sp = {"anchors": ["B0-anchor-s1"], "rerun": [], "dropped_anchors": ["B0-anchor-s2"], "sessions": ["s1", "s2", "s3"]}
    C.check_score_allowed("math500", ["B0-anchor-s9", "S1k-s0"], "bonus", single_pass_done=True, single_pass=sp)
    C.check_score_allowed("math500", ["N1k-s0-rerun"], "bonus", single_pass_done=True, single_pass=sp)
    for r in ("B0-anchor-s1", "B0-anchor-s2", "B0-anchor-s3", "B0"):
        with pytest.raises(ValueError, match="not bonus"):
            C.check_score_allowed("math500", [r], "bonus", single_pass_done=True, single_pass=sp)
    with pytest.raises(ValueError, match="not bonus"):
        C.check_score_allowed("math500", ["N1k-s0-rerun"], "bonus", single_pass_done=True,
                              single_pass={**sp, "rerun": ["N1k-s0-rerun"]})


def _git_ok() -> bool:
    return C.is_git_checkout(C.ROOT)


@pytest.mark.skipif(not _git_ok(), reason="not a git checkout, or git missing")
def test_guard_i_checks_the_commit_with_git(tmp_path, monkeypatch):
    """Guard (i), review finding: any 40-hex string passed. Read-only git on this repository's own history (no
    commit is made): the commit must exist, hold a dated predictions file, and precede every eval commit."""
    assert C.is_git_checkout(C.ROOT)              # also in a worktree, where .git is a file
    head = C._git(C.ROOT, "rev-parse", "HEAD").stdout.strip()
    parent = C._git(C.ROOT, "rev-parse", "HEAD~1").stdout.strip()
    assert C.git_is_commit(C.ROOT, head) and not C.git_is_commit(C.ROOT, "0" * 40)
    assert C.git_is_ancestor(C.ROOT, parent, head) is True and C.git_is_ancestor(C.ROOT, head, parent) is False
    assert C.git_is_ancestor(C.ROOT, head, "0" * 40) is None
    fake = tmp_path / "2026-11-13-distillation.md"            # pass check (a) here; check (b) uses the real history
    fake.write_text("P1-P5\n")
    monkeypatch.setattr(C, "predictions_files", lambda root=C.ROOT: [fake])
    with pytest.raises(ValueError, match="not a commit"):
        C.check_prereg("0" * 40, C.ROOT)
    old = C._git(C.ROOT, "rev-parse", "--verify", "-q", "5f2c211^{commit}")     # before any predictions file
    if old.returncode == 0:
        assert C.git_tree_names(C.ROOT, old.stdout.strip(), "predictions") == ["predictions/README.md"]
        with pytest.raises(ValueError, match="holds no predictions"):
            C.check_prereg(old.stdout.strip(), C.ROOT, [head], require_git=True)


def test_guard_i_without_git_and_without_predictions(tmp_path):
    with pytest.raises(ValueError, match="distillation.md"):
        C.check_prereg("a" * 40, tmp_path)
    (tmp_path / "predictions").mkdir()
    (tmp_path / "predictions" / "README.md").write_text("rules\n")
    (tmp_path / "predictions" / "2026-11-xx-distillation.md").write_text("undated\n")
    with pytest.raises(ValueError, match="distillation.md"):
        C.check_prereg("a" * 40, tmp_path)
    (tmp_path / "predictions" / "2026-11-13-distillation.md").write_text("P1-P5\n")
    info = C.check_prereg("a" * 40, tmp_path, ["b" * 40])
    assert list(info["predictions"]) == ["predictions/2026-11-13-distillation.md"] and info["git"].startswith("not")
    with pytest.raises(ValueError, match="not a git checkout"):
        C.check_prereg("a" * 40, tmp_path, require_git=True)
    with pytest.raises(ValueError, match="40-hex"):
        C.check_prereg("abc", tmp_path)


def test_check_complete():
    rows = [{"unique_id": u, "sample_idx": j} for u in ("a", "b") for j in range(4)]
    assert C.check_complete(rows, ["a", "b"], range(4)) == []
    assert C.check_complete(rows, ["a"], range(2)) == []                     # extra rows are fine (§5.7, §9.4)
    assert C.check_complete(rows[:-1], ["a", "b"], range(4))
    assert any("duplicate" in e for e in C.check_complete(rows + rows[:1], ["a", "b"], range(4)))

# ---------------------------------------------------------------- problems and gold (§5.1, §5.6 step 3, §3.2 step 6)


def test_gold_strings():
    assert C.gold_answer("math500", "\\frac{1}{2}") == "$\\frac{1}{2}$"
    assert C.gold_answer("math500", "\\$18.90") == "$\\$18.90$"               # literal wrap, always
    assert C.gold_answer("dev", "\\(x\\)") == "\\(x\\)"
    assert C.gold_answer("dev", "3") == "$3$"
    assert C.gold_answer("dev", "\n\\displaystyle 3") == "$\n\\displaystyle 3$"   # nothing stripped
    prep = _prep_common()
    for a in ("3", "\\(x\\)", "$y$", "\\[z\\]", " \\(w\\)", "\n\\frac12"):
        assert C.gold_answer("dev", a) == prep.wrap_gold(a)


@needs_data
def test_load_math500_shape(math500):
    assert len(math500) == 500 and [p.index for p in math500] == list(range(500))
    assert Counter(p.level for p in math500) == {1: 43, 2: 90, 3: 105, 4: 128, 5: 134}      # §5.1
    p = math500[0]
    assert (p.dataset, p.unique_id, p.level, p.subject) == ("math500", "test/precalculus/807.json", 2, "Precalculus")
    assert p.gold == "$" + p.answer + "$" and p.reasoning_content is None


@needs_data
def test_load_dev_shape(dev):
    rows = [json.loads(line) for line in open(C.DATA / "dev" / "DEV.jsonl", encoding="utf-8")]
    assert len(dev) == 200 and [p.unique_id for p in dev] == [r["uuid"] for r in rows]
    prep = _prep_common()
    for p, r in zip(dev, rows):
        assert p.level is None and p.subject is None and p.answer == r["expected_answer"]
        assert p.gold == prep.wrap_gold(r["expected_answer"])                  # §5.10: as in §3.2 step 6
        assert (p.reasoning_content, p.content) == (r["reasoning_content"], r["content"])


@needs_data
def test_loaders_check_sha256(tmp_path):
    for dataset, rel in (("math500", "raw/math500-test.jsonl"), ("dev", "dev/DEV.jsonl")):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(C.DATA / rel, dst)
        C.load_problems(dataset, data_root=tmp_path)
        with open(dst, "ab") as f:
            f.write(b"\n")
        with pytest.raises(ValueError, match="sha256"):
            C.load_problems(dataset, data_root=tmp_path)


@needs_data
def test_gpu_share_by_parity(math500):
    a, b = C.gpu_share(math500, 0), C.gpu_share(math500, 1)
    assert len(a) == len(b) == 250 and not {p.unique_id for p in a} & {p.unique_id for p in b}
    assert all(p.index % 2 == 0 for p in a)
    with pytest.raises(ValueError):
        C.gpu_share(math500, 2)

# ---------------------------------------------------------------- fixed selections (§5.9, §9.4 step 7)

ANCHOR_DIGEST = "da3ccf8b53683f1b1e2450a43781ed227b91b6d2dd2632f7e38dbd73bec0a08c"
MATH250_DIGEST = "e305aff35eff46dbfbc55f3655acdda20b944238177c19bb2f74f74e6156e631"


@needs_data
def test_anchor_100_deterministic(math500):
    ids = C.anchor_ids(math500)
    assert len(ids) == len(set(ids)) == 100
    assert ids == C.anchor_ids(list(reversed(math500)))                        # depends on ids only, not file order
    key = lambda u: hashlib.sha256(("3705:anchor:" + u).encode()).hexdigest()
    assert ids == sorted((p.unique_id for p in math500), key=key)[:100]
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == ANCHOR_DIGEST   # frozen selection
    sel = C.select(math500, ids)
    assert [p.index for p in sel] == sorted(p.index for p in sel)
    assert C.problems_for_run(C.get_run("B0-anchor-s1"), math500) == sel


@needs_data
def test_math250_level_counts_9_4(math500):
    ids = C.math250_ids(math500)
    assert len(ids) == len(set(ids)) == 250
    by_id = {p.unique_id: p for p in math500}
    assert Counter(by_id[u].level for u in ids) == {1: 21, 2: 45, 3: 53, 4: 64, 5: 67}
    assert ids == C.math250_ids(list(reversed(math500)))
    for level, n in C.MATH250_PER_LEVEL.items():
        lv = sorted((p.unique_id for p in math500 if p.level == level),
                    key=lambda u: hashlib.sha256(("3705:" + u).encode()).hexdigest())
        assert [u for u in ids if by_id[u].level == level] == lv[:n]
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == MATH250_DIGEST


def test_selections_need_all_of_math500():
    with pytest.raises(ValueError):
        C.anchor_ids([])

# ---------------------------------------------------------------- files (§5.11, §11)


def test_paths(tmp_path):
    assert C.raw_path("N1k-s0", 1, "math500", tmp_path) == tmp_path / "raw" / "N1k-s0.part-1.jsonl"
    assert C.raw_path("N1k-s0", 0, "dev", tmp_path) == tmp_path / "raw" / "dev" / "N1k-s0.part-0.jsonl"
    assert C.score_path("Ref@8k", "math500", tmp_path) == tmp_path / "scores" / "Ref@8k.jsonl"
    # DEV score rows hold the DEV gold (dataset text, §3.6): gitignored with results/raw/ (review finding)
    assert C.score_path("B0", "dev", tmp_path) == tmp_path / "raw" / "scores-dev" / "B0.jsonl"
    assert C.score_path("B0", "dev").relative_to(C.ROOT).parts[:2] == ("results", "raw")
    assert C.b0m_prompts_path("math500", tmp_path) == tmp_path / "eval" / "b0m_prompts_math500.jsonl"
    assert C.b0m_hash_key("math500") == "data/eval/b0m_prompts_math500.jsonl"
    with pytest.raises(ValueError):
        C.raw_path("B0", 0, "gsm8k", tmp_path)


def test_append_fsync_resume(tmp_path, monkeypatch):
    synced = []
    real = os.fsync
    monkeypatch.setattr(C.os, "fsync", lambda fd: (synced.append(fd), real(fd)))
    p = C.raw_path("B0", 0, "dev", tmp_path)
    assert C.append_jsonl(p, [{"unique_id": "a", "sample_idx": 0, "t": "ü"}]) == 1
    assert synced
    with open(p, "ab") as f:                                    # a write killed mid-line
        f.write(b'{"unique_id": "b", "sam')
    assert C.read_jsonl(p) == [{"unique_id": "a", "sample_idx": 0, "t": "ü"}]
    C.append_jsonl(p, [{"unique_id": "b", "sample_idx": 0}])
    rows = C.read_raw("B0", "dev", tmp_path)
    assert C.done_keys(rows) == {("a", 0), ("b", 0)}
    assert p.read_bytes().count(b"\n") == 2 and "ü" in p.read_text(encoding="utf-8")


def test_repair_tail(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_bytes(b'{"a": 1}\n{"a"')
    assert C.repair_tail(p) == 4 and p.read_bytes() == b'{"a": 1}\n'
    assert C.repair_tail(p) == 0


def test_prompt_sha256_serialisation():
    assert C.prompt_sha256([151667, 198]) == hashlib.sha256(b"[151667,198]").hexdigest()
    assert C.prompt_sha256([151667, 198]) == "29feda09ec1e6eebbb07b9152ce58166fa0bf6f6161bc0098c73dcd85c051051"
    assert C.prompt_sha256((151667, 198)) == C.prompt_sha256([151667, 198])
    with pytest.raises(ValueError):
        C.prompt_sha256([1.0])
    assert C.group_prompt_hash(["a", "b"]) == hashlib.sha256(b"a\nb").hexdigest()


def test_update_eval_files_keeps_other_bytes(tmp_path):
    h = tmp_path / "hashes.json"
    shutil.copyfile(C.HASHES, h)
    before = json.loads(h.read_text())
    C.write_json(h, before)
    assert h.read_bytes() == C.HASHES.read_bytes()            # same writer as prep: untouched keys keep their bytes
    C.update_eval_files(h, C.b0m_hash_key("math500"), {"sha256": "0" * 64, "rows": 500})
    after = json.loads(h.read_text())
    assert after["eval_files"][C.b0m_hash_key("math500")]["rows"] == 500
    assert {k: v for k, v in after.items() if k not in ("eval_files", "pending")} == \
           {k: v for k, v in before.items() if k not in ("eval_files", "pending")}
    assert not any("B0m" in p for p in after["pending"])


def test_adapter_sha_from_config(tmp_path):
    (tmp_path / "configs" / "runs").mkdir(parents=True)
    (tmp_path / "configs/runs/N1k-s0.yaml").write_text(
        f"adapter:\n  sha256: {'a' * 64}\n  epoch_sha256:\n    1: {'b' * 64}\n    2: {'c' * 64}\n")
    assert C.expected_adapter_sha256(C.get_run("N1k-s0"), tmp_path) == "a" * 64
    assert C.expected_adapter_sha256(C.get_run("N1k-ep2"), tmp_path) == "c" * 64
    assert C.expected_adapter_sha256(C.get_run("N1k-s0-rerun"), tmp_path) == "a" * 64
    (tmp_path / "configs/runs/C1k-s0.yaml").write_text("run:\n  run_id: C1k-s0\n")
    with pytest.raises(ValueError, match="no adapter"):
        C.expected_adapter_sha256(C.get_run("C1k-s0"), tmp_path)
    with pytest.raises(ValueError):
        C.expected_adapter_sha256(C.get_run("B0"), tmp_path)

# ---------------------------------------------------------------- schema (§11)


def _raw_row(**kw):
    row = {"run_id": "N1k-s0", "group": "student", "dataset": "math500", "unique_id": "test/x/1.json", "level": 3,
           "subject": "Algebra", "sample_idx": 0, "sample_seed": 0, "exemplar_set": None, "prompt_sha256": "0" * 64,
           "n_prompt_tokens": 80, "output_text": "x", "output_token_ids": [87], "n_gen_tokens": 1,
           "finish_reason": "stop", "stop_reason": None, "model_sha": C.BASE_REVISION, "adapter_path": "/a",
           "adapter_sha256": "a" * 64, "engine": "vllm==0.33.0", "dtype": "float16", "gpu": "Tesla T4", "part": 0,
           "max_tokens": 8192, "max_model_len": 12288, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
           "min_p": 0.0, "logit_bias_sha256": C.logit_bias_sha256_for("student"), "session_id": "s01",
           "prereg_commit": "b" * 40, "eval_commit": "c" * 40, "timestamp": "2026-11-20T10:00:00Z"}
    row.update(kw)
    return row


def test_schema_covers_section_11():
    assert set(C.SECTION_11_FIELDS) <= set(C.RAW_FIELDS) | set(C.SCORE_FIELDS)
    assert set(C.SCORE_FIELDS) == (set(C.RAW_FIELDS) | set(C.FILLED_BY)) - {"output_text", "output_token_ids"}
    # n_reflection_li: §6.2's Li keyword-bank variant, for every run (review finding: it existed for the teacher only)
    assert set(C.MARKER_FIELDS) == {"think_closed", "n_reasoning_tokens", "n_reflection", "n_reflection_li",
                                    "n_retok_tokens", "rep4"}
    assert not set(C.MARKER_FIELDS) & set(C.RAW_FIELDS)                    # raw rows never carry markers or scores
    assert not {"correct", "correct_strict", "gold_answer", "parse_status"} & set(C.RAW_FIELDS)


def test_validate_row():
    assert C.validate_row(_raw_row(), "raw") == []
    assert any("prereg_commit" in e for e in C.validate_row(_raw_row(prereg_commit=None), "raw"))
    assert C.validate_row(_raw_row(dataset="dev", prereg_commit=None, level=None, subject=None), "raw") == []
    assert any("n_gen_tokens" in e for e in C.validate_row(_raw_row(n_gen_tokens=2), "raw"))
    assert any("type" in e for e in C.validate_row(_raw_row(sample_idx=True), "raw"))
    assert any("unexpected" in e for e in C.validate_row(_raw_row(correct=1), "raw"))
    # deviation 3: only rows that are not MATH-500 (all written before the bias) may lack logit_bias_sha256
    no_field = {k: v for k, v in _raw_row().items() if k != "logit_bias_sha256"}
    assert C.validate_row(no_field, "raw") == ["missing logit_bias_sha256"]
    assert C.validate_row({**no_field, "dataset": "dev", "prereg_commit": None, "level": None, "subject": None},
                          "raw") == []
    score = {k: v for k, v in _raw_row().items() if k not in C.RAW_ONLY_FIELDS}
    score.update(extracted_answer="5", gold_answer="$5$", parse_status="ok", correct=1, correct_strict=1, boxed=True,
                 think_closed=True, n_reasoning_tokens=10, n_reflection=0, n_reflection_li=0, n_retok_tokens=12,
                 rep4=0.0,
                 score_commit="d" * 40)
    assert C.validate_row(score, "score") == []
    assert C.validate_row({**score, "parse_status": "maybe"}, "score")


def test_eval_and_prep_common_do_not_collide():
    # eval modules are imported as eval.common; a bare `import common` would pick up whichever came first
    spec = importlib.util.find_spec("eval.common")
    assert spec is not None and Path(spec.origin) == ROOT / "eval" / "common.py"
