"""Unit tests for eval/markers.py (protocol §6.2 style markers, §6.3 teacher values, §6.4 / §7.8 aggregation).

  python -m pytest -q eval/tests analysis/tests

Toy strings use a whitespace tokenizer, so every value below is computed by hand. The real-data tests need the
pinned base tokenizer (skipped offline) and the gitignored data/ folder (skipped without it).
"""
import json
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C   # noqa: E402
from eval import markers as M  # noqa: E402

HAVE_DATA = (C.DATA / "train" / "N1k.jsonl").exists() and (C.DATA / "dev" / "DEV.jsonl").exists()
THINK = 151668


class _WordTok:
    """Toy tokenizer: one id per whitespace-separated word; "</think>" is 151668, other words get 1, 2, ... in order
    of first appearance."""

    def __init__(self):
        self.vocab = {"</think>": THINK}

    def __call__(self, s, add_special_tokens=False):
        assert add_special_tokens is False
        ids = []
        for w in s.split():
            if w not in self.vocab:
                self.vocab[w] = len(self.vocab)
            ids.append(self.vocab[w])
        return {"input_ids": ids}


@pytest.fixture(scope="module")
def base_tok():
    try:
        return M.load_marker_tokenizer()
    except Exception as e:  # offline, or no transformers
        pytest.skip(f"pinned base tokenizer not available: {e}")

# ---------------------------------------------------------------- contract


def test_marker_names_are_the_contract():
    assert M.MARKERS == ("length", "reflection_rate", "hit_limit", "boxed", "think_closed", "rep4")
    assert M.P3_MARKERS == ("length", "reflection_rate")
    assert M.R1_PATTERN == r"\b(?:wait|hmm+|let me check|alternatively|verify)\b"     # §6.2, verbatim
    assert len(M.LI_KEYWORDS) == 12                                                  # research-methods.md §1.2

# ---------------------------------------------------------------- reflection count (§6.2 R1)


@pytest.mark.parametrize("text,n", [
    ("Wait, let me check. Hmm... hmmm! I verify it.", 5),
    ("Waiting; awaited; hm; verified; verifying; checking; alternative", 0),   # whole words only
    ("let me\n\n \tcheck", 1),                                                # whitespace runs collapse
    ("LET ME CHECK and Alternatively", 2),                                     # lower-cased
    ("wait wait waitwait", 2),
    ("let me check let me check", 2),                                         # non-overlapping, each counted
    ("hmmmmm", 1),
    ("let me double check", 0),
    ("wait_for it", 0),                                                        # "_" is a word character for \b
    ("Hmm—wait", 2),                                                      # an em dash is a boundary
    ("", 0),
])
def test_r1_counts(text, n):
    assert M.n_reflection(text) == n


def test_normalize_for_match():
    assert M.normalize_for_match("A\t\n B  C\n") == "a b c "


def test_li_keyword_variant():
    text = "But wait, let me just double-check. Hmm, maybe I should consider x. Butter. LET ME VERIFY"
    # but, wait, let me just double-check, hmm, maybe i should consider, let me verify
    assert M.n_reflection_li(text) == 6
    assert M.n_reflection(text) == 3                       # wait, hmm, verify
    assert M.n_reflection_li("a but b") == 1               # "But" also matches mid-sentence
    assert M.n_reflection_li("Hmmm") == 0                  # the bank says "Hmm", matched exactly (R1 has hmm+)
    assert M.n_reflection_li("let me just double check") == 0   # the bank's hyphen is literal


def test_reflection_rate():
    assert M.reflection_rate(1, 10) == 100.0
    assert M.reflection_rate(0, 7) == 0.0
    assert M.reflection_rate(0, 0) is None

# ---------------------------------------------------------------- token-id markers (§6.2)


@pytest.mark.parametrize("ids,value", [
    ([1, 2, 3, 4, 1, 2, 3, 4], 0.2),     # 5 four-grams, 4 distinct
    ([5, 5, 5, 5, 5], 0.5),              # 2 four-grams, 1 distinct
    ([1, 2, 3, 4], 0.0),
    ([1, 2, 3], None),                   # L < 4: excluded
    ([], None),
])
def test_rep4(ids, value):
    got = M.rep4(ids)
    assert got == value if value is None else got == pytest.approx(value)


@pytest.mark.parametrize("ids,n,closed", [
    ([1, THINK, 2, 3, THINK, 4], 4, True),     # before the LAST </think> (INTERFACES Protocol question 6)
    ([THINK], 0, True),
    ([1, 2], None, False),
    ([], None, False),
])
def test_reasoning_tokens_and_closure(ids, n, closed):
    assert M.reasoning_tokens(ids) == n
    assert M.think_closed(ids) is closed


def test_gen_length_counts_the_ids():
    assert M.gen_length([1, 2, 3]) == 3 and M.gen_length([]) == 0

# ---------------------------------------------------------------- marker_fields (one score row)


def _fits_schema(fields: dict) -> bool:
    for f, v in fields.items():
        types, nullable = C.FIELD_TYPES[f]
        types = types if isinstance(types, tuple) else (types,)
        if v is None:
            if not nullable:
                return False
        elif not isinstance(v, types) or (isinstance(v, bool) and bool not in types):
            return False
    return True


def test_marker_fields_hand_computed():
    tok = _WordTok()
    text = "Wait a b c d </think> a b c d"
    ids = tok(text)["input_ids"]                     # [1, 2, 3, 4, 5, T, 2, 3, 4, 5]
    f = M.marker_fields(text, ids, tok)
    assert tuple(f) == C.MARKER_FIELDS and _fits_schema(f)
    assert f == {"think_closed": True, "n_reasoning_tokens": 5, "n_reflection": 1, "n_reflection_li": 1,
                 "n_retok_tokens": 10, "rep4": pytest.approx(1 / 7)}       # 7 four-grams, "a b c d" twice -> 6 distinct
    assert M.reflection_rate(f["n_reflection"], f["n_retok_tokens"]) == 100.0


def test_generated_ids_decide_closure_and_the_text_decides_rep4():
    tok = _WordTok()
    f = M.marker_fields("a b </think> c", [7, 8, 9], tok)
    assert f["think_closed"] is False and f["n_reasoning_tokens"] is None
    assert f["n_retok_tokens"] == 4 and f["rep4"] == 0.0


def test_marker_fields_empty_output():
    f = M.marker_fields("", [], _WordTok())
    assert f == {"think_closed": False, "n_reasoning_tokens": None, "n_reflection": 0, "n_reflection_li": 0,
                 "n_retok_tokens": 0, "rep4": None}
    assert _fits_schema(f)


def test_marker_fields_refuses_an_unremoved_eos():
    with pytest.raises(ValueError, match="151643"):
        M.marker_fields("x", [5, C.EOS_ID], _WordTok())
    M.marker_fields("x", [5, C.IM_END_ID], _WordTok())    # <|im_end|> is not a stop id of the base groups

# ---------------------------------------------------------------- aggregation (§6.2, §6.4)


def _row(uid, j, n_gen, finish, refl=(0, 100), boxed=True, rep=0.1, closed=True, run="N100-s0", group="student"):
    return {"run_id": run, "group": group, "dataset": "dev", "unique_id": uid, "sample_idx": j, "n_gen_tokens": n_gen,
            "finish_reason": finish, "n_reflection": refl[0], "n_reflection_li": 2 * refl[0], "n_retok_tokens": refl[1],
            "boxed": boxed,
            "think_closed": closed, "rep4": rep, "n_reasoning_tokens": n_gen // 2 if closed else None}


def _rows(**kw):
    return [
        _row("A", 0, 10, "stop", refl=(1, 100), **kw),           # rate 10
        _row("A", 1, 8192, "length", refl=(50, 8192), boxed=False, **kw),
        _row("A", 2, 30, "stop", refl=(3, 100), rep=None, **kw),  # rate 30; rep4 undefined
        _row("A", 3, 40, "stop", refl=(0, 0), **kw),              # rate undefined (empty text)
        *[_row("B", j, 8192, "length", boxed=False, **kw) for j in range(4)],
        _row("C", 0, 20, "stop", **kw), _row("C", 1, 60, "stop", **kw),
        _row("C", 2, 8192, "length", **kw), _row("C", 3, 8192, "length", **kw),
    ]


def test_per_output():
    o = M.per_output(_row("A", 0, 10, "stop", refl=(1, 100)))
    assert set(o) == set(M.MARKERS + M.DESCRIPTIVE)
    assert o["length"] == 10 and o["reflection_rate"] == 10.0 and o["hit_limit"] is False and o["reasoning_length"] == 5
    assert M.per_output(_row("A", 0, 10, "length"))["hit_limit"] is True
    with pytest.raises(ValueError):
        M.per_output(_row("A", 0, 10, "abort"))


def test_p3_markers_use_stop_outputs_only():
    rows = _rows()
    pp = M.per_problem(rows, "length", stop_only=True, k=None)
    assert pp == {"A": pytest.approx(80 / 3), "C": 40.0}                # B has no stop output: omitted
    assert M.run_value(pp) == pytest.approx((80 / 3 + 40) / 2)
    assert M.per_problem(rows, "length", stop_only=True, k=2) == {"A": 10.0, "C": 40.0}   # samples 0 and 1 only
    rr = M.per_problem(rows, "reflection_rate", stop_only=True, k=None)
    assert rr == {"A": 20.0, "C": 0.0}                                   # A: (10 + 30) / 2, the empty text left out
    every = M.per_problem(rows, "length", stop_only=False, k=None)      # exploratory reading, all outputs
    assert every == {"A": (10 + 8192 + 30 + 40) / 4, "B": 8192.0, "C": (20 + 60 + 2 * 8192) / 4}


def test_other_markers_use_every_output():
    rows = _rows()
    hit = M.per_problem(rows, "hit_limit", stop_only=False, k=None)
    assert hit == {"A": 0.25, "B": 1.0, "C": 0.5} and M.run_value(hit) == pytest.approx(1.75 / 3)
    assert M.per_problem(rows, "boxed", stop_only=False, k=None) == {"A": 0.75, "B": 0.0, "C": 1.0}
    assert M.per_problem(rows, "rep4", stop_only=False, k=None)["A"] == pytest.approx(0.1)   # 3 defined values
    with pytest.raises(ValueError, match="always 0"):
        M.per_problem(rows, "hit_limit", stop_only=True, k=None)


def test_order_of_rows_does_not_matter():
    rows = _rows()
    shuffled = rows[:]
    random.Random(3705).shuffle(shuffled)
    for m in M.MARKERS:
        stop = m in M.P3_MARKERS
        assert M.per_problem(shuffled, m, stop_only=stop, k=None) == M.per_problem(rows, m, stop_only=stop, k=None)


def test_run_value_ids_and_vector():
    pp = M.per_problem(_rows(), "length", stop_only=True, k=None)
    assert M.run_value(pp, ids=["A"]) == pytest.approx(80 / 3)
    assert M.run_value(pp, ids=["A", "B"]) == pytest.approx(80 / 3)     # B has no value and is skipped
    with pytest.raises(ValueError):
        M.run_value(pp, ids=["B"])
    vec = M.per_problem_vector(pp, ["A", "B", "C"])
    assert vec[0] == pytest.approx(80 / 3) and math.isnan(vec[1]) and vec[2] == 40.0


@pytest.mark.parametrize("bad,match", [
    (lambda rows: rows.append(_row("D", 0, 5, "stop", run="N300-s0")), "more than one run"),
    (lambda rows: rows.append(_row("A", 0, 5, "stop")), "duplicate"),
])
def test_per_problem_rejects_mixed_or_duplicate_rows(bad, match):
    rows = _rows()
    bad(rows)
    with pytest.raises(ValueError, match=match):
        M.per_problem(rows, "length", stop_only=True, k=None)


def test_per_problem_rejects_bad_arguments():
    with pytest.raises(ValueError, match="unknown marker"):
        M.per_problem(_rows(), "accuracy", stop_only=False, k=None)
    with pytest.raises(ValueError, match="k must be"):
        M.per_problem(_rows(), "length", stop_only=True, k=0)


def test_run_summary_reports_hit_limit_next_to_the_p3_markers():
    s = M.run_summary(_rows(), k=None)
    assert s["run_id"] == "N100-s0" and s["n_outputs"] == 12 and s["n_stop"] == 5 and s["n_problems"] == 3
    assert s["length"] == pytest.approx((80 / 3 + 40) / 2) and s["n_problems_length"] == 2
    assert s["reflection_rate"] == pytest.approx(10.0) and s["n_problems_reflection_rate"] == 2
    # review finding: the Li keyword-bank variant (§6.2) is reported per run too, on the same stop outputs as R1
    assert s["reflection_rate_li"] == pytest.approx(20.0) and s["n_problems_reflection_rate_li"] == 2
    assert s["hit_limit"] == pytest.approx(1.75 / 3)
    assert s["boxed"] == pytest.approx(1.75 / 3) and s["think_closed"] == 1.0
    s2 = M.run_summary(_rows(), k=2, ids=["A", "B"])
    assert s2["n_outputs"] == 4 and s2["length"] == 10.0 and s2["hit_limit"] == 0.75
    assert M.run_summary(_rows(group="B0", run="B0"), k=None)["think_closed"] is None   # template runs only


def test_run_summary_with_no_stop_output():
    s = M.run_summary([_row("B", j, 8192, "length") for j in range(2)], k=None)
    assert s["length"] is None and s["n_problems_length"] == 0 and s["hit_limit"] == 1.0

# ---------------------------------------------------------------- teacher (§6.3)


def test_teacher_boxed_is_section_5_6_step_2():
    assert M.teacher_boxed("x \\boxed{1}\n</think>\n\nanswer") is False     # a box in the reasoning only
    assert M.teacher_boxed("a\n</think>\n\nso \\boxed{\\frac{1}{2}}") is True
    assert M.teacher_boxed("a\n</think>\n\n\\boxed{2") is False            # unbalanced
    assert M.teacher_boxed("\\boxed{3}") is True                           # no </think>: the whole text


def _teacher_rows():
    return [{"uuid": "t0", "problem": "P", "reasoning_content": "Wait a b", "content": "so \\boxed{2}"},
            {"uuid": "t1", "problem": "Q", "reasoning_content": "x y", "content": "no box"}]


def test_teacher_values_hand_computed():
    # t0 target "Wait a b\n</think>\n\nso \\boxed{2}": 6 words, 3 before </think>, one R1 match, 3 distinct 4-grams
    # t1 target "x y\n</think>\n\nno box": 5 words, 2 before </think>, no match, no box
    main, extra = M.teacher_values(_teacher_rows(), _WordTok())
    assert main == {"length": 5.5, "reflection_rate": pytest.approx((1000 / 6 + 0) / 2), "rep4": 0.0,
                    "boxed": 0.5, "think_closed": 1.0, "n": 2}
    assert extra == {"reasoning_length": 2.5, "reflection_rate_li": pytest.approx((1000 / 6 + 0) / 2)}
    assert M.teacher_target(_teacher_rows()[0]) == "Wait a b\n</think>\n\nso \\boxed{2}"


def _write_teacher_files(tmp_path):
    train, dev = tmp_path / "train" / "N1k.jsonl", tmp_path / "dev" / "DEV.jsonl"
    C.write_jsonl(train, _teacher_rows())
    C.write_jsonl(dev, _teacher_rows()[:1])
    hashes = tmp_path / "hashes.json"
    hashes.write_text(json.dumps({"files": {
        "data/train/N1k.jsonl": {"sha256": C.sha256_file(train), "rows": 2},
        "data/dev/DEV.jsonl": {"sha256": C.sha256_file(dev), "rows": 1}}}))
    return train, dev, hashes


def test_teacher_cli(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "load_marker_tokenizer", lambda local_files_only=False: _WordTok())
    train, dev, hashes = _write_teacher_files(tmp_path)
    out = tmp_path / "summary" / "teacher_markers.json"
    M.main(["teacher", "--train", str(train), "--dev", str(dev), "--hashes", str(hashes), "--out", str(out),
            "--eval-commit", "0" * 40])
    got = json.loads(out.read_text())
    assert set(got["N1k"]) == set(got["dev"]) == {"length", "reflection_rate", "rep4", "boxed", "think_closed", "n"}
    assert got["N1k"]["n"] == 2 and got["dev"]["n"] == 1 and got["dev"]["boxed"] == 1.0
    assert got["sources"]["N1k"] == {"path": "data/train/N1k.jsonl", "sha256": C.sha256_file(train), "rows": 2}
    assert got["eval_commit"] == "0" * 40 and got["tokenizer"].startswith("Qwen/Qwen3-4B-Base@906bfd4b")
    assert set(got["descriptive"]["N1k"]) == {"reasoning_length", "reflection_rate_li"}


def test_teacher_cli_checks_the_file_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "load_marker_tokenizer", lambda local_files_only=False: _WordTok())
    train, dev, hashes = _write_teacher_files(tmp_path)
    with open(train, "a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="sha256"):
        M.main(["teacher", "--train", str(train), "--dev", str(dev), "--hashes", str(hashes),
                "--out", str(tmp_path / "out.json")])
    assert not (tmp_path / "out.json").exists()

# ---------------------------------------------------------------- pinned tokenizer and real rows


def test_real_tokenizer_golden(base_tok):
    text = "Wait, let me check.\n\nHmm   VERIFY"
    ids = C.encode(base_tok, text)
    assert ids == [14190, 11, 1077, 752, 1779, 382, 80022, 256, 78204]      # transformers 5.23.0, 2026-11-18
    f = M.marker_fields(text, ids, base_tok)
    assert f == {"think_closed": False, "n_reasoning_tokens": None, "n_reflection": 4, "n_reflection_li": 3,
                 "n_retok_tokens": 9, "rep4": 0.0}
    closed = C.encode(base_tok, "a\n</think>\n\nb")
    assert M.marker_fields("a\n</think>\n\nb", closed, base_tok)["n_reasoning_tokens"] == closed.index(THINK)


@pytest.mark.skipif(not HAVE_DATA, reason="gitignored data/ not present")
@pytest.mark.parametrize("folder,name", [("train", "N1k.jsonl"), ("dev", "DEV.jsonl")])
def test_teacher_on_20_real_rows(base_tok, folder, name):
    """§6.3: think closure is 100% by construction and the boxed rate 100% by the answer filter (§3.2 step 6).
    The target length also equals prep's independent count, n_tokens - prompt - EOS (prep/materialize.py)."""
    rows, src = M._checked_rows(C.DATA / folder / name, f"data/{folder}/{name}", C.HASHES)
    rows = rows[:20]
    for i, r in enumerate(rows):
        p = M.teacher_pseudo_row(r, base_tok, i)
        ids = C.encode(base_tok, M.teacher_target(r))
        prompt = C.encode(base_tok, C.T.train_text(r["problem"], r["reasoning_content"], r["content"])[0])
        assert p["think_closed"] is True and p["boxed"] is True
        assert p["n_gen_tokens"] == r["n_tokens"] - len(prompt) - 1 == p["n_retok_tokens"]
        assert ids.count(THINK) == 1 and p["n_reasoning_tokens"] == ids.index(THINK)
        assert 0.0 <= p["rep4"] < 1.0
    main, extra = M.teacher_values(rows, base_tok)
    assert main["think_closed"] == 1.0 and main["boxed"] == 1.0 and main["n"] == 20
    want = [r["n_tokens"] - len(C.encode(base_tok, C.T.train_text(r["problem"], "", "")[0])) - 1 for r in rows]
    assert main["length"] == pytest.approx(sum(want) / 20)
    assert extra["reasoning_length"] < main["length"]
