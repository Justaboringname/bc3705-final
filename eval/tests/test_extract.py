"""Extraction and parse-status unit tests (protocol §5.6 steps 1-4, §3.2 step 6 gold, §5.12 item 6).

  python -m pytest -q eval/tests/test_extract.py

generate.py runs this file at the start of every eval session (§5.12 item 6), so it needs only math-verify and the
repo: no tokenizer, no markers, no GPU. Math-Verify runs in this process's main thread (its timeouts use
signal.alarm). The DEV test is skipped when the gitignored data/ folder is absent. Toy strings only; nothing here
reads a MATH-500 answer or output.
"""
import inspect
import sys
import threading
import time
from multiprocessing import Pipe
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C   # noqa: E402
from eval import extract as X  # noqa: E402

HAVE_DEV = (C.DATA / "dev" / "DEV.jsonl").exists()
TEMPLATE_GROUPS = ("B0z", "student", "Ref")
LONG_GAP = " Hmm, let me double-check this result by recomputing the sum from scratch carefully once more. "


def score(text: str, group: str, gold: str) -> dict:
    """§5.6 for one toy output, Math-Verify in this process."""
    ex = X.extract(text, group)
    item = X.grade_item_for(ex, gold)
    return X.outcome(ex, X.grade(item) if item else None)

# ---------------------------------------------------------------- step 1: region


def test_math_verify_is_the_pinned_version():
    # §4.1 / eval/requirements-eval.txt: math-verify 0.9.0. A missing or different grader fails here, never skips.
    from importlib.metadata import version
    assert version("math-verify") == "0.9.0"


def test_groups_follow_the_common_tables():
    assert {g: C.REGION[g] for g in C.GROUPS} == {"B0": "whole", "B0m": "whole", "B0z": "after_think",
                                                  "student": "after_think", "Ref": "after_think"}
    assert C.EXTRACTION["B0m"] == "math_verify_default"
    assert all(C.EXTRACTION[g] == "last_boxed" for g in C.GROUPS if g != "B0m")
    assert X.THINK_CLOSE == "</think>" and X.BOXED_OPEN == "\\boxed{"
    with pytest.raises(ValueError):
        X.extract("x", "N1k-s0")                        # a run id is not a group


@pytest.mark.parametrize("group", TEMPLATE_GROUPS)
def test_region_after_last_think(group):
    text = "a </think> b </think>\n\nfinal \\boxed{3}"
    assert X.primary_region(text, group) == "\n\nfinal \\boxed{3}"           # after the LAST </think>
    assert X.strict_region(text, group) == "\n\nfinal \\boxed{3}"
    assert X.primary_region("no tag \\boxed{3}", group) == "no tag \\boxed{3}"  # primary: whole output
    assert X.strict_region("no tag \\boxed{3}", group) is None                   # strict: scores 0
    assert X.primary_region("ends with </think>", group) == ""


@pytest.mark.parametrize("group", ("B0", "B0m"))
def test_region_whole_output(group):
    text = "reasoning \\boxed{1} </think> then \\boxed{2}"
    assert X.primary_region(text, group) == text
    assert X.strict_region(text, group) == text           # Protocol question 5: strict = primary here
    assert not X.extract("no tag", group).strict_zero

# ---------------------------------------------------------------- step 2: our brace matcher


@pytest.mark.parametrize("region,boxed,answer", [
    ("so \\boxed{\\frac{1}{2}}.", "\\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),                       # nested braces
    ("\\boxed{f(x)=\\sqrt{\\frac{a}{b^{2}}}} ok", "\\boxed{f(x)=\\sqrt{\\frac{a}{b^{2}}}}", "f(x)=\\sqrt{\\frac{a}{b^{2}}}"),
    ("\\boxed{\\left\\{1,2\\right\\}}", "\\boxed{\\left\\{1,2\\right\\}}", "\\left\\{1,2\\right\\}"),
    ("\\boxed{7} wait, recheck: \\boxed{10}", "\\boxed{10}", "10"),                                # several: last
    ("\\boxed{1}, \\boxed{2} and finally \\boxed{3}", "\\boxed{3}", "3"),
    ("\\boxed{5}. Thus 5, wait, maybe 6.", "\\boxed{5}", "5"),                                     # text after box
    ("\\boxed{7} then \\boxed{10", "\\boxed{7}", "7"),                    # last box cut off: last complete one
    ("\\boxed{10}}", "\\boxed{10}", "10"),                                                         # stray brace after
    ("\\boxed{}", "\\boxed{}", ""),                                                                # empty box
])
def test_last_boxed(region, boxed, answer):
    assert X.last_boxed(region) == (boxed, answer)
    assert X.box_status(region) is None


@pytest.mark.parametrize("region,status", [
    ("the answer is 10", "no_box"),
    ("", "no_box"),
    ("\\boxed 5", "no_box"),                    # only `\boxed{` counts, as in prep's matcher
    ("\\fbox{5}", "no_box"),
    ("so the answer is \\boxed{10", "unbalanced"),
    ("\\boxed{\\frac{1}{2}", "unbalanced"),
    ("\\boxed{a{b}", "unbalanced"),
])
def test_no_complete_box(region, status):
    assert X.last_boxed(region) is None
    assert X.box_status(region) == status


def test_matcher_is_preps():
    # the same matcher as the answer filter and C1k (prep/common.py), not a copy
    s = "x \\boxed{1} y \\boxed{\\frac{2}{3}} z \\boxed{4"
    i, j = C.P.last_boxed_span(s)
    assert X.last_boxed(s) == (s[i:j], s[i + len("\\boxed{"):j - 1])

# ---------------------------------------------------------------- steps 1-4 together


@pytest.mark.parametrize("group", TEMPLATE_GROUPS)
def test_box_inside_reasoning(group):
    # with </think>: only the text after it counts, so a box left in the reasoning is not seen
    r = score("so x = \\boxed{5}\n</think>\n\nThe answer is five.", group, "$5$")
    assert r == {"extracted_answer": None, "parse_status": "no_box", "correct": 0, "correct_strict": 0, "boxed": False}
    # without </think>: the primary rule falls back to the whole output, the strict rule scores 0 (§5.6 step 5)
    r = score("so x = \\boxed{5} and I keep going", group, "$5$")
    assert r == {"extracted_answer": "5", "parse_status": "ok", "correct": 1, "correct_strict": 0, "boxed": True}
    # a box in the reasoning and another after </think>: the one after counts
    r = score("try \\boxed{4}\n</think>\n\nSo \\boxed{5}.", group, "$5$")
    assert (r["extracted_answer"], r["correct"], r["correct_strict"]) == ("5", 1, 1)
    r = score("try \\boxed{5}\n</think>\n\nSo \\boxed{4}.", group, "$5$")
    assert (r["extracted_answer"], r["correct"], r["correct_strict"]) == ("4", 0, 0)


def test_b0_uses_the_whole_output():
    r = score("try \\boxed{5}\n</think>\n\nno box here", "B0", "$5$")
    assert (r["parse_status"], r["correct"], r["correct_strict"]) == ("ok", 1, 1)


@pytest.mark.parametrize("text,group,status,correct,strict", [
    ("</think>\n\n\\boxed{12}", "student", "ok", 1, 1),
    ("</think>\n\n\\boxed{13}", "student", "ok", 0, 0),                      # parsed, verify False
    ("no close tag \\boxed{12}", "student", "ok", 1, 0),                     # fallback only
    ("</think>\n\nthe answer is 12", "student", "no_box", 0, 0),             # a bare 12 is not used
    ("</think>\n\n\\boxed{12", "student", "unbalanced", 0, 0),
    ("</think>\n\n\\boxed{}", "student", "parse_fail", 0, 0),
    ("</think>\n\n\\boxed{ }", "student", "parse_fail", 0, 0),
    ("\\boxed{12}", "B0", "ok", 1, 1),
    ("\\boxed{12", "B0", "unbalanced", 0, 0),
])
def test_parse_status_and_scores(text, group, status, correct, strict):
    r = score(text, group, "$12$")
    assert (r["parse_status"], r["correct"], r["correct_strict"]) == (status, correct, strict)
    assert r["parse_status"] in C.PARSE_STATUSES


def test_empty_box_is_complete_but_unparsable():
    r = score("</think>\n\n\\boxed{}", "student", "$12$")
    assert r["boxed"] is True and r["extracted_answer"] == "" and r["parse_status"] == "parse_fail"


def test_string_only_parse_is_not_a_parse_fail():
    # Math-Verify keeps a string it cannot turn into sympy and compares strings; only an empty parse() is parse_fail
    r = X.grade(X.GradeItem("boxed", "\\boxed{??}", "$10$"))
    assert (r.status, r.verified, r.extracted) == ("ok", False, "??")
    r = X.grade(X.GradeItem("boxed", "\\boxed{50\\%}", "$50\\%$"))
    assert (r.status, r.verified) == ("ok", True)


def test_health_mode_parses_the_prediction_only():
    r = X.grade(X.GradeItem("boxed", "\\boxed{\\frac{1}{2}}", None))
    assert (r.status, r.verified, r.gold_parsed) == ("ok", False, None)
    assert X.grade(X.GradeItem("boxed", "\\boxed{}", None)).status == "parse_fail"


def test_outcome_needs_a_result_exactly_when_something_was_extracted():
    ex = X.extract("\\boxed{3}", "B0")
    with pytest.raises(ValueError):
        X.outcome(ex, None)
    with pytest.raises(ValueError):
        X.outcome(X.extract("none", "B0"), X.GradeResult("ok", True))
    assert X.grade_item_for(X.extract("none", "B0"), "$3$") is None
    assert X.grade_item_for(ex, "$3$") == X.GradeItem("boxed", "\\boxed{3}", "$3$")


def test_math_verify_gets_only_the_boxed_string():
    # §5.6 step 2: Math-Verify merges nearby boxes into a set and then scores False; we hand it the last box only
    text = "\\boxed{7} wait, recheck: \\boxed{10}"
    assert X.extract(text, "B0").pred == "\\boxed{10}"
    assert score(text, "B0", "$10$")["correct"] == 1
    from math_verify import parse, verify
    assert not verify(parse("$10$"), parse(text))           # what handing it the whole text would give

# ---------------------------------------------------------------- timeouts (step 3: 5 s, main thread)


def test_timeouts_are_the_math_verify_defaults():
    from math_verify import parse, verify
    assert X.PARSE_TIMEOUT == inspect.signature(parse).parameters["parsing_timeout"].default == 5
    assert X.VERIFY_TIMEOUT == inspect.signature(verify).parameters["timeout_seconds"].default == 5


def test_parse_timeout_gives_status_timeout(monkeypatch):
    import math_verify.parser as mp
    real = mp.extract_target_from_pred
    monkeypatch.setattr(X, "PARSE_TIMEOUT", 1)
    monkeypatch.setattr(mp, "extract_target_from_pred", lambda *a, **k: (time.sleep(3), real(*a, **k))[1])
    t = time.time()
    r = X.grade(X.GradeItem("boxed", "\\boxed{12}", "$12$"))
    assert r.status == "timeout" and not r.verified and time.time() - t < 2.5
    ex = X.extract("\\boxed{12}", "B0")
    assert X.outcome(ex, r)["correct"] == 0


def test_verify_timeout_gives_status_timeout_even_if_a_string_pair_matches(monkeypatch):
    # verify() compares every (gold, pred) pair; the sympy pair times out but the string pair "12" == "12" still
    # makes Math-Verify return True. §5.6 step 4: a timeout is not "ok", so the output scores 0.
    import math_verify.grader as mg
    real = mg.sympy_expr_eq
    monkeypatch.setattr(X, "VERIFY_TIMEOUT", 1)
    monkeypatch.setattr(mg, "sympy_expr_eq", lambda *a, **k: (time.sleep(3), real(*a, **k))[1])
    from math_verify import parse, verify
    assert verify(parse("$12$"), parse("\\boxed{12}"), timeout_seconds=1) is True
    r = X.grade(X.GradeItem("boxed", "\\boxed{12}", "$12$"))
    assert (r.status, r.verified) == ("timeout", False)


def test_timeout_counter_leaves_logging_as_it_was():
    import logging
    lg = logging.getLogger("math_verify.parser")
    before = (list(lg.handlers), lg.level)
    with X.count_timeouts() as t:
        lg.warning("Timeout during parsing: x")
        lg.warning("something else")
    assert t.n == 1 and (list(lg.handlers), lg.level) == before

# ---------------------------------------------------------------- Math-Verify edge cases (docs/research/mv_test*.py)


@pytest.mark.parametrize("gold,pred,expected", [
    ("$\\frac{1}{2}$", "\\boxed{0.5}", True),                                  # fraction vs decimal
    ("$\\frac{1}{2}$", "\\boxed{1/2}", True),
    ("$\\frac{8}{9}$", "\\boxed{\\dfrac{8}{9}}", True),
    ("$\\left( 3, \\frac{\\pi}{2} \\right)$", "\\boxed{(3, \\frac{\\pi}{2})}", True),   # MATH-500-style tuple
    ("$[2,5)$", "\\boxed{[2,5)}", True),                                       # interval
    ("$x \\in [2,5)$", "\\boxed{[2,5)}", True),                                # gold is a relation
    ("$\\{1,2\\}$", "\\boxed{2,1}", True),                                     # set, any order
    ("$3\\sqrt{2}$", "\\boxed{\\sqrt{18}}", True),
    ("$\\text{(C)}$", "\\boxed{C}", True),                                     # multiple-choice letter
    ("$\\text{Monday}$", "\\boxed{\\text{Monday}}", True),                     # text answers
    ("$\\text{Monday}$", "\\boxed{Monday}", True),
    ("$10$", "\\boxed{\\text{ten}}", False),
    ("$10$", "\\boxed{10\\text{ cm}}", True),                                  # units are dropped
    ("$10$", "\\boxed{10 \\text{ cm}^2}", True),
    ("$50\\%$", "\\boxed{50\\%}", True),                                       # percent: string match
    ("$50$", "\\boxed{50\\%}", False),
    ("$50\\%$", "\\boxed{0.5}", False),
    ("$5$", "\\boxed{x=5}", True),                                             # equations
    ("$x=5$", "\\boxed{5}", True),
    ("$y = 2x+3$", "\\boxed{y=2x+3}", True),
    ("$\\$18.90$", "\\boxed{18.90}", True),                                    # a MATH-500 gold with \$ inside
    ("$\\$18.90$", "\\boxed{\\$18.90}", True),
    ("$10$", "\\boxed{7} wait, recheck: \\boxed{10}", False),                  # merged into {7, 10}
])
def test_math_verify_0_9_0_behaviour(gold, pred, expected):
    r = X.grade(X.GradeItem("boxed", pred, gold))
    assert r.verified is expected and r.status == "ok"


def test_far_apart_boxes_and_truncated_box_in_math_verify():
    # mv_test2.py: boxes > 70 characters apart are not merged; an unclosed box parses to nothing
    assert X.grade(X.GradeItem("boxed", "\\boxed{7}" + LONG_GAP + "So \\boxed{10}", "$10$")).verified
    assert X.grade(X.GradeItem("boxed", "so the answer is \\boxed{10", "$10$")).status == "parse_fail"

# ---------------------------------------------------------------- B0m: Math-Verify default extraction, priority 0


def test_b0m_extraction_config_is_the_default_with_boxed_priority_0():
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse
    default = inspect.signature(parse).parameters["extraction_config"].default
    assert X.extraction_config("boxed") == list(default) == [LatexExtractionConfig(), ExprExtractionConfig()]
    assert X.extraction_config("b0m") == [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]
    assert LatexExtractionConfig().boxed_match_priority == 50
    with pytest.raises(ValueError):
        X.extraction_config("other")


@pytest.mark.parametrize("text,status,correct,extracted", [
    ("Final Answer: The final answer is $10$. I hope it is correct.", "ok", 1, "10"),   # Minerva format
    ("the answer is 10", "ok", 1, "10"),
    ("Final Answer: The final answer is $7$. I hope it is correct.\n\nActually \\boxed{10}", "ok", 1, "10"),
    ("\\boxed{7} wait, recheck: \\boxed{10}", "ok", 0, "7,10"),
    ("I am not sure.", "parse_fail", 0, None),
    ("so the answer is \\boxed{10", "parse_fail", 0, None),
])
def test_b0m(text, status, correct, extracted):
    ex = X.extract(text, "B0m")
    assert ex.mode == "b0m" and ex.pred == text and ex.status is None
    r = X.outcome(ex, X.grade(X.grade_item_for(ex, "$10$")))
    assert (r["parse_status"], r["correct"], r["correct_strict"], r["extracted_answer"]) == (status, correct, correct,
                                                                                            extracted)


def test_b0m_priority_0_changes_the_pick():
    # priority 0 puts \boxed level with "final answer is"; the rightmost match wins. The default (50) would take 7.
    text = "Final Answer: The final answer is $7$. I hope it is correct.\n\nActually \\boxed{10}"
    from math_verify import parse, verify
    assert not verify(parse("$10$"), parse(text))
    assert X.grade(X.GradeItem("b0m", text, "$10$")).verified


def test_b0m_boxed_flag_uses_our_matcher():
    assert X.extract("so \\boxed{3}", "B0m").boxed and not X.extract("Final Answer: 3", "B0m").boxed

# ---------------------------------------------------------------- gold strings (§5.1, §3.2 step 6, §5.10)


def test_dev_gold_already_delimited_is_not_wrapped_again():
    for ans, gold in [("\\(\\frac{8}{9}\\)", "\\(\\frac{8}{9}\\)"), ("$x+1$", "$x+1$"), ("\\[3\\]", "\\[3\\]"),
                      ("8", "$8$"), ("\n\\displaystyle 3", "$\n\\displaystyle 3$"), (" \\(4\\)", "$ \\(4\\)$")]:
        assert C.gold_answer("dev", ans) == gold == C.P.wrap_gold(ans)
    assert score("</think>\n\n\\boxed{\\frac{8}{9}}", "student", C.gold_answer("dev", "\\(\\frac{8}{9}\\)"))["correct"]
    assert score("</think>\n\n\\boxed{3}", "student", C.gold_answer("dev", "\\[3\\]"))["correct"]
    assert score("</think>\n\n\\boxed{3}", "student", C.gold_answer("dev", "\n\\displaystyle 3"))["correct"]


def test_math500_gold_is_always_wrapped():
    assert C.gold_answer("math500", "\\frac{1}{2}") == "$\\frac{1}{2}$"
    assert C.gold_answer("math500", "\\$18.90") == "$\\$18.90$"
    assert score("\\boxed{0.5}", "B0", C.gold_answer("math500", "\\frac{1}{2}"))["correct"] == 1


@pytest.mark.skipif(not HAVE_DEV, reason="gitignored data/ not present")
def test_teacher_solutions_of_20_dev_rows_score_correct():
    # §3.2 step 6: every DEV row passed the answer filter, verify(parse(g), parse(its one \boxed{})) with this g.
    # The teacher "output" is the training target without EOS: reasoning + "\n</think>\n\n" + content.
    problems = C.load_problems("dev")[:20]
    assert sum(p.answer.startswith(("\\(", "\\[", "$")) for p in problems) >= 5     # delimited golds are covered
    for p in problems:
        teacher = C.T.train_text(p.problem, p.reasoning_content, p.content)[1]
        single = C.P.single_boxed(p.content)
        for group in ("student", "B0z", "Ref", "B0"):
            ex = X.extract(teacher, group)
            assert ex.pred == single, (p.unique_id, group)
            r = X.outcome(ex, X.grade(X.grade_item_for(ex, p.gold)))
            assert (r["parse_status"], r["correct"], r["correct_strict"]) == ("ok", 1, 1), (p.unique_id, group, r)
        # the write-up alone, as a B0-style output, also scores correct
        assert score(p.content, "B0", p.gold)["correct"] == 1, p.unique_id

# ---------------------------------------------------------------- worker loop (used by score.py's pool)


def test_worker_loop_round_trip(monkeypatch):
    import logging
    for name in X.MV_LOGGERS:                               # worker_loop silences these; undo it after the test
        monkeypatch.setattr(logging.getLogger(name), "propagate", logging.getLogger(name).propagate)
    parent, child = Pipe()
    th = threading.Thread(target=X.worker_loop, args=(child, len))
    th.start()
    parent.send((0, "abc"))
    parent.send((1, None))                                  # len(None) raises: reported, not raised
    assert parent.recv() == (0, True, 3)
    i, ok, msg = parent.recv()
    assert (i, ok) == (1, False) and "TypeError" in msg
    parent.send(None)
    th.join(timeout=5)
    assert not th.is_alive()
