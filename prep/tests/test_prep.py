"""Unit tests for the data pipeline (protocol §3.4, §3.5, §12). No dataset and no network needed:

  python -m pytest -q prep/tests

The token-length test needs the pinned tokenizer (downloaded once); it is skipped when offline.
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prep"))
import common as C       # noqa: E402
import corrupt as K      # noqa: E402
import decontam as D     # noqa: E402

REASONING = ("We need 3x + 5 = 20, so 3x = 15 and x = 5.\n\nWait, let me check: 3(5) + 5 = 20. Yes.\n\n"
             "So the answer is 5.")
CONTENT = "Subtract 5 from both sides: 3x = 15. Divide by 3: x = 5.\n\n\\boxed{5}"
LONG_R = ("Let x_1 = 12 and y = 3.50, with \\frac{7}{22} of 1000.\n\nStep 2: 45 + 55 = 100.\n\n"
          "Step 3: a2 stays, \\boxed{17} here is not final, 0.125 too.\n\nStep 4: 9 * 9 = 81.\n\nDone: 81.")
LONG_C = "First 12 + 3.50 = 15.50. Then \\boxed{\\frac{15}{2}} is wrong; finally\n\n\\boxed{\\frac{31}{2}}"


def _reference():
    spec = importlib.util.spec_from_file_location("corrupt_ref", ROOT / "docs/research/corrupt_ref.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_appendix_b_is_reproduced():
    r2, c2, m, k = K.corrupt("toy-0001", REASONING, CONTENT)
    assert (m, k) == (16, 8)
    assert r2 == ("We need 3x + 9 = 20, so 3x = 92 and x = 6.\n\nWait, let me check: 9(4) + 5 = 71. Yes.\n\n"
                  "So the answer is 5.")
    assert c2 == "Subtract 4 from both sides: 3x = 15. Divide by 3: x = 7.\n\n\\boxed{5}"


@pytest.mark.parametrize("uid", [f"u{i}" for i in range(40)])
def test_corrupt_invariants(uid):
    r2, c2, m, k = K.corrupt(uid, LONG_R, LONG_C)
    assert k == math.ceil(m / 2)
    assert len(r2) == len(LONG_R) and len(c2) == len(LONG_C)                 # character length unchanged
    a, b = C.last_boxed_span(LONG_C), C.last_boxed_span(c2)
    assert a == b and c2[b[0]:b[1]] == "\\boxed{\\frac{31}{2}}"                # final box intact
    st = K.corruption_stats(LONG_R, LONG_C, r2, c2, m, k)
    assert st["numbers_changed"] == k                                        # exactly ceil(m/2) numbers changed
    for old, new in zip(LONG_R + LONG_C, r2 + c2):                            # only digits change
        assert old == new or (old.isdigit() and new.isdigit())
    old_nums = [s[3] for s in K.number_spans(LONG_R, LONG_C)]
    new_nums = [s[3] for s in K.number_spans(r2, c2)]
    for o, n in zip(old_nums, new_nums, strict=True):
        assert len(o) == len(n) and o.count(".") == n.count(".")
        if len(o.partition(".")[0]) > 1:
            assert n[0] != "0"                                               # no leading zero


def test_ceil_on_odd_m():
    for m in (1, 5, 9):                      # m % 4 == 1 separates ceil from floor and from round-half-even
        txt = " ".join(["7"] * m)
        r2, c2, mm, k = K.corrupt("u", txt, "")
        assert (mm, k) == (m, math.ceil(m / 2))
        assert K.corruption_stats(txt, "", r2, c2, mm, k)["numbers_changed"] == math.ceil(m / 2)
    assert K.corrupt("u", "no numbers here", "\\boxed{3}")[2:] == (0, 0)


NON_ASCII = "Let \U0001D7D9_{10} = 3 and \U0001D7D9 + 12 = 13, with \u0663 and \uFF12 left alone."


def test_non_ascii_digits_untouched():
    # §3.4 counts ASCII digits only; U+1D7D9, an Arabic-Indic and a fullwidth digit are not numbers
    assert [s[3] for s in K.number_spans(NON_ASCII, "")] == ["10", "3", "12", "13"]
    changed = 0
    for i in range(20):
        r2, _, m, k = K.corrupt(f"u{i}", NON_ASCII, "")
        assert (m, k) == (4, 2) and len(r2) == len(NON_ASCII)
        for old, new in zip(NON_ASCII, r2):
            assert old == new or (old in "0123456789" and new in "0123456789")
        changed += r2 != NON_ASCII
    assert changed == 20


def test_number_regex():
    spans = [s[3] for s in K.number_spans("x12 a_3 \\frac12 7 3.14 2x 10.", "")]
    assert spans == ["7", "3.14", "2", "10"]            # not the tail of x12, a_3 or \frac12; "10." has no decimal part
    assert [s[3] for s in K.number_spans("", "9 \\boxed{4} and \\boxed{5}")] == ["9", "4"]   # only the last box is protected


def test_matches_reference_script():
    ref = _reference()
    for i in range(60):
        uid = f"ultra_dsv4_cot_aops_rs0_{i:09d}"
        assert K.corrupt(uid, LONG_R, LONG_C) == ref.corrupt(uid, LONG_R, LONG_C)
        assert K.shuffle_steps(uid, LONG_R)[0] == ref.shuffle_steps(uid, LONG_R)[0]
    assert C.train_text("p", "r", "c") == ref.train_text("p", "r", "c")
    assert C.last_boxed_span(LONG_C) == ref.last_boxed_span(LONG_C)


def test_shuffle_steps():
    for i in range(40):
        s, n, changed = K.shuffle_steps(f"u{i}", LONG_R)
        old, new = LONG_R.split("\n\n"), s.split("\n\n")
        assert n == 5 and changed and s != LONG_R
        assert new[0] == old[0] and new[-1] == old[-1] and sorted(new) == sorted(old)
    assert K.shuffle_steps("u", "a\n\nb\n\nc") == ("a\n\nb\n\nc", 3, False)       # fewer than four paragraphs
    assert K.shuffle_steps("u", "a\n\nb\n\nc\n\nd")[0] == "a\n\nc\n\nb\n\nd"      # two middle ones: always swapped


def test_boxed_helpers():
    assert C.single_boxed("so \\boxed{\\frac{1}{2}}") == "\\boxed{\\frac{1}{2}}"
    assert C.single_boxed("\\boxed{1} and \\boxed{2}") is None
    assert C.single_boxed("\\boxed{1") is None and C.single_boxed("\\boxed 5") is None and C.single_boxed("5") is None
    assert C.single_boxed("\\boxed{\\{1,2\\}}") == "\\boxed{\\{1,2\\}}"
    assert C.wrap_gold("\\( 2^{5/4} \\)") == "\\( 2^{5/4} \\)" and C.wrap_gold("40") == "$40$"


def test_order_and_ids():
    import hashlib
    assert C.problem_id("p") == hashlib.sha256(b"p").hexdigest()
    assert C.order_key("abc") == hashlib.sha256(b"3705:abc").hexdigest()
    prompt, target = C.train_text("P", "R", "A")
    assert prompt == "Problem:\nP\nPlease reason step by step, and put your final answer within \\boxed{}.\n\nSolution:\n<think>\n"
    assert target == "R\n</think>\n\nA"


def test_ngram_and_normalisation():
    assert C.norm_tokens("Find $x^2+1$, if X=3!") == ["find", "x", "2", "1", "if", "x", "3"]
    bench = [("b1", "Let a, b, c be the roots of the cubic polynomial; find the sum of all the squares.")]
    for n, leak in ((13, True), (8, True)):
        idx, short = D.ngram_index(bench, n)
        hit = D.ngram_hits(C.norm_tokens("Suppose that: let a b c be the roots of the cubic polynomial find the sum of all THE squares now"), idx, n)
        assert (hit == {"b1"}) is leak and short == 0
    idx, short = D.ngram_index([("b2", "What is 2+2?")], 8)
    assert short == 1 and not idx
    idx, _ = D.ngram_index(bench, 8)
    assert not D.ngram_hits(C.norm_tokens("a completely different problem about triangles and circles with nothing shared at all"), idx, 8)


def test_fuzzy():
    bench = [("b1", "Compute the remainder when 2^100 is divided by 7.")]
    hits = D.fuzzy_hits([C.norm_text("Compute the remainder when 2^100 is divided by 9."), C.norm_text("Prove that the sum of angles is 180.")], bench)
    assert dict(hits) == {0: {"b1"}}


def test_write_jsonl_bytes(tmp_path):
    p = tmp_path / "x.jsonl"
    C.write_jsonl(p, [{"b": "é\n", "a": 1}])
    assert p.read_bytes() == '{"b": "é\\n", "a": 1}\n'.encode()
    assert C.read_jsonl(p) == [{"b": "é\n", "a": 1}]
    assert json.loads(p.read_text(encoding="utf-8")) == {"b": "é\n", "a": 1}


def test_token_length_unchanged_by_corruption():
    try:
        tok = C.load_tokenizer()
    except Exception as e:                      # offline
        pytest.skip(f"tokenizer not available: {e}")
    n = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    for i in range(20):
        r2, c2, _, _ = K.corrupt(f"u{i}", LONG_R, LONG_C)
        assert n(C.train_text("p", r2, c2)[1]) == n(C.train_text("p", LONG_R, LONG_C)[1])
        r3, _, _, _ = K.corrupt(f"u{i}", NON_ASCII, "")
        assert n(C.train_text("p", r3, "")[1]) == n(C.train_text("p", NON_ASCII, "")[1])


def test_blocklist_counts_by_benchmark():
    lines = [{"hits": {"8g": ["test/algebra/1.json"], "fuzzy": ["test/algebra/1.json", "test/algebra/2.json"]}},
             {"hits": {"8g": ["gsm8k-test/7"]}}, {"hits": {"13g": ["test/x/3.json"], "8g": ["test/x/3.json"], "audit": ["test/x/9.json"]}}]
    assert C.checks_by_benchmark(lines) == {"GSM8K": {"8g": 1}, "MATH-500": {"13g": 1, "8g": 2, "audit": 1, "fuzzy": 1}}
