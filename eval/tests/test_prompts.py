"""Unit tests for eval/prompts.py (protocol §5.2, §5.3 "Engine memory", §5.12 item 3, Appendix A).

  python -m pytest -q eval/tests analysis/tests

The real-prompt tests need the pinned tokenizers (skipped offline) and the gitignored data/ folder (skipped
without it). Ref prompts need jinja2 for the chat template; they are skipped where it is missing (the prep venv).
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C   # noqa: E402
from eval import prompts as PR  # noqa: E402

HAVE_DATA = (C.DATA / "raw" / "math500-test.jsonl").exists() and (C.DATA / "dev" / "DEV.jsonl").exists()
INSTR = "\nPlease reason step by step, and put your final answer within \\boxed{}."

# Appendix A.4 for the toy problem "What is 1+1?", rendered with the pinned Qwen3-4B tokenizer
# (transformers 5.23.0, jinja2 3.1.6) on 2026-11-18. Generation starts after "<|im_start|>assistant\n".
REF_TOY_TEXT = ("<|im_start|>user\nWhat is 1+1?\nPlease reason step by step, and put your final answer within "
                "\\boxed{}.<|im_end|>\n<|im_start|>assistant\n")
REF_TOY_IDS = [151644, 872, 198, 3838, 374, 220, 16, 10, 16, 5267, 5501, 2874, 3019, 553, 3019, 11, 323, 2182, 697,
               1590, 4226, 2878, 1124, 79075, 46391, 151645, 198, 151644, 77091, 198]


def _tok(kind):
    try:
        return C.load_tokenizer(kind)
    except Exception as e:  # offline, or no transformers
        pytest.skip(f"pinned {kind} tokenizer not available: {e}")


@pytest.fixture(scope="module")
def base_tok():
    return _tok("base")


@pytest.fixture(scope="module")
def ref_tok():
    pytest.importorskip("jinja2", reason="the Qwen3 chat template needs jinja2 (not in the prep venv)")
    return _tok("ref")


@pytest.fixture(scope="module")
def data():
    if not HAVE_DATA:
        pytest.skip("gitignored data/ not present")
    return {"dev": C.load_problems("dev"), "math500": C.load_problems("math500")}

# ---------------------------------------------------------------- prompt text (Appendix A), no tokenizer needed


def test_a1_text_is_the_training_prompt():
    assert PR.a1_prompt_text("P") == C.T.train_text("P", "R", "S")[0]
    assert PR.a1_prompt_text("P") == "Problem:\nP" + INSTR + "\n\nSolution:\n<think>\n"


def test_b0_text_appendix_a2():
    prefix = "Problem:\nE" + INSTR + "\n\nSolution:\nW\n\n"
    assert PR.b0_prompt_text("T", prefix) == prefix + "Problem:\nT" + INSTR + "\n\nSolution:\n"
    assert PR.b0_prompt_text("T", prefix).endswith("Solution:\n")


def test_ref_messages_appendix_a4():
    assert PR.ref_messages("P") == [{"role": "user", "content": "P" + INSTR}]


class _CharTok:
    """Toy tokenizer: one id per character, the special tags as their Qwen ids."""
    SPECIAL = {"<think>": 151667, "</think>": 151668}

    def __call__(self, s, add_special_tokens=False):
        assert add_special_tokens is False
        ids, i = [], 0
        while i < len(s):
            for t, tid in self.SPECIAL.items():
                if s.startswith(t, i):
                    ids.append(tid)
                    i += len(t)
                    break
            else:
                ids.append(198 if s[i] == "\n" else 1000 + ord(s[i]))
                i += 1
        return {"input_ids": ids}


def _toy_problems(dataset="dev", n=3):
    return [C.Problem(dataset, i, f"u{i}", f"What is {i}+{i}?", str(2 * i), C.gold_answer(dataset, str(2 * i)),
                      None, None) for i in range(n)]


def test_build_prompt_with_toy_tokenizer():
    probs = _toy_problems()
    prefixes = {e: f"Problem:\nE{e}{INSTR}\n\nSolution:\nW{e}\n\n" for e in range(4)}
    ctx = PR.PromptContext("dev", base_tok=_CharTok(), b0_prefixes=prefixes)
    for j in range(8):
        pr = PR.build_prompt("B0", probs[1], j, ctx)
        assert pr.exemplar_set == j % 4 and pr.text.startswith(f"Problem:\nE{j % 4}")
        assert pr.sha256 == C.prompt_sha256(pr.token_ids) and list(pr.token_ids) == _CharTok()(pr.text)["input_ids"]
    z, s = PR.build_prompt("B0z", probs[0], 3, ctx), PR.build_prompt("student", probs[0], 0, ctx)
    assert z == s and z.exemplar_set is None and list(z.token_ids[-2:]) == [151667, 198]
    with pytest.raises(ValueError):
        PR.build_prompt("B0", _toy_problems("math500")[0], 0, ctx)      # wrong dataset for this context
    keys = PR.group_hashes(probs, ctx, ["B0", "B0z"])
    assert set(keys) == {"B0/E0", "B0/E1", "B0/E2", "B0/E3", "B0z"}
    assert keys["B0z"] == C.group_prompt_hash(PR.build_prompt("B0z", p, 0, ctx).sha256 for p in probs)
    assert PR.longest_prompt("B0", probs, ctx, samples=[0])[0] == len(PR.build_prompt("B0", probs[2], 0, ctx).token_ids)


def test_check_prompt_hashes(tmp_path):
    probs = _toy_problems()
    ctx = PR.PromptContext("dev", base_tok=_CharTok())
    h = tmp_path / "hashes.json"
    h.write_text(json.dumps({"files": {}, "eval_files": {}}))
    assert PR.check_prompt_hashes(probs, ctx, ["B0z"], h) == ["dev B0z: no committed prompt hash"]
    C.update_eval_files(h, "prompt_ids", {"dev": PR.group_hashes(probs, ctx, ["B0z"])})
    assert PR.check_prompt_hashes(probs, ctx, ["B0z"], h) == []
    C.update_eval_files(h, "prompt_ids", {"dev": {"B0z": "0" * 64}})
    assert "!=" in PR.check_prompt_hashes(probs, ctx, ["B0z"], h)[0]

# ---------------------------------------------------------------- B0m file format (rendered by eval/render_b0m.py)


def _write_b0m(tmp_path, probs, mutate=None):
    rows = [{"index": p.index, "unique_id": p.unique_id,
             "prompt": f"Problem:\nfew-shot\n\nSolution: x\n\nProblem:\n{p.problem}\n\nSolution:", **PR.B0M_META}
            for p in probs]
    if mutate:
        mutate(rows)
    path = C.b0m_prompts_path(probs[0].dataset, tmp_path)
    C.write_jsonl(path, rows)
    h = tmp_path / "hashes.json"
    h.write_text(json.dumps({"files": {}, "eval_files": {}}))
    C.update_eval_files(h, C.b0m_hash_key(probs[0].dataset), {"sha256": C.sha256_file(path), "rows": len(rows)})
    return h


def test_b0m_loader_accepts_the_contract_format(tmp_path):
    probs = _toy_problems("math500")
    h = _write_b0m(tmp_path, probs)
    got = PR.load_b0m_prompts("math500", probs, tmp_path, h)
    assert list(got) == [p.unique_id for p in probs] and all(v.endswith("Solution:") for v in got.values())
    ctx = PR.PromptContext("math500", base_tok=_CharTok(), b0m=got)
    assert PR.build_prompt("B0m", probs[0], 0, ctx).text == got["u0"]


@pytest.mark.parametrize("mutate,match", [
    (lambda rows: rows.reverse(), "unique_ids"),
    (lambda rows: rows[0].update(task_version="3.0"), "rendered with"),
    (lambda rows: rows[1].update(prompt=rows[1]["prompt"] + " "), "A.3"),
    (lambda rows: rows[2].update(extra=1), "keys"),
])
def test_b0m_loader_rejects_bad_files(tmp_path, mutate, match):
    probs = _toy_problems("math500")
    h = _write_b0m(tmp_path, probs, mutate)
    with pytest.raises(ValueError, match=match):
        PR.load_b0m_prompts("math500", probs, tmp_path, h)


def test_b0m_loader_checks_the_hash(tmp_path):
    probs = _toy_problems("math500")
    h = _write_b0m(tmp_path, probs)
    with open(C.b0m_prompts_path("math500", tmp_path), "ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="sha256"):
        PR.load_b0m_prompts("math500", probs, tmp_path, h)
    h.write_text(json.dumps({"files": {}, "eval_files": {}}))
    with pytest.raises(ValueError, match="render B0m first"):
        PR.load_b0m_prompts("math500", probs, tmp_path, h)

# ---------------------------------------------------------------- real files and tokenizers


@pytest.mark.skipif(not HAVE_DATA, reason="gitignored data/ not present")
def test_b0_prefix_files_match_hashes_json():
    want = C.load_hashes()["files"]
    for e in range(4):
        rel = f"data/exemplars/b0_prefix_E{e}.txt"
        assert hashlib.sha256((C.DATA / "exemplars" / f"b0_prefix_E{e}.txt").read_bytes()).hexdigest() == want[rel]["sha256"]
    assert set(PR.load_b0_prefixes()) == {0, 1, 2, 3}


@pytest.mark.skipif(not HAVE_DATA, reason="gitignored data/ not present")
def test_b0_prefixes_are_what_materialize_wrote():
    # prep/materialize.py::b0_prefix: per exemplar, "Problem:\n{problem}{INSTR}\n\nSolution:\n{content}\n\n"
    ex = [json.loads(line) for line in open(C.DATA / "exemplars" / "exemplars.jsonl", encoding="utf-8")]
    prefixes = PR.load_b0_prefixes()
    for e in range(4):
        blocks = [r for r in ex if r["exemplar_set"] == f"E{e}"]
        assert len(blocks) == 4
        assert prefixes[e] == "".join(f"Problem:\n{b['problem']}{INSTR}\n\nSolution:\n{b['content']}\n\n" for b in blocks)


@pytest.mark.skipif(not HAVE_DATA, reason="gitignored data/ not present")
def test_prefix_files_fail_on_a_changed_byte(tmp_path):
    (tmp_path / "exemplars").mkdir()
    for e in range(4):
        (tmp_path / "exemplars" / f"b0_prefix_E{e}.txt").write_bytes((C.DATA / "exemplars" / f"b0_prefix_E{e}.txt").read_bytes())
    PR.load_b0_prefixes(tmp_path)
    p = tmp_path / "exemplars" / "b0_prefix_E2.txt"
    p.write_bytes(p.read_bytes().replace(b"Solution:", b"Solution :", 1))
    with pytest.raises(ValueError, match="sha256"):
        PR.load_b0_prefixes(tmp_path)


def test_base_tokenizer_checks(base_tok):
    C.check_base_tokenizer(base_tok, dev_problem="What is 1+1?")
    with pytest.raises(AssertionError):
        C.check_ref_tokenizer(base_tok)          # EOS 151643, not 151645


def test_trained_prompt_equals_encode_example_on_dev(base_tok, data):
    """§5.2: the prompt of B0z and every trained run is byte-identical to the training prompt; here, its ids
    equal the prompt part of training/train_common.py::encode_example for every DEV row."""
    rows = {json.loads(line)["uuid"]: json.loads(line) for line in open(C.DATA / "dev" / "DEV.jsonl", encoding="utf-8")}
    ctx = PR.make_context(["B0z"], "dev", data["dev"], base_tok=base_tok)
    for p in data["dev"]:
        ex = C.T.encode_example(base_tok, rows[p.unique_id])
        pr = PR.build_prompt("student", p, 0, ctx)
        assert list(pr.token_ids) == ex["input_ids"][:ex["n_prompt"]]
        assert list(pr.token_ids[-2:]) == [151667, 198]


def test_b0_prompt_ids(base_tok, data):
    problems = data["math500"]
    ctx = PR.make_context(["B0"], "math500", problems, base_tok=base_tok)
    p = problems[0]
    for j in range(4):
        pr = PR.build_prompt("B0", p, j, ctx)
        assert pr.text == ctx.b0_prefixes[j] + f"Problem:\n{p.problem}{INSTR}\n\nSolution:\n"
        assert list(pr.token_ids) == base_tok(pr.text, add_special_tokens=False)["input_ids"]
    assert PR.build_prompt("B0", p, 5, ctx) == PR.build_prompt("B0", p, 1, ctx)


@pytest.mark.parametrize("dataset,groups", [
    ("dev", ["B0", "B0z", "student"]),
    ("math500", ["B0", "B0z", "student"]),
    ("math500", ["B0m"]),
    ("dev", ["B0m"]),
])
def test_longest_prompts_fit_12288(base_tok, data, dataset, groups):
    """§5.3: on every DEV and MATH-500 problem, the longest prompt of each non-Ref group + 8,192 <= 12,288.
    B0m is checked once eval/render_b0m.py has written its file (DEV rendering is optional)."""
    problems = data[dataset]
    if "B0m" in groups and not C.b0m_prompts_path(dataset).exists():
        pytest.skip(f"B0m not rendered yet for {dataset}: {C.b0m_prompts_path(dataset)} is missing")
    ctx = PR.make_context(groups, dataset, problems, base_tok=base_tok)
    for g in groups:
        n, uid = PR.longest_prompt(g, problems, ctx, samples=range(4))
        assert n + C.MAX_TOKENS[g] <= C.MAX_MODEL_LEN, (g, uid, n)
        assert C.max_model_len(g, n) == 12288


def test_ref_prompt_golden(ref_tok):
    C.check_ref_tokenizer(ref_tok)
    p = C.Problem("dev", 0, "toy", "What is 1+1?", "2", "$2$", None, None)
    ctx = PR.make_context(["Ref"], "dev", [p], ref_tok=ref_tok)
    pr = PR.build_prompt("Ref", p, 0, ctx)
    assert pr.text == REF_TOY_TEXT and list(pr.token_ids) == REF_TOY_IDS
    assert list(pr.token_ids[-3:]) == [151644, 77091, 198]
    with pytest.raises(AssertionError):
        C.check_base_tokenizer(ref_tok)          # EOS 151645: §3.2 step 3 as written fails on Ref


@pytest.mark.parametrize("dataset", ["dev", "math500"])
def test_ref_max_model_len(ref_tok, data, dataset):
    problems = data[dataset]
    ctx = PR.make_context(["Ref"], dataset, problems, ref_tok=ref_tok)
    n, _ = PR.longest_prompt("Ref", problems, ctx)
    assert C.max_model_len("Ref", n) == n + 32768 <= 40960
