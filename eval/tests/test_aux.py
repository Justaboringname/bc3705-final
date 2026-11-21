"""Unit tests for the auxiliary evaluation tools (protocol §4.1, §5.3, §5.8, Appendix A.3):
eval/render_b0m.py, eval/logprob_ref.py, eval/logprob_vllm.py, eval/compare_logprobs.py, eval/make_random_adapter.py.

  python -m pytest -q eval/tests analysis/tests

No model is run and no weights are downloaded: log-prob alignment is tested on toy logits, the vLLM side on fake
prompt_logprobs, the parity rule on synthetic files, and the adapter on a tiny config. Tests that read data/ skip
without it; tests that need the pinned tokenizer skip offline. The PEFT load check needs torch and peft (not in the
prep venv) and skips without them.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import compare_logprobs as CL  # noqa: E402
from eval import logprob_ref as LR  # noqa: E402
from eval import logprob_vllm as LV  # noqa: E402
from eval import make_random_adapter as RA  # noqa: E402
from eval import prompts as PR  # noqa: E402
from eval import render_b0m as RB  # noqa: E402

HAVE_DATA = (C.DATA / "raw" / "math500-test.jsonl").exists() and (C.DATA / "dev" / "DEV.jsonl").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="gitignored data/ not present")


def _tok():
    try:
        return C.load_tokenizer("base")
    except Exception as e:  # offline, or no transformers
        pytest.skip(f"pinned base tokenizer not available: {e}")


def _problems(dataset="math500", n=3):
    return [C.Problem(dataset, i, f"test/x/{i}.json", f"What is {i}+{i}?", str(2 * i),
                      C.gold_answer(dataset, str(2 * i)), 1, "Algebra") for i in range(n)]

# ================================================================ render_b0m.py (§4.1, Appendix A.3)


class _FakeConfig:
    task = "minerva_math500"
    process_docs = None


class _FakeTask:
    """The parts of an lm-eval 0.4.13 ConfigurableTask that render_b0m uses."""
    task_name = "minerva_math500"
    VERSION = 3.1                       # lm-eval keeps the yaml's metadata.version, a float
    config = _FakeConfig()

    def __init__(self, docs=()):
        self.docs = list(docs)

    def fewshot_context(self, doc, num_fewshot):
        assert num_fewshot == 4
        return "Problem:\nFEW\n\nSolution: shot\n\n" + "Problem:\n" + doc["problem"] + "\n\nSolution:"

    def test_docs(self):
        return self.docs


def test_check_task_pins_4_1():
    RB.check_task(_FakeTask(), "0.4.13")
    with pytest.raises(ValueError, match="lm-eval"):
        RB.check_task(_FakeTask(), "0.4.12")
    t = _FakeTask()
    t.VERSION = 3.0
    with pytest.raises(ValueError, match="version"):
        RB.check_task(t, "0.4.13")
    t = _FakeTask()
    t.task_name = "minerva_math_algebra"
    with pytest.raises(ValueError, match="task"):
        RB.check_task(t, "0.4.13")


def test_check_same_problems_q18():
    probs = _problems()
    RB.check_same_problems([p.problem for p in probs], probs)
    with pytest.raises(ValueError, match="problem 0"):
        RB.check_same_problems([p.problem for p in reversed(probs)], probs)
    with pytest.raises(ValueError, match="has 2 problems"):
        RB.check_same_problems([p.problem for p in probs[:2]], probs)


def test_render_prompt_appendix_a3():
    t = _FakeTask()
    assert RB.render_prompt(t, {"problem": "Q"}).endswith("Problem:\nQ\n\nSolution:")

    class Bad(_FakeTask):
        def fewshot_context(self, doc, num_fewshot):
            return super().fewshot_context(doc, num_fewshot) + " "      # a trailing space is not A.3
    with pytest.raises(ValueError, match="A.3"):
        RB.render_prompt(Bad(), {"problem": "Q"})


def test_make_docs_without_process_docs_copies_rows():
    rows = [{"problem": "a", "solution": "s"}]
    docs = RB.make_docs(_FakeTask(), rows)
    assert docs == rows and docs[0] is not rows[0]


def test_render_write_and_read_back_through_prompts_py(tmp_path):
    """The consumer's contract: what render_b0m writes, with the entry it prints stored by C.update_eval_files,
    is accepted by prompts.py::load_b0m_prompts with require_hash=True."""
    probs = _problems()
    rows = RB.render_rows(_FakeTask(), probs, [{"problem": p.problem} for p in probs])
    assert [tuple(r) for r in rows] == [PR.B0M_ROW_KEYS] * 3
    out = C.b0m_prompts_path("math500", tmp_path)
    entry = RB.write_rendered(rows, out, probs, "math500")
    assert entry == {"sha256": C.sha256_file(out), "rows": 3, "lm_eval_version": "0.4.13",
                     "task": "minerva_math500", "task_version": "3.1"}
    h = tmp_path / "hashes.json"
    h.write_text(json.dumps({"files": {}, "eval_files": {}, "pending": ["the 500 rendered B0m prompts"]}))
    C.update_eval_files(h, C.b0m_hash_key("math500"), entry)
    got = PR.load_b0m_prompts("math500", probs, tmp_path, h)
    assert list(got.values()) == [r["prompt"] for r in rows]
    assert json.loads(h.read_text())["pending"] == []
    with pytest.raises(ValueError, match="exists"):
        RB.write_rendered(rows, out, probs, "math500")
    RB.write_rendered(rows, out, probs, "math500", overwrite=True)


def test_render_rows_refuses_misaligned_docs():
    probs = _problems()
    with pytest.raises(ValueError, match="not problem"):
        RB.render_rows(_FakeTask(), probs, [{"problem": p.problem} for p in reversed(probs)])
    with pytest.raises(ValueError, match="docs"):
        RB.render_rows(_FakeTask(), probs, [{"problem": "x"}])


def test_out_path_layout(tmp_path):
    assert RB.check_out_path(tmp_path / "eval" / "b0m_prompts_dev.jsonl", "dev") == tmp_path
    for bad in (tmp_path / "b0m_prompts_dev.jsonl", tmp_path / "eval" / "b0m_prompts_math500.jsonl"):
        with pytest.raises(ValueError, match="--out"):
            RB.check_out_path(bad, "dev")


class _LenTok:
    """Toy tokenizer: one id per character."""

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": [ord(c) % 1000 for c in s]}


def test_token_report_doc0_690_and_12288():
    first = "Problem:\n" + "x" * (690 - len("Problem:\n\n\nSolution:")) + "\n\nSolution:"
    rep = RB.token_report({"a": first, "b": "Problem:\nyy\n\nSolution:"}, _LenTok(), "math500")
    assert (rep["doc0_tokens"], rep["longest_unique_id"], rep["max_model_len"]) == (690, "a", 12288)
    with pytest.raises(ValueError, match="690"):
        RB.token_report({"a": first + "z"}, _LenTok(), "math500")
    RB.token_report({"a": first + "z"}, _LenTok(), "dev")                  # no doc-0 figure for DEV
    with pytest.raises(ValueError, match="12288"):
        RB.token_report({"a": "x" * 4097}, _LenTok(), "dev")                # 4,097 + 8,192 > 12,288


@needs_data
def test_pinned_rows_align_with_problems():
    probs, rows = RB.pinned_rows("math500")
    assert len(rows) == 500 and all("solution" in r for r in rows)
    assert [r["unique_id"] for r in rows] == [p.unique_id for p in probs]
    probs, rows = RB.pinned_rows("dev")
    assert [r["problem"] for r in rows] == [p.problem for p in probs] and rows[0]["solution"] == probs[0].content


@needs_data
def test_rendered_math500_file_doc0_is_690_tokens():
    """§5.2, once eval/render_b0m.py has written data/eval/b0m_prompts_math500.jsonl."""
    path = C.b0m_prompts_path("math500")
    if not path.exists():
        pytest.skip(f"B0m not rendered yet: {path} is missing")
    probs = C.load_problems("math500")
    rep = RB.token_report(PR.load_b0m_prompts("math500", probs, require_hash=False), _tok(), "math500")
    assert rep["doc0_tokens"] == 690

# ================================================================ log-prob alignment (§5.8, §5.3)


def test_target_slice():
    assert LR.target_slice(3, 6) == (2, 5)
    assert LR.target_slice(1, 2) == (0, 1)
    for bad in ((0, 4), (4, 4), (5, 4)):
        with pytest.raises(ValueError):
            LR.target_slice(*bad)


def _toy_logits(L=6, V=5, seed=0):
    return np.random.default_rng(seed).normal(size=(L, V))


def test_target_logprobs_np_known_values():
    logits = _toy_logits()
    ids, n_prompt = [0, 3, 1, 4, 2, 2], 2
    got = LR.target_logprobs_np(logits, ids, n_prompt)
    want = []
    for p in range(n_prompt, len(ids)):                 # token p is scored by the row before it
        row = logits[p - 1]
        want.append(row[ids[p]] - math.log(sum(math.exp(v) for v in row)))
    assert len(got) == len(ids) - n_prompt == 4
    assert np.allclose(got, want, atol=1e-12)
    # an off-by-one (row p scoring token p) gives different numbers
    wrong = [logits[p][ids[p]] - math.log(sum(math.exp(v) for v in logits[p])) for p in range(n_prompt, len(ids))]
    assert not np.allclose(got, wrong)


class _LP:
    """Stand-in for vllm.logprobs.Logprob."""

    def __init__(self, logprob, rank=1):
        self.logprob, self.rank, self.decoded_token = logprob, rank, None


def _vllm_prompt_logprobs(logits, ids):
    """What vLLM 0.33.0 returns for prompt_logprobs=0 (vllm/logprobs.py): None, then for every later position p
    {ids[p]: Logprob(log_softmax(logits[p - 1])[ids[p]])}."""
    lp = LR.log_softmax(logits)
    return [None] + [{ids[p]: _LP(float(lp[p - 1][ids[p]]))} for p in range(1, len(ids))]


def test_vllm_and_reference_sides_agree_on_alignment():
    logits = _toy_logits(L=8, V=7, seed=1)
    ids, n_prompt = [5, 1, 0, 6, 2, 3, 3, 4], 3
    a = LV.prompt_logprobs_to_targets(_vllm_prompt_logprobs(logits, ids), ids, n_prompt)
    b = LR.target_logprobs_np(logits, ids, n_prompt)
    assert len(a) == len(b) == 5 and np.allclose(a, b, atol=1e-12)


def test_prompt_logprobs_to_targets_checks():
    ids, n_prompt = [9, 8, 7, 6], 2
    plp = [None, {8: _LP(-0.1)}, {7: _LP(-0.2)}, {6: -0.3}]           # bare floats accepted too
    assert LV.prompt_logprobs_to_targets(plp, ids, n_prompt) == [-0.2, -0.3]
    with pytest.raises(ValueError, match="entries"):
        LV.prompt_logprobs_to_targets(plp[:-1], ids, n_prompt)
    with pytest.raises(ValueError, match="not None"):
        LV.prompt_logprobs_to_targets([{9: _LP(0.0)}] + plp[1:], ids, n_prompt)
    with pytest.raises(ValueError, match="prompt token 6"):
        LV.prompt_logprobs_to_targets(plp[:3] + [{5: _LP(-1.0)}], ids, n_prompt)
    with pytest.raises(ValueError, match="entries"):
        LV.prompt_logprobs_to_targets(None, ids, n_prompt)


def test_engine_kwargs_5_3():
    kw = LV.engine_kwargs("half", with_lora=False)
    assert kw == {"model": "Qwen/Qwen3-4B-Base", "revision": C.BASE_REVISION, "tokenizer_revision": C.BASE_REVISION,
                  "generation_config": "vllm", "dtype": "half", "max_model_len": 12288}
    kw = LV.engine_kwargs("half", with_lora=True, gpu_memory_utilization=0.85)
    assert kw["enable_lora"] is True and kw["max_lora_rank"] == 64 and kw["max_loras"] == 1
    assert kw["gpu_memory_utilization"] == 0.85
    assert LV.engine_kwargs("float32", with_lora=False)["dtype"] == "float32"
    fb = LV.engine_kwargs("float32", with_lora=True, pipeline_parallel_size=2)    # §5.8 fallback stack
    assert fb["pipeline_parallel_size"] == 2 and "tensor_parallel_size" not in fb
    with pytest.raises(ValueError):
        LV.engine_kwargs("bfloat16", with_lora=False)       # T4 has no bf16 (§5.8)
    with pytest.raises(ValueError):
        LV.engine_kwargs("half", with_lora=False, tensor_parallel_size=0)


def _logits_for(ids, V=160):
    """Deterministic toy logits for a sequence, the same for the fake engine and the reference."""
    return np.random.default_rng(sum(ids) + len(ids)).normal(size=(len(ids), V))


class _StubBaseTok:
    """Just enough of a tokenizer for C.check_base_tokenizer (§3.2 step 3)."""
    eos_token_id = 151643

    def __call__(self, s, add_special_tokens=False):
        return {"input_ids": {"<think>\n": [151667, 198], "\n</think>\n\n": [198, 151668, 271]}[s]}

    def convert_tokens_to_ids(self, t):
        return {"<|vision_pad|>": 151654}[t]


def _install_fake_vllm(monkeypatch, calls):
    """Fake vllm, vllm.lora.request and torch.cuda modules for logprob_vllm.run (removed after the test)."""
    import os
    import types
    from types import SimpleNamespace

    class SamplingParams:
        def __init__(self, **kw):
            calls["sampling"] = kw

    class TokensPrompt(dict):
        def __init__(self, prompt_token_ids):
            super().__init__(prompt_token_ids=prompt_token_ids)

    class LLM:
        def __init__(self, **kw):
            calls["llm"], calls["env"] = kw, os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING")

        def get_tokenizer(self):
            return _StubBaseTok()

        def generate(self, prompts, sp, lora_request=None):
            calls["lora_request"] = lora_request
            return [SimpleNamespace(prompt_token_ids=p["prompt_token_ids"],
                                    prompt_logprobs=_vllm_prompt_logprobs(_logits_for(p["prompt_token_ids"]),
                                                                          p["prompt_token_ids"])) for p in prompts]

    class LoRARequest:
        def __init__(self, name, int_id, path):
            calls["lora_args"] = (name, int_id, path)

    vllm = types.ModuleType("vllm")
    vllm.__version__, vllm.LLM, vllm.SamplingParams, vllm.TokensPrompt = "0.33.0", LLM, SamplingParams, TokensPrompt
    lora, req = types.ModuleType("vllm.lora"), types.ModuleType("vllm.lora.request")
    req.LoRARequest, lora.request, vllm.lora = LoRARequest, req, lora
    torch = types.ModuleType("torch")
    torch.cuda = SimpleNamespace(get_device_name=lambda i: "Tesla T4")
    for name, mod in (("vllm", vllm), ("vllm.lora", lora), ("vllm.lora.request", req), ("torch", torch)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")


def _toy_examples():
    return [{"uuid": f"u{i}", "ids": list(range(10 + i, 22 + 2 * i)), "n_prompt": 4 + i} for i in range(3)]


def test_logprob_vllm_run_with_a_fake_engine(monkeypatch, tmp_path):
    calls = {}
    _install_fake_vllm(monkeypatch, calls)
    exs = _toy_examples()
    rows = LV.run(exs, tmp_path / "adapter", "f" * 64, "half")
    assert calls["env"] == "0"                                   # set before the engine was built (§5.3)
    assert calls["llm"] == {**LV.engine_kwargs("half", with_lora=True)}
    assert calls["sampling"] == {"max_tokens": 1, "prompt_logprobs": 0}          # §5.8 (a)
    assert calls["lora_args"] == ("adapter", 1, str(tmp_path / "adapter"))
    for ex, r in zip(exs, rows):
        assert tuple(r) == LR.ROW_KEYS and r["target_ids"] == ex["ids"][ex["n_prompt"]:]
        assert np.allclose(r["logprobs"], LR.target_logprobs_np(_logits_for(ex["ids"]), ex["ids"], ex["n_prompt"]))
        assert (r["dtype"], r["engine"], r["device"], r["adapter_sha256"]) == ("float16", "vllm==0.33.0", "Tesla T4",
                                                                                "f" * 64)
    calls.clear()
    LV.run(exs[:1], None, None, "half")
    assert "enable_lora" not in calls["llm"] and calls["lora_request"] is None


def test_logprob_ref_torch_gather_matches_numpy():
    """The torch path's slicing and chunking against the numpy reference, with a stub in place of the model (no
    forward pass of any network). The stub's decoder returns the toy logits as its last hidden state and its
    lm_head is the identity, so lm_head(last_hidden_state) is the toy logits, as in Qwen3ForCausalLM."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    class StubDecoder:
        def __call__(self, input_ids, use_cache):
            assert use_cache is False
            ids = input_ids[0].tolist()
            return SimpleNamespace(last_hidden_state=torch.tensor(_logits_for(ids), dtype=torch.float32)[None])

    class StubModel:
        model = StubDecoder()

        def lm_head(self, h):
            return h

        def to(self, device):
            return self

    class StubPeft(StubModel):          # a PEFT wrapper: the causal LM is get_base_model()
        model = None

        def get_base_model(self):
            return StubModel()

    for ex in _toy_examples():
        want = LR.target_logprobs_np(_logits_for(ex["ids"]), ex["ids"], ex["n_prompt"])
        for chunk in (1, 2, 3, LR.LOGIT_CHUNK):
            got = LR.target_logprobs_torch(StubModel(), ex["ids"], ex["n_prompt"], "cpu", chunk=chunk)
            assert len(got) == len(want) and np.allclose(got, want, atol=1e-5), chunk
        assert np.allclose(LR.target_logprobs_torch(StubPeft(), ex["ids"], ex["n_prompt"], "cpu", chunk=2), want,
                           atol=1e-5)
    with pytest.raises(ValueError):
        LR.target_logprobs_torch(StubModel(), _toy_examples()[0]["ids"], _toy_examples()[0]["n_prompt"], "cpu",
                                 chunk=0)
    rows = LR.run(_toy_examples(), StubModel(), "transformers==x", "cpu", None)
    assert [r["uuid"] for r in rows] == ["u0", "u1", "u2"] and rows[0]["dtype"] == "float32"


def test_logprob_ref_cast_params_fp32_keeps_ties_and_values():
    """The in-place bf16 -> fp32 cast: exact values, tied weights stay one tensor, config.dtype follows, and a
    non-fp32 floating buffer is refused."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(7, 3)
            self.head = torch.nn.Linear(3, 7, bias=False)
            self.head.weight = self.embed.weight                       # tied, as lm_head = embed_tokens
            self.proj = torch.nn.Linear(3, 3)
            self.register_buffer("inv_freq", torch.arange(3, dtype=torch.float32), persistent=False)
            self.config = SimpleNamespace(dtype=torch.bfloat16)

    m = Toy()
    m.embed.weight.data = m.embed.weight.data.bfloat16()
    m.proj.weight.data = m.proj.weight.data.bfloat16()
    m.proj.bias.data = m.proj.bias.data.bfloat16()
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    LR.cast_params_fp32(m, "cpu")
    for n, p in m.named_parameters():
        assert p.dtype == torch.float32 and torch.equal(p, before[n].float()), n
    assert m.head.weight is m.embed.weight and m.config.dtype == torch.float32
    m.inv_freq = m.inv_freq.bfloat16()
    with pytest.raises(ValueError, match="non-fp32 floating buffers"):
        LR.cast_params_fp32(m, "cpu")


def test_logprob_ref_checkpoint_dtypes_reads_headers(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    hub = pytest.importorskip("huggingface_hub")
    st.save_file({"a": torch.zeros(2, dtype=torch.bfloat16)}, str(tmp_path / "model-1.safetensors"))
    st.save_file({"b": torch.zeros(2, dtype=torch.bfloat16)}, str(tmp_path / "model-2.safetensors"))
    monkeypatch.setattr(hub, "snapshot_download", lambda *a, **k: str(tmp_path))
    assert LR.checkpoint_dtypes() == {"BF16"}
    st.save_file({"c": torch.zeros(2, dtype=torch.float32)}, str(tmp_path / "model-3.safetensors"))
    assert LR.checkpoint_dtypes() == {"BF16", "F32"}


def test_modules_import_without_vllm_or_torch():
    code = ("import sys; sys.path.insert(0, %r); import eval.logprob_vllm, eval.logprob_ref, eval.compare_logprobs, "
            "eval.make_random_adapter, eval.render_b0m; print(sorted(m for m in ('vllm', 'torch', 'peft', 'lm_eval') "
            "if m in sys.modules))" % str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"

# ================================================================ rows and files


class _ThinkTok:
    """Toy tokenizer for encode_example: one id per character, <think> / </think> as their Qwen ids."""
    SPECIAL = {"<think>": 151667, "</think>": 151668}

    def __call__(self, s, add_special_tokens=False):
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


def test_encode_rows_is_the_training_encoding():
    rows = [{"uuid": "u0", "problem": "P", "reasoning_content": "R", "content": "\\boxed{1}"}]
    ex = LR.encode_rows(_ThinkTok(), rows)[0]
    ref = C.T.encode_example(_ThinkTok(), rows[0])
    assert ex == {"uuid": "u0", "ids": ref["input_ids"], "n_prompt": ref["n_prompt"]}
    assert ex["ids"][ex["n_prompt"] - 2:ex["n_prompt"]] == [151667, 198] and ex["ids"][-1] == C.EOS_ID


def _row(uuid, n_prompt, target, lps, *, adapter=None, dtype="float32", engine="transformers==5.23.0", device="cpu"):
    ids = list(range(100, 100 + n_prompt)) + list(target)
    return LR.make_row(uuid, ids, n_prompt, lps, adapter_sha256=adapter, dtype=dtype, engine=engine, device=device)


def test_make_row_format_section_10():
    r = _row("u", 3, [7, 8], [-0.5, -1.5])
    assert tuple(r) == LR.ROW_KEYS and r["target_ids"] == [7, 8] and r["model"] == f"{C.BASE_MODEL}@{C.BASE_REVISION}"
    with pytest.raises(ValueError, match="log-probs"):
        _row("u", 3, [7, 8], [-0.5])
    with pytest.raises(ValueError, match="dtype"):
        _row("u", 3, [7, 8], [-0.5, -1.0], dtype="bfloat16")


def test_nonfinite_values_survive_the_jsonl_round_trip(tmp_path):
    path = LR.logprobs_path("toy", tmp_path)
    assert path == tmp_path / "raw" / "logprobs" / "toy.jsonl"
    LR.write_rows(path, [_row("u", 2, [5, 6, 7], [float("nan"), -math.inf, -0.25])])
    back = C.read_jsonl(path)[0]["logprobs"]
    assert math.isnan(back[0]) and back[1] == -math.inf and back[2] == -0.25
    assert CL.nonfinite(C.read_jsonl(path)) == 2
    with pytest.raises(ValueError, match="exists"):
        LR.write_rows(path, [])
    with pytest.raises(ValueError, match="tag"):
        LR.logprobs_path("../x", tmp_path)


def test_adapter_sha256_checks(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": C.BASE_MODEL}))
    with pytest.raises(ValueError, match="safetensors"):
        LR.adapter_sha256(tmp_path)
    (tmp_path / "adapter_model.safetensors").write_bytes(b"weights")
    sha = LR.adapter_sha256(tmp_path)
    assert sha == C.sha256_file(tmp_path / "adapter_model.safetensors")
    assert LR.adapter_sha256(tmp_path, sha) == sha
    with pytest.raises(ValueError, match="expected"):
        LR.adapter_sha256(tmp_path, "0" * 64)
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "unsloth/Qwen3-4B-Base"}))
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        LR.adapter_sha256(tmp_path)


@needs_data
def test_dev_rows_are_the_first_n_in_file_order():
    rows = LR.dev_rows(20)
    assert [r["uuid"] for r in rows] == [p.unique_id for p in C.load_problems("dev")[:20]]
    assert [r["uuid"] for r in LR.dev_rows(50)][:20] == [r["uuid"] for r in rows]     # 20 is a prefix of 50
    with pytest.raises(ValueError):
        LR.dev_rows(0)
    with pytest.raises(ValueError):
        LR.dev_rows(201)


@needs_data
def test_encode_rows_on_dev_with_the_pinned_tokenizer():
    exs = LR.encode_rows(_tok(), LR.dev_rows(2))
    for ex in exs:
        assert ex["ids"][ex["n_prompt"] - 2:ex["n_prompt"]] == [151667, 198]
        assert ex["ids"][-1] == C.EOS_ID and len(ex["ids"]) <= 4096 and C.THINK_CLOSE_ID in ex["ids"][ex["n_prompt"]:]

# ================================================================ compare_logprobs.py (§5.8, §5.3)


def _pair(n=3, diff=0.01, shift=0.0, adapter=None, seed=0, n_tok=4):
    """A (vLLM fp16) and B (transformers fp32) rows on the first n toy DEV rows: B is a fixed log-prob pattern
    shifted by `shift` (the adapter's effect), A = B + diff alternating in sign."""
    rng = np.random.default_rng(seed)
    a, b = [], []
    for i in range(n):
        base = (-rng.uniform(0.1, 3.0, size=n_tok)).tolist()
        lb = [v - shift for v in base]
        la = [v + (diff if t % 2 == 0 else -diff) for t, v in enumerate(lb)]
        tgt = [10 + t for t in range(n_tok)]
        a.append(_row(f"u{i}", 5, tgt, la, adapter=adapter, dtype="float16", engine="vllm==0.33.0", device="Tesla T4"))
        b.append(_row(f"u{i}", 5, tgt, lb, adapter=adapter))
    return a, b


def test_compare_mean_and_max_abs_diff():
    a, b = _pair(diff=0.01)
    a[1]["logprobs"][2] += 0.5                                 # one large difference
    s = CL.compare(a, b)
    assert s["n_examples"] == 3 and s["n_tokens"] == 12 and s["n_tokens_compared"] == 12
    assert s["max_abs_diff"] == pytest.approx(0.51) and s["max_abs_diff_at"] == {"uuid": "u1", "t": 2}
    assert s["mean_abs_diff"] == pytest.approx((11 * 0.01 + 0.51) / 12)
    assert s["rule_5_8a"] == {"side": "a", "nonfinite": 0, "fallback_triggered": False}
    assert [e["uuid"] for e in s["per_example"]] == ["u0", "u1", "u2"]


def test_nonfinite_counted_and_left_out_of_the_means():
    a, b = _pair(diff=0.01)
    a[0]["logprobs"][0] = float("nan")
    a[2]["logprobs"][3] = -math.inf
    s = CL.compare(a, b)
    assert (s["a"]["nonfinite"], s["b"]["nonfinite"]) == (2, 0)
    assert s["n_tokens_compared"] == 10 and s["n_tokens_nonfinite_pair"] == 2
    assert s["mean_abs_diff"] == pytest.approx(0.01) and s["a"]["mean_logprob"] is None
    assert s["rule_5_8a"]["fallback_triggered"] is True          # §5.8: any non-finite value in (a)


def test_compare_alignment_rules():
    a50, b50 = _pair(n=5)
    a20, _ = _pair(n=2)
    s = CL.compare(a20, b50)                                  # a prefix of the longer file
    assert s["uuids"] == ["u0", "u1"] and s["b"]["n_rows_in_file"] == 5
    with pytest.raises(ValueError, match="first-N"):
        CL.compare(list(reversed(a50)), b50)
    bad = json.loads(json.dumps(b50))
    bad[1]["target_ids"][0] += 1
    with pytest.raises(ValueError, match="target_ids"):
        CL.compare(a50, bad)
    with pytest.raises(ValueError, match="adapters"):
        CL.compare(_pair(adapter="a" * 64)[0], b50[:3])
    other = json.loads(json.dumps(b50))
    for r in other:
        r["model"] = "Qwen/Qwen3-4B@x"
    with pytest.raises(ValueError, match="models"):
        CL.compare(a50, other)


def test_read_logprobs_validation(tmp_path):
    a, _ = _pair()
    p = tmp_path / "a.jsonl"
    C.write_jsonl(p, a)
    assert CL.read_logprobs(p) == a
    mixed = json.loads(json.dumps(a))
    mixed[1]["dtype"] = "float32"
    C.write_jsonl(p, mixed)
    with pytest.raises(ValueError, match="disagree on dtype"):
        CL.read_logprobs(p)
    C.write_jsonl(p, [a[0], a[0]])
    with pytest.raises(ValueError, match="duplicate"):
        CL.read_logprobs(p)
    C.write_jsonl(p, [{**a[0], "extra": 1}])
    with pytest.raises(ValueError, match="keys"):
        CL.read_logprobs(p)


def _parity(diff_base=0.01, diff_adapter=0.015, shift=0.5, nan=False, n_adapter=20):
    base_a, base_b = _pair(n=50, diff=diff_base)                      # §5.8: 50 DEV targets
    ad_a, ad_b = _pair(n=n_adapter, diff=diff_adapter, shift=shift, adapter="c" * 64)   # §5.3: the first 20
    if nan:
        ad_a[0]["logprobs"][1] = float("nan")
    return CL.run_parity(ad_a, ad_b, CL.compare(base_a, base_b), base_a, base_b)["parity"]


def test_parity_rule_5_3():
    p = _parity()
    assert p["n_examples"] == 20 and p["tolerance"] == pytest.approx(0.02)
    assert p["mean_abs_diff"] == pytest.approx(0.015)
    assert p["adapter_shift_reference"]["abs_shift"] == pytest.approx(0.5)
    assert p["adapter_shift_served"]["abs_shift"] == pytest.approx(0.5, abs=0.02)
    assert p["within_tolerance"] and p["moves_beyond_tolerance"] and p["pass"]
    assert not _parity(diff_adapter=0.03)["pass"]              # served and reference disagree by > 2x base
    assert not _parity(shift=0.01)["pass"]                     # the adapter barely moves the model
    assert _parity(diff_adapter=0.0199)["pass"]                # just inside the tolerance passes
    assert not _parity(diff_adapter=0.0201)["pass"]            # just outside fails
    assert not _parity(nan=True)["pass"]                       # a non-finite value never passes


def test_parity_uses_the_first_20_targets_of_50_row_files():
    """The N1k-s0 repeat writes 50 rows per side (§5.8); the parity verdict still rests on 20 (§5.3)."""
    base_a, base_b = _pair(n=50)
    ad_a, ad_b = _pair(n=50, diff=0.015, shift=0.5, adapter="c" * 64)
    for r in ad_a[20:]:                                        # rows 21-50 disagree a lot: ignored by parity
        r["logprobs"] = [v + 1.0 for v in r["logprobs"]]
    out = CL.run_parity(ad_a, ad_b, CL.compare(base_a, base_b), base_a, base_b)
    assert out["n_examples"] == 20 and out["uuids"] == [f"u{i}" for i in range(20)]
    assert out["parity"]["n_examples"] == 20 and out["parity"]["pass"]
    assert not CL.compare(ad_a, ad_b)["mean_abs_diff"] < 0.02  # all 50 rows would fail
    with pytest.raises(ValueError, match="share only 19"):
        CL.run_parity(ad_a[:19], ad_b[:19], CL.compare(base_a, base_b), base_a, base_b)


def test_parity_input_checks():
    base_a, base_b = _pair(n=50)
    ad_a, ad_b = _pair(n=20, adapter="c" * 64)
    with pytest.raises(ValueError, match="adapter"):
        CL.check_base_summary(CL.compare(ad_a, ad_b))           # the base value must come from the bare base
    with pytest.raises(ValueError, match="50"):
        CL.check_base_summary(CL.compare(base_a[:20], base_b[:20]))   # the §5.8 value is the 50-target value
    fp32 = json.loads(json.dumps(base_a))
    for r in fp32:
        r["dtype"] = "float32"
    with pytest.raises(ValueError, match="fp16 vs fp32"):
        CL.check_base_summary(CL.compare(fp32, base_b))
    nan = json.loads(json.dumps(base_a))
    nan[3]["logprobs"][0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        CL.check_base_summary(CL.compare(nan, base_b))         # fallback case: no fp16-vs-fp32 value
    cmp = CL.compare(ad_a, ad_b)
    with pytest.raises(ValueError, match="bare base"):
        CL.parity(cmp, ad_a, ad_b, 0.01, ad_a, base_b)          # a "bare" file with an adapter
    with pytest.raises(ValueError, match="same stack"):
        CL.parity(cmp, ad_a, ad_b, 0.01, base_b, base_b)        # fp32 transformers as the served bare base
    with pytest.raises(ValueError, match="both files have none"):
        CL.parity(CL.compare(base_a, base_b), base_a, base_b, 0.01, base_a, base_b)


def test_compare_cli_end_to_end(tmp_path, capsys):
    raw = tmp_path / "raw" / "logprobs"
    base_a, base_b = _pair(n=50, diff=0.01)
    ad_a, ad_b = _pair(n=20, diff=0.015, shift=0.5, adapter="c" * 64)
    ad_a[1]["logprobs"][0] = -math.inf                          # only to check the summary stays strict JSON
    for name, rows in (("vb", base_a), ("rb", base_b), ("va", ad_a), ("ra", ad_b)):
        LR.write_rows(raw / f"{name}.jsonl", rows)
    base_out = tmp_path / "summary" / "base.json"
    CL.main([str(raw / "vb.jsonl"), str(raw / "rb.jsonl"), "--out", str(base_out)])
    base = json.loads(base_out.read_text())
    assert base["kind"] == "compare" and base["mean_abs_diff"] == pytest.approx(0.01) and base["n_examples"] == 50
    out = tmp_path / "summary" / "parity.json"
    CL.main([str(raw / "va.jsonl"), str(raw / "ra.jsonl"), "--base-ref", str(base_out),
             "--bare-a", str(raw / "vb.jsonl"), "--bare-b", str(raw / "rb.jsonl"), "--out", str(out)])
    s = json.loads(out.read_text())
    assert s["kind"] == "parity" and s["parity"]["pass"] is False and s["parity"]["all_finite"] is False
    assert s["a"]["mean_logprob"] is None and "Infinity" not in out.read_text()
    with pytest.raises(SystemExit):
        CL.main([str(raw / "va.jsonl"), str(raw / "ra.jsonl"), "--base-ref", str(base_out), "--out", str(out)])

# ================================================================ make_random_adapter.py (§5.3)


TINY = {"num_hidden_layers": 2, "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 16, "intermediate_size": 128}


def test_shapes_and_parameter_count_4_2_4_3():
    shapes = RA.module_shapes(RA.ARCH_4_2)
    assert len(shapes) == 36 * 7
    assert shapes["model.layers.0.self_attn.q_proj"] == (2560, 4096)
    assert shapes["model.layers.0.self_attn.k_proj"] == (2560, 1024)
    assert shapes["model.layers.35.self_attn.o_proj"] == (4096, 2560)
    assert shapes["model.layers.0.mlp.down_proj"] == (9728, 2560)
    assert RA.n_lora_params(shapes) == C.T.EXPECTED_LORA_PARAMS == 132_120_576
    RA.check_arch(RA.ARCH_4_2)
    with pytest.raises(ValueError, match="4.2"):
        RA.check_arch({**RA.ARCH_4_2, "intermediate_size": 9729})


def test_pinned_config_is_the_4_2_architecture():
    try:
        cfg = RA.load_base_config(local_files_only=True)
    except Exception as e:
        pytest.skip(f"pinned config.json not cached: {e}")
    RA.check_arch(cfg)


def _vllm_parse(name):
    """vllm/lora/utils.py::parse_fine_tuned_lora_name at v0.33.0, for names with the base_model.model. prefix."""
    assert name.startswith("base_model.model.")
    parts = name.split(".")
    assert parts[-1] == "weight" and parts[-2] in ("lora_A", "lora_B")
    return ".".join(parts[2:-2]), parts[-2] == "lora_A"


def test_tiny_adapter_files(tmp_path):
    rec = RA.build(TINY, tmp_path / "a", seed=7)
    from safetensors.numpy import load_file
    st = load_file(str(tmp_path / "a" / "adapter_model.safetensors"))
    shapes = RA.module_shapes(TINY)
    assert set(st) == {RA.lora_key(m, w) for m in shapes for w in "AB"}
    a_vals, b_vals = [], []
    for m, (fan_in, fan_out) in shapes.items():
        A, B = st[RA.lora_key(m, "A")], st[RA.lora_key(m, "B")]
        assert A.shape == (64, fan_in) and B.shape == (fan_out, 64) and A.dtype == B.dtype == np.float32
        assert np.abs(A).max() <= 1 / math.sqrt(fan_in)
        a_vals.append(A.ravel() * math.sqrt(fan_in))
        b_vals.append(B.ravel())
        module, is_a = _vllm_parse(RA.lora_key(m, "A"))
        assert module == m and is_a and module.split(".")[-1] in RA.TARGETS
    a_all, b_all = np.concatenate(a_vals), np.concatenate(b_vals)
    assert abs(a_all.std() - 1 / math.sqrt(3)) < 0.01           # U(-1, 1) after scaling: std 1/sqrt(3)
    assert abs(b_all.mean()) < 0.001 and abs(b_all.std() - 0.02) < 0.001
    assert rec["adapter_sha256"] == LR.adapter_sha256(tmp_path / "a")      # what logprob_* check
    assert rec["n_params"] == RA.n_lora_params(shapes)
    assert RA.build(TINY, tmp_path / "b", seed=7)["adapter_sha256"] == rec["adapter_sha256"]   # reproducible
    assert RA.build(TINY, tmp_path / "c", seed=8)["adapter_sha256"] != rec["adapter_sha256"]
    with pytest.raises(ValueError, match="exists"):
        RA.build(TINY, tmp_path / "a", seed=7)


def test_adapter_config_is_accepted_by_vllm_and_training():
    cfg = RA.adapter_config()
    # vllm/lora/peft_helper.py at v0.33.0: required fields, then validate_legal with max_lora_rank 64
    assert {"r", "lora_alpha", "target_modules"} <= set(cfg)
    assert cfg["r"] <= C.LORA_KWARGS["max_lora_rank"] and cfg["bias"] == "none"
    assert not cfg["modules_to_save"] and not cfg["use_dora"] and not cfg["lora_bias"]
    assert cfg["init_lora_weights"] is True and not cfg["use_rslora"]
    assert cfg["lora_alpha"] / cfg["r"] == 1.0                         # scaling alpha / r, as trained (§4.3)
    # training/train_lora.py::check_adapter_dir and the §4.3 settings
    assert cfg["base_model_name_or_path"] == C.BASE_MODEL and cfg["revision"] == C.BASE_REVISION
    assert cfg["target_modules"] == C.T.FIXED["target_modules"] and cfg["lora_dropout"] == 0.0
    assert cfg["peft_type"] == "LORA" and cfg["task_type"] == "CAUSAL_LM"


def test_tiny_adapter_loads_in_peft(tmp_path):
    """The file format check: PEFT loads the tiny adapter into a tiny randomly initialised Qwen3 (built from a
    config, nothing downloaded, no forward pass) and holds exactly the saved weights."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    from peft import PeftModel
    from peft.utils import get_peft_model_state_dict
    from transformers import AutoModelForCausalLM, Qwen3Config
    RA.build(TINY, tmp_path / "a", seed=7)
    model = AutoModelForCausalLM.from_config(Qwen3Config(vocab_size=128, max_position_embeddings=64, **TINY))
    pm = PeftModel.from_pretrained(model, str(tmp_path / "a"))
    from safetensors.numpy import load_file
    saved = load_file(str(tmp_path / "a" / "adapter_model.safetensors"))
    loaded = get_peft_model_state_dict(pm, save_embedding_layers=False)   # "auto" would compare the toy vocab
    assert set(loaded) == set(saved)                                        # with the hub config of the real base
    for k, v in saved.items():
        assert torch.equal(loaded[k].float(), torch.from_numpy(v)), k
    assert pm.peft_config["default"].r == 64 and pm.peft_config["default"].lora_alpha == 64
