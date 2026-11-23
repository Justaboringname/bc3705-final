"""Unit tests for the generation line: eval/engines.py, eval/generate.py, eval/k_rule.py, eval/measure_r.py and
eval/kaggle/ (protocol §5.2-5.5, §5.7-5.9, §5.11, §5.12, §8).

  python -m pytest -q eval/tests analysis/tests

No model runs and nothing is generated on MATH-500: the tests use FakeEngine (deterministic outputs from the
prompt hash and the seed), toy problems, DEV rows and a stand-in `vllm` module that only records how it is called.
Tests that read data/ skip without the gitignored folder; tests that need the pinned tokenizer skip offline.
"""
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import engines as E  # noqa: E402
from eval import generate as G  # noqa: E402
from eval import k_rule as K  # noqa: E402
from eval import measure_r as MR  # noqa: E402
from eval import prompts as PR  # noqa: E402

HAVE_DATA = (C.DATA / "raw" / "math500-test.jsonl").exists() and (C.DATA / "dev" / "DEV.jsonl").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="gitignored data/ not present")
INSTR = C.INSTR
SHA_A, SHA_B = "a" * 40, "b" * 40
VOLATILE = ("timestamp", "session_id")


def _load_script(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RS = _load_script("bc3705_run_session", "eval/kaggle/run_session.py")
D1 = _load_script("bc3705_day1_check", "eval/kaggle/day1_check.py")

# ---------------------------------------------------------------- toy fixtures


class ToyTok:
    """Passes the §3.2 step 3 assertions: <think> 151667, </think> 151668, "\\n\\n" 271, "\\n" 198, EOS 151643,
    <|vision_pad|> 151654; every other character is one id (1000 + code point)."""
    eos_token_id = C.EOS_ID
    SPECIAL = {"<think>": C.THINK_OPEN_ID, "</think>": C.THINK_CLOSE_ID, "\n\n": 271, "\n": 198}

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
                ids.append(1000 + ord(s[i]))
                i += 1
        return {"input_ids": ids}

    def convert_tokens_to_ids(self, t):
        return {"<|vision_pad|>": C.PAD_ID}[t]


PREFIXES = {e: f"Problem:\nExemplar {e}{INSTR}\n\nSolution:\nWorked {e}\n\n" for e in range(4)}


def toy_problems(n=7, dataset="dev"):
    return [C.Problem(dataset, i, f"u{i:03d}", f"What is {i}+{i}?", str(2 * i), C.gold_answer(dataset, str(2 * i)),
                      None if dataset == "dev" else 1 + i % 5, None if dataset == "dev" else "Algebra")
            for i in range(n)]


def make_plan(tmp_path, run_id="B0", samples=(0, 1, 2, 3), problems=None, gpu=0, n_gpus=1, dataset="dev",
              shard_size=50, mml=12288):
    run = C.get_run(run_id)
    probs = C.gpu_share(problems if problems is not None else toy_problems(dataset=dataset), gpu, n_gpus)
    ctx = PR.PromptContext(dataset, base_tok=ToyTok(), b0_prefixes=PREFIXES)
    student = run.group == "student"
    return G.Plan(run=run, dataset=dataset, gpu=gpu, n_gpus=n_gpus, k=len(samples), samples=list(samples),
                  problems=probs, ctx=ctx, max_model_len=mml,
                  out_path=C.raw_path(run_id, gpu, dataset, tmp_path), session_id="test-s1", eval_commit=SHA_A,
                  prereg_commit=SHA_B if dataset == "math500" else None,
                  adapter_path="/adapters/x" if student else None, adapter_sha256="c" * 64 if student else None,
                  shard_size=shard_size)


def fake_engine(plan, **kw):
    cfg = E.EngineConfig(group=plan.group, max_model_len=plan.max_model_len,
                         lora_dir="/adapters/x" if plan.group == "student" else None)
    return E.FakeEngine(cfg, ToyTok(), **kw)


def quiet(*a, **k):
    pass


def strip(rows):
    return {(r["unique_id"], r["sample_idx"]): {k: v for k, v in r.items() if k not in VOLATILE} for r in rows}

# ---------------------------------------------------------------- imports and engine config


def test_imports_do_not_load_vllm_or_torch():
    code = ("import sys; sys.path.insert(0, %r); import eval.engines, eval.generate, eval.k_rule, eval.measure_r; "
            "print(sorted(m for m in ('vllm', 'torch', 'peft') if m in sys.modules))" % str(ROOT))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_vllm_pin_is_read_from_requirements(tmp_path):
    assert E.vllm_pin() == "0.33.0"
    p = tmp_path / "req.txt"
    p.write_text("# comment\nmath-verify==0.9.0\n")
    with pytest.raises(ValueError):
        E.vllm_pin(p)


def test_engine_config_llm_kwargs():
    s = E.EngineConfig("student", 12288, lora_dir="/a").llm_kwargs()
    assert s == {"model": "Qwen/Qwen3-4B-Base", "revision": C.BASE_REVISION, "tokenizer_revision": C.BASE_REVISION,
                 "generation_config": "vllm", "dtype": "half", "max_model_len": 12288,
                 "enable_lora": True, "max_lora_rank": 64, "max_loras": 1}
    b0 = E.EngineConfig("B0", 12288).llm_kwargs()
    assert "enable_lora" not in b0 and "gpu_memory_utilization" not in b0
    ref = E.EngineConfig("Ref", 33582, enforce_eager=True, tensor_parallel_size=2).llm_kwargs()
    assert ref["model"] == "Qwen/Qwen3-4B" and ref["revision"] == ref["tokenizer_revision"] == C.REF_REVISION
    assert ref["gpu_memory_utilization"] == 0.95 and ref["enforce_eager"] and ref["tensor_parallel_size"] == 2
    lab = E.EngineConfig("B0", 12288, gpu_memory_utilization=0.88).llm_kwargs()     # B0-sel runs as group B0
    assert lab["gpu_memory_utilization"] == 0.88
    with pytest.raises(ValueError):
        E.EngineConfig("Ref", 33582, gpu_memory_utilization=0.88)    # Ref's value is fixed by §5.3
    with pytest.raises(ValueError):
        E.EngineConfig("B0", 12288, gpu_memory_utilization=0.3)
    fp32 = E.EngineConfig("B0", 12288, dtype="float32", pipeline_parallel_size=2)
    assert fp32.llm_kwargs()["dtype"] == "float32" and fp32.row_dtype == "float32"
    assert fp32.llm_kwargs()["pipeline_parallel_size"] == 2
    with pytest.raises(ValueError):
        E.EngineConfig("student", 12288)                     # students need an adapter
    with pytest.raises(ValueError):
        E.EngineConfig("B0", 12288, lora_dir="/a")           # and only students take one
    with pytest.raises(ValueError):
        E.EngineConfig("B0", 12288, dtype="bfloat16")        # T4: fp16 or fp32 only (§5.8)

# ---------------------------------------------------------------- the fake engine copies vLLM's output rules


def test_fake_engine_is_deterministic_and_vllm_shaped():
    eng = E.FakeEngine(E.EngineConfig("B0", 12288), ToyTok())
    kw = lambda j: C.sampling_kwargs("B0", j)
    reqs = [E.GenRequest(tuple(range(10 + i)), kw(j)) for i in range(40) for j in range(2)]
    a, b = eng.generate(reqs), eng.generate(reqs)
    assert [(o.text, o.token_ids) for o in a] == [(o.text, o.token_ids) for o in b]
    assert a[0].token_ids != a[1].token_ids                   # another seed, another output
    kinds = set()
    for o in a:
        assert o.finish_reason in ("stop", "length")
        if o.finish_reason == "length":
            assert len(o.token_ids) == 8192 and o.stop_reason is None
            kinds.add("length")
        elif o.stop_reason is None:                           # EOS: id kept in token_ids
            assert o.token_ids[-1] == C.EOS_ID
            kinds.add("eos")
        elif isinstance(o.stop_reason, str):                  # stop string: its tokens stay, text excludes it
            assert o.stop_reason == "\n\nProblem:" and tuple(o.token_ids[-2:]) == E.FAKE_STOP_STRING_IDS
            kinds.add("string")
    assert kinds == {"length", "eos", "string"}
    ref = E.FakeEngine(E.EngineConfig("Ref", 33010), eos_token_id=C.IM_END_ID)
    outs = ref.generate([E.GenRequest((1, 2, 3), C.sampling_kwargs("Ref", j)) for j in range(60)])
    assert {o.stop_reason for o in outs if o.finish_reason == "stop"} == {None, C.EOS_ID}   # 151645 EOS, 151643 id
    assert all(o.token_ids[-1] == C.IM_END_ID for o in outs if o.finish_reason == "stop" and o.stop_reason is None)


def test_fake_engine_caps_and_bad_requests():
    eng = E.FakeEngine(E.EngineConfig("B0z", 12288), ToyTok())
    (cap,) = eng.generate([E.GenRequest((1, 2), {"max_tokens": 4096, "ignore_eos": True})])
    assert len(cap.token_ids) == 4096 and cap.finish_reason == "length"
    reqs = MR.r_requests([PR.Prompt((5, 6, 7), "x", None, "t")], 33)
    assert all(len(o.token_ids) == 33 for o in eng.generate(reqs))
    small = E.FakeEngine(E.EngineConfig("B0z", 100), ToyTok())
    (o,) = small.generate([E.GenRequest(tuple(range(90)), {"max_tokens": 4096, "ignore_eos": True})])
    assert len(o.token_ids) == 10 and o.finish_reason == "length"      # stopped by max_model_len
    with pytest.raises(ValueError, match="n must be 1"):
        eng.generate([E.GenRequest((1,), {**C.sampling_kwargs("B0z", 0), "n": 4})])
    with pytest.raises(ValueError, match="unknown"):
        eng.generate([E.GenRequest((1,), {**C.sampling_kwargs("B0z", 0), "best_of": 2})])


def test_strip_final_stop():
    s = G.strip_final_stop
    assert s([5, 6, C.EOS_ID], "stop", [C.EOS_ID], C.EOS_ID) == [5, 6]
    assert s([5, 6, C.EOS_ID], "stop", [C.IM_END_ID, C.EOS_ID], C.IM_END_ID) == [5, 6]     # Ref: stop id 151643
    assert s([5, 6, C.IM_END_ID], "stop", [C.IM_END_ID, C.EOS_ID], C.IM_END_ID) == [5, 6]  # Ref: EOS 151645
    assert s([5, 6, 1001, 1002], "stop", [C.EOS_ID], C.EOS_ID) == [5, 6, 1001, 1002]      # stop string: kept
    assert s([5, 6, C.EOS_ID], "length", [C.EOS_ID], C.EOS_ID) == [5, 6, C.EOS_ID]        # only on "stop"
    assert s([], "stop", [C.EOS_ID], C.EOS_ID) == []

# ---------------------------------------------------------------- rows: schema, seeds, exemplar sets


def test_rows_schema_seeds_and_exemplar_sets(tmp_path):
    plan = make_plan(tmp_path, "B0", samples=range(8))
    eng = fake_engine(plan)
    res = G.generate_run(plan, eng, log=quiet)
    rows = C.read_jsonl(plan.out_path)
    assert res["written"] == len(rows) == 7 * 8 and res["skipped"] == 0
    by_prompt = {}
    for r in rows:
        assert C.validate_row(r, "raw") == [] and tuple(r) == C.RAW_FIELDS
        j = r["sample_idx"]
        p = next(p for p in plan.problems if p.unique_id == r["unique_id"])
        pr = PR.build_prompt("B0", p, j, plan.ctx)
        assert r["sample_seed"] == j and r["exemplar_set"] == j % 4 == pr.exemplar_set
        assert pr.text.startswith(PREFIXES[j % 4]) and r["prompt_sha256"] == pr.sha256
        assert r["n_prompt_tokens"] == len(pr.token_ids) and r["n_gen_tokens"] == len(r["output_token_ids"])
        assert (r["engine"], r["dtype"], r["gpu"], r["part"]) == ("fake", "none", "none", 0)
        assert (r["max_tokens"], r["max_model_len"], r["model_sha"]) == (8192, 12288, C.BASE_REVISION)
        assert (r["temperature"], r["top_p"], r["top_k"], r["min_p"]) == (0.6, 0.95, 20, 0.0)
        assert r["adapter_path"] is None and r["prereg_commit"] is None and r["eval_commit"] == SHA_A
        if r["finish_reason"] == "stop" and not isinstance(r["stop_reason"], str):
            assert not r["output_token_ids"] or r["output_token_ids"][-1] != C.EOS_ID
        by_prompt[(pr.token_ids, j)] = r
    for req in eng.seen:                                       # one request per (problem, j), n = 1, seed j
        assert req.sampling == C.sampling_kwargs("B0", req.sampling["seed"])
        assert (req.prompt_ids, req.sampling["seed"]) in by_prompt
    assert len(eng.seen) == len(rows)
    first = rows[:8]                                           # rows in (dataset index, j) order
    assert [r["sample_idx"] for r in first] == list(range(8)) and {r["unique_id"] for r in first} == {"u000"}


def test_rows_of_template_groups_and_students(tmp_path):
    for run_id in ("B0z", "N1k-s0"):
        plan = make_plan(tmp_path / run_id, run_id, samples=range(2))
        G.generate_run(plan, fake_engine(plan), log=quiet)
        rows = C.read_jsonl(plan.out_path)
        assert all(C.validate_row(r, "raw") == [] and r["exemplar_set"] is None for r in rows)
        assert len({r["prompt_sha256"] for r in rows}) == len(plan.problems)    # same prompt for every j
    assert {r["adapter_sha256"] for r in rows} == {"c" * 64} and rows[0]["group"] == "student"


def test_make_row_refuses_other_finish_reasons(tmp_path):
    plan = make_plan(tmp_path, "B0z", samples=[0])
    eng = fake_engine(plan)
    p = plan.problems[0]
    pr = PR.build_prompt("B0z", p, 0, plan.ctx)
    for reason in ("abort", "error", "repetition", None):
        with pytest.raises(ValueError, match="finish_reason"):
            G.make_row(G.settings(plan, eng), p, 0, pr, E.GenOutput("x", [1, 2], reason, None), C.EOS_ID)

# ---------------------------------------------------------------- resume (§5.11)


def test_resume_skips_finished_pairs_and_reproduces_the_rows(tmp_path):
    full = make_plan(tmp_path / "a", "B0", samples=range(4), shard_size=3)
    G.generate_run(full, fake_engine(full), log=quiet)
    want = strip(C.read_jsonl(full.out_path))

    plan = make_plan(tmp_path / "b", "B0", samples=range(4), shard_size=3)
    with pytest.raises(RuntimeError, match="simulated crash"):
        G.generate_run(plan, fake_engine(plan, crash_after_calls=1), log=quiet)
    assert len(C.read_jsonl(plan.out_path)) == 12               # one shard of 3 problems x 4 samples survived
    data = plan.out_path.read_bytes()                            # a write torn in the middle of the shard's last row
    plan.out_path.write_bytes(data[:-40])
    eng = fake_engine(plan)
    res = G.generate_run(plan, eng, log=quiet)
    rows = C.read_jsonl(plan.out_path)
    assert res["torn_bytes_cut"] > 0 and res["skipped"] == 11 and res["written"] == len(want) - 11
    assert len(eng.seen) == len(want) - 11                       # only the missing pairs were generated
    assert C.check_complete(rows, [p.unique_id for p in plan.problems], range(4)) == []
    assert strip(rows) == want
    again = fake_engine(plan)
    assert G.generate_run(plan, again, log=quiet)["written"] == 0 and again.calls == 0


def test_resume_refuses_mixed_files(tmp_path):
    plan = make_plan(tmp_path, "B0z", samples=range(2))
    G.generate_run(plan, fake_engine(plan), log=quiet)
    other = make_plan(tmp_path, "B0z", samples=range(2), mml=12000)
    with pytest.raises(ValueError, match="max_model_len"):
        G.generate_run(other, fake_engine(other), log=quiet)
    rows = C.read_jsonl(plan.out_path)
    C.write_jsonl(plan.out_path, rows + [{**rows[0], "run_id": "B0"}])
    with pytest.raises(ValueError, match="holds a row of B0"):
        G.generate_run(plan, fake_engine(plan), log=quiet)
    C.write_jsonl(plan.out_path, rows + [rows[0]])
    with pytest.raises(ValueError, match="duplicate"):
        G.generate_run(plan, fake_engine(plan), log=quiet)

# ---------------------------------------------------------------- parity split and first k' samples


def test_parity_split_covers_every_problem_once(tmp_path):
    probs = toy_problems(11)
    parts = [make_plan(tmp_path, "B0", samples=range(2), problems=probs, gpu=g, n_gpus=2) for g in (0, 1)]
    for p in parts:
        G.generate_run(p, fake_engine(p), log=quiet)
    ids = [{r["unique_id"] for r in C.read_jsonl(p.out_path)} for p in parts]
    assert not ids[0] & ids[1] and ids[0] | ids[1] == {p.unique_id for p in probs}
    assert all(int(u[1:]) % 2 == g for g, s in enumerate(ids) for u in s)
    rows = C.read_raw("B0", "dev", tmp_path)
    assert len(rows) == 22 and C.check_complete(rows, [p.unique_id for p in probs], range(2)) == []
    assert {r["part"] for r in C.read_jsonl(parts[1].out_path)} == {1}


@pytest.mark.parametrize("k,k_small", [(8, 2), (8, 4), (4, 1)])
def test_first_k_prime_samples_of_a_k_run_equal_a_k_prime_run(tmp_path, k, k_small):
    big = make_plan(tmp_path / "big", "B0", samples=range(k), shard_size=2)
    small = make_plan(tmp_path / "small", "B0", samples=range(k_small), shard_size=5)
    for p in (big, small):
        G.generate_run(p, fake_engine(p), log=quiet)
    restricted = {key: v for key, v in strip(C.read_jsonl(big.out_path)).items() if key[1] < k_small}
    assert restricted == strip(C.read_jsonl(small.out_path))

# ---------------------------------------------------------------- guards


def args(*extra):
    return G.build_parser().parse_args(["--gpu", "0", "--session-id", "s1", *extra])


@pytest.mark.parametrize("argv,match", [
    (["--run", "B0", "--dataset", "math500", "--k", "4", "--backend", "fake", "--prereg-commit", SHA_B], "debug backend"),
    (["--run", "B0", "--dataset", "math500", "--k", "4", "--backend", "hf-debug", "--prereg-commit", SHA_B], "debug backend"),
    (["--run", "B0", "--dataset", "math500", "--k", "4"], "prereg-commit"),
    (["--run", "B0", "--dataset", "math500", "--k", "4", "--prereg-commit", "abc"], "prereg-commit"),
    (["--run", "Ref@8k", "--dataset", "math500", "--k", "1", "--prereg-commit", SHA_B], "never generated"),
    (["--run", "Q17-N300", "--dataset", "dev", "--k", "1"], "not supported"),
    (["--run", "B0-anchor-s1", "--dataset", "dev", "--k", "4"], "MATH-500 only"),
    (["--run", "N1k-s0-rerun", "--dataset", "dev", "--k", "4"], "MATH-500 only"),
    (["--run", "B0-anchor-s2", "--dataset", "math500", "--k", "4", "--prereg-commit", SHA_B], "its session"),
    (["--run", "Ref", "--dataset", "dev", "--k", "4"], "k = 1"),
    (["--run", "B0m", "--dataset", "dev", "--k", "2"], "k = 1"),
    (["--run", "B0", "--dataset", "dev", "--k", "3"], "k must be one of"),
    (["--run", "B0", "--dataset", "dev", "--k", "4", "--debug-skip-checklist"], "debug backends on DEV"),
    (["--run", "Ref", "--dataset", "dev", "--k", "1", "--tensor-parallel-size", "2"], "--n-gpus 1"),
    (["--run", "N1k-s0", "--dataset", "dev", "--k", "4", "--eval-commit", SHA_A], "--adapter-dir"),
    (["--run", "B0", "--dataset", "dev", "--k", "4", "--eval-commit", SHA_A, "--adapter-dir", "/x"], "no adapter"),
    (["--run", "B0", "--dataset", "dev", "--k", "4", "--eval-commit", "123"], "--eval-commit"),
    (["--run", "GSM8K-B0", "--dataset", "dev", "--k", "1"], "GSM8K"),
])
def test_guards_stop_before_anything_loads(argv, match):
    with pytest.raises(ValueError, match=match):
        G.prepare(args(*argv))


def test_bad_session_id_is_refused():
    with pytest.raises(ValueError, match="session-id"):
        G.prepare(G.build_parser().parse_args(["--run", "B0", "--dataset", "dev", "--gpu", "0", "--k", "4",
                                               "--session-id", "bad id"]))


def test_main_turns_guard_failures_into_exit(tmp_path):
    with pytest.raises(SystemExit, match="debug backend"):
        G.main(["--run", "B0", "--dataset", "math500", "--gpu", "0", "--k", "4", "--session-id", "s1",
                "--backend", "fake", "--prereg-commit", SHA_B, "--results-root", str(tmp_path)])
    rec = json.loads((tmp_path / "sessions" / "s1.json").read_text())["records"][0]
    assert rec["status"] == "failed" and "debug backend" in rec["error"]


def test_engines_refuse_math500_before_loading():
    cfg = E.EngineConfig("B0", 12288)
    with pytest.raises(ValueError, match="DEV harness debugging only"):
        E.HfDebugEngine(cfg, dataset="math500")
    for backend in ("fake", "hf-debug"):
        with pytest.raises(ValueError, match="debug backend"):
            E.make_engine(backend, cfg, dataset="math500")


def test_subset_rules():
    dev = toy_problems(10)
    assert [p.index for p in G.select_problems(C.get_run("B0"), "dev", dev, "first:3")] == [0, 1, 2]
    with pytest.raises(ValueError, match="DEV only"):
        G.select_problems(C.get_run("B0"), "math500", toy_problems(10, "math500"), "first:3")
    with pytest.raises(ValueError, match="math250"):
        G.select_problems(C.get_run("B0"), "dev", dev, "math250")
    with pytest.raises(ValueError, match="anchor-100"):
        G.select_problems(C.get_run("N1k-s0-rerun"), "math500", toy_problems(10, "math500"), "math250")
    for bad in ("first:0", "first:x", "half"):
        with pytest.raises(ValueError):
            G.parse_subset(bad)


def math500_like():
    return [C.Problem("math500", i, f"test/x/{i}.json", f"P{i}", "1", "$1$", 1 + i % 5, "Algebra") for i in range(500)]


def test_anchor_guard(tmp_path):
    probs = math500_like()
    sel = G.select_problems(C.get_run("B0-anchor-s1"), "math500", probs, "all")
    assert [p.unique_id for p in sel] == sorted(C.anchor_ids(probs), key=lambda u: int(u.split("/")[2][:-5]))
    assert len(G.check_anchor(tmp_path, "s1", probs, 0, 2)) == 1                  # nothing generated yet
    share = G.anchor_share(probs, 0, 2)
    C.append_jsonl(C.raw_path("B0-anchor-s1", 0, "math500", tmp_path),
                   [{"unique_id": p.unique_id, "sample_idx": 0} for p in share[:-1]])
    assert "missing" in G.check_anchor(tmp_path, "s1", probs, 0, 2)[0]
    C.append_jsonl(C.raw_path("B0-anchor-s1", 0, "math500", tmp_path), [{"unique_id": share[-1].unique_id,
                                                                        "sample_idx": 0}])
    assert G.check_anchor(tmp_path, "s1", probs, 0, 2) == []
    assert G.check_anchor(tmp_path, "s1", probs, 1, 2) != []                      # the other half is missing
    assert G.check_anchor(tmp_path, "s2", probs, 0, 2) != []                      # and so is another session
    assert len(share) + len(G.anchor_share(probs, 1, 2)) == 100


def test_anchor_made_by_two_processes_serves_a_one_process_step(tmp_path):
    """Review finding: an anchor generated by two processes, then Ref with --tensor-parallel-size 2 --n-gpus 1 in the
    same session. The anchor counts as complete over both part files, and re-running the anchor with --n-gpus 1
    writes nothing, so no key ends up in two part files."""
    probs = math500_like()
    halves = [G.anchor_share(probs, g, 2) for g in (0, 1)]
    for g, half in enumerate(halves):
        C.append_jsonl(C.raw_path("B0-anchor-s1", g, "math500", tmp_path),
                       [{"unique_id": p.unique_id, "sample_idx": 0} for p in half])
    assert G.check_anchor(tmp_path, "s1", probs, 0, 1) == []                      # was: "55 of 100 ... missing"
    toy = toy_problems(10, "math500")
    for g in (0, 1):                                                             # an anchor-like run, two processes
        plan = make_plan(tmp_path / "gen", "B0-anchor-s1", samples=[0], problems=toy, gpu=g, n_gpus=2,
                         dataset="math500")
        G.generate_run(plan, fake_engine(plan), log=quiet)
    one = make_plan(tmp_path / "gen", "B0-anchor-s1", samples=[0], problems=toy, gpu=0, n_gpus=1, dataset="math500")
    eng = fake_engine(one)
    res = G.generate_run(one, eng, log=quiet)
    assert res["written"] == 0 and eng.calls == 0 and res["skipped"] == 10
    rows = C.read_raw("B0-anchor-s1", "math500", tmp_path / "gen")
    assert len(rows) == 10 and C.check_complete(rows, [p.unique_id for p in toy], [0]) == []


ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")


def write_adapter(ad: Path, **cfg_over) -> str:
    """A toy adapter directory: fake weights and the adapter_config.json of make_random_adapter (the week-1 parity
    adapter), with fields overridden. Returns the sha256 of the weights file."""
    MRA = pytest.importorskip("eval.make_random_adapter")
    ad.mkdir(parents=True, exist_ok=True)
    (ad / "adapter_model.safetensors").write_bytes(b"weights")
    (ad / "adapter_config.json").write_text(json.dumps({**MRA.adapter_config(), **cfg_over}))
    return C.sha256_file(ad / "adapter_model.safetensors")


def test_adapter_sha256_is_checked_against_the_run_config(tmp_path):
    ad = tmp_path / "adapter"
    sha = write_adapter(ad)
    cfg = tmp_path / "configs" / "runs"
    cfg.mkdir(parents=True)
    (cfg / "N1k-s0.yaml").write_text(f"adapter:\n  sha256: {sha}\n  epoch_sha256: {{1: {'1' * 64}}}\n")
    path, got, info = G.check_adapter(C.get_run("N1k-s0"), str(ad), tmp_path)
    assert (path, got) == (str(ad), sha)
    assert [f for f, _ in info["files"]] == sorted(ADAPTER_FILES) and not info["config_sha256_in_run_config"]
    assert info["config_sha256"] == C.sha256_file(ad / "adapter_config.json")
    assert G.check_adapter(C.get_run("N1k-s0-rerun"), str(ad), tmp_path)[1] == sha  # same config, same adapter
    with pytest.raises(ValueError, match="item 7"):
        G.check_adapter(C.get_run("N1k-ep1"), str(ad), tmp_path)                   # epoch adapter differs
    with pytest.raises(ValueError, match="not found"):
        G.check_adapter(C.get_run("N1k-s0"), str(tmp_path), tmp_path)
    (cfg / "N300-s0.yaml").write_text("run: {}\n")                             # adapter block not filled yet
    with pytest.raises(ValueError, match="no adapter sha256"):
        G.check_adapter(C.get_run("N300-s0"), str(ad), tmp_path)


@pytest.mark.parametrize("over,match", [
    ({"lora_alpha": 16}, "lora_alpha"),                    # review finding: 4x smaller scaling, same weights sha256
    ({"lora_alpha": 64.0, "r": 32}, "r = 32"),
    ({"use_rslora": True}, "use_rslora"),                  # alpha / sqrt(r) in vLLM
    ({"rank_pattern": {"q_proj": 8}}, "rank_pattern"),
    ({"alpha_pattern": {"q_proj": 8}}, "alpha_pattern"),
    ({"target_modules": ["q_proj", "v_proj"]}, "target_modules"),
    ({"target_modules": "q_proj|v_proj"}, "target_modules"),
    ({"base_model_name_or_path": "unsloth/Qwen3-4B-Base"}, "base_model_name_or_path"),
    ({"use_dora": True}, "use_dora"),
    ({"bias": "all"}, "bias"),
    ({"modules_to_save": ["lm_head"]}, "modules_to_save"),
])
def test_adapter_config_fields_that_change_the_served_model_are_checked(tmp_path, over, match):
    """The same adapter_model.safetensors with another adapter_config.json is another model in vLLM 0.33.0
    (vllm/lora/peft_helper.py), so item 7 checks the config's values too."""
    ad = tmp_path / "adapter"
    sha = write_adapter(ad, **over)
    (tmp_path / "configs" / "runs").mkdir(parents=True)
    (tmp_path / "configs" / "runs" / "N1k-s0.yaml").write_text(f"adapter:\n  sha256: {sha}\n")
    assert G.adapter_file_sha256(ad) == sha                                     # the weights alone cannot tell
    with pytest.raises(ValueError, match=match):
        G.check_adapter(C.get_run("N1k-s0"), str(ad), tmp_path)


def test_random_parity_adapter_config_passes_and_config_sha_is_checked(tmp_path):
    MRA = pytest.importorskip("eval.make_random_adapter")
    assert G.adapter_config_errors(MRA.adapter_config()) == []
    ad = tmp_path / "adapter"
    write_adapter(ad)
    block = G.adapter_block_text(ad, {1: ad})                                   # the helper for the run config
    assert block.startswith("adapter:\n  sha256: ") and "config_sha256: " in block and "epoch_sha256: {1: " in block
    (tmp_path / "configs" / "runs").mkdir(parents=True)
    (tmp_path / "configs" / "runs" / "N1k-s0.yaml").write_text(block)
    assert G.check_adapter(C.get_run("N1k-s0"), str(ad), tmp_path)[2]["config_sha256_in_run_config"]
    assert G.check_adapter(C.get_run("N1k-ep1"), str(ad), tmp_path)[2]["config_sha256_in_run_config"]
    cfg = json.loads((ad / "adapter_config.json").read_text())
    (ad / "adapter_config.json").write_text(json.dumps({**cfg, "inference_mode": False}))   # values still fine
    with pytest.raises(ValueError, match="adapter_config.json: sha256"):
        G.check_adapter(C.get_run("N1k-s0"), str(ad), tmp_path)
    with pytest.raises(SystemExit, match="lora_alpha"):
        (ad / "adapter_config.json").write_text(json.dumps({**cfg, "lora_alpha": 1}))
        G.main(["adapter-block", "--adapter-dir", str(ad)])


def test_gate_record_for_students_on_math500(tmp_path):
    """§5.3 / §5.8: the parity test and dtype repeat with the N1k-s0 adapter come before any student on MATH-500."""
    sha = "d" * 64
    rec = tmp_path / "parity.json"
    good = {"kind": "parity", "adapter_sha256": sha, "parity": {"pass": True},
            "rule_5_8a": {"side": "a", "nonfinite": 0, "fallback_triggered": False}}
    with pytest.raises(ValueError, match="--gate-record"):
        G.check_gate_record(None, sha, "float16")
    for doc, match in [({**good, "kind": "compare"}, "not a parity summary"),
                       ({**good, "parity": {"pass": False}}, "did not pass"),
                       ({**good, "adapter_sha256": "e" * 64}, "not N1k-s0's"),
                       ({**good, "rule_5_8a": {"fallback_triggered": True}}, "rule \\(a\\) fired")]:
        rec.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match=match):
            G.check_gate_record(rec, sha, "float16")
    assert G.check_gate_record(rec, sha, "float32")["parity_pass"]              # the fp32 fallback may go on
    rec.write_text(json.dumps(good))
    out = G.check_gate_record(rec, sha, "float16")
    assert out["sha256"] == C.sha256_file(rec) and out["adapter_sha256"] == sha


def test_prereg_guard_needs_the_predictions_file(tmp_path, monkeypatch):
    """Guard (i), review finding: any 40-hex sha used to pass. Now the checkout must hold the dated predictions file
    of the pre-registration commit (and, with git, the commit must contain it, see test_common)."""
    argv = ["--run", "B0", "--dataset", "math500", "--k", "4", "--prereg-commit", SHA_B, "--eval-commit", SHA_A,
            "--repo-root", str(tmp_path), "--data-root", str(tmp_path / "no-data")]
    with pytest.raises(ValueError, match="distillation.md"):
        G.prepare(args(*argv))
    (tmp_path / "predictions").mkdir()
    (tmp_path / "predictions" / "2026-11-13-distillation.md").write_text("P1-P5\n")
    # past guard (i): deviation 4's gate stops MATH-500 under a proposed manifest. The committed manifest has been
    # "adopted" since 2026-11-22, so the test makes its own proposed copy.
    proposed = tmp_path / "think_tie-proposed.json"
    proposed.write_text(json.dumps({**json.loads(C.THINK_TIE.read_text()), "status": "proposed"}))
    monkeypatch.setattr(C, "THINK_TIE", proposed)
    with pytest.raises(ValueError, match="still 'proposed'"):
        G.prepare(args(*argv))
    monkeypatch.setattr(C, "check_think_tie_for", lambda dataset, **kw: {"status": "adopted"})
    with pytest.raises(FileNotFoundError):                    # past both: it stops only at the missing data file
        G.prepare(args(*argv))
    assert C.check_prereg(SHA_B, tmp_path)["git"].startswith("not checked")      # a Kaggle copy without .git


def test_main_refuses_a_debug_engine_on_math500(tmp_path, monkeypatch):
    """Guard (iii) on the engine that actually runs: an injected engine factory used to bypass the --backend check."""
    plan = make_plan(tmp_path, "B0", samples=[0], dataset="math500")
    probes = {"dev_problem": toy_problems(1)[0], "first_prompt": PR.build_prompt("B0", plan.problems[0], 0, plan.ctx),
              "cap_prompt": PR.build_prompt("B0z", plan.problems[0], 0, plan.ctx)}
    monkeypatch.setattr(G, "prepare", lambda a, **kw: (plan, {}, probes))
    with pytest.raises(SystemExit, match="not the real engine"):
        G.main(["--run", "B0", "--dataset", "math500", "--gpu", "0", "--k", "1", "--session-id", "s1", "--n-gpus", "1",
                "--prereg-commit", SHA_B, "--results-root", str(tmp_path)],
               extract_runner=lambda: {"ok": True}, engine_factory=lambda cfg: fake_engine(plan))
    assert not plan.out_path.exists()


def _n1k_rows(probs, session, **over):
    base = {"run_id": "N1k-s0", "sample_idx": 0, "session_id": session, "adapter_sha256": "c" * 64,
            "dtype": "float16", "max_model_len": 12288, "model_sha": C.BASE_REVISION, "max_tokens": 8192,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "engine": "vllm==0.33.0",
            "logit_bias_sha256": C.logit_bias_sha256_for("student")}
    return [{**base, "unique_id": u, **over} for u in C.anchor_ids(probs)]


def test_byte_identity_rerun_needs_a_fresh_session_and_the_same_settings(tmp_path):
    """§5.9, review finding: a re-run from N1k-s0's own session, or with another dtype, was accepted."""
    probs = math500_like()
    with pytest.raises(ValueError, match="must be in"):
        G.check_rerun_plan(tmp_path, "s2", "c" * 64, "half", 12288, probs)
    C.append_jsonl(C.raw_path("N1k-s0", 0, "math500", tmp_path), _n1k_rows(probs, "s1"))
    with pytest.raises(ValueError, match="fresh session"):
        G.check_rerun_plan(tmp_path, "s1", "c" * 64, "half", 12288, probs)
    with pytest.raises(ValueError, match="dtype"):
        G.check_rerun_plan(tmp_path, "s2", "c" * 64, "float32", 12288, probs)
    with pytest.raises(ValueError, match="adapter_sha256"):
        G.check_rerun_plan(tmp_path, "s2", "f" * 64, "half", 12288, probs)
    info = G.check_rerun_plan(tmp_path, "s2", "c" * 64, "half", 12288, probs)
    assert info == {"original_sessions": ["s1"], "original_engines": ["vllm==0.33.0"]}
    G.rerun_engine_check(info, "vllm==0.33.0")
    with pytest.raises(ValueError, match="identical|generated with"):
        G.rerun_engine_check(info, "vllm==0.34.0")
    orig = _n1k_rows(probs, "s1")
    same = [{**r, "run_id": "N1k-s0-rerun"} for r in orig]
    assert any("fresh session" in e for e in C.rerun_problems(same, orig))
    other = [{**r, "run_id": "N1k-s0-rerun", "session_id": "s2", "dtype": "float32"} for r in orig]
    assert C.rerun_problems(other, orig) == ["settings differ from N1k-s0 in ['dtype']"]
    assert C.rerun_problems([{**r, "session_id": "s2"} for r in same], orig) == []


def test_fp16_outputs_are_archived_before_the_fp32_regeneration(tmp_path):
    """§5.8 fallback, review finding: raw files were keyed by run and part only, so the fp32 re-generation stopped on
    the fp16 rows. archive-fp16 moves them (never deletes) to results/raw/fp16/raw/, readable as a results root."""
    raw = lambda run, part, dtype, n=2: C.append_jsonl(C.raw_path(run, part, "math500", tmp_path),   # noqa: E731
                                                       [{"run_id": run, "unique_id": f"u{i}", "sample_idx": 0,
                                                         "dtype": dtype} for i in range(n)])
    raw("B0", 0, "float16")
    raw("B0", 1, "float16")
    raw("B0z", 0, "float32")
    C.append_jsonl(C.raw_path("B0", 0, "dev", tmp_path), [{"dtype": "float16"}])
    moved = G.archive_fp16(tmp_path)
    assert sorted(Path(s).name for s, _ in moved) == ["B0.part-0.jsonl", "B0.part-1.jsonl"]
    assert C.raw_paths("B0", "math500", tmp_path) == [] and len(C.raw_paths("B0z", "math500", tmp_path)) == 1
    assert len(C.read_raw("B0", "math500", G.fp16_archive_root(tmp_path))) == 4
    assert C.raw_path("B0", 0, "dev", tmp_path).exists()                        # DEV is not touched
    raw("B0", 0, "float16")
    with pytest.raises(ValueError, match="exists already"):
        G.archive_fp16(tmp_path)
    C.append_jsonl(C.raw_path("C1k-s0", 0, "math500", tmp_path), [{"dtype": "float16"}, {"dtype": "float32"}])
    with pytest.raises(ValueError, match="mixed|dtypes"):
        G.archive_fp16(tmp_path, ["C1k-s0"])
    assert C.raw_path("B0", 0, "math500", tmp_path).exists()                    # nothing moved on a refusal

# ---------------------------------------------------------------- §5.12 checklist pieces


def test_checklist_pieces_with_the_fake_engine(tmp_path):
    plan = make_plan(tmp_path, "B0", samples=range(4))
    eng = fake_engine(plan)
    p0 = plan.problems[0]
    first = PR.build_prompt("B0", p0, 0, plan.ctx)
    assert G.check_engine_tokenizer("B0", eng.get_tokenizer(), p0, first)["ok"]
    bad = ToyTok()
    bad.eos_token_id = 0
    assert not G.check_engine_tokenizer("B0", bad, p0, first)["ok"]
    wrong = PR.Prompt(first.token_ids[:-1], "x", 0, first.text)
    assert not G.check_engine_tokenizer("B0", eng.get_tokenizer(), p0, wrong)["ok"]
    cap = G.output_cap_check(eng, PR.build_prompt("B0z", p0, 0, plan.ctx).token_ids)
    assert cap == {"ok": True, "n_tokens": 4096, "finish_reason": "length", "override_lines": []}
    s = G.sampling_check(eng, "B0", list(range(4)), 12288)
    assert s["ok"] and s["stop"] == ["\n\nProblem:"] and s["stop_token_ids"] == [C.EOS_ID]
    assert not G.sampling_check(eng, "B0", [0], 8000)["ok"]
    assert G.kv_check(eng)["ok"]
    assert G.checklist_failures({"a": {"ok": True}, "b": {"ok": False, "detail": "x"}}) == ["b: x"]


def test_extract_tests_runner_reports_missing_file(tmp_path):
    res = G.run_extract_tests(tmp_path)
    assert res["ok"] is False and "missing" in res["detail"]

# ---------------------------------------------------------------- health numbers and the §5.8 rule


def test_health_numbers_and_fp16_rule():
    rows = [{"n_gen_tokens": 3, "finish_reason": "stop", "output_token_ids": [1, 0, 2]},
            {"n_gen_tokens": 60, "finish_reason": "length", "output_token_ids": [5] + [0] * 50 + [0] * 9},
            {"n_gen_tokens": 51, "finish_reason": "stop", "output_token_ids": [0] * 49 + [3, 0]}]
    h = G.health_numbers(rows)
    assert h["n_outputs"] == 3 and h["hit_limit_rate"] == pytest.approx(1 / 3)
    assert h["n_gen_tokens"] == {"mean": pytest.approx(38.0), "median": 51, "max": 60}
    assert h["zero_run_outputs"] == 1 and h["longest_zero_run"] == 59
    assert G.fp16_rule("N1k-s0", "math500", h)["triggered"] is True
    assert G.fp16_rule("N1k-s0", "math500", {**h, "zero_run_outputs": 0})["triggered"] is False
    assert G.fp16_rule("N1k-s0", "dev", h) is None and G.fp16_rule("C1k-s0", "math500", h) is None
    assert G.max_zero_run([]) == 0 and G.health_numbers([])["hit_limit_rate"] is None


def test_byte_identity_share():
    orig = [{"unique_id": u, "sample_idx": j, "output_token_ids": [1, j], "output_text": f"t{j}", "session_id": "s1"}
            for u in ("a", "b", "c") for j in range(2)]
    rerun = [{"unique_id": "a", "sample_idx": 0, "output_token_ids": [1, 0], "output_text": "t0"},
             {"unique_id": "b", "sample_idx": 0, "output_token_ids": [1, 9], "output_text": "t0"},
             {"unique_id": "c", "sample_idx": 0, "output_token_ids": [1, 0], "output_text": "other"}]
    rep = G.byte_identity([{**r, "session_id": "s2"} for r in rerun], orig)
    assert rep == {"n": 3, "missing_original": [], "identical": 1, "share_identical": pytest.approx(1 / 3),
                   "identical_ids_only": 2, "comparable": True, "not_comparable_because": []}
    same = G.byte_identity([{**r, "session_id": "s1"} for r in rerun] +
                           [{"unique_id": "d", "sample_idx": 0, "output_token_ids": [], "output_text": "",
                             "session_id": "s2"}], orig)
    assert same["missing_original"] == ["d"] and not same["comparable"]          # labelled, not a §5.9 re-run
    assert any("fresh session" in e for e in same["not_comparable_because"])


def test_byte_identity_waits_for_the_single_pass(tmp_path):
    with pytest.raises(SystemExit, match="single scoring pass"):
        G.main(["byte-identity", "--results-root", str(tmp_path)])

# ---------------------------------------------------------------- session files


def test_session_file_is_shared_safely_by_two_processes(tmp_path):
    code = ("import sys; sys.path.insert(0, %r); from eval import generate as G\n"
            "for i in range(25): G.append_session_record(%r, 'sess', {'part': int(sys.argv[1]), 'i': i})"
            % (str(ROOT), str(tmp_path)))
    procs = [subprocess.Popen([sys.executable, "-c", code, str(g)]) for g in (0, 1)]
    assert [p.wait() for p in procs] == [0, 0]
    doc = json.loads((tmp_path / "sessions" / "sess.json").read_text())
    assert doc["session_id"] == "sess" and len(doc["records"]) == 50
    assert sorted((r["part"], r["i"]) for r in doc["records"]) == [(g, i) for g in (0, 1) for i in range(25)]
    with pytest.raises(ValueError):
        G.session_file(tmp_path, "../escape")


def test_environment_info_keeps_no_secrets(monkeypatch):
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Batch")
    monkeypatch.setenv("KAGGLE_USER_SECRETS_TOKEN", "do-not-log")
    env = G.environment_info(freeze=False)
    assert env["kaggle_env"].get("KAGGLE_KERNEL_RUN_TYPE") == "Batch"
    assert "KAGGLE_USER_SECRETS_TOKEN" not in env["kaggle_env"]

# ---------------------------------------------------------------- the vLLM engine's wiring, with a stand-in module


@pytest.fixture
def fake_vllm(monkeypatch):
    """A stand-in `vllm` (and `torch`) that records how VllmEngine calls it. Not vLLM: it only checks the wiring."""
    calls = {}

    class SamplingParams:
        def __init__(self, **kw):
            calls.setdefault("sampling", []).append(kw)
            for k in E.SAMPLING_KEYS:
                setattr(self, k, kw.get(k, {"n": 1}.get(k)))
            # as vllm/sampling_params.py L577-585 (v0.33.0): None -> [], a str -> [str], ids de-duplicated
            self.stop = [] if self.stop is None else [self.stop] if isinstance(self.stop, str) else self.stop
            self.stop_token_ids = list(dict.fromkeys(self.stop_token_ids or []))

    class LLM:
        def __init__(self, **kw):
            calls["llm"] = kw
            print("INFO 11-20 10:00:00 [kv_cache_utils.py:1147] GPU KV cache size: 36,000 tokens, "
                  "Maximum concurrency for 12,288 tokens per request: 2.93x")
            cc = types.SimpleNamespace(kv_cache_size_tokens=36000, kv_cache_max_concurrency=2.93)
            mc = types.SimpleNamespace(max_model_len=kw["max_model_len"] - calls.get("shrink", 0))
            self.llm_engine = types.SimpleNamespace(model_config=mc, vllm_config=types.SimpleNamespace(cache_config=cc))

        def get_tokenizer(self):
            return ToyTok()

        def generate(self, prompts, params, use_tqdm=True, lora_request=None):
            calls["generate"] = (prompts, params, lora_request)
            out = lambda i: types.SimpleNamespace(text=f"t{i}", token_ids=(7, 8, C.EOS_ID), finish_reason="stop",
                                                  stop_reason=None)
            return [types.SimpleNamespace(request_id=str(i), outputs=[out(i)]) for i in range(len(prompts))]

    vllm = types.ModuleType("vllm")
    vllm.__version__ = "0.33.0"
    vllm.LLM, vllm.SamplingParams = LLM, SamplingParams
    vllm.TokensPrompt = lambda **kw: dict(kw)
    lora_mod = types.ModuleType("vllm.lora.request")
    lora_mod.LoRARequest = lambda name, i, path: ("lora", name, i, path)
    torch = types.ModuleType("torch")
    torch.__version__ = "stand-in"
    torch.version = types.SimpleNamespace(cuda="12.9")
    torch.cuda = types.SimpleNamespace(device_count=lambda: 1, get_device_name=lambda i: "Tesla T4")
    for name, mod in {"vllm": vllm, "vllm.lora": types.ModuleType("vllm.lora"), "vllm.lora.request": lora_mod,
                      "torch": torch}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(sys, "stdout", sys.stdout)            # LineTee replaces it; restored after the test
    for k in ("VLLM_ENABLE_V1_MULTIPROCESSING", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(k, raising=False)
    return calls


def test_vllm_engine_wiring(fake_vllm, tmp_path):
    import os
    cfg = E.EngineConfig("student", 12288, lora_dir="/kaggle/input/n1k", lora_name="N1k-s0")
    eng = E.make_engine("vllm", cfg, dataset="math500", cuda_visible_devices="1")
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0" and os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    assert fake_vllm["llm"] == cfg.llm_kwargs()
    assert (eng.name, eng.row_dtype, eng.device_name, eng.eos_token_id) == ("vllm==0.33.0", "float16", "Tesla T4",
                                                                            C.EOS_ID)
    outs = eng.generate([E.GenRequest((1, 2), C.sampling_kwargs("student", j)) for j in range(3)])
    prompts, params, lora = fake_vllm["generate"]
    assert prompts == [{"prompt_token_ids": [1, 2]}] * 3 and lora == ("lora", "N1k-s0", 1, "/kaggle/input/n1k")
    assert [p.seed for p in params] == [0, 1, 2] and len({id(p) for p in params}) == 3   # one object per request
    assert all(p.logit_bias == {C.THINK_CLOSE_ID: C.tie_bias(2228)[C.THINK_CLOSE_ID]} for p in params)  # deviation 3
    assert outs[0] == E.GenOutput("t0", [7, 8, C.EOS_ID], "stop", None, C.logit_bias_sha256_for("student"))
    kv = eng.kv_cache_info()
    assert kv["kv_cache_size_tokens"] == 36000 and "Maximum concurrency" in kv["log_lines"][0]
    assert G.kv_check(eng)["ok"]
    view = eng.sampling_view(C.sampling_kwargs("student", 5))
    assert view["seed"] == 5 and view["stop_token_ids"] == [C.EOS_ID]
    assert view["logit_bias_sha256"] == C.logit_bias_sha256_for("student")        # from the built object
    assert G.sampling_check(eng, "student", [0, 1], 12288)["ok"]
    assert G.logit_bias_check(eng, "student", [0, 1])["ok"]


def test_sampling_check_for_ref_with_vllms_normal_form(fake_vllm):
    ref = E.make_engine("vllm", E.EngineConfig("Ref", 33010), dataset="dev")
    assert ref.sampling_view(C.sampling_kwargs("Ref", 0))["stop"] == []             # stop=None became []
    res = G.sampling_check(ref, "Ref", [0], 33010)
    assert res["ok"], res["errors"]
    assert res["stop"] == [] and res["stop_token_ids"] == [C.IM_END_ID, C.EOS_ID] and res["max_model_len"] == 33010


def test_vllm_engine_refuses_wrong_version_and_max_model_len(fake_vllm):
    sys.modules["vllm"].__version__ = "0.34.0"
    with pytest.raises(ValueError, match="pins 0.33.0"):
        E.VllmEngine(E.EngineConfig("B0", 12288))
    sys.modules["vllm"].__version__ = "0.33.0"
    fake_vllm["shrink"] = 1024
    with pytest.raises(ValueError, match="max_model_len 11264"):
        E.VllmEngine(E.EngineConfig("B0", 12288))

# ---------------------------------------------------------------- end to end on DEV (fake engine, real prompts)


@pytest.fixture(scope="module")
def base_tok():
    try:
        return C.load_tokenizer("base")
    except Exception as e:  # offline, or no transformers
        pytest.skip(f"pinned base tokenizer not available: {e}")


def dev_hashes(tmp_path, base_tok, groups=("B0", "B0z")):
    """A copy of manifests/hashes.json with the DEV prompt hashes of `groups` (computed here, never committed)."""
    h = tmp_path / "hashes.json"
    h.write_bytes(C.HASHES.read_bytes())
    dev = C.load_problems("dev", C.DATA, h)
    ctx = PR.make_context(groups, "dev", dev, hashes_path=h, base_tok=base_tok)
    C.update_eval_files(h, "prompt_ids", {"dev": PR.group_hashes(dev, ctx, groups)})
    return h


@needs_data
def test_main_end_to_end_on_dev(tmp_path, base_tok):
    h = dev_hashes(tmp_path, base_tok)
    argv = ["--run", "B0", "--dataset", "dev", "--gpu", "1", "--k", "4", "--session-id", "mac-dev", "--backend",
            "fake", "--subset", "first:9", "--hashes", str(h), "--results-root", str(tmp_path / "res")]
    ok = lambda: {"ok": True}
    assert G.main(argv, extract_runner=ok, base_tok=base_tok) == 0
    rows = C.read_jsonl(C.raw_path("B0", 1, "dev", tmp_path / "res"))
    dev = C.load_problems("dev", C.DATA, h)
    assert {r["unique_id"] for r in rows} == {p.unique_id for p in dev[:9] if p.index % 2 == 1}
    assert len(rows) == 4 * 4 and all(C.validate_row(r, "raw") == [] for r in rows)
    assert G.main(argv, extract_runner=ok, base_tok=base_tok) == 0                 # resume: nothing new
    assert len(C.read_jsonl(C.raw_path("B0", 1, "dev", tmp_path / "res"))) == 16
    recs = json.loads((tmp_path / "res" / "sessions" / "mac-dev.json").read_text())["records"]
    assert [r["status"] for r in recs] == ["ok", "ok"] and recs[1]["result"]["written"] == 0
    assert all(v["ok"] for v in recs[0]["checklist"].values()) and set(recs[0]["checklist"]) == {
        "1_tokenizer", "2_output_cap", "3_prompt_hashes", "4_sampling", "5_kv_cache", "6_extract_tests",
        "8_logit_bias"}
    assert recs[0]["health"]["n_outputs"] == 16 and recs[0]["max_model_len"] == 12288
    # the checklist stops the run: no stored DEV prompt hash for B0z in a copy of hashes.json without prompt_ids
    bare = tmp_path / "bare.json"
    stripped = json.loads(C.HASHES.read_text())
    stripped.get("eval_files", {}).pop("prompt_ids", None)
    bare.write_text(json.dumps(stripped))
    argv_z = ["--run", "B0z", "--dataset", "dev", "--gpu", "0", "--k", "1", "--session-id", "mac-dev", "--backend",
              "fake", "--subset", "first:2", "--hashes", str(bare), "--results-root", str(tmp_path / "res")]
    with pytest.raises(SystemExit, match="3_prompt_hashes"):
        G.main(argv_z, extract_runner=ok, base_tok=base_tok)
    with pytest.raises(SystemExit, match="6_extract_tests"):
        G.main(argv_z[:-4] + ["--hashes", str(h), "--results-root", str(tmp_path / "res")],
               extract_runner=lambda: {"ok": False, "detail": "x"}, base_tok=base_tok)
    assert G.main(argv_z + ["--debug-skip-checklist"], extract_runner=ok, base_tok=base_tok) == 0


@needs_data
def test_measure_r_with_the_fake_engine(tmp_path, base_tok):
    for g in (0, 1):
        doc = MR.main(["--gpu", str(g), "--session-id", "r1", "--lbar", "16", "--backend", "fake",
                       "--results-root", str(tmp_path), "--eval-commit", SHA_A], base_tok=base_tok)
    agg = doc["aggregate"]
    assert set(doc["parts"]) == {"part-0", "part-1"} and agg["generated_tokens"] == 200 * 4 * 16
    assert agg["R"] == pytest.approx(agg["generated_tokens"] / agg["wall_seconds"])
    assert K.load_r(tmp_path / "sessions" / "r1-R.json")["R"] == pytest.approx(agg["R"])

# ---------------------------------------------------------------- measure_r and the k rule (§5.7)


def test_r_requests_follow_section_5_7():
    reqs = MR.r_requests([PR.Prompt((1, 2), "a", None, "x"), PR.Prompt((3,), "b", None, "y")], 2240)
    assert len(reqs) == 8 and [r.sampling["seed"] for r in reqs] == [0, 1, 2, 3, 0, 1, 2, 3]
    for r in reqs:
        assert r.sampling["min_tokens"] == r.sampling["max_tokens"] == 2240 and r.sampling["ignore_eos"] is True
        assert "stop" not in r.sampling and "stop_token_ids" not in r.sampling and r.sampling["n"] == 1
    with pytest.raises(ValueError):
        MR.r_requests([], 0)
    assert MR.process_start_epoch() <= __import__("time").time()


def test_part_record_needs_exact_lengths():
    eng = E.FakeEngine(E.EngineConfig("B0z", 12288), ToyTok())
    outs = [E.GenOutput("", [1] * 5, "length", None)] * 3
    rec = MR.part_record(0, outs, 5, 100.0, 110.0, eng)
    assert rec["generated_tokens"] == 15 and rec["tokens_per_second_part"] == 1.5
    with pytest.raises(ValueError, match="exactly 6"):
        MR.part_record(0, outs, 6, 100.0, 110.0, eng)


def test_projected_hours_formula():
    lb = K.lbars_for(C.SINGLE_PASS_RUNS, 2000, 500, 4000)
    assert lb["B0"] == 500 and lb["B0z"] == 4000 and lb["N1k-s0"] == 2000 and len(lb) == 12
    want = 2 * (500 * 4 * (500 + 4000 + 10 * 2000)) / (3600 * 1000)
    assert K.projected_hours(4, lb, 1000.0, 2.0) == pytest.approx(want)
    assert K.projected_hours(4, lb, 1000.0, 1.0) == pytest.approx(want / 2)
    with pytest.raises(ValueError):
        K.lbars_for(["B0m"], 1, 1, 1)
    with pytest.raises(ValueError):
        K.projected_hours(1, lb, 0.0)


def test_choose_k_takes_the_largest_k_that_fits():
    lb = K.lbars_for(C.SINGLE_PASS_RUNS, 2000, 500, 4000)
    h1 = K.projected_hours(1, lb, 1000.0)                        # H is linear in k
    for budget, want in [(8 * h1 / 0.6, 8), (8 * h1 / 0.6 - 1e-6, 4), (4 * h1 / 0.6, 4), (2 * h1 / 0.6, 2),
                         (h1 / 0.6, 1), (h1 / 0.6 - 1e-6, None)]:
        k, table = K.choose_k(budget, lb, 1000.0)
        assert k == want and set(table) == {8, 4, 2, 1}


def test_recompute_lowers_k_and_never_raises_it():
    lens = [3000] * 2000                                         # N1k-s0 at k = 4: 2,000 outputs of 3,000 tokens
    out = K.recompute(4, 1000.0, lens, 10.0, 500, 4000)
    assert out["R_effective"] == pytest.approx(6e6 / (10.0 / 2 * 3600)) and out["lbar_student"] == 3000
    assert out["k_rule"] == 8 and out["k"] == 4 and not out["lowered"]          # the rule would allow 8: no raise
    tight = K.recompute(4, 100.0, lens, 10.0, 500, 4000)      # H(1) = 28.75 h, so 0.6 x 100 h fits k = 2
    assert tight["H"][1] == pytest.approx(28.75) and tight["k"] == 2 and tight["lowered"]
    assert K.recompute(4, 0.001, lens, 10.0, 500, 4000)["k"] is None
    with pytest.raises(ValueError):
        K.recompute(3, 10.0, lens, 1.0, 1, 1)


def test_r_from_parts_uses_the_session_wall_clock():
    parts = {"part-0": {"generated_tokens": 1000, "start_epoch": 10.0, "end_epoch": 110.0},
             "part-1": {"generated_tokens": 3000, "start_epoch": 12.0, "end_epoch": 210.0}}
    agg = K.r_from_parts(parts)
    assert agg["wall_seconds"] == 200.0 and agg["R"] == 20.0 and agg["generated_tokens"] == 4000


def test_lengths_for_the_k_rule():
    rows = [{"problem": "P", "reasoning_content": "abc", "content": "\\boxed{1}"}]
    want = len(ToyTok()("abc\n</think>\n\n\\boxed{1}")["input_ids"])
    assert K.mean_target_length(rows, ToyTok()) == want
    raw = [{"unique_id": u, "n_gen_tokens": n} for u, n in [("a", 10), ("b", 20), ("c", 999)]]
    assert K.dev_mean_length(raw, ["a", "b"]) == (15.0, 2)
    with pytest.raises(ValueError):
        K.dev_mean_length(raw, ["z"])

# ---------------------------------------------------------------- Kaggle scripts


def test_run_session_steps_and_commands(tmp_path):
    assert RS.session_steps(["B0", "B0z"], "math500", "k1") == ["B0-anchor-k1", "B0", "B0z"]
    assert RS.session_steps(["B0", "B0"], "dev", "k1") == ["B0"]
    with pytest.raises(ValueError):
        RS.session_steps(["Ref@8k"], "math500", "k1")
    a = RS.main.__globals__["argparse"].Namespace(
        dataset="math500", n_gpus=2, k=4, session_id="k1", data_root=Path("/d"), hashes=Path("/h"),
        results_root=Path("/r"), subset="math250", dtype="half", prereg_commit=SHA_B, eval_commit=SHA_A,
        enforce_eager=True, tensor_parallel_size=1, pipeline_parallel_size=1, gate_record=None)
    ads = RS.parse_adapters(["N1k-s0=/kaggle/input/n1k"])
    with pytest.raises(ValueError, match="--gate-record"):                         # §5.3 parity record first
        RS.generate_cmd("N1k-s0", 1, a, ads)
    a.gate_record = Path("/kaggle/input/gate/parity-n1k.json")
    cmd = RS.generate_cmd("N1k-s0", 1, a, ads)
    assert cmd[cmd.index("--gate-record") + 1] == "/kaggle/input/gate/parity-n1k.json"
    assert cmd[cmd.index("--adapter-dir") + 1] == "/kaggle/input/n1k" and cmd[cmd.index("--gpu") + 1] == "1"
    assert cmd[cmd.index("--subset") + 1] == "math250" and "--enforce-eager" not in cmd
    anchor = RS.generate_cmd("B0-anchor-k1", 0, a, ads)
    assert anchor[anchor.index("--subset") + 1] == "all" and "--adapter-dir" not in anchor
    ref = RS.generate_cmd("Ref", 0, a, ads)
    assert "--enforce-eager" in ref and ref[ref.index("--k") + 1] == "1"           # Ref and B0m: k = 1 always
    assert RS.run_k("B0m", 4) == 1 and RS.run_k("B0z", 4) == 4
    with pytest.raises(ValueError, match="--adapter C1k-s0"):
        RS.generate_cmd("C1k-s0", 0, a, ads)
    with pytest.raises(ValueError):
        RS.parse_adapters(["N1k-s0"])
    src, dst = tmp_path / "src", tmp_path / "dst"
    C.append_jsonl(src / "raw" / "B0.part-0.jsonl", [{"x": 1}])
    C.append_jsonl(dst / "raw" / "B0.part-1.jsonl", [{"x": 2}])
    C.append_jsonl(src / "raw" / "B0.part-1.jsonl", [{"x": 3}])
    assert RS.copy_resume([src], dst) == [str(dst / "raw" / "B0.part-0.jsonl")]
    assert C.read_jsonl(dst / "raw" / "B0.part-1.jsonl") == [{"x": 2}]           # never overwritten


def test_day1_helpers():
    assert D1.python_ok((3, 11, 4)) and D1.python_ok((3, 14, 0)) and not D1.python_ok((3, 10, 9))
    probs = D1.day1_problems(None, C.HASHES)
    assert len(probs) == 10 and all(p.dataset == "dev" and p.unique_id.startswith("toy-") for p in probs)
    eng = E.FakeEngine(E.EngineConfig("B0z", 12288), ToyTok())
    pr = PR.build_prompt("B0z", probs[0], 0, PR.PromptContext("dev", base_tok=ToyTok()))
    assert D1.seed_check(eng, pr)["ok"]

    class BatchDependent(E.FakeEngine):
        """Same seed, same batch: same ids; a batch of one differs from token 5 on (no batch invariance on T4)."""
        def generate(self, requests):
            outs = super().generate(requests)
            if len(requests) == 1:
                outs[0] = E.GenOutput("x", outs[0].token_ids[:5] + [7] * 20, "length", None)
            return outs
    res = D1.seed_check(BatchDependent(E.EngineConfig("B0z", 12288), ToyTok()), pr)
    assert res["ok"] and res["same_seed_across_calls"] is False                # review finding: not a failure
    assert res["across_calls_first_difference"] == 5 and res["across_calls_decides"] is False
    assert D1.first_difference([1, 2], [1, 2]) is None and D1.first_difference([1, 2], [1]) == 1


def test_hf_debug_postprocess_matches_vllm_output_rules():
    class DecTok(ToyTok):
        def decode(self, ids, skip_special_tokens=True):
            return "".join("" if i >= C.EOS_ID else "\n" if i == 198 else chr(i - 1000) for i in ids)

    tok, enc = DecTok(), lambda s: ToyTok()(s)["input_ids"]
    kw = dict(stop_strings=["\n\nProblem:"], end_ids=[C.EOS_ID], eos_id=C.EOS_ID, cap=100)
    o = E.hf_postprocess(enc("abc") + [C.EOS_ID], tok, **kw)
    assert (o.text, o.finish_reason, o.stop_reason, o.token_ids[-1]) == ("abc", "stop", None, C.EOS_ID)
    o = E.hf_postprocess(enc("ab") + [C.EOS_ID], tok, **{**kw, "end_ids": [C.IM_END_ID, C.EOS_ID],
                                                         "eos_id": C.IM_END_ID})
    assert (o.finish_reason, o.stop_reason) == ("stop", C.EOS_ID)
    ids = [1000 + ord(c) for c in "x=1\n\nProblem:"]                 # per-character ids: each "\n" its own id
    o = E.hf_postprocess(ids + [1000 + ord("Z")], tok, **kw)
    assert (o.text, o.stop_reason, o.token_ids) == ("x=1", "\n\nProblem:", ids)
    o = E.hf_postprocess(enc("y" * 100), tok, **kw)
    assert (o.finish_reason, len(o.token_ids), o.text) == ("length", 100, "y" * 100)


def test_gate_record_hash_is_the_hand_off_hash(tmp_path):
    """The parity summary's adapter_sha256 comes from the log-prob rows (eval/logprob_ref.py::adapter_sha256, also
    used by logprob_vllm.py); check_gate_record compares it with the run config's adapter.sha256. Both must be the
    sha256 of adapter_model.safetensors, or no student could ever be generated on MATH-500."""
    LR = pytest.importorskip("eval.logprob_ref")
    ad = tmp_path / "adapter"
    write_adapter(ad)
    assert LR.adapter_sha256(ad) == G.adapter_file_sha256(ad) == C.sha256_file(ad / "adapter_model.safetensors")
