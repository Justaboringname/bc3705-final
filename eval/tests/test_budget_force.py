"""Unit tests for the thinking-budget follow-up (docs/followup-budget-forcing.md): the eval/common.py additions
(C.BF_*, C.bf_*, the derived runs in C.get_run), eval/budget_force.py and eval/kaggle/bf_math500.py.

  python -m pytest -q eval/tests/test_budget_force.py

FakeEngine, toy problems, toy source rows and tmp folders only: no model, no data/ folder, no pinned tokenizer, and
no MATH-500 output is read. MATH-500 here means toy rows labelled "math500".
"""
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import budget_force as BF  # noqa: E402
from eval import common as C  # noqa: E402
from eval import engines as E  # noqa: E402
from eval import generate as G  # noqa: E402
from eval import prompts as PR  # noqa: E402
from eval import score as SC  # noqa: E402

SHA_A, SHA_B = "a" * 40, "b" * 40
SRC = "N1k-s0"
CLOSE = list(C.BF_CLOSE_IDS)
SRC_SESSION = "k1124-src"


def _load_script(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RS = _load_script("bc3705_run_session_bf", "eval/kaggle/run_session.py")

# ---------------------------------------------------------------- toy tokenizer, problems, source rows


class Tok:
    """Passes the §3.2 step 3 assertions (<think> 151667, </think> 151668, "\\n\\n" 271, "\\n" 198, EOS, pad), one id
    per other character (1000 + code point), and decodes: the four tags to their text, ASCII ids back, every other
    id to a fixed CJK character, special ids >= EOS to nothing (skip_special_tokens)."""
    eos_token_id = C.EOS_ID
    SPECIAL = {"<think>": C.THINK_OPEN_ID, "</think>": C.THINK_CLOSE_ID, "\n\n": 271, "\n": 198}
    TEXT = {v: k for k, v in SPECIAL.items()}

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

    def decode(self, ids, skip_special_tokens=True):
        out = []
        for i in ids:
            if i in self.TEXT:
                out.append(self.TEXT[i])
            elif i >= C.EOS_ID:
                out.append("" if skip_special_tokens else "<special>")
            elif 1000 <= i < 1128:
                out.append(chr(i - 1000))
            else:
                out.append(chr(0x4E00 + i % 0x5000))
        return "".join(out)


TOK = Tok()


def toy_problems(n: int, dataset: str = "dev") -> list[C.Problem]:
    uid = (lambda i: f"u{i:03d}") if dataset == "dev" else (lambda i: f"test/x/{i}.json")
    return [C.Problem(dataset, i, uid(i), f"What is {i}+{i}?", str(2 * i), C.gold_answer(dataset, str(2 * i)),
                      None if dataset == "dev" else 1 + i % 5, None if dataset == "dev" else "Algebra")
            for i in range(n)]


def body(n: int, close_at: int | None = None) -> list[int]:
    """n "thinking" ids (ASCII letters), with </think> at close_at if given."""
    ids = [1000 + ord("a") + j % 26 for j in range(n)]
    if close_at is not None:
        ids[close_at] = C.THINK_CLOSE_ID
    return ids


def src_row(p: C.Problem, ids: list[int], ctx, *, session=SRC_SESSION, adapter_sha="c" * 64, engine="fake",
            dtype="none", prereg=None, **over) -> dict:
    pr = PR.build_prompt("student", p, 0, ctx)
    row = {"run_id": SRC, "group": "student", "dataset": p.dataset, "unique_id": p.unique_id, "level": p.level,
           "subject": p.subject, "sample_idx": 0, "sample_seed": 0, "exemplar_set": None, "prompt_sha256": pr.sha256,
           "n_prompt_tokens": len(pr.token_ids), "output_text": TOK.decode(ids), "output_token_ids": ids,
           "n_gen_tokens": len(ids), "finish_reason": "length" if len(ids) >= 8192 else "stop", "stop_reason": None,
           "model_sha": C.BASE_REVISION, "adapter_path": "/kaggle/input/src-adapter", "adapter_sha256": adapter_sha,
           "engine": engine, "dtype": dtype, "gpu": "none", "part": p.index % 2, "max_tokens": 8192,
           "max_model_len": 12288, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
           "logit_bias_sha256": C.logit_bias_sha256_for("student"), "session_id": session, "prereg_commit": prereg,
           "eval_commit": SHA_A, "timestamp": "2026-11-24T00:00:00Z"}
    row.update(over)
    return {f: row[f] for f in C.RAW_FIELDS}


# DEV world: 12 problems; source output of problem i (stored ids, final EOS stripped) and what the rule does with it
DEV_IDS = {0: body(4100), 1: body(3500, 3000), 2: body(600, 500), 3: body(900), 4: body(1500), 5: body(2000, 1023),
           6: body(3000, 1024), 7: body(2048), 8: body(2049), 9: body(8192), 10: body(300, 100), 11: body(50, 10)}
DEV_FORCED = {4096: {0, 9}, 2048: {0, 1, 8, 9}, 1024: {0, 1, 4, 6, 7, 8, 9}}


def write_adapter(d: Path) -> str:
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(b"toy weights")
    F = C.T.FIXED
    (d / "adapter_config.json").write_text(json.dumps({"r": F["lora_r"], "lora_alpha": F["lora_alpha"],
                                                       "base_model_name_or_path": C.BASE_MODEL,
                                                       "target_modules": list(F["target_modules"]), "bias": "none"}))
    return C.sha256_file(d / "adapter_model.safetensors")


def make_world(tmp: Path, dataset: str = "dev", n: int = 12, ids_of=None, engine="fake", dtype="none") -> SimpleNamespace:
    """A results root, a source root with N1k-s0's toy rows split by parity, an adapter and its run config, a copy of
    hashes.json with the toy prompt hashes and the conftest manifest's sha256, and a repo root holding both dated
    predictions files."""
    w = SimpleNamespace(tmp=tmp, res=tmp / "res", src=tmp / "src", configs=tmp / "cfg", repo=tmp / "repo",
                        hashes=tmp / "hashes.json", adapter=tmp / "adapter", dataset=dataset)
    w.sha = write_adapter(w.adapter)
    (w.configs / "configs" / "runs").mkdir(parents=True)
    for s in C.BF_SOURCES:
        (w.configs / "configs" / "runs" / f"{s}.yaml").write_text(f"adapter:\n  sha256: {w.sha}\n")
    (w.repo / "predictions").mkdir(parents=True)
    (w.repo / "predictions" / "2026-11-19-distillation.md").write_text("P1-P5\n")
    (w.repo / "predictions" / "2026-12-05-budget-forcing.md").write_text("follow-up\n")
    w.problems = toy_problems(n, dataset)
    w.dev = w.problems if dataset == "dev" else toy_problems(12, "dev")
    ctx = PR.PromptContext(dataset, base_tok=TOK)
    dctx = PR.PromptContext("dev", base_tok=TOK)
    w.hashes.write_bytes(C.HASHES.read_bytes())
    C.update_eval_files(w.hashes, "prompt_ids", {
        dataset: PR.group_hashes(w.problems, ctx, ["student"]),
        **({} if dataset == "dev" else {"dev": PR.group_hashes(w.dev, dctx, ["student"])})})
    C.update_eval_files(w.hashes, C.THINK_TIE_HASH_KEY, {"sha256": C.sha256_file(C.THINK_TIE), "status": "adopted"})
    ids_of = ids_of or (lambda i: DEV_IDS[i])
    prereg = SHA_B if dataset == "math500" else None
    rows = [src_row(p, ids_of(p.index), ctx, adapter_sha=w.sha, engine=engine, dtype=dtype, prereg=prereg)
            for p in w.problems]
    for g in (0, 1):
        C.write_jsonl(C.raw_path(SRC, g, dataset, w.src), [r for r in rows if r["part"] == g])
    w.rows = rows
    return w


def gen_argv(w, gpu, *extra, session="bf-s1", backend="fake", dataset=None):
    return ["generate", "--source", SRC, "--dataset", dataset or w.dataset, "--gpu", str(gpu), "--n-gpus", "2",
            "--session-id", session, "--backend", backend, "--eval-commit", SHA_A, "--adapter-dir", str(w.adapter),
            "--configs-root", str(w.configs), "--hashes", str(w.hashes), "--results-root", str(w.res),
            "--source-root", str(w.src), "--repo-root", str(w.repo), "--data-root", str(w.tmp / "no-data"),
            "--shard-size", "2", *extra]


def run_gen(w, argv, engines=None, factory=None):
    def make(cfg):
        eng = (factory or (lambda c: E.FakeEngine(c, TOK)))(cfg)
        if engines is not None:
            engines.append(eng)
        return eng
    return BF.main(argv, problems=w.problems, dev_problems=w.dev, base_tok=TOK, engine_factory=make,
                   extract_runner=lambda: {"ok": True})


def prep(w, argv):
    return BF.prepare(BF.build_parser().parse_args(argv), base_tok=TOK, problems=w.problems, dev_problems=w.dev)


def rid(b: int) -> str:
    return C.bf_run_id(SRC, b)


def forced_rows(w, b):
    return BF.read_parts(BF.part_files(rid(b), "forced", w.dataset, w.res))


def side_rows(w, b):
    return BF.read_parts(BF.part_files(rid(b), "side", w.dataset, w.res))


def compose_argv(w, b, *extra):
    return ["compose", "--source", SRC, "--budget", str(b), "--dataset", w.dataset, "--results-root", str(w.res),
            "--source-root", str(w.src), *extra]


@pytest.fixture
def dev_done(tmp_path):
    """The DEV world with both parts generated by the fake engine (every budget of N1k-s0)."""
    w = make_world(tmp_path)
    w.engines = []
    for g in (0, 1):
        assert run_gen(w, gen_argv(w, g), engines=w.engines) == 0
    return w

# ---------------------------------------------------------------- eval/common.py: ids, the registry, the guards


def test_constants_and_the_16_ids():
    assert C.BF_TAG == "@bf" and C.BF_BUDGETS == (1024, 2048, 4096) and C.BF_PRIMARY == 4096
    assert C.BF_CLOSE_IDS == (198, 151668, 271) == tuple(C.THINK_CLOSE_IDS)
    assert len(C.BF_SOURCES) == 10 and set(C.BF_GRID_SOURCES) == {"N100-s0", "N300-s0", "N1k-s0"}
    ids = C.bf_run_ids()
    assert len(ids) == len(set(ids)) == 16
    assert ids[:10] == [f"{s}@bf4096" for s in C.BF_SOURCES]
    assert ids[10:] == ["N100-s0@bf2048", "N100-s0@bf1024", "N300-s0@bf2048", "N300-s0@bf1024",
                        "N1k-s0@bf2048", "N1k-s0@bf1024"]
    for r in ids:
        s, b = C.bf_parse(r)
        assert C.bf_run_id(s, b) == r and b in C.bf_budgets_for(s)
    assert C.bf_budgets_for("N1k-s0") == (4096, 2048, 1024) and C.bf_budgets_for("E1-s0") == (4096,)
    assert C.bf_budgets_for("B0") == () and C.bf_budgets_for("S1k-s0") == ()


@pytest.mark.parametrize("bad", ["N1k-s0@bf512", "N1k-s0@bf04096", "E1-s0@bf1024", "N3k-s0@bf2048", "B0@bf4096",
                                 "S1k-s0@bf4096", "H300-s0@bf4096", "N1k-s0@bf4096x", "n1k-s0@bf4096", "N1k-s0@BF4096",
                                 "@bf4096", "N1k-s0@bf", "N1k-s0@bf4096@bf4096", "x N1k-s0@bf4096"])
def test_other_ids_with_the_tag_are_not_runs(bad):
    assert C.bf_parse(bad) is None
    with pytest.raises(ValueError, match="unknown run id"):          # the message every unknown id gets
        C.get_run(bad)


def test_bf_parse_of_non_strings_and_bf_run_id_refusals():
    for x in (None, 4096, "N1k-s0", "Ref@8k", "B0-anchor-k1"):
        assert C.bf_parse(x) is None
    for src, b in [("N1k-s0", 512), ("E1-s0", 1024), ("B0", 4096), ("N1k-s0", "4096"), ("N1k-s0", True),
                   ("N1k-s0", 4096.0), ("E1-s0", 4096.0), ("N1k-s0", 1024.0)]:
        with pytest.raises(ValueError, match="no budget-forcing run"):
            C.bf_run_id(src, b)


def test_get_run_resolves_every_derived_id(tmp_path):
    cfg = tmp_path / "configs" / "runs"
    cfg.mkdir(parents=True)
    for i, s in enumerate(C.BF_SOURCES):
        (cfg / f"{s}.yaml").write_text(f"adapter:\n  sha256: '{hashlib.sha256(s.encode()).hexdigest()}'\n")
    for r in C.bf_run_ids():
        run = C.get_run(r)
        s, _ = C.bf_parse(r)
        src = C.REGISTRY[s]
        assert (run.run_id, run.group, run.priority, run.score_pass, run.generated) == (r, "student", "bonus", "bonus",
                                                                                        False)
        assert (run.config, run.train_data, run.train_seed, run.adapter_epoch) == (src.config, src.train_data,
                                                                                   src.train_seed, src.adapter_epoch)
        assert run.problems == "all" and run.supported and not run.never_cut and C.sample_indices(run, 1) == [0]
        assert C.expected_adapter_sha256(run, tmp_path) == C.expected_adapter_sha256(src, tmp_path)
        assert r not in C.REGISTRY and r not in C.SINGLE_PASS_RUNS and r not in C.CUT_ORDER


def test_ref8k_anchors_gsm8k_and_unknown_ids_unchanged():
    assert C.get_run("Ref@8k") is C.REGISTRY["Ref@8k"] and C.get_run("N1k-s0") is C.REGISTRY["N1k-s0"]
    a = C.get_run("B0-anchor-k1205-bf-n1k-s0-v1")
    assert (a.group, a.priority, a.problems, a.only_sample) == ("B0", "anchor", "anchor100", 0)
    with pytest.raises(ValueError, match="GSM8K"):
        C.get_run("GSM8K-B0")
    with pytest.raises(ValueError, match="unknown run id 'N9k-s0'"):
        C.get_run("N9k-s0")
    assert len(C.REGISTRY) == 23 and "N1k-s0@bf4096" not in C.REGISTRY


def test_derived_runs_and_the_guards():
    ids = C.bf_run_ids()
    for r in ids:
        with pytest.raises(ValueError, match="never generated"):        # generate.py never makes one from scratch
            C.check_generate_allowed(C.get_run(r), "math500")
    with pytest.raises(ValueError, match="only after the single pass"):
        C.check_score_allowed("math500", ids, "bonus")
    sp = {"runs": list(C.SINGLE_PASS_RUNS), "anchors": ["B0-anchor-k1124-n1k-s0-v1"], "rerun": [],
          "dropped_anchors": [], "sessions": ["k1124-n1k-s0-v1"], "prereg_commit": SHA_B}
    C.check_score_allowed("math500", ids, "bonus", single_pass_done=True, single_pass=sp)   # accepted as it stands
    C.check_score_allowed("math500", ids + ["B0-anchor-k1205-bf-n1k-s0-v1"], "bonus", single_pass_done=True,
                          single_pass=sp)                                                 # with the new anchor
    with pytest.raises(ValueError, match="blind"):
        C.check_score_allowed("math500", ["N1k-s0@bf4096"], "early")
    with pytest.raises(ValueError, match="not part of the single pass"):
        C.check_score_allowed("math500", list(C.SINGLE_PASS_RUNS) + ["N1k-s0@bf4096"], "single")
    assert any("N1k-s0@bf4096" in e for e in C.validate_single_pass(list(C.SINGLE_PASS_RUNS) + ["N1k-s0@bf4096"], []))
    assert C.validate_single_pass(list(C.SINGLE_PASS_RUNS), []) == []       # the single pass is unaffected


def test_the_rule_at_the_boundary():
    B = 8
    f = lambda ids: C.bf_is_forced(ids, B)                               # noqa: E731
    assert not f([1] * 7 + [C.THINK_CLOSE_ID] + [1] * 5)                 # close at B - 1: kept
    assert f([1] * 8 + [C.THINK_CLOSE_ID] + [1] * 5)                     # close at B: forced
    assert not f([1] * 8)                                                # no close, length exactly B: kept
    assert f([1] * 9)                                                    # no close, length B + 1: forced
    assert not f([1] * 5)                                                # EOS before B without a close: kept
    assert not f([1, C.THINK_CLOSE_ID])                                  # closed and short: kept
    assert f([C.THINK_OPEN_ID] + [1] * 8)                                # <think> is not </think>
    assert C.bf_first_close([1, 2, C.THINK_CLOSE_ID, 3, C.THINK_CLOSE_ID]) == 2 and C.bf_first_close([1, 2]) is None
    assert C.bf_continuation_max_tokens(4096) == 4093 and C.bf_continuation_max_tokens(1024) == 7165
    for bad in (0, -1, True, 4096.0, "4096"):
        with pytest.raises(ValueError):
            C.bf_is_forced([1], bad)
    with pytest.raises(ValueError):
        C.bf_continuation_max_tokens(8190)                               # no room left under 8,192
    for b, ids in DEV_FORCED.items():                                    # the DEV world's table
        assert {i for i, t in DEV_IDS.items() if C.bf_is_forced(t, b)} == ids

# ---------------------------------------------------------------- eval/budget_force.py: pure pieces


def test_parse_budgets_and_classify():
    assert BF.parse_budgets("N1k-s0") == (4096, 2048, 1024) and BF.parse_budgets("E1-s0") == (4096,)
    assert BF.parse_budgets("N300-s0", [1024, 4096]) == (4096, 1024)
    for src, bud, match in [("S1k-s0", None, "not a source"), ("B0", None, "not a source"),
                            ("E1-s0", [1024], "plan gives it"), ("N1k-s0", [4096, 4096], "plan gives it"),
                            ("N1k-s0", [3072], "plan gives it")]:
        with pytest.raises(ValueError, match=match):
            BF.parse_budgets(src, bud)
    assert [BF.classify(DEV_IDS[i], 2048) for i in (0, 1, 2, 3)] == ["forced_no_close", "forced_late_close",
                                                                     "kept_closed", "kept_short"]


def test_continuation_request_construction():
    prompt = (5, 6, C.THINK_OPEN_ID, 198)
    src = body(5000)
    req = BF.continuation_request(prompt, src, 4096, 0, 12288)
    assert req.prompt_ids == prompt + tuple(src[:4096]) + (198, 151668, 271)
    canon = C.sampling_kwargs("student", 0)
    assert req.sampling["max_tokens"] == 4093 and {k: v for k, v in req.sampling.items() if k != "max_tokens"} == \
        {k: v for k, v in canon.items() if k != "max_tokens"}
    assert req.sampling["logit_bias"] == C.logit_bias_for("student") and req.sampling["seed"] == 0    # deviation 3
    assert req.sampling["stop"] == ["\n\nProblem:"] and req.sampling["stop_token_ids"] == [C.EOS_ID]
    assert BF.request_length(4, 4096) == 4 + 4096 + 3 + 4093 == 8196
    BF.check_fits(813, 1024, 12288)                                       # the longest MATH-500 prompt
    with pytest.raises(ValueError, match="max_model_len 8195"):
        BF.continuation_request(prompt, src, 4096, 0, 8195)               # 8,196 positions needed
    with pytest.raises(ValueError, match="does not force"):
        BF.continuation_request(prompt, body(5000, 10), 4096, 0, 12288)


def test_paths():
    assert BF.bf_dir("math500", Path("r")) == Path("r/raw/bf") and BF.bf_dir("dev", Path("r")) == Path("r/raw/dev/bf")
    assert BF.forced_path("N1k-s0@bf4096", 1, "math500", Path("r")) == Path("r/raw/bf/N1k-s0@bf4096.forced.part-1.jsonl")
    assert BF.side_path("N1k-s0@bf4096", 0, "dev", Path("r")) == Path("r/raw/dev/bf/N1k-s0@bf4096.side.part-0.jsonl")
    assert BF.report_path("N1k-s0@bf4096", "math500", "compose", Path("r")) == \
        Path("r/summary/bf/N1k-s0@bf4096.compose.json")
    assert BF.report_path("N1k-s0@bf1024", "dev", "check", Path("r")) == Path("r/summary/bf/dev/N1k-s0@bf1024.check.json")
    assert C.raw_path("N1k-s0@bf4096", 0, "math500", Path("r")) == Path("r/raw/N1k-s0@bf4096.part-0.jsonl")
    with pytest.raises(ValueError):
        BF.bf_dir("n3k")


def _base_from(src: dict, b: int, session="bf-s1") -> dict:
    keys = ("group", "dataset", "model_sha", "adapter_path", "adapter_sha256", "engine", "dtype", "gpu", "part",
            "max_tokens", "max_model_len", "temperature", "top_p", "top_k", "min_p", "logit_bias_sha256",
            "prereg_commit", "eval_commit")
    return {"run_id": rid(b), **{k: src[k] for k in keys}, "session_id": session}


def test_forced_row_assembly_text_and_side_record():
    p = toy_problems(1)[0]
    ctx = PR.PromptContext("dev", base_tok=TOK)
    src = src_row(p, body(5000), ctx)
    pr = PR.build_prompt("student", p, 0, ctx)
    req = BF.continuation_request(pr.token_ids, src["output_token_ids"], 4096, 0, 12288)
    item = BF.Item(p, src, pr, req)
    bias = C.logit_bias_sha256_for("student")
    out = E.GenOutput("The answer is \\boxed{2}.", [1100, 1101, C.EOS_ID], "stop", None, bias)
    row = BF.forced_row(_base_from(src, 4096), item, 4096, out, C.EOS_ID, lambda ids: TOK.decode(ids))
    assert C.validate_row(row, "raw") == [] and tuple(row) == C.RAW_FIELDS
    assert row["output_token_ids"] == src["output_token_ids"][:4096] + CLOSE + [1100, 1101]     # EOS stripped
    assert row["n_gen_tokens"] == 4096 + 3 + 2 and row["finish_reason"] == "stop" and row["stop_reason"] is None
    assert row["output_text"] == TOK.decode(src["output_token_ids"][:4096]) + "\n</think>\n\n" + out.text
    assert row["output_text"].rsplit("</think>", 1)[1] == "\n\n" + out.text      # the scored region: the engine's
    assert row["max_tokens"] == 8192 and row["run_id"] == "N1k-s0@bf4096" and row["session_id"] == "bf-s1"
    assert all(row[f] == src[f] for f in BF.FROM_SOURCE)
    side = BF.side_record(src, row, 4096, req)
    assert tuple(side) == BF.SIDE_FIELDS and BF.side_errors(side, src, row, 4096) == []
    assert side["n_continuation_tokens"] == 2 and side["max_tokens_request"] == 4093
    assert side["first_close_in_source"] is None and side["source_session_id"] == SRC_SESSION
    assert side["continuation_prompt_sha256"] == C.prompt_sha256(list(req.prompt_ids))
    late = src_row(p, body(5000, 4500), ctx)
    assert BF.side_record(late, row, 4096, req)["first_close_in_source"] == 4500
    # max_tokens_request is the request's own value, and side_errors checks it against 8,192 - B - 3
    odd = E.GenRequest(req.prompt_ids, {**req.sampling, "max_tokens": 4000})
    assert BF.side_record(src, row, 4096, odd)["max_tokens_request"] == 4000
    assert any("max_tokens_request 4000 != 4093" in e for e in BF.side_errors(BF.side_record(src, row, 4096, odd),
                                                                            src, row, 4096))
    stop_str = E.GenOutput("x", [1100, 1001, 1002], "stop", "\n\nProblem:", bias)    # stop-string tokens stay
    assert BF.forced_row(_base_from(src, 4096), item, 4096, stop_str, C.EOS_ID, TOK.decode)["output_token_ids"][-2:] \
        == [1001, 1002]
    with pytest.raises(ValueError, match="deviation 3"):
        BF.forced_row(_base_from(src, 4096), item, 4096, E.GenOutput("x", [1], "stop", None, "f" * 64), C.EOS_ID,
                      TOK.decode)
    with pytest.raises(ValueError, match="finish_reason"):
        BF.forced_row(_base_from(src, 4096), item, 4096, E.GenOutput("x", [1], "abort", None, bias), C.EOS_ID,
                      TOK.decode)
    with pytest.raises(ValueError, match="differs from its source row"):
        BF.forced_row({**_base_from(src, 4096), "max_tokens": 4093}, item, 4096, out, C.EOS_ID, TOK.decode)
    assert BF.side_errors({**side, "budget": 2048}, src, row, 4096) and BF.side_errors({**side, "extra": 1}, src,
                                                                                         row, 4096)

# ---------------------------------------------------------------- generate on DEV, end to end (fake engine)


def test_generate_on_dev_end_to_end(dev_done):
    w = dev_done
    for b, want in DEV_FORCED.items():
        rows, sides = forced_rows(w, b), side_rows(w, b)
        assert {int(r["unique_id"][1:]) for r in rows} == want and len(rows) == len(want) == len(sides)
        for r in rows:
            src = next(s for s in w.rows if s["unique_id"] == r["unique_id"])
            assert C.validate_row(r, "raw") == [] and r["run_id"] == rid(b) and r["session_id"] == "bf-s1"
            assert r["output_token_ids"][:b + 3] == src["output_token_ids"][:b] + CLOSE
            assert r["n_gen_tokens"] <= 8192 and "</think>" in r["output_text"] and r["part"] == src["part"]
            assert r["output_text"].startswith(TOK.decode(src["output_token_ids"][:b] + CLOSE))
            assert all(r[f] == src[f] for f in BF.FROM_SOURCE) and r["prereg_commit"] is None
    seen = [q for eng in w.engines for q in eng.seen if len(q.prompt_ids) > 4096 or q.sampling.get("seed") == 0]
    bf_reqs = [q for q in seen if q.sampling.get("max_tokens") in (4093, 6141, 7165)]
    assert len(bf_reqs) == sum(map(len, DEV_FORCED.values()))
    for q in bf_reqs:
        assert tuple(q.prompt_ids[-3:]) == C.BF_CLOSE_IDS and q.sampling["logit_bias"] == C.logit_bias_for("student")
    recs = json.loads((w.res / "sessions" / "bf-s1.json").read_text())["records"]
    assert [r["kind"] for r in recs] == ["budget_force"] * 2 and {r["status"] for r in recs} == {"ok"}
    assert set(recs[0]["checklist"]) == {"1_tokenizer", "2_output_cap", "3_prompt_hashes", "4_sampling",
                                         "4_continuation_requests", "5_kv_cache", "6_extract_tests", "7_adapter_sha256",
                                         "8_logit_bias"} == set(recs[0]["checklist_ran"])
    assert all(v["ok"] for v in recs[0]["checklist"].values())
    assert recs[0]["run_ids"] == [rid(4096), rid(2048), rid(1024)] and recs[0]["adapter_dir"] == str(w.adapter)
    assert recs[0]["source"] == SRC and recs[0]["source_rows"]["sessions"] == [SRC_SESSION]
    assert recs[0]["planned"] == {rid(b): len([i for i in v if i % 2 == 0]) for b, v in DEV_FORCED.items()}
    again = []
    assert run_gen(w, gen_argv(w, 0), engines=again) == 0 and again == []         # nothing to do: no engine load
    assert json.loads((w.res / "sessions" / "bf-s1.json").read_text())["records"][-1]["status"] == "nothing to do"


def test_resume_after_a_crash_and_a_torn_line(tmp_path, dev_done):
    """Engine calls of part 0: the output-cap check, one shard at B = 4096, one at 2048, two at 1024. A crash on the
    first B = 1024 shard leaves 4096 and 2048 written; a second, torn write of 2048's last row (killed mid-line,
    before its side record) is cut and regenerated. The result equals an uninterrupted run."""
    w = make_world(tmp_path / "b")
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_gen(w, gen_argv(w, 0), factory=lambda cfg: E.FakeEngine(cfg, TOK, crash_after_calls=3))
    assert BF.forced_path(rid(2048), 0, "dev", w.res).exists() and not BF.forced_path(rid(1024), 0, "dev", w.res).exists()
    f, s = BF.forced_path(rid(2048), 0, "dev", w.res), BF.side_path(rid(2048), 0, "dev", w.res)
    f.write_bytes(f.read_bytes()[:-30])
    C.write_jsonl(s, C.read_jsonl(s)[:-1])
    assert run_gen(w, gen_argv(w, 0)) == 0
    rec = json.loads((w.res / "sessions" / "bf-s1.json").read_text())["records"][-1]
    assert rec["result"][rid(2048)]["torn_bytes_cut"] > 0 and rec["result"][rid(2048)]["written"] == 1
    assert rec["result"][rid(4096)]["written"] == 0 and rec["result"][rid(1024)]["written"] == 4
    strip = lambda rows: {BF._key(r): {k: v for k, v in r.items() if k != "timestamp"} for r in rows}   # noqa: E731
    for b in DEV_FORCED:
        mine = [r for r in forced_rows(w, b) if r["part"] == 0]
        ref = [r for r in forced_rows(dev_done, b) if r["part"] == 0]
        assert strip(mine) == strip(ref)                   # the same rows as an uninterrupted run
        assert [BF._key(x) for x in side_rows(w, b)] == [BF._key(r) for r in mine]


def test_resume_writes_missing_side_records_and_refuses_other_settings(tmp_path):
    w = make_world(tmp_path)
    argv = gen_argv(w, 0, "--budgets", "1024")
    assert run_gen(w, argv) == 0
    sp, f = BF.side_path(rid(1024), 0, "dev", w.res), BF.forced_path(rid(1024), 0, "dev", w.res)
    sides, rows = C.read_jsonl(sp), C.read_jsonl(f)
    assert len(rows) == 4
    sp.write_text("")                                      # killed between the rows and their side records ...
    C.write_jsonl(f, rows[:1])                             # ... with 3 rows still to do, so the engine loads again
    assert run_gen(w, argv) == 0
    got = C.read_jsonl(sp)
    assert [BF._key(x) for x in got] == [BF._key(r) for r in C.read_jsonl(f)] == [BF._key(r) for r in rows]
    assert got[0] == sides[0]                              # derived from the row: the record a whole run wrote
    rec = json.loads((w.res / "sessions" / "bf-s1.json").read_text())["records"][-1]
    assert rec["result"][rid(1024)]["side_records_repaired"] == 1 and rec["result"][rid(1024)]["written"] == 3
    C.write_jsonl(f, [{**C.read_jsonl(f)[0], "dtype": "float16"}])
    with pytest.raises(SystemExit, match=r"differs in \['dtype'\]"):
        run_gen(w, argv)
    C.write_jsonl(f, [])
    C.write_jsonl(sp, got)
    with pytest.raises(SystemExit, match="has no forced row"):
        run_gen(w, argv)
    C.write_jsonl(sp, [])
    C.write_jsonl(f, [{**rows[0], "unique_id": "u002"}])   # a row of an output the rule keeps
    with pytest.raises(SystemExit, match="not an output the rule forces"):
        run_gen(w, argv)


def test_nothing_left_to_generate_still_completes_the_side_records(dev_done):
    """Review finding 1: every forced row exists, but side records were lost (part 0: the last two records of
    N1k-s0@bf1024 never written; part 1: N1k-s0@bf2048's last side line torn). Compose refuses; the next run of
    each part loads no engine, writes exactly the missing records (equal to what the uninterrupted run wrote), and
    compose then succeeds for every budget."""
    w = dev_done
    ref = {b: {BF._key(s): s for s in side_rows(w, b)} for b in DEV_FORCED}
    s0 = BF.side_path(rid(1024), 0, "dev", w.res)
    C.write_jsonl(s0, C.read_jsonl(s0)[:-2])
    s1 = BF.side_path(rid(2048), 1, "dev", w.res)
    s1.write_bytes(s1.read_bytes()[:-20])
    with pytest.raises(SystemExit, match="side records that do not match"):
        BF.main(compose_argv(w, 1024), problems=w.problems, base_tok=TOK)
    with pytest.raises(SystemExit, match="side records that do not match"):
        BF.main(compose_argv(w, 2048), problems=w.problems, base_tok=TOK)
    reps = {}
    for g in (0, 1):
        engines = []
        assert run_gen(w, gen_argv(w, g), engines=engines) == 0 and engines == []        # no engine was loaded
        reps[g] = json.loads((w.res / "sessions" / "bf-s1.json").read_text())["records"][-1]
        assert reps[g]["status"] == "nothing to do"
    assert reps[0]["side_repair"][rid(1024)] == {"torn_bytes_cut": 0, "side_records_repaired": 2}
    assert reps[1]["side_repair"][rid(2048)]["torn_bytes_cut"] > 0
    assert reps[1]["side_repair"][rid(2048)]["side_records_repaired"] == 1
    assert sum(v["side_records_repaired"] for r in reps.values() for v in r["side_repair"].values()) == 3
    for b in DEV_FORCED:
        assert {BF._key(s): s for s in side_rows(w, b)} == ref[b] and len(side_rows(w, b)) == len(ref[b])
        assert BF.main(compose_argv(w, b), problems=w.problems, base_tok=TOK) == 0
    again = []
    assert run_gen(w, gen_argv(w, 0), engines=again) == 0 and again == []                  # idempotent
    rec = json.loads((w.res / "sessions" / "bf-s1.json").read_text())["records"][-1]
    assert all(v == {"torn_bytes_cut": 0, "side_records_repaired": 0} for v in rec["side_repair"].values())


def test_plan_counts_from_ids_only(tmp_path, capsys):
    w = make_world(tmp_path)
    assert BF.main(["plan", "--source", SRC, "--dataset", "dev", "--source-root", str(w.src),
                    "--results-root", str(w.res)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert {int(b): v["forced"] for b, v in out["budgets"].items()} == {b: len(v) for b, v in DEV_FORCED.items()}
    assert out["budgets"]["2048"]["kept_short"] == 3 and out["budgets"]["2048"]["forced_late_close"] == 1
    assert BF.main(["plan", "--source", SRC, "--dataset", "dev", "--source-root", str(w.src), "--limit", "5"],
                   problems=w.problems) == 0
    assert json.loads(capsys.readouterr().out)["budgets"]["1024"]["forced"] == 3       # u000, u001, u004
    assert not w.res.exists()                                                          # wrote nothing

# ---------------------------------------------------------------- generate: every guard


@pytest.mark.parametrize("extra,match", [
    (["--debug-skip-checklist"], "debug backends on DEV"),
    (["--limit", "0"], "DEV only"),
    (["--shard-size", "0"], "shard-size"),
    (["--deadline-epoch", "1e10"], "ref-seconds-per-output"),
    (["--ref-seconds-per-output", "5"], "only goes with"),
    (["--budgets", "3072"], "plan gives it"),
])
def test_generate_argument_guards(tmp_path, extra, match):
    w = make_world(tmp_path)
    backend = "vllm" if "--debug-skip-checklist" in extra else "fake"
    with pytest.raises(ValueError, match=match):
        prep(w, gen_argv(w, 0, *extra, backend=backend))


def _bad_source(w, mutate):
    rows = [dict(r) for r in w.rows]
    mutate(rows)
    for g in (0, 1):
        C.write_jsonl(C.raw_path(SRC, g, w.dataset, w.src), [r for r in rows if r["part"] == g])


@pytest.mark.parametrize("mutate,match", [
    (lambda rows: rows.pop(0), "incomplete"),
    (lambda rows: rows.__setitem__(2, {**rows[2], "run_id": "E1-s0"}), "hold a row of E1-s0"),
    (lambda rows: rows.__setitem__(2, {**rows[2], "dataset": "math500"}), "hold a row of"),
    (lambda rows: rows.__setitem__(2, {**rows[2], "sample_idx": 1}), "sample_idx 1"),
    (lambda rows: rows.append(rows[0]), "duplicate source row"),
    (lambda rows: [r.__setitem__("logit_bias_sha256", None) for r in rows], "logit_bias"),        # setup-1 rows
    (lambda rows: rows.__setitem__(4, {**rows[4], "logit_bias_sha256": "e" * 64}), "logit_bias"),
    (lambda rows: rows.__setitem__(0, {**rows[0], "adapter_sha256": "d" * 64}), r"settings in \['adapter_sha256'\]"),
    (lambda rows: rows.__setitem__(0, {**rows[0], "temperature": 1.0}), r"settings in \['temperature'\]"),
    (lambda rows: rows.__setitem__(0, {**rows[0], "prompt_sha256": "0" * 64}), "prompt ids rebuilt"),
    (lambda rows: rows.__setitem__(0, {**rows[0], "n_prompt_tokens": 3}), "prompt ids rebuilt"),
])
def test_generate_source_row_guards(tmp_path, mutate, match):
    w = make_world(tmp_path)
    _bad_source(w, mutate)
    with pytest.raises(ValueError, match=match):
        prep(w, gen_argv(w, 0))


def test_generate_other_guards_on_dev(tmp_path):
    w = make_world(tmp_path)
    with pytest.raises(ValueError, match="fresh session"):
        prep(w, gen_argv(w, 0, session=SRC_SESSION))
    with pytest.raises(ValueError, match="not a source"):
        prep(w, [x if x != SRC else "S1k-s0" for x in gen_argv(w, 0)])
    with pytest.raises(ValueError, match="session-id"):
        prep(w, gen_argv(w, 0, session="bad id"))
    with pytest.raises(ValueError, match="no raw rows"):
        prep(w, gen_argv(w, 0) + ["--source-root", str(tmp_path / "empty")])
    (w.configs / "configs" / "runs" / f"{SRC}.yaml").write_text(f"adapter:\n  sha256: {'d' * 64}\n")
    with pytest.raises(ValueError, match="item 7"):
        prep(w, gen_argv(w, 0))


@pytest.mark.parametrize("gpu,n_gpus", [(0, 1), (0, 3), (2, 3)])
def test_generate_refuses_a_gpu_layout_unlike_the_source(tmp_path, gpu, n_gpus):
    """The source ran on two T4s (parts 0 and 1); any other layout writes rows compose would refuse on `part`."""
    w = make_world(tmp_path)
    with pytest.raises(ValueError, match="GPU layout"):
        prep(w, gen_argv(w, gpu, "--n-gpus", str(n_gpus)))
    rows = [dict(r) for r in w.rows]
    rows[2]["part"] = 1                                            # a source row of part 0's share labelled part 1
    _bad_source(w, lambda rs: rs.__setitem__(slice(None), rows))
    with pytest.raises(ValueError, match="GPU layout"):
        prep(w, gen_argv(w, 0))


def test_dev_limit_takes_the_first_n_problems(tmp_path):
    w = make_world(tmp_path)
    plan, checks, probes = prep(w, gen_argv(w, 1, "--limit", "5"))
    assert [p.index for p in plan.share] == [1, 3] and checks["3_prompt_hashes"]["ok"]
    assert {bp.budget: [it.problem.index for it in bp.items] for bp in plan.budgets} == {4096: [], 2048: [1],
                                                                                          1024: [1]}
    assert plan.max_model_len == 12288 and plan.prereg_commit is None and probes["first_prompt"] is not None


def test_fits_guard_in_the_plan(tmp_path):
    w = make_world(tmp_path)
    ctx = PR.PromptContext("dev", base_tok=TOK)
    index = BF.source_index(w.rows, SRC, "dev")
    with pytest.raises(ValueError, match="max_model_len"):
        BF.build_items(w.problems, index, 1024, ctx, 8000)
    assert len(BF.build_items(w.problems, index, 1024, ctx, 12288)) == 7


def pilot_record(rel: str, **over) -> dict:
    """A check record of the DEV pilot as `check` writes it, every test passed and M2 run (fields as in mechanics)."""
    tests = {f"M{i}": {"pass": True} for i in range(1, 6)}
    tests["M2"].update(ran=True, composed_rows_checked=True)
    rec = {"run_id": Path(rel).name[:-len(".check.json")], "dataset": "dev", "all_pass": True, "tests": tests}
    rec.update(over)
    return rec


def write_pilot(repo: Path, records=None) -> None:
    """The three DEV-pilot check records (BF.DEV_PILOT_CHECKS) in a repo root; `records` replaces some of them."""
    for rel in BF.DEV_PILOT_CHECKS:
        C.write_json(repo / rel, (records or {}).get(rel, pilot_record(rel)))


def score_row_of(raw: dict) -> dict:
    """A toy score row of a raw row: the fields score.py copies from it (RAW_COPIED) and think_closed."""
    return {**{f: raw[f] for f in BF.RAW_COPIED}, "think_closed": C.THINK_CLOSE_ID in raw["output_token_ids"]}


def write_scores(w, rows=None, sessions=(SRC_SESSION, "k1123-b0")) -> None:
    """results/scores/<SRC>.jsonl (from the source rows) and results/scores/single_pass.json with these sessions."""
    C.write_jsonl(C.score_path(SRC, "math500", w.res), [score_row_of(r) for r in (rows or w.rows)])
    C.write_json(C.single_pass_marker(w.res), {"runs": [SRC], "sessions": list(sessions), "prereg_commit": SHA_B})


def math500_world(tmp: Path, session="bf-m1") -> SimpleNamespace:
    """500 toy "math500" problems; the source output of every 100th problem is long and unclosed (forced at every
    budget), the others short and closed. This session's anchor is complete on both parts; the repo root holds the
    three passed DEV-pilot check records; results/scores/ holds the source's score rows and single_pass.json."""
    long = {0, 101, 200, 301, 400}
    w = make_world(tmp, "math500", 500, ids_of=lambda i: body(4200) if i in long else body(30, 5),
                   engine="vllm==0.33.0", dtype="float16")
    w.long = long
    w.session = session
    probs = w.problems
    for g in (0, 1):
        C.append_jsonl(C.raw_path(C.anchor_run_id(session), g, "math500", w.res),
                       [{"unique_id": p.unique_id, "sample_idx": 0} for p in G.anchor_share(probs, g, 2)])
    (w.tmp / "parity.json").write_text(json.dumps({"kind": "parity", "adapter_sha256": w.sha, "parity": {"pass": True},
                                                   "rule_5_8a": {"fallback_triggered": False}}))
    write_pilot(w.repo)
    write_scores(w)
    return w


def m_argv(w, gpu=0, *extra, backend="vllm", prereg=SHA_B):
    argv = gen_argv(w, gpu, *extra, session=w.session, backend=backend) + ["--gate-record", str(w.tmp / "parity.json")]
    return argv + (["--prereg-commit", prereg] if prereg else [])


class StandInVllm(E.FakeEngine):
    """The fake engine dressed as the real one (guard iii passes), for the MATH-500 path of the toy world only."""
    is_real = True
    name = "vllm==0.33.0"

    def __init__(self, cfg, tok):
        super().__init__(cfg, tok)
        self.row_dtype = "float16"


def test_math500_guards(tmp_path, monkeypatch):
    w = math500_world(tmp_path)
    plan, checks, _ = prep(w, m_argv(w))                                   # every guard passes on the toy world
    assert {bp.budget: len(bp.items) for bp in plan.budgets} == {4096: 3, 2048: 3, 1024: 3}     # part 0: 0, 200, 400
    assert plan.notes["followup_prereg"]["git"].startswith("not checked") and plan.prereg_commit == SHA_B
    with pytest.raises(ValueError, match="debug backend"):                 # guard (iii)
        prep(w, m_argv(w, backend="fake"))
    with pytest.raises(ValueError, match="prereg-commit"):                 # guard (i)
        prep(w, m_argv(w, prereg=None))
    with pytest.raises(ValueError, match="prereg-commit"):
        prep(w, m_argv(w, prereg="abc"))
    with pytest.raises(ValueError, match="DEV only"):
        prep(w, m_argv(w, 0, "--limit", "5"))
    with pytest.raises(ValueError, match="--gate-record"):
        prep(w, [x for x in m_argv(w) if x not in ("--gate-record", str(w.tmp / "parity.json"))])
    (w.repo / "predictions" / "2026-12-05-budget-forcing.md").unlink()
    with pytest.raises(ValueError, match="budget-forcing.md"):            # the follow-up's own pre-registration
        prep(w, m_argv(w))
    (w.repo / "predictions" / "2026-11-19-distillation.md").unlink()
    with pytest.raises(ValueError, match="distillation.md"):
        prep(w, m_argv(w))
    w2 = math500_world(tmp_path / "w2")
    proposed = tmp_path / "proposed.json"
    proposed.write_text(json.dumps({**json.loads(C.THINK_TIE.read_text()), "status": "proposed"}))
    monkeypatch.setattr(C, "THINK_TIE", proposed)
    with pytest.raises(ValueError, match="still 'proposed'"):              # deviation 3 adopted
        prep(w2, m_argv(w2))


def test_math500_anchor_guard(tmp_path):
    w = math500_world(tmp_path)
    p = C.raw_path(C.anchor_run_id(w.session), 1, "math500", w.res)
    C.write_jsonl(p, C.read_jsonl(p)[:-1])
    prep(w, m_argv(w, 0))                                                   # part 0's share is complete
    with pytest.raises(ValueError, match="anchor first"):
        prep(w, m_argv(w, 1))
    with pytest.raises(ValueError, match="anchor first"):
        prep(w, gen_argv(w, 0, session="bf-other", backend="vllm") + ["--prereg-commit", SHA_B, "--gate-record",
                                                                       str(w.tmp / "parity.json")])


@pytest.mark.parametrize("how,match", [
    ("missing", "missing or not JSON"),
    ("not_json", "missing or not JSON"),
    ("all_pass_false", "not every mechanics test passed"),
    ("a_test_failed", "not every mechanics test passed"),
    ("m2_not_run", "M2 did not run"),
    ("other_run", "not the check record of N1k-s0@bf2048 on DEV"),
    ("math500_record", "not the check record"),
])
def test_math500_needs_the_passed_dev_pilot(tmp_path, how, match):
    """Plan §6 / review finding 5: MATH-500 generation is refused unless the repo root holds the three DEV-pilot
    check records, each of its run on DEV with all_pass true, every test passed and M2 run."""
    w = math500_world(tmp_path)
    plan, _, _ = prep(w, m_argv(w))                                        # all three passed: accepted
    assert set(plan.notes["dev_pilot"]["checks"]) == set(BF.DEV_PILOT_CHECKS)
    assert plan.notes["dev_pilot"]["git"].startswith("not checked")
    rel = BF.DEV_PILOT_CHECKS[1]                                           # the B = 2,048 record
    p = w.repo / rel
    if how == "missing":
        p.unlink()
    elif how == "not_json":
        p.write_text("{")
    elif how == "all_pass_false":
        C.write_json(p, pilot_record(rel, all_pass=False))
    elif how == "a_test_failed":
        rec = pilot_record(rel)
        rec["tests"]["M5"]["pass"] = False
        C.write_json(p, rec)
    elif how == "m2_not_run":
        rec = pilot_record(rel)
        rec["tests"]["M2"]["ran"] = False
        C.write_json(p, rec)
    elif how == "other_run":
        C.write_json(p, pilot_record(BF.DEV_PILOT_CHECKS[0]))
    elif how == "math500_record":
        C.write_json(p, pilot_record(rel, dataset="math500"))
    with pytest.raises(ValueError, match=match):
        prep(w, m_argv(w))
    with pytest.raises(ValueError, match="DEV mechanics pilot"):
        BF.check_dev_pilot(w.repo, SHA_A)


def test_dev_pilot_guard_in_a_git_checkout(tmp_path, monkeypatch):
    """Where the repo root is a git checkout, each record must be in the eval commit with the same bytes."""
    write_pilot(tmp_path)
    monkeypatch.setattr(C, "is_git_checkout", lambda root=C.ROOT: True)
    shown = {}
    monkeypatch.setattr(C, "_git", lambda root, *args: SimpleNamespace(returncode=0 if args[1] in shown else 128,
                                                                       stdout=shown.get(args[1], "")))
    with pytest.raises(ValueError, match="does not hold"):
        BF.check_dev_pilot(tmp_path, SHA_A)                                # not committed
    for rel in BF.DEV_PILOT_CHECKS:
        shown[f"{SHA_A}:{rel}"] = (tmp_path / rel).read_text()
    assert BF.check_dev_pilot(tmp_path, SHA_A)["git"] == "checked"
    with pytest.raises(ValueError, match="eval commit"):
        BF.check_dev_pilot(tmp_path, None)
    shown[f"{SHA_A}:{BF.DEV_PILOT_CHECKS[0]}"] = json.dumps(pilot_record(BF.DEV_PILOT_CHECKS[0], all_pass=False))
    with pytest.raises(ValueError, match="does not hold"):                 # committed bytes differ from the checkout
        BF.check_dev_pilot(tmp_path, SHA_A)


def test_the_follow_up_guard_refuses_without_its_predictions_file(tmp_path):
    """A repo root (not a git checkout) whose predictions/ holds only the P1-P5 file: MATH-500 generation is refused.
    A tmp root, not this checkout, so the test stays green once the follow-up's predictions file is committed."""
    (tmp_path / "predictions").mkdir()
    (tmp_path / "predictions" / "2026-11-19-distillation.md").write_text("P1-P5\n")
    with pytest.raises(ValueError, match="budget-forcing.md"):
        BF.check_followup_prereg(tmp_path, SHA_A)
    with pytest.raises(ValueError, match="budget-forcing.md"):
        BF.check_followup_prereg(tmp_path / "no-repo", SHA_A)            # no predictions/ at all
    (tmp_path / "predictions" / "2026-12-05-budget-forcing.md").write_text("follow-up\n")
    info = BF.check_followup_prereg(tmp_path, SHA_A)
    assert list(info["predictions"]) == ["predictions/2026-12-05-budget-forcing.md"]
    assert info["git"].startswith("not checked")
    assert not BF.FOLLOWUP_PREDICTIONS_RE.fullmatch("2026-11-19-distillation.md")
    assert not C.PREDICTIONS_RE.fullmatch("2026-12-05-budget-forcing.md")


def test_math500_end_to_end_with_a_stand_in_engine(tmp_path, monkeypatch):
    w = math500_world(tmp_path)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)              # --backend vllm sets it per process
    with pytest.raises(SystemExit, match="not the real engine"):           # guard (iii) on the engine that runs
        run_gen(w, m_argv(w, 0))
    assert not BF.part_files(rid(4096), "forced", "math500", w.res)
    for g in (0, 1):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert run_gen(w, m_argv(w, g), factory=lambda cfg: StandInVllm(cfg, TOK)) == 0
        assert os.environ["CUDA_VISIBLE_DEVICES"] == str(g)                # one T4 per process (§5.3)
    for b in C.bf_budgets_for(SRC):
        rows = forced_rows(w, b)
        assert {r["unique_id"] for r in rows} == {f"test/x/{i}.json" for i in w.long}
        assert all(r["prereg_commit"] == SHA_B and r["engine"] == "vllm==0.33.0" for r in rows)
        assert BF.main(compose_argv(w, b), problems=w.problems, base_tok=TOK) == 0
        comp = C.read_raw(rid(b), "math500", w.res)
        assert len(comp) == 500 and C.check_complete(comp, [p.unique_id for p in w.problems], [0]) == []
        assert {r["session_id"] for r in comp} == {SRC_SESSION, w.session}
        # score.py takes the composed run as it stands: its checks before any grading (score_main is not called)
        assert SC.read_run(rid(b), "math500", w.res) == comp
        assert SC.check_raw_rows(comp, rid(b), "math500", {p.unique_id: p for p in w.problems}) == []
        ids, samples = SC.required_set(C.get_run(rid(b)), w.problems, 1, "all")
        assert C.check_complete(comp, ids, samples) == [] and SC.prereg_of({rid(b): comp}) == SHA_B
        sp = {"anchors": [], "rerun": [], "dropped_anchors": [], "sessions": [SRC_SESSION], "prereg_commit": SHA_B}
        C.check_score_allowed("math500", [rid(b), C.anchor_run_id(w.session)], "bonus", single_pass_done=True,
                              single_pass=sp)
    rep = json.loads(BF.report_path(rid(4096), "math500", "compose", w.res).read_text())
    assert rep["n_forced"] == 5 and rep["n_rows"] == 500 and rep["forced_sessions"] == [w.session]

@pytest.fixture
def m500_done(tmp_path, monkeypatch):
    """The toy MATH-500 world with both parts generated by the stand-in engine (every budget of N1k-s0)."""
    w = math500_world(tmp_path)
    for g in (0, 1):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert run_gen(w, m_argv(w, g), factory=lambda cfg: StandInVllm(cfg, TOK)) == 0
    return w


def _compose_m500(w, b, src=None, scores=None, sessions=(SRC_SESSION, "k1123-b0"), forced=None):
    src = src if src is not None else w.rows
    return BF.compose_rows([(g, [r for r in src if r["part"] == g]) for g in (0, 1)],
                           forced if forced is not None else forced_rows(w, b), side_rows(w, b), source=SRC, budget=b,
                           dataset="math500", keys=[(p.unique_id, 0) for p in w.problems], decode=TOK.decode,
                           score_rows=[score_row_of(r) for r in w.rows] if scores is None else scores,
                           single_pass_sessions=sessions)


def test_raw_copied_mirrors_score_py():
    assert BF.RAW_COPIED == SC.RAW_COPIED
    assert "output_text" not in BF.RAW_COPIED and "output_token_ids" not in BF.RAW_COPIED
    assert {"n_gen_tokens", "finish_reason", "engine", "session_id", "prompt_sha256", "timestamp"} <= set(BF.RAW_COPIED)


@pytest.mark.parametrize("what,match", [
    ("ids_same_length", "think_closed"),            # a kept source row's close id replaced: same length, same fields
    ("ids_and_text", r"differs from its score row in \['n_gen_tokens'\]"),
    ("engine", r"differs from its score row in \['engine'\]"),
    ("forced_source_ids", r"differs from its score row in \['n_gen_tokens'\]"),
    ("timestamp", r"\['timestamp'\]"),
    ("no_score_row", "no score row"),
    ("duplicate_score_row", "duplicate score row"),
    ("extra_score_row", "score rows without a source row"),
])
def test_compose_checks_the_source_against_its_score_rows(m500_done, what, match):
    """Review finding 4: on MATH-500 every source row must be the row the single pass scored (RAW_COPIED fields, and
    think_closed from its ids). The checks run on the source rows compose reads, against the committed score rows."""
    w, b = m500_done, 4096
    _compose_m500(w, b)                                                    # untouched: accepted
    src, scores = [dict(r) for r in w.rows], [score_row_of(r) for r in w.rows]
    kept = next(n for n, r in enumerate(src) if r["unique_id"] == "test/x/3.json")
    forced = next(n for n, r in enumerate(src) if r["unique_id"] == "test/x/0.json")
    if what == "ids_same_length":
        src[kept]["output_token_ids"] = [1100 if t == C.THINK_CLOSE_ID else t for t in src[kept]["output_token_ids"]]
    elif what == "ids_and_text":
        ids = src[kept]["output_token_ids"] + [1100]
        src[kept].update(output_token_ids=ids, n_gen_tokens=len(ids), output_text=TOK.decode(ids))
    elif what == "engine":
        src[kept]["engine"] = "vllm==0.34.0"
    elif what == "forced_source_ids":
        ids = src[forced]["output_token_ids"][:-1]
        src[forced].update(output_token_ids=ids, n_gen_tokens=len(ids))
    elif what == "timestamp":
        src[kept]["timestamp"] = "2026-12-01T00:00:00Z"
    elif what == "no_score_row":
        scores = scores[:kept] + scores[kept + 1:]
    elif what == "duplicate_score_row":
        scores = scores + [scores[kept]]
    elif what == "extra_score_row":
        scores = scores + [{**scores[kept], "unique_id": "test/x/999.json"}]
    with pytest.raises(ValueError, match=match):
        _compose_m500(w, b, src=src, scores=scores)


def test_compose_on_math500_needs_the_score_files_and_refuses_single_pass_sessions(m500_done):
    """Findings 4 and N5: without results/scores/<R>.jsonl or single_pass.json compose stops on MATH-500; a forced
    row carrying any session of the single pass (here B0's) is refused, not only the source's sessions."""
    w, b = m500_done, 2048
    fr = forced_rows(w, b)
    with pytest.raises(ValueError, match="a session of the single pass"):
        _compose_m500(w, b, forced=_edit(fr, 0, session_id="k1123-b0"))
    with pytest.raises(ValueError, match="a session of the source run"):
        _compose_m500(w, b, forced=_edit(fr, 0, session_id=SRC_SESSION))
    with pytest.raises(ValueError, match="needs N1k-s0's score rows"):
        _compose_m500(w, b, sessions=None)
    score_file, sp_file = C.score_path(SRC, "math500", w.res), C.single_pass_marker(w.res)
    keep = score_file.read_bytes()
    score_file.unlink()
    with pytest.raises(SystemExit, match="N1k-s0.jsonl not found"):
        BF.main(compose_argv(w, b), problems=w.problems, base_tok=TOK)
    score_file.write_bytes(keep)
    sp = sp_file.read_bytes()
    sp_file.unlink()
    with pytest.raises(SystemExit, match="single_pass.json not found"):
        BF.main(compose_argv(w, b), problems=w.problems, base_tok=TOK)
    sp_file.write_bytes(sp)
    assert not C.raw_paths(rid(b), "math500", w.res)                    # nothing was written by the refusals
    assert BF.main(compose_argv(w, b), problems=w.problems, base_tok=TOK) == 0
    rep = json.loads(BF.report_path(rid(b), "math500", "compose", w.res).read_text())
    assert {"scores/N1k-s0.jsonl", "scores/single_pass.json"} <= set(rep["inputs"])


def test_check_on_math500_after_compose(m500_done, capsys):
    """README step 9: `check --dataset math500` runs on every derived run before the bonus pass; counts only."""
    w = m500_done
    for b in C.bf_budgets_for(SRC):
        assert BF.main(compose_argv(w, b), problems=w.problems, base_tok=TOK) == 0
        argv = ["check", "--source", SRC, "--budget", str(b), "--dataset", "math500", "--results-root", str(w.res),
                "--source-root", str(w.src)]
        assert BF.main(argv, problems=w.problems, base_tok=TOK) == 0
        rep = json.loads(BF.report_path(rid(b), "math500", "check", w.res).read_text())
        assert rep["all_pass"] is True and rep["tests"]["M2"]["ran"] and rep["n_keys"] == 500
    assert "output_text" not in capsys.readouterr().out

def test_a_replicate_in_a_results_root_of_its_own(m500_done, monkeypatch):
    """Deviation row 20: a second copy of a derived run lives in a results root of its own (results-bfrep), here with
    the session id of the first copy, as happened for N300-s1. With byte copies of the source's score file and of
    single_pass.json there, compose and check run with --results-root <replicate root> --source-root <the source
    rows>, score.py's checks before grading accept the composed copy, and nothing under the first root changes."""
    w, b = m500_done, 4096
    assert BF.main(compose_argv(w, b), problems=w.problems, base_tok=TOK) == 0
    before = {q: q.read_bytes() for q in sorted(w.res.rglob("*")) if q.is_file()}
    rep = SimpleNamespace(**{**vars(w), "res": w.tmp / "results-bfrep"})
    for g in (0, 1):                                                       # the second session, same id: its anchor
        C.append_jsonl(C.raw_path(C.anchor_run_id(rep.session), g, "math500", rep.res),
                       [{"unique_id": q.unique_id, "sample_idx": 0} for q in G.anchor_share(w.problems, g, 2)])
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        assert run_gen(rep, m_argv(rep, g), factory=lambda cfg: StandInVllm(cfg, TOK)) == 0
    assert [q.name for q in BF.part_files(rid(b), "forced", "math500", rep.res)] == \
        [q.name for q in BF.part_files(rid(b), "forced", "math500", w.res)]         # same names: never one folder
    with pytest.raises(SystemExit, match="N1k-s0.jsonl not found"):        # compose reads the score files there
        BF.main(compose_argv(rep, b), problems=w.problems, base_tok=TOK)
    for src_file in (C.score_path(SRC, "math500", w.res), C.single_pass_marker(w.res)):
        dst = rep.res / src_file.relative_to(w.res)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(src_file.read_bytes())
    assert BF.main(compose_argv(rep, b), problems=w.problems, base_tok=TOK) == 0
    argv = ["check", "--source", SRC, "--budget", str(b), "--dataset", "math500", "--results-root", str(rep.res),
            "--source-root", str(w.src)]
    assert BF.main(argv, problems=w.problems, base_tok=TOK) == 0
    chk = json.loads(BF.report_path(rid(b), "math500", "check", rep.res).read_text())
    assert chk["all_pass"] is True and chk["tests"]["M2"]["ran"]
    comp = C.read_raw(rid(b), "math500", rep.res)
    assert len(comp) == 500 and {r["session_id"] for r in comp} == {SRC_SESSION, w.session}
    assert SC.check_raw_rows(comp, rid(b), "math500", {q.unique_id: q for q in w.problems}) == []
    sp = json.loads(C.single_pass_marker(rep.res).read_text())
    C.check_score_allowed("math500", [rid(b), C.anchor_run_id(rep.session)], "bonus", single_pass_done=True,
                          single_pass=sp)
    assert {q: q.read_bytes() for q in sorted(w.res.rglob("*")) if q.is_file()} == before

# ---------------------------------------------------------------- compose


def test_compose_writes_the_derived_run(dev_done):
    w = dev_done
    for b, want in DEV_FORCED.items():
        assert BF.main(compose_argv(w, b), problems=w.problems, base_tok=TOK) == 0
        for g in (0, 1):
            comp = C.read_jsonl(C.raw_path(rid(b), g, "dev", w.res))
            src = C.read_jsonl(C.raw_path(SRC, g, "dev", w.src))
            assert [r["unique_id"] for r in comp] == [r["unique_id"] for r in src]       # the source's order
            for c, s in zip(comp, src):
                assert C.validate_row(c, "raw") == []
                if int(s["unique_id"][1:]) in want:
                    assert c["session_id"] == "bf-s1" and c["output_token_ids"][:b] == s["output_token_ids"][:b]
                else:
                    assert c == {**s, "run_id": rid(b)} and list(c) == list(s)           # only run_id changed
            src_lines = C.raw_path(SRC, g, "dev", w.src).read_text().splitlines()
            comp_lines = C.raw_path(rid(b), g, "dev", w.res).read_text().splitlines()
            kept = [i for i, s in enumerate(src) if int(s["unique_id"][1:]) not in want]
            assert all(comp_lines[i] == src_lines[i].replace(f'"run_id": "{SRC}"', f'"run_id": "{rid(b)}"', 1)
                       for i in kept)                                                     # byte for byte
        rep = json.loads(BF.report_path(rid(b), "dev", "compose", w.res).read_text())
        assert rep["n_forced"] == len(want) and rep["n_rows"] == 12 and rep["written"]
        assert "output_text" not in json.dumps(rep)
    assert BF.main(compose_argv(w, 4096), problems=w.problems, base_tok=TOK) == 0                    # again: unchanged, no error
    assert json.loads(BF.report_path(rid(4096), "dev", "compose", w.res).read_text())["written"] == []
    p = C.raw_path(rid(4096), 0, "dev", w.res)
    rows = C.read_jsonl(p)
    C.write_jsonl(p, [{**rows[0], "timestamp": "x"}] + rows[1:])
    with pytest.raises(SystemExit, match="other content"):
        BF.main(compose_argv(w, 4096), problems=w.problems, base_tok=TOK)
    C.write_jsonl(C.raw_path(rid(2048), 5, "dev", w.res), [])
    with pytest.raises(SystemExit, match="parts the source does not have"):
        BF.main(compose_argv(w, 2048), problems=w.problems, base_tok=TOK)


def _compose(w, b, src=None, forced=None, sides=None, keys=None):
    src = src if src is not None else w.rows
    parts = [(g, [r for r in src if r["part"] == g]) for g in (0, 1)]
    return BF.compose_rows(parts, forced if forced is not None else forced_rows(w, b),
                           sides if sides is not None else side_rows(w, b), source=SRC, budget=b, dataset="dev",
                           keys=keys if keys is not None else [(p.unique_id, 0) for p in w.problems],
                           decode=TOK.decode)


def _edit(rows, i, **over):
    rows = [dict(r) for r in rows]
    rows[i].update(over)
    return rows


def test_compose_rows_happy_and_limit(dev_done):
    w = dev_done
    parts, counts = _compose(w, 2048)
    assert counts["n_forced"] == 4 and counts["forced_classes"] == {"forced_no_close": 3, "forced_late_close": 1}
    lim = [(p.unique_id, 0) for p in w.problems[:5]]
    with pytest.raises(ValueError, match="not the rule's set"):            # forced rows outside the limit
        _compose(w, 2048, keys=lim)
    keep = {"u000", "u001"}
    parts, counts = _compose(w, 2048, forced=[r for r in forced_rows(w, 2048) if r["unique_id"] in keep],
                             sides=[s for s in side_rows(w, 2048) if s["unique_id"] in keep], keys=lim)
    assert counts["n_rows"] == 5 and counts["n_forced"] == 2


@pytest.mark.parametrize("what,match", [
    ("drop_forced", "not the rule's set"),
    ("extra_forced", "not the rule's set"),
    ("duplicate_forced", "duplicate forced row"),
    ("prefix", "first 4096 ids are not the source's"),
    ("close", "close ids"),
    ("too_long", "tokens > 8192"),
    ("no_close_text", '"</think>"'),
    ("n_gen", "n_gen_tokens"),
    ("bias", "logit_bias_sha256"),
    ("source_session", "session k1124-src is a session of the source"),
    ("part", "part 1 != the source row's 0"),
    ("prereg", "prereg_commit differs"),
    ("dtype", "dtype differs"),
    ("run_id", "run_id"),
    ("from_source", "prompt_sha256"),
    ("no_side", "side records"),
    ("side_field", "side record n_continuation_tokens"),
    ("duplicate_side", "duplicate side record"),
    ("source_incomplete", "source rows"),
    ("source_bias_mix", "different logit_bias_sha256"),
    ("garbage_text", "does not start with decode"),                    # "garbage </think> 42" (review finding 3)
    ("close_only_at_end", "does not start with decode"),               # its only "</think>" at the end
    ("length_short", "a length stop ends at exactly 8192 ids"),        # "length" with 3 continuation ids
    ("stop_at_cap", "only a length stop does"),                        # "stop" with exactly 8,192 ids
])
def test_compose_catches_each_kind_of_tampering(dev_done, what, match):
    w, b = dev_done, 4096
    fr, sd, src = forced_rows(w, b), side_rows(w, b), w.rows
    i = next(n for n, r in enumerate(fr) if r["unique_id"] == "u000")
    ids = fr[i]["output_token_ids"]
    if what == "drop_forced":
        fr, sd = fr[1:], sd[1:]
    elif what == "extra_forced":
        fr = fr + [{**fr[i], "unique_id": "u002"}]
    elif what == "duplicate_forced":
        fr = fr + [fr[i]]
    elif what == "prefix":
        fr = _edit(fr, i, output_token_ids=[7] + ids[1:])
    elif what == "close":
        fr = _edit(fr, i, output_token_ids=ids[:b] + [198, 151668, 198] + ids[b + 3:])
    elif what == "too_long":
        long = ids[:b + 3] + [5] * (8192 - b - 3 + 1)
        fr = _edit(fr, i, output_token_ids=long, n_gen_tokens=len(long))
    elif what == "no_close_text":
        fr = _edit(fr, i, output_text=fr[i]["output_text"].replace("</think>", "<\\think>"))
    elif what == "n_gen":
        fr = _edit(fr, i, n_gen_tokens=fr[i]["n_gen_tokens"] + 1)
    elif what == "bias":
        fr = _edit(fr, i, logit_bias_sha256="e" * 64)
    elif what == "source_session":
        fr = _edit(fr, i, session_id=SRC_SESSION)
    elif what == "part":
        fr = _edit(fr, i, part=1)
    elif what == "prereg":
        fr = _edit(fr, i, prereg_commit=SHA_B)
    elif what == "dtype":
        fr = _edit(fr, i, dtype="float16")
    elif what == "run_id":
        fr = _edit(fr, i, run_id=rid(2048))
    elif what == "from_source":
        fr = _edit(fr, i, prompt_sha256="0" * 64)
    elif what == "no_side":
        sd = [s for s in sd if s["unique_id"] != "u000"]
    elif what == "side_field":
        sd = _edit(sd, next(n for n, s in enumerate(sd) if s["unique_id"] == "u000"), n_continuation_tokens=1)
    elif what == "duplicate_side":
        sd = sd + [sd[0]]
    elif what == "source_incomplete":
        src = [r for r in src if r["unique_id"] != "u005"]
    elif what == "source_bias_mix":
        src = _edit(src, 5, logit_bias_sha256=None)
    elif what == "garbage_text":
        fr = _edit(fr, i, output_text="garbage </think> 42")
    elif what == "close_only_at_end":
        fr = _edit(fr, i, output_text=fr[i]["output_text"].replace("</think>", "") + "</think>")
    elif what == "length_short":
        three = ids[:b + 3] + [5, 6, 7]
        fr = _edit(fr, i, output_token_ids=three, n_gen_tokens=len(three), finish_reason="length", stop_reason=None)
    elif what == "stop_at_cap":
        full = ids[:b + 3] + [5] * (8192 - b - 3)
        fr = _edit(fr, i, output_token_ids=full, n_gen_tokens=len(full), finish_reason="stop", stop_reason=None)
    with pytest.raises(ValueError, match=match):
        _compose(w, b, src=src, forced=fr, sides=sd)


def test_compose_accepts_a_length_stop_at_the_cap(dev_done):
    """A forced row that is a length stop of exactly 8,192 ids (with its side record) passes the new length rule."""
    w, b = dev_done, 4096
    fr, sd = forced_rows(w, b), side_rows(w, b)
    i = next(n for n, r in enumerate(fr) if r["unique_id"] == "u000")
    j = next(n for n, s in enumerate(sd) if s["unique_id"] == "u000")
    full = fr[i]["output_token_ids"][:b + 3] + [1100] * (8192 - b - 3)
    fr = _edit(fr, i, output_token_ids=full, n_gen_tokens=8192, finish_reason="length", stop_reason=None)
    sd = _edit(sd, j, n_continuation_tokens=8192 - b - 3, continuation_finish_reason="length")
    _, counts = _compose(w, b, forced=fr, sides=sd)
    assert counts["forced_finish_reason"]["length"] >= 1 and counts["forced_n_gen_tokens_max"] == 8192

# ---------------------------------------------------------------- check: M1-M5


def test_check_needs_the_composed_run_and_writes_counts(dev_done, capsys, tmp_path):
    """Before compose, M2 is "not run" and all_pass is false (exit 1); after compose every test passes. The three
    DEV records then pass the MATH-500 gate (check_dev_pilot) once copied into a repo root."""
    w = dev_done
    argv = lambda b: ["check", "--source", SRC, "--budget", str(b), "--dataset", "dev",       # noqa: E731
                      "--results-root", str(w.res), "--source-root", str(w.src)]
    assert BF.main(argv(1024), problems=w.problems, base_tok=TOK) == 1
    out = capsys.readouterr().out
    assert all(f"M{i}: pass" in out for i in (1, 3, 4, 5)) and "M2: NOT RUN" in out and "M2: pass" not in out
    rep = json.loads(BF.report_path(rid(1024), "dev", "check", w.res).read_text())
    assert rep["all_pass"] is False and rep["tests"]["M2"]["ran"] is False and rep["tests"]["M2"]["pass"] is False
    assert rep["tests"]["M3"]["forced_by_rule"] == 7 and not rep["tests"]["M2"]["composed_rows_checked"]
    assert rep["tests"]["M5"]["continuation_text_equals_decoded_ids"] == 0     # the fake engine's text is not a decode
    assert rep["tests"]["M3"]["continuation_starts_with_problem"] == 0         # fake texts start with "fake"
    assert BF.dev_pilot_errors(BF.DEV_PILOT_CHECKS[2], rep)                    # such a record does not open MATH-500
    for b in DEV_FORCED:
        assert BF.main(compose_argv(w, b), problems=w.problems, base_tok=TOK) == 0
        assert BF.main(argv(b), problems=w.problems, base_tok=TOK) == 0
        rep = json.loads(BF.report_path(rid(b), "dev", "check", w.res).read_text())
        assert rep["all_pass"] is True and rep["tests"]["M2"]["ran"] and rep["tests"]["M2"]["composed_rows_checked"]
        assert "output_text" not in json.dumps(rep)
    out = capsys.readouterr().out
    assert all(f"M{i}: pass" in out for i in range(1, 6)) and "NOT RUN" not in out
    for rel in BF.DEV_PILOT_CHECKS:                                           # check's own records open the gate
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes((w.res / Path(rel).relative_to("results")).read_bytes())
    assert BF.check_dev_pilot(tmp_path, SHA_A)["git"].startswith("not checked")
    assert [str(BF.report_path(rid(b), "dev", "check", Path("results"))) for b in C.bf_budgets_for(SRC)] == \
        list(BF.DEV_PILOT_CHECKS)


def _mech(w, b, forced=None, composed=None, src=None):
    return BF.mechanics(src or w.rows, forced if forced is not None else forced_rows(w, b), source=SRC, budget=b,
                        dataset="dev", keys=[(p.unique_id, 0) for p in w.problems], decode=TOK.decode,
                        composed=composed)["tests"]


def test_mechanics_tests_fail_on_their_defects(dev_done):
    w, b = dev_done, 2048
    fr = forced_rows(w, b)
    i = next(n for n, r in enumerate(fr) if r["unique_id"] == "u000")
    ids, text = fr[i]["output_token_ids"], fr[i]["output_text"]
    parts, _ = _compose(w, b)
    comp = [r for g in sorted(parts) for r in parts[g]]
    assert all(t["pass"] for t in _mech(w, b, composed=comp).values())
    t = _mech(w, b)                                                       # no composed rows: M2 is not run
    assert not t["M2"]["pass"] and t["M2"]["ran"] is False and all(t[m]["pass"] for m in ("M1", "M3", "M4", "M5"))
    assert not _mech(w, b, _edit(fr, i, output_token_ids=[7] + ids[1:]))["M1"]["pass"]
    assert not _mech(w, b, _edit(fr, i, output_token_ids=ids[:b] + [198, 198, 271] + ids[b + 3:]))["M1"]["pass"]
    t = _mech(w, b, fr + [{**fr[i], "unique_id": "u002"}], composed=comp)
    assert not t["M2"]["pass"] and t["M2"]["forced_rows_of_kept_outputs"] == 1
    j = next(n for n, r in enumerate(comp) if r["unique_id"] == "u002")      # a kept row
    t = _mech(w, b, composed=_edit(comp, j, output_text="changed"))
    assert not t["M2"]["pass"] and t["M2"]["ran"] and t["M2"]["kept_rows_differing"] == 1
    t = _mech(w, b, composed=comp[:j] + comp[j + 1:])                     # a kept row missing: M2 is not run
    assert not t["M2"]["pass"] and t["M2"]["ran"] is False and t["M2"]["kept_rows_missing_from_composed"] == 1
    t = _mech(w, b, composed=[])                                          # an empty composed run proves nothing
    assert not t["M2"]["pass"] and t["M2"]["ran"] is False
    prefix0 = TOK.decode(w.rows[0]["output_token_ids"][:b] + CLOSE)
    t = _mech(w, b, _edit(fr, i, output_text=prefix0 + "Problem: 3"), composed=comp)   # N4: counted, not a failure
    assert t["M3"]["continuation_starts_with_problem"] == 1 and t["M3"]["pass"]
    t = _mech(w, b, fr[:i] + fr[i + 1:])
    assert not t["M3"]["pass"] and t["M3"]["missing_forced_rows"] == 1
    assert not _mech(w, b, _edit(fr, i, finish_reason="abort"))["M3"]["pass"]
    prefix = TOK.decode(w.rows[0]["output_token_ids"][:b] + CLOSE)
    t = _mech(w, b, _edit(fr, i, output_text=prefix, stop_reason="\n\nProblem:", finish_reason="stop"))
    assert not t["M3"]["pass"] and t["M3"]["empty_continuation_stopped_by_string"] == 1
    t = _mech(w, b, _edit(fr, i, output_token_ids=ids + [5] * 8200))
    assert not t["M4"]["pass"] and t["M4"]["outputs_over_cap"] == 1
    assert not _mech(w, b, _edit(fr, i, output_text=text.replace("</think>", "")))["M4"]["pass"]
    t = _mech(w, b, _edit(fr, i, output_text="x" + text))
    assert not t["M5"]["pass"] and t["M5"]["text_not_prefix_plus_continuation"] == 1
    stop_src = [dict(r) for r in w.rows]
    stop_src[0]["output_token_ids"] = [1000 + ord(c) for c in "\n\nProblem:"] + stop_src[0]["output_token_ids"][10:]
    t = _mech(w, b, [{**r, "output_token_ids": stop_src[0]["output_token_ids"][:b] + CLOSE + r["output_token_ids"][b + 3:]}
                     if r["unique_id"] == "u000" else r for r in fr], src=stop_src)
    assert not t["M3"]["pass"] and t["M3"]["prefix_holds_stop_string"] == 1


def test_check_exit_code_on_a_failure(dev_done, capsys):
    w = dev_done
    f = BF.part_files(rid(4096), "forced", "dev", w.res)[0]
    rows = C.read_jsonl(f)
    C.write_jsonl(f, [{**rows[0], "output_text": "x" + rows[0]["output_text"]}] + rows[1:])
    argv = ["check", "--source", SRC, "--budget", "4096", "--dataset", "dev", "--results-root", str(w.res),
            "--source-root", str(w.src)]
    assert BF.main(argv, problems=w.problems, base_tok=TOK) == 1
    assert "M5: FAIL" in capsys.readouterr().out

# ---------------------------------------------------------------- the Kaggle kernel


def test_run_session_runs_the_anchor_alone():
    """bf_math500.py runs the session anchor through run_session.py as it stands: `--runs B0-anchor-<session>`."""
    assert RS.session_steps(["B0-anchor-k1205-bf-n1k-s0-v1"], "math500", "k1205-bf-n1k-s0-v1") == \
        ["B0-anchor-k1205-bf-n1k-s0-v1"]
    a = RS.main.__globals__["argparse"].Namespace(
        dataset="math500", n_gpus=2, k=1, session_id="k1205-bf-n1k-s0-v1", data_root=Path("/d"), hashes=Path("/h"),
        results_root=Path("/r"), subset="all", dtype="half", prereg_commit=SHA_B, eval_commit=SHA_A,
        enforce_eager=False, tensor_parallel_size=1, pipeline_parallel_size=1, gate_record=None, shard_size=10,
        version_start_epoch=1.0, ref_seconds_per_output=["B0=22.2"])
    cmd = RS.generate_cmd("B0-anchor-k1205-bf-n1k-s0-v1", 1, a, {})
    assert "--adapter-dir" not in cmd and "--gate-record" not in cmd and cmd[cmd.index("--k") + 1] == "1"
    assert cmd[cmd.index("--ref-seconds-per-output") + 1] == "22.2"


KERNEL = ROOT / "eval" / "kaggle" / "bf_math500.py"


def _kernel_env(inp: Path, work: Path) -> dict:
    return {**os.environ, "BC3705_INPUT": str(inp), "BC3705_WORK": str(work), "BC3705_PLAN_ONLY": "1"}


EXPECT_LINE = re.compile(r'^(    "[^"]+": )"[^"]*",$', re.M)       # the EXPECT entries of the kernel
COMMIT_LINE = re.compile(r'^EVAL_COMMIT = "[^"]*"', re.M)


def _with_values(text: str, commit: str, sha: str) -> str:
    """The kernel's text with EVAL_COMMIT and every EXPECT value set, whatever they hold now (placeholders before
    the code is frozen, real values after), so these tests pass either way."""
    return EXPECT_LINE.sub(lambda m: f'{m.group(1)}"{sha}",', COMMIT_LINE.sub(f'EVAL_COMMIT = "{commit}"', text))


def test_kernel_refuses_while_placeholders_are_there(tmp_path):
    assert len(EXPECT_LINE.findall(KERNEL.read_text())) == 9 and COMMIT_LINE.search(KERNEL.read_text())
    kernel = tmp_path / "kernel.py"
    kernel.write_text(_with_values(KERNEL.read_text(), "<EVAL_COMMIT>", "<sha256>"))
    p = subprocess.run([sys.executable, str(kernel)], env=_kernel_env(tmp_path, tmp_path), capture_output=True,
                       text=True)
    assert p.returncode == 1 and "placeholders not filled in" in p.stderr and "EVAL_COMMIT" in p.stderr
    kernel.write_text(_with_values(KERNEL.read_text(), SHA_A, "<sha256>"))
    p = subprocess.run([sys.executable, str(kernel)], env=_kernel_env(tmp_path, tmp_path), capture_output=True,
                       text=True)
    assert p.returncode == 1 and "EXPECT[eval/budget_force.py]" in p.stderr and "'EVAL_COMMIT'" not in p.stderr


def _kernel_inputs(tmp: Path, dataset: str) -> tuple[Path, Path]:
    """A filled-in copy of the kernel and a toy /kaggle/input tree."""
    inp = tmp / "input"
    code = inp / "bc3705-code"
    text = KERNEL.read_text()
    expect = [m.group(1).strip()[1:-2] for m in EXPECT_LINE.finditer(text)]
    for rel in expect + ["eval/generate.py", "predictions/2026-12-05-budget-forcing.md",
                         "results/summary/logprobs/parity-n1k-s0.json"]:
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text("x\n")
    write_pilot(code)                                                      # the DEV pilot's three passed records
    (inp / "bc3705-data" / "raw").mkdir(parents=True)
    (inp / "bc3705-data" / "raw" / "math500-test.jsonl").write_text("x\n")
    (inp / "bc3705-adapter-n1k-s0").mkdir()
    (inp / "bc3705-adapter-n1k-s0" / "adapter_model.safetensors").write_bytes(b"w")
    raw = inp / "bc3705-out-src" / "results" / ("raw" if dataset == "math500" else "raw/dev")
    raw.mkdir(parents=True)
    (raw / "N1k-s0.part-0.jsonl").write_text("{}\n")
    text = _with_values(text, SHA_A, hashlib.sha256(b"x\n").hexdigest())
    if dataset == "dev":
        text = text.replace('DATASET = "math500"', 'DATASET = "dev"', 1)
    kernel = tmp / "kernel.py"
    kernel.write_text(text)
    return kernel, inp


@pytest.mark.parametrize("dataset", ["math500", "dev"])
def test_kernel_plan_only(tmp_path, dataset):
    kernel, inp = _kernel_inputs(tmp_path, dataset)
    p = subprocess.run([sys.executable, str(kernel)], env=_kernel_env(inp, tmp_path / "work"), capture_output=True,
                       text=True)
    assert p.returncode == 0, p.stderr
    plans = [ln[5:].split() for ln in p.stdout.splitlines() if ln.startswith("PLAN ")]
    assert len(plans) == 3
    src_root = str(inp / "bc3705-out-src" / "results")
    for gpu, cmd in zip((0, 1), plans[1:]):
        assert cmd[1:3] == ["eval/budget_force.py", "generate"] and cmd[cmd.index("--gpu") + 1] == str(gpu)
        assert cmd[cmd.index("--source-root") + 1] == src_root and cmd[cmd.index("--source") + 1] == "N1k-s0"
        assert cmd[cmd.index("--eval-commit") + 1] == SHA_A and cmd[cmd.index("--shard-size") + 1] == "10"
        assert "--deadline-epoch" in cmd and "--budgets" not in cmd          # budgets: C.bf_budgets_for(SOURCE)
        if dataset == "math500":
            assert cmd[cmd.index("--prereg-commit") + 1] == "2a81e0e0e9992118a2907569b3cbb4d3c2be5885"
            assert "--gate-record" in cmd and "--limit" not in cmd
        else:
            assert cmd[cmd.index("--limit") + 1] == "50" and "--prereg-commit" not in cmd and "--gate-record" not in cmd
    session = plans[1][plans[1].index("--session-id") + 1]
    if dataset == "math500":
        assert re.fullmatch(r"k\d{4}-bf-n1k-s0-v1", session)
        assert plans[0][1:3] == ["eval/kaggle/run_session.py", "run"]
        assert plans[0][plans[0].index("--runs") + 1:plans[0].index("--runs") + 2] == [f"B0-anchor-{session}"]
    else:
        assert re.fullmatch(r"k\d{4}-bfdev-n1k-s0-v1", session) and "snapshot_download" in " ".join(plans[0])
    os.remove(inp / "bc3705-code" / "eval" / "common.py")                   # a code input that is not EVAL_COMMIT
    (inp / "bc3705-code" / "eval" / "common.py").write_text("y\n")
    p = subprocess.run([sys.executable, str(kernel)], env=_kernel_env(inp, tmp_path / "work"), capture_output=True,
                       text=True)
    assert p.returncode == 1 and "eval/common.py sha256" in p.stderr


def test_kernel_refuses_math500_without_the_follow_up_predictions(tmp_path):
    kernel, inp = _kernel_inputs(tmp_path, "math500")
    (inp / "bc3705-code" / "predictions" / "2026-12-05-budget-forcing.md").unlink()
    p = subprocess.run([sys.executable, str(kernel)], env=_kernel_env(inp, tmp_path / "work"), capture_output=True,
                       text=True)
    assert p.returncode == 1 and "budget-forcing.md" in p.stderr


@pytest.mark.parametrize("how", ["missing", "all_pass_false", "m2_not_run"])
def test_kernel_refuses_math500_before_the_dev_pilot_passed(tmp_path, how):
    """The cell checks the three DEV-pilot records (BF.DEV_PILOT_CHECKS) before pip and the anchor."""
    kernel, inp = _kernel_inputs(tmp_path, "math500")
    rel = BF.DEV_PILOT_CHECKS[2]
    p = inp / "bc3705-code" / rel
    if how == "missing":
        p.unlink()
    elif how == "all_pass_false":
        C.write_json(p, pilot_record(rel, all_pass=False))
    else:
        rec = pilot_record(rel)
        rec["tests"]["M2"]["ran"] = False
        C.write_json(p, rec)
    r = subprocess.run([sys.executable, str(kernel)], env=_kernel_env(inp, tmp_path / "work"), capture_output=True,
                       text=True)
    assert r.returncode == 1 and rel in r.stderr and "PLAN " not in r.stdout
    dev_kernel, dev_inp = _kernel_inputs(tmp_path / "dev", "dev")          # the pilot itself needs no records
    for q in BF.DEV_PILOT_CHECKS:
        (dev_inp / "bc3705-code" / q).unlink()
    r = subprocess.run([sys.executable, str(dev_kernel)], env=_kernel_env(dev_inp, tmp_path / "dev" / "work"),
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_kernel_version_rules(tmp_path):
    kernel, inp = _kernel_inputs(tmp_path, "math500")
    prev = inp / "prev-output" / "results" / "raw" / "bf"
    prev.mkdir(parents=True)
    (prev / "N1k-s0@bf4096.forced.part-0.jsonl").write_text("{}\n")
    p = subprocess.run([sys.executable, str(kernel)], env=_kernel_env(inp, tmp_path / "work"), capture_output=True,
                       text=True)
    assert p.returncode == 1 and "raise VERSION" in p.stderr
    v2 = tmp_path / "kernel2.py"
    v2.write_text(kernel.read_text().replace("VERSION = 1 ", "VERSION = 2 ", 1))
    p = subprocess.run([sys.executable, str(v2)], env=_kernel_env(inp, tmp_path / "work"), capture_output=True,
                       text=True)
    assert p.returncode == 0 and "-v2" in p.stdout
