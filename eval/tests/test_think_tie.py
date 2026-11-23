"""Tests for deviations 3, 4, 6 and 8 (docs/deviations.md): the </think> tie-merge bias and its manifest, the row
field and resume keys, the §5.12 item 8 check, the pilot's mechanics tests (eval/close_probe.py), the measured-cost
k rule and the shard deadline guard.

  python -m pytest -q eval/tests/test_think_tie.py

No model runs. The real manifest (manifests/think_tie.json, built from the pinned safetensors) is read explicitly;
every other test uses conftest.py's temporary copy with a stand-in Ref entry.
"""
import json
import math
import random
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import close_probe as CP  # noqa: E402
from eval import common as C  # noqa: E402
from eval import engines as E  # noqa: E402
from eval import generate as G  # noqa: E402
from eval import k_rule as K  # noqa: E402
from eval import logprob_vllm as LV  # noqa: E402
from eval import think_tie as TT  # noqa: E402
from eval.kaggle import run_session as RS  # noqa: E402

REAL = C.MANIFESTS / "think_tie.json"
LN = math.log(2228)
HAVE_DATA = (C.DATA / "dev" / "DEV.jsonl").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="gitignored data/ not present")

# ---------------------------------------------------------------- the committed manifest (deviation 3 numbers)


def test_real_manifest_base_entry_has_the_declared_values():
    e = C.think_tie_entry(C.BASE_MODEL, C.BASE_REVISION, REAL)
    assert e["n_class"] == 2228 and e["ids_sha256"].startswith("b3c4dc4d8d118b18")
    assert e["n_class_at"] == {"0.0003": 2228, "0.001": 2228, "0.003": 2228, "0.01": 2236}
    assert e["n_bit_identical"] == 582 and abs(e["row_norm"] - 0.357) < 1e-3
    ids = set(e["ids"])
    assert sum(i < 151643 for i in ids) == 1936 and set(range(151644, 151936)) <= ids
    assert C.THINK_OPEN_ID in ids and C.IM_END_ID in ids and C.EOS_ID not in ids
    assert {int(k): v for k, v in e["bias"].items()} == {151668: LN}
    assert TT.m1_errors(e) == []
    assert e["shard"] == "model-00001-of-00003.safetensors"


def test_real_manifest_is_recorded_in_hashes_json():
    entry = C.eval_files()["manifests/think_tie.json"]
    assert entry["sha256"] == C.sha256_file(REAL)
    assert entry["checkpoints"] == [C.checkpoint_key(C.BASE_MODEL, C.BASE_REVISION)]


def test_ref_has_no_entry_in_the_committed_manifest_so_ref_cannot_be_sampled_yet():
    with pytest.raises(ValueError, match="no entry for Qwen/Qwen3-4B@"):
        C.logit_bias_for("Ref", REAL)

# ---------------------------------------------------------------- the rule and its hashes


def test_tie_bias_rule():
    assert C.tie_bias(1) == {}
    assert C.tie_bias(2228) == {151668: LN}
    assert C.tie_bias(2) == {151668: math.log(2)}
    for bad in (0, -1, True, 2.0):
        with pytest.raises(ValueError):
            C.tie_bias(bad)


def test_bias_sha256_encoding_is_pinned():
    want = C.sha256_hex(json.dumps({"151668": LN}, sort_keys=True, separators=(",", ":")))
    assert C.bias_sha256({151668: LN}) == want == C.bias_sha256({"151668": LN})
    assert C.bias_sha256({}) is None and C.bias_sha256(None) is None
    assert C.bias_sha256({151668: LN}) == C.think_tie_entry(C.BASE_MODEL, C.BASE_REVISION, REAL)["logit_bias_sha256"]
    assert C.tie_ids_sha256([3, 1, 2]) == C.sha256_hex("[1, 2, 3]")          # default separators, sorted


def _tampered(tmp_path, **change):
    doc = json.loads(REAL.read_text())
    key = C.checkpoint_key(C.BASE_MODEL, C.BASE_REVISION)
    doc["checkpoints"][key] = {**doc["checkpoints"][key], **change}
    p = tmp_path / "tie.json"
    p.write_text(json.dumps(doc))
    return p


def test_inconsistent_manifest_entries_are_refused(tmp_path):
    e = C.think_tie_entry(C.BASE_MODEL, C.BASE_REVISION, REAL)
    cases = {"ids_sha256": {"ids": e["ids"][:-1]},
             "bias": {"bias": {"151668": 5.0}},
             "EOS": {"ids": sorted(e["ids"] + [C.EOS_ID]), "n_class": 2229,
                     "ids_sha256": C.tie_ids_sha256(e["ids"] + [C.EOS_ID])},
             "logit_bias_sha256": {"logit_bias_sha256": "0" * 64},
             "threshold": {"threshold": 1e-2}}
    for match, change in cases.items():
        with pytest.raises(ValueError, match=match):
            C.think_tie_entry(C.BASE_MODEL, C.BASE_REVISION, _tampered(tmp_path, **change))


def test_missing_manifest_is_refused(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        C.load_think_tie(tmp_path / "none.json")

# ---------------------------------------------------------------- building a class from bf16 bytes


def _bf16(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0] >> 16


def test_bf16_widening_is_exact():
    vals = [0.0, 1.0, -2.5, 0.3566, 1e-5, 3.0e38]
    u = np.array([_bf16(v) for v in vals], dtype=np.uint16)
    back = TT.bf16_to_f32(u)
    for v, b in zip(vals, back):
        assert struct.unpack("<f", struct.pack("<I", _bf16(v) << 16))[0] == b


def _toy_matrix(n=151936, h=8, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.normal(0, 1, (n, h)).astype(np.float32)
    v = np.full(h, 0.0625, dtype=np.float32)       # 2^-4: one bf16 step above it is 2^-11 = 4.88e-4
    tie = [7, 900, 151644, 151667, 151668, 151935]
    m[tie] = v                                     # exact copies
    m[1234] = v
    m[1234, 0] += np.float32(2 ** -11)             # L2 4.9e-4: within 1e-3, not within 3e-4, not bit-identical
    m[4321] = v
    m[4321, 0] += np.float32(8 * 2 ** -11)         # L2 3.9e-3: within 1e-2 only
    u16 = (m.view(np.uint32) >> 16).astype(np.uint16)
    return u16, sorted(tie + [1234])


def test_tie_class_on_a_toy_matrix():
    u16, want = _toy_matrix()
    res = TT.tie_class(u16, chunk=50_000)
    assert res["ids"] == want and res["n_class"] == len(want)
    assert res["n_bit_identical"] == 6
    assert res["n_class_at"] == {"0.0003": len(want) - 1, "0.001": len(want), "0.003": len(want),
                                 "0.01": len(want) + 1}
    assert res["bias"] == {"151668": math.log(len(want))}
    assert res["logit_bias_sha256"] == C.bias_sha256({151668: math.log(len(want))})
    assert res["eos_in_class"] is False


def test_safetensors_reader_on_a_handmade_file(tmp_path):
    u16, _ = _toy_matrix(n=151936, h=4)
    data = u16.astype("<u2").tobytes()
    header = {"model.embed_tokens.weight": {"dtype": "BF16", "shape": list(u16.shape), "data_offsets": [0, len(data)]}}
    hb = json.dumps(header).encode()
    p = tmp_path / "m.safetensors"
    p.write_bytes(struct.pack("<Q", len(hb)) + hb + data)
    rows = TT.tensor_rows_bf16(p)
    assert rows.shape == u16.shape and np.array_equal(np.asarray(rows[151668]), u16[151668])
    bad = {"model.embed_tokens.weight": {**header["model.embed_tokens.weight"], "dtype": "F32"}}
    hb2 = json.dumps(bad).encode()
    p2 = tmp_path / "f32.safetensors"
    p2.write_bytes(struct.pack("<Q", len(hb2)) + hb2 + data)
    with pytest.raises(ValueError, match="BF16"):
        TT.tensor_rows_bf16(p2)


def test_merge_entry_refuses_a_different_class_unless_replaced():
    e = C.think_tie_entry(C.BASE_MODEL, C.BASE_REVISION, REAL)
    doc = TT.merge_entry(None, e)
    assert TT.merge_entry(doc, {**e, "built_utc": "later"})["checkpoints"][C.checkpoint_key(e["model"], e["revision"])][
        "built_utc"] == e["built_utc"]                              # same class: the first build is kept
    other = {**e, "ids_sha256": "f" * 64}
    with pytest.raises(ValueError, match="another class"):
        TT.merge_entry(doc, other)
    assert TT.merge_entry(doc, other, replace=True)["checkpoints"][C.checkpoint_key(e["model"], e["revision"])] == other

# ---------------------------------------------------------------- sampling, rows, resume


def test_sampling_kwargs_carry_the_bias_for_base_groups_only():
    for g in ("B0", "B0z", "B0m", "student"):
        assert C.sampling_kwargs(g, 2)["logit_bias"] == {151668: LN}
        assert C.logit_bias_sha256_for(g) == C.bias_sha256({151668: LN})
    assert "logit_bias" not in C.sampling_kwargs("Ref", 2) and C.logit_bias_sha256_for("Ref") is None


def test_legacy_rows_without_the_field_validate_and_read_as_null():
    from eval.tests.test_score import raw_row
    r = raw_row("B0", "u1", 0, "x")
    assert r["logit_bias_sha256"] == C.bias_sha256({151668: LN}) and C.validate_row(r, "raw") == []
    legacy = {k: v for k, v in r.items() if k != "logit_bias_sha256"}
    assert C.validate_row(legacy, "raw") == []
    assert C.with_legacy_nulls(legacy)["logit_bias_sha256"] is None
    assert C.validate_row({**r, "logit_bias_sha256": 5}, "raw") == ["logit_bias_sha256 has type int"]
    score = {k: v for k, v in legacy.items() if k not in C.RAW_ONLY_FIELDS}
    assert not any("logit_bias" in e for e in C.validate_row(score, "score"))


def test_check_sampling_limits_the_bias():
    ok = C.sampling_kwargs("B0", 0)
    E.check_sampling(ok)
    with pytest.raises(ValueError, match="at most 1024"):
        E.check_sampling({**ok, "logit_bias": {i: -100.0 for i in range(1025)}})
    with pytest.raises(ValueError, match="int token ids"):
        E.check_sampling({**ok, "logit_bias": {"151668": 1.0}})
    with pytest.raises(ValueError, match="non-empty"):
        E.check_sampling({**ok, "logit_bias": {}})


def test_model_runner_line():
    assert E.model_runner(["x", "INFO 11-21 [gpu_worker.py:513] Using V2 Model Runner"]) == "V2"
    assert E.model_runner(["nothing"]) is None
    assert E.LineTee.KEEP.search("Using V2 Model Runner")


def test_item_8_check_passes_and_catches_a_dropped_bias():
    eng = E.FakeEngine(E.EngineConfig("B0z", 12288))
    res = G.logit_bias_check(eng, "B0z", [0, 1, 2])
    assert res["ok"] and res["n_class"] == 2228 and res["manifest_logit_bias_sha256"] == C.bias_sha256({151668: LN})

    class Dropper(E.FakeEngine):
        def sampling_view(self, sampling):
            return super().sampling_view({k: v for k, v in sampling.items() if k != "logit_bias"})
    bad = G.logit_bias_check(Dropper(E.EngineConfig("B0z", 12288)), "B0z", [0, 1])
    assert not bad["ok"] and "samples [0, 1]" in bad["errors"][0]
    ref = G.logit_bias_check(E.FakeEngine(E.EngineConfig("Ref", 33010), eos_token_id=C.IM_END_ID), "Ref", [0])
    assert ref["ok"] and ref["manifest_logit_bias_sha256"] is None


@pytest.fixture(scope="module")
def base_tok():
    try:
        return C.load_tokenizer("base")
    except Exception as e:  # offline
        pytest.skip(f"pinned base tokenizer not available: {e}")


def _dev_hashes(tmp_path, base_tok, groups=("B0z",)):
    from eval import prompts as PR
    h = tmp_path / "hashes.json"
    h.write_bytes(C.HASHES.read_bytes())
    dev = C.load_problems("dev", C.DATA, h)
    ctx = PR.make_context(groups, "dev", dev, hashes_path=h, base_tok=base_tok)
    C.update_eval_files(h, "prompt_ids", {"dev": PR.group_hashes(dev, ctx, groups)})
    return h


def _argv(tmp_path, h, *extra, run="B0z", k="2", subset="first:8"):
    return ["--run", run, "--dataset", "dev", "--gpu", "0", "--k", k, "--session-id", "mac-tie", "--backend", "fake",
            "--subset", subset, "--hashes", str(h), "--results-root", str(tmp_path / "res"), *extra]


@needs_data
def test_rows_carry_the_hash_and_legacy_rows_block_resume(tmp_path, base_tok):
    h = _dev_hashes(tmp_path, base_tok)
    ok = lambda: {"ok": True}
    assert G.main(_argv(tmp_path, h), extract_runner=ok, base_tok=base_tok) == 0
    path = C.raw_path("B0z", 0, "dev", tmp_path / "res")
    rows = C.read_jsonl(path)
    assert rows and all(r["logit_bias_sha256"] == C.bias_sha256({151668: LN}) for r in rows)
    rec = json.loads((tmp_path / "res" / "sessions" / "mac-tie.json").read_text())["records"][0]
    assert rec["checklist"]["8_logit_bias"]["ok"] and rec["think_tie"]["n_class"] == 2228
    # a part file holding setup-1 rows (no field, i.e. generated without the bias) refuses to be resumed into
    C.write_jsonl(path, [{k: v for k, v in r.items() if k != "logit_bias_sha256"} for r in rows])
    with pytest.raises(SystemExit, match="logit_bias_sha256"):
        G.main(_argv(tmp_path, h), extract_runner=ok, base_tok=base_tok)


@needs_data
def test_deadline_guard_before_and_during_generation(tmp_path, base_tok):
    h = _dev_hashes(tmp_path, base_tok)
    ok = lambda: {"ok": True}
    with pytest.raises(SystemExit, match="needs --ref-seconds-per-output"):
        G.main(_argv(tmp_path, h, "--deadline-epoch", "1"), extract_runner=ok, base_tok=base_tok)
    # the deadline has passed: the engine is not loaded and nothing is written
    assert G.main(_argv(tmp_path, h, "--deadline-epoch", "1", "--ref-seconds-per-output", "100"), extract_runner=ok,
                  base_tok=base_tok) == 0
    assert not C.raw_path("B0z", 0, "dev", tmp_path / "res").exists()
    rec = json.loads((tmp_path / "res" / "sessions" / "mac-tie.json").read_text())["records"][-1]
    assert rec["status"] == "deadline"
    # during: the first shard fits, the second does not (fake clock: +400 s per call, deadline at 2,700 s)
    a = G.build_parser().parse_args(_argv(tmp_path, h, "--shard-size", "2", "--deadline-epoch", "2700",
                                          "--ref-seconds-per-output", "1e-9"))
    plan, _, _ = G.prepare(a, base_tok=base_tok)
    t = [0.0]

    def clk():
        t[0] += 400.0
        return t[0]
    res = G.generate_run(plan, E.FakeEngine(G.engine_config(plan, a), base_tok), log=lambda *x, **y: None, clock=clk)
    assert res["stopped_by_deadline"] and res["stopped_at_shard"] == 1 and res["written"] == 2 * 2
    assert len(C.read_jsonl(plan.out_path)) == 4


def test_shard_fits():
    assert G.shard_fits(0, None, 10, 0, None)
    assert G.shard_fits(0, 1250, 10, 0, 100)            # 1.25 x 1,000 = 1,250
    assert not G.shard_fits(1, 1250, 10, 0, 100)
    assert not G.shard_fits(0, 1000, 1, 900, 1)          # the longest shard so far dominates

# ---------------------------------------------------------------- run_session passthrough (deviation 8)


def _rs_args(**over):
    import argparse
    base = dict(dataset="dev", n_gpus=2, k=4, session_id="k1", data_root=Path("d"), hashes=Path("h.json"),
                results_root=Path("r"), subset="first:50", dtype="half", prereg_commit=None, eval_commit="e" * 40,
                gpu_memory_utilization=None, enforce_eager=False, tensor_parallel_size=1, pipeline_parallel_size=1,
                gate_record=None, shard_size=None, version_start_epoch=None, deadline_hours=RS.DEADLINE_HOURS,
                ref_seconds_per_output=None)
    return argparse.Namespace(**{**base, **over})


def test_run_session_passes_shard_size_and_the_deadline():
    cmd = RS.generate_cmd("B0", 0, _rs_args(), {})
    assert "--shard-size" not in cmd and "--deadline-epoch" not in cmd          # unchanged until deviation 8
    cmd = RS.generate_cmd("B0z", 1, _rs_args(shard_size=10, version_start_epoch=1000.0,
                                             ref_seconds_per_output=["B0z=9.5", "student=220"]), {})
    i = cmd.index("--shard-size")
    assert cmd[i + 1] == "10"
    j = cmd.index("--deadline-epoch")
    assert float(cmd[j + 1]) == 1000.0 + 11.5 * 3600 and cmd[cmd.index("--ref-seconds-per-output") + 1] == "9.5"
    cmd = RS.generate_cmd("N1k-s0", 0, _rs_args(version_start_epoch=0.0, ref_seconds_per_output=["student=220"]),
                          {"N1k-s0": "/a"})
    assert cmd[cmd.index("--ref-seconds-per-output") + 1] == "220"             # the group's value
    with pytest.raises(ValueError, match="reference per-output time"):
        RS.generate_cmd("B0", 0, _rs_args(version_start_epoch=0.0, ref_seconds_per_output=["B0z=1"]), {})
    with pytest.raises(ValueError, match="> 0"):
        RS.parse_ref_seconds(["B0=0"])
    with pytest.raises(ValueError):
        RS.parse_ref_seconds(["nope=1"])


def test_logprob_vllm_enforce_eager_flag():
    assert "enforce_eager" not in LV.engine_kwargs("half", True)
    assert LV.engine_kwargs("half", True, enforce_eager=True)["enforce_eager"] is True

# ---------------------------------------------------------------- deviation 6: measured k


def _session(sid, run, parts, bias="any", dataset="dev"):
    tie = {} if bias == "any" else {"think_tie": {"logit_bias_sha256": bias}}
    return {"session_id": sid, "records": [
        {"kind": "generate", "run_id": run, "status": "ok", "part": g, "started": s, "finished": f, "dataset": dataset,
         "result": {"written": n}, **tie} for g, (s, f, n) in enumerate(parts)]}


def test_measured_cost_spans_parts_and_sums_invocations():
    s1 = _session("a", "N1k-s0", [("2026-11-21T00:00:00Z", "2026-11-21T01:00:00Z", 50),
                                  ("2026-11-21T00:00:10Z", "2026-11-21T01:30:00Z", 50)])
    s2 = _session("b", "N1k-s0", [("2026-11-22T00:00:00Z", "2026-11-22T00:30:00Z", 100)])
    m = K.measured_cost({"a": s1, "b": s2}, "N1k-s0")
    assert m["outputs"] == 200 and abs(m["c"] - (1.5 + 0.5) / 200) < 1e-12
    with pytest.raises(ValueError, match="no finished"):
        K.measured_cost({"a": s1}, "B0")
    # row 6: only records that ran with the bias (and on DEV) count
    sha = C.bias_sha256({151668: LN})
    biased = _session("c", "N1k-s0", [("2026-11-22T00:00:00Z", "2026-11-22T02:00:00Z", 50)], bias=sha)
    m = K.measured_cost({"a": s1, "c": biased}, "N1k-s0", want_bias=sha)
    assert m["outputs"] == 50 and abs(m["c"] - 2 / 50) < 1e-12
    with pytest.raises(ValueError, match="with logit_bias"):
        K.measured_cost({"a": s1}, "N1k-s0", want_bias=sha)
    assert K.measured_cost({"a": s1, "c": biased}, "N1k-s0", want_bias=None)["outputs"] == 100   # setup-1 records
    m5 = _session("d", "N1k-s0", [("2026-11-22T00:00:00Z", "2026-11-22T02:00:00Z", 50)], bias=sha, dataset="math500")
    with pytest.raises(ValueError):
        K.measured_cost({"d": m5}, "N1k-s0", want_bias=sha)              # MATH-500 records are not the pilot's


def test_recompute_measured_never_raises_k_and_respects_cuts():
    costs = K.costs_for(C.SINGLE_PASS_RUNS, 0.004, 0.002, 0.0025)
    assert K.recompute_measured(2, 120, costs)["k"] == 2
    assert K.recompute_measured(1, 120, costs)["k"] == 1                 # never raised
    dear = K.costs_for(C.SINGLE_PASS_RUNS, 0.0306, 0.0022, 0.0025)
    r = K.recompute_measured(1, 120, dear, cuts=list(C.CUT_ORDER), subset="math250")
    assert r["k"] == 1 and set(r["runs"]) == set(C.SINGLE_PASS_RUNS) - set(C.CUT_ORDER)
    assert K.recompute_measured(4, 120, dear)["k"] is None


def test_choose_measured_fits_walks_the_cuts_and_reaches_math250():
    runs = C.SINGLE_PASS_RUNS
    cheap = K.costs_for(runs, 0.004, 0.002, 0.0025)
    res = K.choose_measured(120, cheap)
    assert res["k"] == 2 and res["cuts"] == [] and res["subset"] == "all"     # H(2) = 2 x (20 + 2.25) = 44.5
    mid = K.costs_for(runs, 0.0145, 0.0022, 0.0025)                           # H(1) = 72.5 + 2.35 > 72
    res = K.choose_measured(120, mid)
    assert res["k"] == 1 and res["cuts"] == ["N100-d1"] and res["subset"] == "all"
    dear = K.costs_for(runs, 0.0306, 0.0022, 0.0025)
    res = K.choose_measured(120, dear)
    assert res["cuts"] == list(C.CUT_ORDER) and res["subset"] == "math250" and res["k"] == 1
    assert abs(res["H"] - 250 * (5 * 0.0306 + 0.0047)) < 1e-9
    assert K.choose_measured(120, K.costs_for(runs, 1.0, 1.0, 1.0))["k"] is None
    res = K.choose_measured(120, mid, h_exists=False)                         # no H run: its place drops out
    assert C.H_SLOT not in res["cuts"] and res["k"] == 1


@pytest.mark.skipif(not (C.RESULTS / "sessions" / "k1121-dev.json").exists(), reason="session record not present")
def test_choose_measured_on_the_setup_1_sessions():
    sessions = {s: json.loads((C.RESULTS / "sessions" / f"{s}.json").read_text()) for s in ("k1120-dev", "k1121-dev")}
    meas = {r: K.measured_cost(sessions, r) for r in ("B0", "B0z", "N1k-s0")}
    assert round(meas["N1k-s0"]["c"], 4) == 0.0306 and round(meas["B0"]["c"], 4) == 0.0022
    res = K.choose_measured(120, K.costs_for(C.SINGLE_PASS_RUNS, meas["N1k-s0"]["c"], meas["B0"]["c"],
                                             meas["B0z"]["c"]))
    assert round(res["H_all"][1], 1) == 155.1 and res["subset"] == "math250" and round(res["H"], 1) == 39.4

# ---------------------------------------------------------------- deviation 4: P0 and P1 checks


def test_seeds_never_repeat_across_arms_and_attempts():
    seeds = [CP.draw_seed(a, arm, i, j) for a in range(3) for arm in CP.ARMS for i in range(50) for j in range(100)]
    assert len(set(seeds)) == len(seeds)
    assert not set(seeds) & {CP.logits_seed(a, i) for a in range(3) for i in range(50)}
    for bad in ((0, "bias", 0, 100), (0, "bias", 50, 0), (0, "other", 0, 0), (-1, "bias", 0, 0)):
        with pytest.raises(ValueError):
            CP.draw_seed(*bad)


def test_close_prefixes():
    exs = [{"uuid": "u", "ids": [1, 2, 3, 4, C.THINK_CLOSE_ID, 271, 9, C.EOS_ID], "n_prompt": 2}]
    (pf,) = CP.close_prefixes(exs)
    assert pf["prefix_ids"] == [1, 2, 3, 4] and pf["close_index"] == 4 and pf["prev_id"] == 4
    with pytest.raises(ValueError, match="holds 0"):
        CP.close_prefixes([{"uuid": "v", "ids": [1, 2, 3], "n_prompt": 1}])
    with pytest.raises(ValueError, match="holds 2"):
        CP.close_prefixes([{"uuid": "w", "ids": [1, C.THINK_CLOSE_ID, C.THINK_CLOSE_ID], "n_prompt": 1}])


def test_np_top_k_top_p_matches_a_direct_reading():
    rng = np.random.default_rng(1)
    for _ in range(20):
        x = rng.normal(0, 3, 300)
        out = CP.np_top_k_top_p(x, 20, 0.95)
        kept = np.isfinite(out)
        top = np.argsort(-x)[:20]
        assert set(np.nonzero(kept)[0]) <= set(top)
        p = np.exp(x[top] - x[top].max())
        p /= p.sum()
        n_keep = int(np.searchsorted(np.cumsum(p), 0.95) + 1)         # smallest prefix with mass >= 0.95 ...
        assert kept.sum() in (n_keep, n_keep + 1)                     # ... up to vLLM's "<= 1 - p" boundary


def _c_ids():
    return np.array(sorted(C.think_tie_entry(C.BASE_MODEL, C.BASE_REVISION, REAL)["ids"]))


def test_one_entry_bias_equals_the_merged_model():
    """Deviation 3's claim: {151668: ln|C|} alone gives (to <= 5e-5) the distribution of the model in which C is
    one token, because top-p drops the other ids of C. Checked on tie classes of 2,228 ids at many class masses."""
    rng = np.random.default_rng(7)
    c_ids = _c_ids()
    others = np.setdiff1d(np.arange(151936), c_ids)
    for trial in range(30):
        lp = np.full(151936, -40.0)
        comp = rng.choice(others, 30, replace=False)
        lp[comp] = rng.normal(0, 2.5, 30)
        lp[c_ids] = rng.uniform(-14, 2)                                # one tied logit, mass from tiny to dominant
        bias = {151668: LN}
        one = CP.replica_probs(lp, bias)
        merged_lp = lp.copy()
        merged_lp[np.setdiff1d(c_ids, [151668])] = -np.inf             # the merged model: one token for the class
        merged = CP.replica_probs(merged_lp, bias)
        assert np.abs(one - merged).max() <= 5e-5, trial
        assert one[np.setdiff1d(c_ids, [151668])].sum() <= 5e-5


def _noisy_regimes(seed, trials):
    """Raw log-prob rows across regimes (few or many competitors, the tie class absent or present at any mass, the
    bias on or off), each with a target; for the interval tests."""
    rng = np.random.default_rng(seed)
    c_ids = _c_ids()
    for _ in range(trials):
        lp = np.full(151936, -60.0)
        ncomp = int(rng.integers(2, 25))
        comp = rng.choice(np.arange(1000, 5000), ncomp, replace=False)
        lp[comp] = rng.normal(0, rng.uniform(0.5, 3), ncomp)
        if rng.random() < 0.6:
            lp[c_ids] = rng.uniform(-6, 1)
        bias = {151668: LN} if rng.random() < 0.5 else None
        tgt = C.THINK_CLOSE_ID if (bias or rng.random() < 0.3) else int(comp[rng.integers(ncomp)])
        yield rng, lp, bias, tgt


def test_prob_interval_is_conservative_for_noise_up_to_delta():
    """Row 4's delta tolerance: for raw log-probs moved by up to delta per token (independent noise, and the two
    extreme patterns), the replica's probability stays inside [lo, hi]."""
    n = 0
    for rng, lp, bias, tgt in _noisy_regimes(0, 60):
        lo, p, hi = CP.prob_interval(lp, bias, tgt)
        assert lo <= p <= hi
        for mode in range(3):
            if mode == 0:
                nz = rng.uniform(-CP.DELTA, CP.DELTA, lp.shape)
            else:
                nz = np.where(lp <= lp[tgt], CP.DELTA, -CP.DELTA) * (1 if mode == 1 else -1)
            q = CP.replica_probs(lp + nz, bias)[tgt]
            assert lo - 1e-9 <= q <= hi + 1e-9, (lo, q, hi)
            n += 1
    assert n == 180


def test_prob_interval_covers_a_target_at_the_top_p_cut():
    """The second review's counterexample: the target is cut by top-p at the base logits, but lower tokens rising by
    < delta bring it back (p 0.0057). The interval must allow it."""
    T = C.SAMPLING["temperature"]
    lp = np.full(151936, -60.0)
    masses = {100: 0.9525, C.THINK_CLOSE_ID: 0.005, **{200 + i: 0.00425 for i in range(10)}}
    for t, m in masses.items():
        lp[t] = T * math.log(m)
    lo, p, hi = CP.prob_interval(lp, None, C.THINK_CLOSE_ID)
    noisy = lp.copy()
    noisy[[t for t in masses if t != 100]] += 0.024
    noisy[100] -= 0.024
    q = CP.replica_probs(noisy, None)[C.THINK_CLOSE_ID]
    assert p == 0.0 and q > 0.005 and lo == 0.0 and hi >= q
    # and the cliff from the other side: a competitor at the boundary takes p from 1.0 to about 0.95
    lp2 = np.full(151936, -60.0)
    lp2[C.THINK_CLOSE_ID] = 0.0
    lp2[5] = T * math.log(0.0499 / 0.9501)
    lo2, p2, hi2 = CP.prob_interval(lp2, None, C.THINK_CLOSE_ID)
    up = lp2.copy()
    up[5] += 0.04
    assert p2 == 1.0 and CP.replica_probs(up, None)[C.THINK_CLOSE_ID] < 0.96 and lo2 < 0.96 and hi2 == 1.0


def test_exactly_k_ties_matter_for_the_one_entry_argument():
    """The one-entry bias equals the merged model when top-k keeps exactly k tokens (the Triton kernel, which the V2
    sampler uses). With the PyTorch reference, which keeps every token tied at the k-th value, the 2,227 other class
    ids can survive top-k and push a competitor over the top-p cut: here 0.95 instead of 1.0."""
    c_ids = _c_ids()
    T = C.SAMPLING["temperature"]
    lp = np.full(151936, -60.0)
    lp[c_ids] = 0.0
    w_close = 1.0 / T * (0.0 + LN)                                    # tempered log-weight of 151668 with the bias
    lp[7] = T * (w_close + math.log(0.05))                            # a competitor at 5% of 151668's weight
    merged = lp.copy()
    merged[np.setdiff1d(c_ids, [151668])] = -np.inf
    bias = {151668: LN}
    exact = CP.replica_probs(lp, bias)[151668]
    exact_m = CP.replica_probs(merged, bias)[151668]
    ties = CP.replica_probs(lp, bias, topk_topp=CP.np_top_k_top_p_ties)[151668]
    assert abs(exact - exact_m) <= 5e-5 and exact_m == 1.0
    assert ties < 0.96


def test_binomial_and_poisson_binomial():
    pmf = CP.binom_pmf(10, 0.3)
    assert abs(pmf.sum() - 1) < 1e-12 and abs(pmf[3] - math.comb(10, 3) * 0.3 ** 3 * 0.7 ** 7) < 1e-12
    pb = CP.poisson_binomial_pmf([(2, 0.5), (1, 1.0)])
    assert np.allclose(pb, [0, 0.25, 0.5, 0.25])
    assert CP.central_ok(CP.binom_pmf(100, 0.8), 80, 0.001)["ok"]
    assert not CP.central_ok(CP.binom_pmf(100, 0.8), 40, 0.001)["ok"]
    assert CP.binom_pmf(5, 0.0)[0] == 1.0 and CP.binom_pmf(5, 1.0)[5] == 1.0
    # the interval test: a count fits if some p in [lo, hi] allows it; p = 1.0 at hi no longer fails on one miss
    assert not CP.interval_ok([(100, 1.0)], [(100, 1.0)], 99, 2e-4)["ok"]
    assert CP.interval_ok([(100, 0.95)], [(100, 1.0)], 99, 2e-4)["ok"]
    assert not CP.interval_ok([(100, 0.7)], [(100, 0.8)], 40, 2e-4)["ok"]


def _fake_engine(raw, *, honour_bias=True, noise=0.0, seed=0, bias_scale=1.0):
    """A stand-in for vLLM in P0: each request is sampled from the replica distribution of its own kwargs (optionally
    of log-probs with per-request noise), with a generator seeded by the request seed, and reports the drawn token's
    own log-prob and the bias of the object it 'submitted'."""
    rng0 = np.random.default_rng(seed)
    cache = {}

    def generate_prefix(prefix_ids, kws):
        i = prefix_ids[0]
        out = []
        for kw in kws:
            b = kw.get("logit_bias") if honour_bias else None
            used = {t: v * bias_scale for t, v in b.items()} if b else None
            full_req = kw.get("logprobs") == -1        # the replica's reference pass: noise is relative to it
            lp = raw[i] + (rng0.uniform(-noise, noise, raw[i].shape) if noise and not full_req else 0.0)
            key = (i, bool(b))
            p = CP.replica_probs(lp, used) if noise else cache.setdefault(key, CP.replica_probs(raw[i], used))
            tok = int(np.random.default_rng(kw["seed"]).choice(len(p), p=p))
            out.append({"token_id": tok, "logit_bias_sha256": C.bias_sha256(b), "seed": kw["seed"],
                        "token_logprob": float(lp[tok]),
                        "full": {t: float(v) for t, v in enumerate(lp)} if kw.get("logprobs") == -1 else None})
        return out
    return generate_prefix


def _raw_logprobs(n_prefix, seed=11):
    rng = np.random.default_rng(seed)
    c_ids = _c_ids()
    others = np.setdiff1d(np.arange(151936), c_ids)
    raw = []
    for _ in range(n_prefix):
        lp = np.full(151936, -40.0)
        lp[rng.choice(others, 25, replace=False)] = rng.normal(0, 2.0, 25)
        lp[c_ids] = rng.uniform(-4.5, -1.5)                       # class mass from about 10% to about 95%
        raw.append(lp - np.log(np.exp(lp).sum()))
    return raw, list(c_ids)


def _run_p0(n_prefix, n_draws, **fake):
    raw, c_ids = _raw_logprobs(n_prefix)
    prefixes = [{"uuid": f"u{i}", "prefix_ids": [i, 1, 2], "close_index": 3, "prev_id": 2} for i in range(n_prefix)]
    draws, exp, raw_all = CP.probe_loop(prefixes, attempt=0, n_draws=n_draws, bias={151668: LN}, c_ids=c_ids,
                                        vocab=151936, generate_prefix=_fake_engine(raw, **fake),
                                        log=lambda *a, **k: None)
    return draws, exp, raw_all, c_ids


def test_probe_loop_and_m3_end_to_end_with_a_fake_engine():
    draws, exp, raw_all, c_ids = _run_p0(4, 60)
    sha = C.bias_sha256({151668: LN})
    assert len(draws) == 4 * 2 * 60 and raw_all.shape == (4, 151936)
    assert len({d["seed"] for d in draws}) == len(draws)                    # no seed twice, both arms included
    assert all(abs(exp[str(i)]["p_close_bias"] - CP.replica_probs(raw_all[i], {151668: LN})[151668]) < 1e-6
               for i in range(4))
    assert all(0.05 < exp[str(i)]["p_close_bias"] < 0.999 for i in range(4))     # the test has power
    res = CP.m3(draws, exp, c_ids, sha, n_prefixes=4, n_draws=60)
    assert res["pass"], res["errors"]
    assert res["delta"]["max_abs"] < 1e-5                                      # float32 storage only
    # an engine that drops the bias fails (ii)/(iii)
    d2, e2, _, _ = _run_p0(4, 60, honour_bias=False)
    bad = CP.m3(d2, e2, c_ids, sha, n_prefixes=4, n_draws=60)
    assert not bad["pass"] and any("(ii)" in e or "(iii)" in e or "M2" in e for e in bad["errors"])
    # an engine that adds the bias after temperature (= T ln|C| before it) fails too
    d3, e3, _, _ = _run_p0(4, 60, bias_scale=C.SAMPLING["temperature"])
    bad = CP.m3(d3, e3, c_ids, sha, n_prefixes=4, n_draws=60)
    assert not bad["pass"] and any("(ii)" in e or "(iii)" in e for e in bad["errors"])


def test_m3_tolerates_logit_noise_within_delta_and_flags_noise_beyond_it():
    draws, exp, _, c_ids = _run_p0(3, 40, noise=0.02, seed=1)
    sha = C.bias_sha256({151668: LN})
    res = CP.m3(draws, exp, c_ids, sha, n_prefixes=3, n_draws=40)
    assert res["delta"]["max_abs"] <= 0.04 and not any("delta" in e for e in res["errors"])
    draws, exp, _, c_ids = _run_p0(2, 20, noise=0.2, seed=2)
    res = CP.m3(draws, exp, c_ids, sha, n_prefixes=2, n_draws=20)
    assert any("delta check" in e for e in res["errors"])


def test_m3_refuses_incomplete_or_tampered_draws():
    draws, exp, _, c_ids = _run_p0(2, 10)
    sha = C.bias_sha256({151668: LN})
    assert CP.m3(draws, exp, c_ids, sha, n_prefixes=2, n_draws=10)["pass"]
    missing_arm = [d for d in draws if d["arm"] == "bias"]
    assert any("grid" in e for e in CP.m3(missing_arm, exp, c_ids, sha, n_prefixes=2, n_draws=10)["errors"])
    assert any("grid" in e for e in CP.m3(draws[:-1], exp, c_ids, sha, n_prefixes=2, n_draws=10)["errors"])
    other_attempt = CP.m3(draws, exp, c_ids, sha, attempt=1, n_prefixes=2, n_draws=10)
    assert any("declared seed" in e for e in other_attempt["errors"])
    wrong_sha = [{**d, "logit_bias_sha256": "0" * 64} if d["arm"] == "bias" else d for d in draws]
    assert any(e.startswith("M2") for e in CP.m3(wrong_sha, exp, c_ids, sha, n_prefixes=2, n_draws=10)["errors"])
    other_c = [dict(d) for d in draws]
    other_c[0]["token_id"] = int(c_ids[0])
    assert any("(i)" in e for e in CP.m3(other_c, exp, c_ids, sha, n_prefixes=2, n_draws=10)["errors"])
    # the declared size: a 2 x 10 run is not row 4's 50 x 100
    assert not CP.m3(draws, exp, c_ids, sha)["pass"]


def _p1_row(run, ids, text, sha, uid="u0", j=0):
    return {"run_id": run, "output_token_ids": ids, "output_text": text, "logit_bias_sha256": sha,
            "finish_reason": "stop", "n_gen_tokens": len(ids), "unique_id": uid, "sample_idx": j}


def test_m4_and_p1_coverage():
    c_ids = list(_c_ids())
    sha = C.bias_sha256({151668: LN})
    dev = ["a", "b"]
    good = {"N1k-s0": [_p1_row("N1k-s0", [5, C.THINK_CLOSE_ID, 271, 6], "a</think>\n\nb", sha, "a"),
                       _p1_row("N1k-s0", [5, 6], "ab", sha, "b")],
            "B0z": [_p1_row("B0z", [5, 6], "ab", sha, u, j) for u in dev for j in range(4)],
            "B0": [_p1_row("B0", [7], "c", sha, u, j) for u in dev for j in range(4)]}
    res = CP.m4(good, c_ids, sha, dev)
    assert res["pass"], res["errors"]
    assert res["runs"]["N1k-s0"]["closed"] == 1
    bad = {**good, "B0z": good["B0z"][:-1]}
    assert any("P1 B0z" in e for e in CP.m4(bad, c_ids, sha, dev)["errors"])
    bad = {**good, "B0z": [_p1_row("B0z", [5, C.THINK_CLOSE_ID], "a", sha, u, j) for u in dev for j in range(4)]}
    assert any("(a)" in e for e in CP.m4(bad, c_ids, sha, dev)["errors"])
    bad = {**good, "B0": [_p1_row("B0", [c_ids[0]], "x", sha, u, j) for u in dev for j in range(4)]}
    assert any("(b)" in e for e in CP.m4(bad, c_ids, sha, dev)["errors"])
    bad = {**good, "N1k-s0": [_p1_row("N1k-s0", [5, 6], "ab", sha, u) for u in dev]}
    assert any("(c)" in e for e in CP.m4(bad, c_ids, sha, dev)["errors"])
    legacy = {**good, "B0": [{k: v for k, v in r.items() if k != "logit_bias_sha256"} for r in good["B0"]]}
    assert any(e.startswith("M2 B0") for e in CP.m4(legacy, c_ids, sha, dev)["errors"])


def test_probe_sampling():
    kw = CP.probe_sampling(10_005, {151668: LN}, logprobs=0)
    assert kw["max_tokens"] == 1 and kw["seed"] == 10_005 and kw["logit_bias"] == {151668: LN} and kw["logprobs"] == 0
    assert "logit_bias" not in CP.probe_sampling(1, None) and "logprobs" not in CP.probe_sampling(1, None)


def test_check_p0_reads_meta_and_refuses_reused_attempts(tmp_path, monkeypatch):
    draws, exp, raw_all, c_ids = _run_p0(2, 10)
    sha_ad = C.expected_adapter_sha256(C.get_run("N1k-s0"))
    entry = C.think_tie_entry(*C.model_for("student"))
    meta = {"n_prefixes": 50, "draws_per_arm": 100, "delta": CP.DELTA, "adapter_sha256": sha_ad,
            "ids_sha256": entry["ids_sha256"], "logit_bias_sha256": entry["logit_bias_sha256"], "attempt": 0,
            "tag": "a0", "model_runner": "V2", "has_triton": True}
    for tag in ("a0", "b0"):
        d = tmp_path / tag
        d.mkdir()
        C.write_jsonl(d / "draws.jsonl", draws)
        (d / "expected.json").write_text(json.dumps(exp))
        np.save(d / "raw_logprobs.npy", raw_all)
        (d / "meta.json").write_text(json.dumps({**meta, "tag": tag,
                                                 "raw_logprobs_sha256": C.sha256_file(d / "raw_logprobs.npy")}))
    res = CP.check_p0_dir(tmp_path / "a0")
    assert any("also ran as b0" in e for e in res["errors"])
    assert any("grid" in e for e in res["errors"])                     # 2 x 10 is not the declared 50 x 100
    assert not any("runner" in e or "raw_logprobs" in e or "tie class" in e for e in res["errors"])
    assert res["numpy_vs_kernel_max_abs_diff"] < 1e-12
    (tmp_path / "a0" / "meta.json").write_text(json.dumps({**meta, "has_triton": False,
                                                           "raw_logprobs_sha256": "0" * 64}))
    res = CP.check_p0_dir(tmp_path / "a0")
    assert any("Triton" in e for e in res["errors"]) and any("raw_logprobs.npy" in e for e in res["errors"])
    (tmp_path / "b0" / "meta.json").write_text(json.dumps({**meta, "attempt": 1, "adapter_sha256": "f" * 64}))
    res = CP.check_p0_dir(tmp_path / "b0")
    assert any("not N1k-s0's" in e for e in res["errors"])


@pytest.mark.skipif(not (C.RESULTS / "raw" / "logprobs" / "vllm-N1k-s0-fp16.jsonl").exists(),
                    reason="setup-1 logprob file not present")
def test_tc_on_the_setup_1_n1k_logprobs():
    res = CP.tc_from_logprobs(C.read_jsonl(C.RESULTS / "raw" / "logprobs" / "vllm-N1k-s0-fp16.jsonl"), 2228)
    assert res["n"] == 50 and round(res["T_C_median"], 2) == 0.71 and res["below_0.5"] == 4

# ---------------------------------------------------------------- review fixes: adoption gate, M2 source, mixing


def _with_status(tmp_path, status, *, record_in_hashes=True):
    """A copy of the test manifest with a status, and a hashes.json whose entry matches it (or not). The copy starts
    from "proposed" whatever the committed manifest says (it has been "adopted" since 2026-11-22)."""
    doc = json.loads(C.THINK_TIE.read_text())
    doc = {**{k: v for k, v in doc.items() if k != "status_history"}, "status": "proposed"}
    doc = TT.set_status(doc, status, "test") if status != "proposed" else doc
    man = tmp_path / "tie.json"
    man.write_text(json.dumps(doc))
    hashes = tmp_path / "hashes.json"
    hashes.write_bytes(C.HASHES.read_bytes())
    if record_in_hashes:
        TT.record_hashes(man, hashes)
    return man, hashes


def test_math500_needs_an_adopted_committed_manifest(tmp_path):
    man, hashes = _with_status(tmp_path, "proposed")
    assert C.check_think_tie_for("dev", man, hashes)["status"] == "proposed"
    with pytest.raises(ValueError, match="still 'proposed'"):
        C.check_think_tie_for("math500", man, hashes)
    man, hashes = _with_status(tmp_path, "adopted")
    assert C.check_think_tie_for("math500", man, hashes)["hashes_json"] == "matches"
    man, hashes = _with_status(tmp_path, "adopted", record_in_hashes=False)
    with pytest.raises(ValueError, match="hashes.json"):
        C.check_think_tie_for("math500", man, hashes)


def test_the_committed_manifest_is_adopted_and_recorded():
    """Deviation 4, adopted on 2026-11-22 (docs/decisions.md): the real manifest and its hashes.json entry are
    committed together (INTERFACES reading 52), so the MATH-500 gate passes on a clean checkout."""
    info = C.check_think_tie_for("math500", C.MANIFESTS / "think_tie.json", C.HASHES)
    assert info["status"] == "adopted" and info["hashes_json"] == "matches"
    entry = C.eval_files(C.HASHES)[C.THINK_TIE_HASH_KEY]
    assert entry["status"] == "adopted"


def test_withdrawn_rule_decodes_without_the_bias(tmp_path, monkeypatch):
    man, _ = _with_status(tmp_path, "withdrawn")
    assert C.logit_bias_for("B0", man) == {} and "logit_bias" not in C.sampling_kwargs("student", 0, man)
    with pytest.raises(ValueError, match="cannot go back"):
        TT.set_status(json.loads(man.read_text()), "proposed", "x")
    with pytest.raises(ValueError, match="final"):
        TT.set_status(json.loads(man.read_text()), "adopted", "x")
    with pytest.raises(ValueError, match="--note"):
        TT.set_status(json.loads(TT.json.dumps({"status": "proposed"})), "adopted", " ")
    # item 8 and generation under a withdrawn rule: no bias, rows with a null hash, checklist ok
    monkeypatch.setattr(C, "THINK_TIE", man)
    eng = E.FakeEngine(E.EngineConfig("B0z", 12288))
    res = G.logit_bias_check(eng, "B0z", [0, 1])
    assert res["ok"] and res["manifest_logit_bias_sha256"] is None and res["status"] == "withdrawn"
    from eval.tests.test_generate import make_plan
    plan = make_plan(tmp_path / "gen", "B0z", samples=[0])
    G.generate_run(plan, eng, log=lambda *a, **k: None)
    rows = C.read_jsonl(plan.out_path)
    assert rows and all(r["logit_bias_sha256"] is None for r in rows)


def test_rebuild_errors():
    e = C.think_tie_entry(C.BASE_MODEL, C.BASE_REVISION, REAL)
    assert TT.rebuild_errors(e, dict(e)) == []
    assert TT.rebuild_errors(e, {**e, "row_sha256": "0" * 64})[0].startswith("row_sha256")


def test_rows_record_what_the_engine_submitted_and_a_dropped_bias_stops_the_run():
    """Row 4's M2 for P1: the row's hash comes from the request object the engine submitted, so an engine that
    drops the bias cannot write a row that looks biased."""
    from eval.tests.test_generate import make_plan
    plan = make_plan(Path(__import__("tempfile").mkdtemp()), "B0z", samples=[0])
    eng = E.FakeEngine(E.EngineConfig("B0z", 12288))
    G.generate_run(plan, eng, log=lambda *a, **k: None)
    rows = C.read_jsonl(plan.out_path)
    assert rows and all(r["logit_bias_sha256"] == C.bias_sha256({151668: LN}) for r in rows)

    class Dropper(E.FakeEngine):
        def generate(self, requests):
            stripped = [E.GenRequest(r.prompt_ids, {k: v for k, v in r.sampling.items() if k != "logit_bias"})
                        for r in requests]
            return super().generate(stripped)
    plan2 = make_plan(Path(__import__("tempfile").mkdtemp()), "B0z", samples=[0])
    with pytest.raises(ValueError, match="submitted logit_bias None"):
        G.generate_run(plan2, Dropper(E.EngineConfig("B0z", 12288)), log=lambda *a, **k: None)
    assert not plan2.out_path.exists() or not C.read_jsonl(plan2.out_path)


def test_score_refuses_mixed_rows_and_math500_rows_off_the_manifest():
    from eval import score as S
    from eval.tests.test_score import raw_row
    a = raw_row("N1k-s0", "u1", 0, "x", dataset="math500")
    b = {k: v for k, v in raw_row("N1k-s0", "u2", 0, "x", dataset="math500").items()}
    b["logit_bias_sha256"] = None
    errs = S.check_raw_rows([a, b], "N1k-s0", "math500", {"u1", "u2"})
    assert any("different logit_bias_sha256" in e for e in errs)
    c = {**raw_row("N1k-s0", "u3", 0, "x", dataset="math500"), "logit_bias_sha256": None}
    errs = S.check_raw_rows([c], "N1k-s0", "math500", {"u3"})
    assert any("committed manifest gives" in e for e in errs)
    assert S.check_raw_rows([a], "N1k-s0", "math500", {"u1"}) == []


def test_legacy_rows_rescore_without_gaining_the_field():
    from eval import score as S
    from eval.tests.test_score import raw_row
    legacy = {k: v for k, v in raw_row("B0", "u1", 0, "x").items() if k != "logit_bias_sha256"}
    vals = {"extracted_answer": None, "parse_status": "no_box", "correct": 0, "correct_strict": 0, "boxed": False}
    marks = {f: (False if f == "think_closed" else 0 if f != "rep4" else None) for f in C.MARKER_FIELDS}
    marks["n_reasoning_tokens"] = None
    row = S.assemble(legacy, vals, "$1$", marks, "d" * 40)
    assert "logit_bias_sha256" not in row and C.validate_row(row, "score") == []
    new = S.assemble(raw_row("B0", "u1", 0, "x"), vals, "$1$", marks, "d" * 40)
    assert new["logit_bias_sha256"] == C.bias_sha256({151668: LN})


def test_stats_requires_one_bias_over_the_base_model_runs():
    from analysis import stats as ST
    sha = C.bias_sha256({151668: LN})
    ok = {"B0": [{"logit_bias_sha256": sha}], "N1k-s0": [{"logit_bias_sha256": sha}], "Ref": [{"logit_bias_sha256": None}]}
    assert ST.check_one_bias(ok) == sha
    with pytest.raises(ValueError, match="different logit_bias"):
        ST.check_one_bias({**ok, "B0z": [{"logit_bias_sha256": None}]})


def test_selection_pass_rows_must_be_unbiased():
    from eval import select_hard as H
    from eval.tests.test_select_hard import raw_row
    r = {k: v for k, v in raw_row("u1", 0, "x").items() if k not in C.RAW_ONLY_FIELDS}
    r.update(extracted_answer=None, gold_answer="$1$", parse_status="no_box", correct=0, correct_strict=0,
             boxed=False, think_closed=False, n_reasoning_tokens=None, n_reflection=0, n_reflection_li=0,
             n_retok_tokens=3, rep4=None, score_commit="d" * 40)
    biased = {**r, "logit_bias_sha256": C.bias_sha256({151668: LN})}
    errs = H.check_score_rows([biased], ["u1"])
    assert any("ran without the deviation-3 bias" in e for e in errs)
    assert not any("deviation-3" in e for e in H.check_score_rows([r], ["u1"]))


def test_invocations_are_split_by_start_time():
    recs = [{"started": "2026-11-22T00:00:00Z", "finished": "2026-11-22T01:00:00Z", "part": 0},
            {"started": "2026-11-22T00:00:20Z", "finished": "2026-11-22T01:10:00Z", "part": 1},
            {"started": "2026-11-22T03:00:00Z", "finished": "2026-11-22T03:30:00Z", "part": 0}]
    inv = K.invocations(recs)
    assert [len(i) for i in inv] == [2, 1]
    s = {"session_id": "x", "records": [{**r, "kind": "generate", "run_id": "B0", "status": "ok", "dataset": "dev",
                                         "result": {"written": 10}} for r in recs]}
    m = K.measured_cost({"x": s}, "B0")
    assert abs(m["span_hours"] - (70 / 60 + 0.5)) < 1e-9            # the 2-hour gap is not counted
