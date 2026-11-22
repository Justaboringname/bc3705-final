#!/usr/bin/env python
"""Generate the raw outputs of one run on one dataset, in one GPU process (protocol §5.2-5.5, §5.7-5.9, §5.11,
§5.12, §8). Run from the repo root.

  # DEV, anywhere (debug backends refuse MATH-500):
  python eval/generate.py --run B0z --dataset dev --gpu 0 --k 1 --session-id mac-dev-1 --backend fake --subset first:20
  # Kaggle T4 x2, one process per GPU (eval/kaggle/run_session.py starts both):
  CUDA_VISIBLE_DEVICES=0 python eval/generate.py --run B0-anchor-k1120a --dataset math500 --gpu 0 --k 4 \
      --session-id k1120a --prereg-commit <40-hex> --eval-commit <40-hex>
  CUDA_VISIBLE_DEVICES=0 python eval/generate.py --run N1k-s0 --dataset math500 --gpu 0 --k 4 \
      --session-id k1120a --prereg-commit <40-hex> --eval-commit <40-hex> --adapter-dir /kaggle/input/n1k-s0
  # the selection pass (change 25): the base model, B0 prompt, samples 0 and 1, on the 3,000 N3k problems:
  CUDA_VISIBLE_DEVICES=0 python eval/generate.py --run B0-sel --dataset n3k --gpu 0 --k 2 \
      --session-id k1120sel --eval-commit <40-hex>
  # §5.9 byte-identity share, after the single scoring pass:
  python eval/generate.py byte-identity [--results-root results]
  # §5.8 fp32 fallback: move the fp16 MATH-500 parts to results/raw/fp16/raw/ (kept, never deleted):
  python eval/generate.py archive-fp16 [--results-root results] [--run B0 ...]
  # the adapter: block of configs/runs/<id>.yaml (§5.3 hand-off; printed only):
  python eval/generate.py adapter-block --adapter-dir DIR [--epoch-dir 1=DIR --epoch-dir 2=DIR]

What one invocation does, in order:
1. Guards, before anything is loaded (a failure stops the run; never a warning):
   - (i) MATH-500 needs --prereg-commit (§8), this checkout's dated predictions/*-distillation.md and, where it is a
     git checkout, a commit that holds that file and precedes the eval commit (C.check_prereg);
   - (iii) only the vLLM backend may generate on MATH-500 (§5.10) or run the selection pass (change 25), checked
     again on the engine actually built;
   - B0-sel runs on --dataset n3k only, with --k 2 and --subset all, and no other run is generated there;
   - Ref@8k, Q17-*, GSM8K-* and anchors / the re-run on DEV are refused; k must follow §5.7 (Ref, B0m: k = 1);
   - an anchor run id must be B0-anchor-<--session-id>; on MATH-500 every other run needs this session's
     anchor (§5.9) to be complete for this GPU part first;
   - students: the adapter sha256 equals the run config and adapter_config.json holds the §4.3 values (§5.12
     item 7); on MATH-500 also --gate-record, the §5.3 parity summary of the N1k-s0 adapter;
   - N1k-s0-rerun: a fresh session with N1k-s0's settings (§5.9);
   - deviation 3: manifests/think_tie.json holds a consistent entry for the run's checkpoint (C.think_tie_entry).
2. Prompts (§5.2): token ids from the pinned tokenizers (eval/prompts.py); their hashes equal manifests/hashes.json
   (§5.12 item 3); max_model_len from the longest prompt of the whole dataset (§5.3 "Engine memory").
3. The engine loads, then the rest of the §5.12 checklist runs: tokenizer assertions on the engine tokenizer
   (item 1), the output-cap assertion (item 2), the logged SamplingParams (item 4), the KV-cache lines (item 5),
   the extraction unit tests (item 6), and the logit_bias hash of the built SamplingParams against the manifest
   (item 8, deviation 3).
4. Shards of --shard-size problems x the run's samples (§5.11: 50; deviation 8: 10). One request per (problem,
   sample j) with seed j, plus the deviation-3 logit_bias of the group's checkpoint; B0 sample j uses exemplar set
   E(j mod 4). Each finished shard is appended to results/raw/<run_id>.part-<gpu>.jsonl and fsynced; on restart
   every (unique_id, sample_idx) already in the file is skipped. With --deadline-epoch (deviation 8) no shard starts
   unless 1.25 x its projected time fits before the deadline, and the engine is not loaded if the first does not.
5. A score-free health report of this part (§8: hit-limit rate, n_gen_tokens, the §5.8 token-id check), and a
   record in results/sessions/<session_id>.json. For N1k-s0 on MATH-500, the first student generation (§9.5),
   a run of >= 50 consecutive token id 0 triggers the §5.8 fp32 fallback rule: exit code 3.

No extraction, no parse status, no marker and no score is computed here (INTERFACES.md section 1).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import engines as E  # noqa: E402
from eval import prompts as PR  # noqa: E402

SHARD_SIZE = 50                 # §5.11: shards of 50 problems x k samples
ZERO_RUN = 50                   # §5.8: a run of >= 50 consecutive token id 0 ("!")
FIRST_STUDENT = "N1k-s0"        # §9.5: the first student generated on MATH-500
EXIT_FP16_RULE = 3              # exit code when the §5.8 token-id rule fires
EXTRACT_TESTS = ("eval/tests/test_extract.py",)      # §5.12 item 6
ADAPTER_FILE = "adapter_model.safetensors"           # §5.3 "Saving": the adapter only, in safetensors
ADAPTER_CONFIG = "adapter_config.json"               # read by vLLM next to it (r, lora_alpha, target_modules, ...)
RERUN, RERUN_OF = "N1k-s0-rerun", "N1k-s0"           # §5.9 byte-identity re-run and the run it repeats
_SECRETISH = re.compile(r"KEY|TOKEN|SECRET|PASS|AUTH|CRED|USER", re.I)

# ---------------------------------------------------------------- problem selection (§5.3, §5.9, §9.4 step 7)


def parse_subset(text: str) -> tuple[str, int | None]:
    """--subset all | math250 | first:N."""
    if text in ("all", "math250"):
        return text, None
    m = re.fullmatch(r"first:([1-9][0-9]*)", text or "")
    if not m:
        raise ValueError(f"--subset must be all, math250 or first:N, got {text!r}")
    return "first", int(m.group(1))


def select_problems(run: C.Run, dataset: str, problems: list[C.Problem], subset: str) -> list[C.Problem]:
    """The problems of a run before the GPU split: all, the anchor-100 set (anchors, re-run), MATH-250 (§9.4
    step 7, MATH-500 only) or the first N in file order (DEV only, INTERFACES.md 4.1). The selection pass always
    takes all 3,000 N3k problems (change 25)."""
    kind, n = parse_subset(subset)
    if dataset == C.SELECTION_DATASET and kind != "all":
        raise ValueError("the selection pass covers all 3,000 N3k problems (change 25); --subset must be all")
    if run.problems != "all" and kind != "all":
        raise ValueError(f"{run.run_id} always uses the anchor-100 set (§5.9); --subset must be all")
    chosen = C.problems_for_run(run, problems)
    if kind == "math250":
        if dataset != "math500":
            raise ValueError("--subset math250 is the §9.4 step 7 half of MATH-500")
        return C.select(chosen, C.math250_ids(problems))
    if kind == "first":
        if dataset != "dev":
            raise ValueError("--subset first:N is for DEV only (§5.10)")
        return chosen[:n]
    return chosen


def anchor_share(problems: list[C.Problem], gpu: int, n_gpus: int) -> list[C.Problem]:
    """This process's half of the §5.9 anchor-100 set (index parity, like every run)."""
    return C.gpu_share(C.select(problems, C.anchor_ids(problems)), gpu, n_gpus)


def check_anchor(results_root: Path, session_id: str, problems: list[C.Problem], gpu: int, n_gpus: int) -> list[str]:
    """§5.9 "In every Kaggle eval session, also generate B0 ... on a fixed 100-problem anchor". A MATH-500 run
    other than the anchor itself starts only once this process's share of the anchor is complete, counted over
    every part file of this session's anchor (a session may switch between one and two processes, e.g. for Ref's
    tensor_parallel_size=2, §5.3). [] = complete."""
    rows = C.read_raw(C.anchor_run_id(session_id), "math500", results_root)
    return C.check_complete(rows, [p.unique_id for p in anchor_share(problems, gpu, n_gpus)], [0])

# ---------------------------------------------------------------- adapters (§5.3 "Hand-off", §5.12 item 7)


def adapter_file_sha256(adapter_dir: str | Path) -> str:
    path = Path(adapter_dir) / ADAPTER_FILE
    if not path.is_file():
        raise ValueError(f"{path} not found: --adapter-dir must be the saved adapter directory (§5.3)")
    return C.sha256_file(path)


def adapter_config_errors(cfg: dict) -> list[str]:
    """The adapter_config.json fields that change what vLLM 0.33.0 computes, against §4.3 and §4.2. vLLM reads them
    from the adapter directory, not from the safetensors file (vllm/lora/peft_helper.py at the v0.33.0 tag:
    PEFTHelper.from_local_dir, and _scaling, which sets the LoRA scaling to lora_alpha / r, or lora_alpha / sqrt(r)
    under use_rslora; rank_pattern / alpha_pattern override r and alpha per module). So the sha256 of
    adapter_model.safetensors alone does not pin the evaluated model. Checked:
      r = 64 and lora_alpha = 64 (§4.3), target_modules = the seven §4.3 modules (as a set),
      base_model_name_or_path = Qwen/Qwen3-4B-Base (§4.2 abort check), use_rslora false, empty rank_pattern and
      alpha_pattern, and none of the features vLLM rejects or that change the adapter (DoRA, LoRA bias, bias other
      than "none", modules_to_save, layer_replication, QA-LoRA)."""
    F = C.T.FIXED
    errs = []
    for key, want in (("r", F["lora_r"]), ("lora_alpha", F["lora_alpha"]), ("base_model_name_or_path", C.BASE_MODEL)):
        if cfg.get(key) != want or isinstance(cfg.get(key), bool):
            errs.append(f"{key} = {cfg.get(key)!r}, expected {want!r}")
    tm = cfg.get("target_modules")
    if not isinstance(tm, list) or len(set(tm)) != len(tm) or set(tm) != set(F["target_modules"]):
        errs.append(f"target_modules = {tm!r}, expected the seven §4.3 modules {F['target_modules']}")
    for key in ("use_rslora", "use_dora", "lora_bias", "use_qalora"):
        if cfg.get(key, False) is not False:
            errs.append(f"{key} = {cfg.get(key)!r}, expected false")
    for key in ("rank_pattern", "alpha_pattern", "modules_to_save", "layer_replication"):
        if cfg.get(key):
            errs.append(f"{key} = {cfg.get(key)!r}, expected empty")
    if cfg.get("bias", "none") != "none":
        errs.append(f"bias = {cfg.get('bias')!r}, expected 'none'")
    return errs


def adapter_manifest(adapter_dir: str | Path) -> list[list[str]]:
    """Every regular file of the adapter directory as sorted [relative path, sha256] pairs: what was uploaded as
    "the adapter directory" (§5.3 "Hand-off"), recorded in the session record."""
    d = Path(adapter_dir)
    return sorted([p.relative_to(d).as_posix(), C.sha256_file(p)] for p in d.rglob("*") if p.is_file())


def manifest_sha256(manifest: list[list[str]]) -> str:
    """One sha256 for a directory manifest: of its compact JSON."""
    return C.sha256_hex(json.dumps(manifest, separators=(",", ":")))


def read_adapter_config(adapter_dir: str | Path) -> dict:
    path = Path(adapter_dir) / ADAPTER_CONFIG
    if not path.is_file():
        raise ValueError(f"{path} not found: vLLM reads r, lora_alpha and target_modules from it (§5.3)")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: not JSON ({e})") from e
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: not a JSON object")
    return cfg


def check_adapter(run: C.Run, adapter_dir: str | None, configs_root: Path = C.ROOT) -> tuple[str, str, dict]:
    """(adapter_path, adapter_sha256, record) after the §5.12 item 7 check: the sha256 of adapter_model.safetensors
    equals configs/runs/<id>.yaml, adapter_config.json holds the §4.3 / §4.2 values (adapter_config_errors) and, if
    the run config has `adapter.config_sha256` (or `epoch_config_sha256` for N1k-ep1/-ep2), it matches. The record
    (config sha256 and the directory manifest) goes into the session record."""
    if not adapter_dir:
        raise ValueError(f"{run.run_id} is a student run: pass --adapter-dir")
    want = C.expected_adapter_sha256(run, configs_root)
    got = adapter_file_sha256(adapter_dir)
    if got != want:
        raise ValueError(f"{adapter_dir}/{ADAPTER_FILE}: sha256 {got} != {run.config} {want} (§5.12 item 7)")
    errs = adapter_config_errors(read_adapter_config(adapter_dir))
    if errs:
        raise ValueError(f"{adapter_dir}/{ADAPTER_CONFIG} does not describe the §4.3 adapter: " + "; ".join(errs))
    cfg_sha = C.sha256_file(Path(adapter_dir) / ADAPTER_CONFIG)
    want_cfg = C.expected_adapter_config_sha256(run, configs_root)
    if want_cfg is not None and cfg_sha != want_cfg:
        raise ValueError(f"{adapter_dir}/{ADAPTER_CONFIG}: sha256 {cfg_sha} != {run.config} {want_cfg} (§5.12 item 7)")
    files = adapter_manifest(adapter_dir)
    return str(adapter_dir), got, {"config_sha256": cfg_sha, "config_sha256_in_run_config": want_cfg is not None,
                                   "files": files, "files_sha256": manifest_sha256(files)}


def check_gate_record(path: str | Path | None, n1k_adapter_sha256: str, dtype: str) -> dict:
    """§5.3 "Parity test (... repeated with the N1k-s0 adapter, the first trained checkpoint, before any student is
    generated on MATH-500)" and the §5.8 dtype repeat with the same adapter. The record is the parity summary that
    eval/compare_logprobs.py writes (results/summary/logprobs/<tag>.json): kind "parity", parity.pass true, made
    with N1k-s0's adapter (adapter_sha256 = configs/runs/N1k-s0.yaml adapter.sha256). If its §5.8 rule (a) fired
    (a non-finite fp16 log-prob), only the fp32 fallback may generate. Gates 1b and 2 (§9.3) have no machine
    record; they stay with docs/decisions.md (Protocol question)."""
    if not path:
        raise ValueError("a student on MATH-500 needs --gate-record <parity summary of the N1k-s0 adapter, written by "
                         "eval/compare_logprobs.py> (§5.3 parity test and §5.8 repeat come first)")
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"--gate-record {p} not found")
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("kind") != "parity" or not isinstance(doc.get("parity"), dict):
        raise ValueError(f"--gate-record {p} is not a parity summary of eval/compare_logprobs.py")
    if doc["parity"].get("pass") is not True:
        raise ValueError(f"--gate-record {p}: the §5.3 parity test did not pass")
    if doc.get("adapter_sha256") != n1k_adapter_sha256:
        raise ValueError(f"--gate-record {p} was made with adapter {doc.get('adapter_sha256')}, not N1k-s0's "
                         f"{n1k_adapter_sha256} (§5.3: repeated with the N1k-s0 adapter)")
    rule = doc.get("rule_5_8a") or {}
    if rule.get("fallback_triggered") and dtype != "float32":
        raise ValueError(f"--gate-record {p}: §5.8 rule (a) fired on the N1k-s0 repeat, so T4 fp16 is not kept")
    return {"path": str(p), "sha256": C.sha256_file(p), "adapter_sha256": doc["adapter_sha256"], "parity_pass": True,
            "rule_5_8a": rule or None}

# ---------------------------------------------------------------- rows (§11, INTERFACES.md section 5)


def strip_final_stop(token_ids: list[int], finish_reason: str, stop_token_ids, eos_id: int | None) -> list[int]:
    """output_token_ids: vLLM's token_ids minus the last id iff the output stopped on a stop token, i.e.
    finish_reason == "stop" and that id is one of the group's stop_token_ids or the engine EOS (§6.2 "excluding a
    final stop token"). Tokens of a matched stop string stay (INTERFACES.md Protocol question 9)."""
    ids = list(token_ids)
    if finish_reason == "stop" and ids and (ids[-1] in set(stop_token_ids) or ids[-1] == eos_id):
        return ids[:-1]
    return ids


@dataclass
class Plan:
    """Everything one process generates, fixed before the engine loads."""
    run: C.Run
    dataset: str
    gpu: int
    n_gpus: int
    k: int
    samples: list[int]
    problems: list[C.Problem]            # this process's share, in dataset order
    ctx: PR.PromptContext
    max_model_len: int
    out_path: Path
    session_id: str
    eval_commit: str
    prereg_commit: str | None = None
    adapter_path: str | None = None
    adapter_sha256: str | None = None
    shard_size: int = SHARD_SIZE
    deadline_epoch: float | None = None          # deviation 8: no new shard unless it is projected to end by then
    ref_seconds_per_output: float | None = None  # deviation 8: the reference per-output time for that projection
    notes: dict = field(default_factory=dict)

    @property
    def group(self) -> str:
        return self.run.group

    def keys(self) -> list[tuple[str, int]]:
        return [(p.unique_id, j) for p in self.problems for j in self.samples]


# fields that must agree between rows already in a part file and the rows this process would write; with
# logit_bias_sha256 (deviation 3), rows made before and after the tie-merge bias never mix in one file
RESUME_FIELDS = ("group", "dataset", "model_sha", "adapter_sha256", "engine", "dtype", "max_tokens", "max_model_len",
                 "temperature", "top_p", "top_k", "min_p", "logit_bias_sha256")


# the selection pass (change 25): one value each over all 6,000 rows; eval/select_hard.py checks the same fields
SELECTION_ONE_VALUE_FIELDS = ("engine", "dtype", "gpu", "eval_commit")


def settings(plan: Plan, engine: E.Engine) -> dict:
    """The per-run constant fields of a raw row."""
    return {"run_id": plan.run.run_id, "group": plan.group, "dataset": plan.dataset,
            "model_sha": C.model_for(plan.group)[1], "adapter_path": plan.adapter_path,
            "adapter_sha256": plan.adapter_sha256, "engine": engine.name, "dtype": engine.row_dtype,
            "gpu": engine.device_name, "part": plan.gpu, "max_tokens": C.MAX_TOKENS[plan.group],
            "max_model_len": engine.max_model_len, "temperature": C.SAMPLING["temperature"],
            "top_p": C.SAMPLING["top_p"], "top_k": C.SAMPLING["top_k"], "min_p": C.SAMPLING["min_p"],
            "logit_bias_sha256": C.logit_bias_sha256_for(plan.group),
            "session_id": plan.session_id, "prereg_commit": plan.prereg_commit, "eval_commit": plan.eval_commit}


def make_row(base: dict, problem: C.Problem, j: int, prompt: PR.Prompt, out: E.GenOutput,
             eos_id: int | None) -> dict:
    """One raw row, keys in C.RAW_FIELDS order (§11, INTERFACES.md section 5). Raises on any vLLM finish reason
    other than stop / length (abort, error, repetition), so such an output is never written."""
    if out.finish_reason not in C.FINISH_REASONS:
        raise ValueError(f"{problem.unique_id} sample {j}: finish_reason {out.finish_reason!r} is not stop/length")
    if out.logit_bias_sha256 != E.UNREPORTED and out.logit_bias_sha256 != base["logit_bias_sha256"]:
        raise ValueError(f"{problem.unique_id} sample {j}: the engine submitted logit_bias {out.logit_bias_sha256}, "
                         f"the manifest gives {base['logit_bias_sha256']} (deviation 3)")
    ids = strip_final_stop(out.token_ids, out.finish_reason, C.STOP_TOKEN_IDS[base["group"]], eos_id)
    vals = {**base, "unique_id": problem.unique_id, "level": problem.level, "subject": problem.subject,
            "sample_idx": j, "sample_seed": j, "exemplar_set": prompt.exemplar_set,
            "prompt_sha256": prompt.sha256, "n_prompt_tokens": len(prompt.token_ids), "output_text": out.text,
            "output_token_ids": ids, "n_gen_tokens": len(ids), "finish_reason": out.finish_reason,
            "stop_reason": out.stop_reason, "timestamp": C.utc_now()}
    row = {f: vals[f] for f in C.RAW_FIELDS}
    errs = C.validate_row(row, "raw")
    if errs:
        raise ValueError(f"{problem.unique_id} sample {j}: bad raw row: {errs}")
    return row


def part_files(plan: Plan) -> list[Path]:
    """Every part file of this plan's run and dataset (this process's file included), sorted."""
    return sorted(plan.out_path.parent.glob(f"{C.glob_escape(plan.run.run_id)}.part-*.jsonl"))


def check_existing(rows: list[dict], plan: Plan, base: dict) -> None:
    """Resume safety (§5.11): the part files of a run hold that run on one dataset, without duplicate keys, and rows
    already there for this plan's keys were made from the same prompt ids and the same settings. `rows` are the rows
    of every part file of the run, so a key generated by another process layout is never generated twice. Raises
    on any difference."""
    want = set(plan.keys())
    prompts = {(p.unique_id, j): PR.build_prompt(plan.group, p, j, plan.ctx).sha256
               for p in plan.problems for j in plan.samples}
    seen = set()
    for r in map(C.with_legacy_nulls, rows):
        key = (r.get("unique_id"), r.get("sample_idx"))
        if r.get("run_id") != plan.run.run_id or r.get("dataset") != plan.dataset:
            raise ValueError(f"{plan.out_path}: holds a row of {r.get('run_id')}/{r.get('dataset')}")
        if key in seen:
            raise ValueError(f"part files of {plan.run.run_id} next to {plan.out_path}: duplicate row {key}")
        seen.add(key)
        if r.get("logit_bias_sha256") != base["logit_bias_sha256"]:      # deviation 3: one value over the whole run
            raise ValueError(f"{plan.out_path}: row {key} (some part file of {plan.run.run_id}) has logit_bias_sha256 "
                             f"{r.get('logit_bias_sha256')}, this run {base['logit_bias_sha256']}; rows with and "
                             f"without the tie-merge bias never mix in one run")
        if plan.dataset == C.SELECTION_DATASET:      # §3.2 step 15 "Machine": every row of the pass, in every part
            mixed = [f for f in SELECTION_ONE_VALUE_FIELDS if r.get(f) != base[f]]
            if mixed:
                raise ValueError(f"{plan.out_path}: row {key} differs in {mixed}; the whole selection pass runs on "
                                 f"one kind of machine and one code commit (change 25)")
        if key not in want:
            continue
        if r.get("prompt_sha256") != prompts[key]:
            raise ValueError(f"{plan.out_path}: row {key} was made from different prompt ids")
        diff = [f for f in RESUME_FIELDS if r.get(f) != base[f]]
        if diff:
            raise ValueError(f"{plan.out_path}: row {key} differs in {diff} from this run's settings; "
                             f"resume only with identical settings (§5.11)")


def shard_list(problems: list[C.Problem], size: int) -> list[list[C.Problem]]:
    if size < 1:
        raise ValueError("shard size must be >= 1")
    return [problems[i:i + size] for i in range(0, len(problems), size)]


DEADLINE_MARGIN = 1.25          # deviation 8: a shard starts only if 1.25 x its projected time fits before the deadline


def projected_shard_seconds(n_outputs: int, longest_shard_s: float, ref_seconds_per_output: float | None) -> float:
    """Deviation 8: a shard's projected wall time, the larger of the longest shard of this run so far in this
    process and the reference per-output time x the shard's outputs."""
    return max(longest_shard_s, (ref_seconds_per_output or 0.0) * n_outputs)


def shard_fits(now: float, deadline_epoch: float | None, n_outputs: int, longest_shard_s: float,
               ref_seconds_per_output: float | None) -> bool:
    """True if no deadline is set, or now + 1.25 x the projected shard time is at most the deadline."""
    if deadline_epoch is None:
        return True
    return now + DEADLINE_MARGIN * projected_shard_seconds(n_outputs, longest_shard_s,
                                                           ref_seconds_per_output) <= deadline_epoch


def generate_run(plan: Plan, engine: E.Engine, log=print, clock=None) -> dict:
    """§5.11 loop. Before the first shard the torn tail of the part file (if any) is cut; then every shard's
    missing (unique_id, sample_idx) pairs are generated in one engine call, in (dataset index, j) order, and the
    shard's rows are appended and fsynced together. A pair already in another part file of the run (e.g. the
    other half of an anchor made by two processes, before a one-process step of the same session) counts as
    done, so no key is ever written twice. With plan.deadline_epoch (deviation 8), no shard starts unless it is
    projected to finish by then; the rest waits for the next version (resume). Returns counts."""
    clock = clock or time.time
    path = plan.out_path
    cut = C.repair_tail(path)
    existing = [r for p in part_files(plan) for r in C.read_jsonl(p)]
    base = settings(plan, engine)
    check_existing(existing, plan, base)
    done = C.done_keys(existing)
    shards = shard_list(plan.problems, plan.shard_size)
    written = skipped = 0
    stopped_at = None
    longest = 0.0
    t0 = clock()
    for si, shard in enumerate(shards):
        todo = [(p, j) for p in shard for j in plan.samples if (p.unique_id, j) not in done]
        skipped += len(shard) * len(plan.samples) - len(todo)
        if not todo:
            continue
        if not shard_fits(clock(), plan.deadline_epoch, len(todo), longest, plan.ref_seconds_per_output):
            stopped_at = si
            log(f"[{plan.run.run_id} part {plan.gpu}] deadline: shard {si + 1}/{len(shards)} ({len(todo)} outputs) "
                f"would not finish by the version deadline; stopping here, the next version resumes", flush=True)
            break
        ts = clock()
        prompts = [PR.build_prompt(plan.group, p, j, plan.ctx) for p, j in todo]
        for (p, j), pr in zip(todo, prompts):
            if pr.exemplar_set != C.exemplar_set(plan.group, j):
                raise ValueError(f"{p.unique_id} sample {j}: exemplar set {pr.exemplar_set}")
        reqs = [E.GenRequest(pr.token_ids, C.sampling_kwargs(plan.group, j)) for (p, j), pr in zip(todo, prompts)]
        outs = engine.generate(reqs)
        if len(outs) != len(reqs):
            raise ValueError(f"engine returned {len(outs)} outputs for {len(reqs)} requests")
        if engine.is_real and any(o.logit_bias_sha256 == E.UNREPORTED for o in outs):
            raise ValueError("the real engine did not report the logit_bias it submitted (deviation 3)")
        rows = [make_row(base, p, j, pr, o, engine.eos_token_id) for (p, j), pr, o in zip(todo, prompts, outs)]
        C.append_jsonl(path, rows)
        done |= {(p.unique_id, j) for p, j in todo}
        written += len(rows)
        longest = max(longest, clock() - ts)
        log(f"[{plan.run.run_id} part {plan.gpu}] shard {si + 1}/{len(shards)}: {len(rows)} rows "
            f"({written} new, {skipped} already present, {clock() - t0:.0f} s)", flush=True)
    out = {"path": str(path), "written": written, "skipped": skipped, "torn_bytes_cut": cut,
           "planned": len(plan.keys())}
    if plan.deadline_epoch is not None:
        out.update(deadline_epoch=plan.deadline_epoch, stopped_by_deadline=stopped_at is not None,
                   stopped_at_shard=stopped_at, longest_shard_seconds=round(longest, 1))
    return out

# ---------------------------------------------------------------- health numbers (§5.8, §8)


def max_zero_run(ids, token: int = 0) -> int:
    """Longest run of consecutive `token` in a list of ids (§5.8: id 0 is "!", an fp16-overflow symptom)."""
    best = cur = 0
    for t in ids:
        cur = cur + 1 if t == token else 0
        best = max(best, cur)
    return best


def health_numbers(rows: list[dict]) -> dict:
    """Score-free numbers of raw rows, the ones §8 allows before the single pass (no text is parsed): the hit-limit
    rate, n_gen_tokens, and the §5.8 token-id check (outputs with >= 50 consecutive token id 0)."""
    n = len(rows)
    lens = [r["n_gen_tokens"] for r in rows]
    runs = [max_zero_run(r["output_token_ids"]) for r in rows]
    return {"n_outputs": n,
            "hit_limit_rate": (sum(r["finish_reason"] == "length" for r in rows) / n) if n else None,
            "n_gen_tokens": {"mean": statistics.fmean(lens), "median": statistics.median(lens), "max": max(lens)}
            if n else None,
            "zero_run_outputs": sum(x >= ZERO_RUN for x in runs), "longest_zero_run": max(runs, default=0)}


def fp16_rule(run_id: str, dataset: str, health: dict) -> dict | None:
    """§5.8 rule (b): any output of the first student generation (N1k-s0 on MATH-500, §9.5) with >= 50 consecutive
    token id 0 means T4 fp16 is not kept. Returns the verdict for that run, None for every other run."""
    if run_id != FIRST_STUDENT or dataset != "math500":
        return None
    hit = health["zero_run_outputs"] > 0
    return {"rule": "§5.8 (b)", "triggered": hit,
            "verdict": "fp32 fallback (record in docs/decisions.md; lower k first, §9.4)" if hit else "keep T4 fp16"}

# ---------------------------------------------------------------- §5.12 checklist


def check_engine_tokenizer(group: str, tok, dev_problem: C.Problem, probe: PR.Prompt) -> dict:
    """Item 1: the §3.2 step 3 assertions on the engine tokenizer (llm.get_tokenizer()) and on one tokenized DEV
    prompt; for Ref, C.check_ref_tokenizer (INTERFACES.md Protocol question 1). Also: the engine tokenizer gives
    the same ids as the pinned tokenizer on this run's first prompt (§5.2 "Token ids, not strings")."""
    try:
        if group == "Ref":
            C.check_ref_tokenizer(tok)
        else:
            C.check_base_tokenizer(tok, dev_problem=dev_problem.problem)
        got = C.encode(tok, probe.text)
        if got != list(probe.token_ids):
            raise AssertionError(f"engine tokenizer gives {len(got)} ids for the first prompt, the pinned "
                                 f"tokenizer {len(probe.token_ids)}")
    except (AssertionError, ValueError, TypeError, KeyError) as e:
        return {"ok": False, "detail": str(e)}
    return {"ok": True, "eos_token_id": getattr(tok, "eos_token_id", None)}


def output_cap_check(engine: E.Engine, prompt_ids) -> dict:
    """Item 2, §5.3 "Output-cap assertion": one request with SamplingParams(max_tokens=4096, ignore_eos=True) and
    no stops returns exactly 4,096 tokens, and vLLM's "Default ... sampling parameters have been overridden" line
    is absent (pitfall P1)."""
    want = C.OUTPUT_CAP_CHECK_TOKENS
    if not engine.cap_check:
        return {"ok": True, "detail": f"n/a for engine {engine.name}"}
    out = engine.generate([E.GenRequest(tuple(prompt_ids), {"max_tokens": want, "ignore_eos": True})])[0]
    override = [ln for ln in engine.log_lines() if E.OVERRIDE_LINE in ln.lower()]
    ok = len(out.token_ids) == want and out.finish_reason == "length" and not override
    return {"ok": ok, "n_tokens": len(out.token_ids), "finish_reason": out.finish_reason, "override_lines": override}


def _norm_stop(key: str, value):
    """vLLM's SamplingParams.__post_init__ turns stop=None into [] and a str into [str], and stop_token_ids=None
    into [] (vllm/sampling_params.py L577-585 at v0.33.0); compare in that normal form."""
    if key not in ("stop", "stop_token_ids"):
        return value
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def sampling_check(engine: E.Engine, group: str, samples: list[int], max_model_len: int) -> dict:
    """Item 4: the SamplingParams the engine builds for every sample equal §5.3-5.5 (C.sampling_kwargs), and the
    engine's max_model_len is the one asked for. The kwargs are logged before any request is submitted."""
    views, errs = {}, []
    for j in samples:
        kw = C.sampling_kwargs(group, j)
        v = engine.sampling_view(kw)
        views[j] = v["repr"]
        bad = [k for k in kw if _norm_stop(k, v.get(k)) != _norm_stop(k, kw[k])]
        if bad:
            errs.append(f"sample {j}: {bad}")
    if engine.max_model_len != max_model_len:
        errs.append(f"engine max_model_len {engine.max_model_len} != {max_model_len}")
    return {"ok": not errs, "errors": errs, "sampling_params": views, "max_tokens": C.MAX_TOKENS[group],
            "stop": C.STOP_STRINGS[group], "stop_token_ids": C.STOP_TOKEN_IDS[group], "max_model_len": max_model_len}


def logit_bias_check(engine: E.Engine, group: str, samples: list[int]) -> dict:
    """Item 8 (deviation 3): the manifest entry of the group's checkpoint is consistent (C.think_tie_entry), and the
    logit_bias of the SamplingParams the engine builds for every sample hashes to the manifest's logit_bias_sha256
    (null when the class is {151668} alone). The hash is taken from the built object, not its repr, which vLLM
    0.33.0 prints without logit_bias."""
    try:
        entry = C.think_tie_entry(*C.model_for(group))
        want = C.logit_bias_sha256_for(group)         # status-aware: a withdrawn rule wants no bias
        status = C.think_tie_status()
    except ValueError as e:
        return {"ok": False, "detail": str(e)}
    got = {j: engine.sampling_view(C.sampling_kwargs(group, j)).get("logit_bias_sha256") for j in samples}
    bad = sorted(j for j, v in got.items() if v != want)
    return {"ok": not bad, "errors": [f"samples {bad}: logit_bias_sha256 != manifest {want}"] if bad else [],
            "manifest_logit_bias_sha256": want, "status": status, "entry_logit_bias_sha256": entry.get("logit_bias_sha256"),
            "n_class": entry.get("n_class"), "ids_sha256": entry.get("ids_sha256"), "bias": entry.get("bias"),
            "checkpoint": C.checkpoint_key(*C.model_for(group))}


def kv_check(engine: E.Engine) -> dict:
    """Item 5: the "KV cache size" and "Maximum concurrency" line is logged (vLLM only)."""
    info = engine.kv_cache_info()
    if not info.get("applicable"):
        return {"ok": True, "detail": f"n/a for engine {engine.name}"}
    ok = bool(info.get("log_lines")) or info.get("kv_cache_size_tokens") is not None
    return {"ok": ok, **info}


def run_extract_tests(root: Path = C.ROOT) -> dict:
    """Item 6: the extraction and parse-status unit tests pass in this session's env (§5.6)."""
    files = [f for f in EXTRACT_TESTS if (root / f).exists()]
    if len(files) != len(EXTRACT_TESTS):
        return {"ok": False, "detail": f"missing {sorted(set(EXTRACT_TESTS) - set(files))}"}
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *files], cwd=root,
                       capture_output=True, text=True)
    return {"ok": p.returncode == 0, "returncode": p.returncode, "tail": (p.stdout + p.stderr)[-1500:]}


def checklist_failures(checks: dict) -> list[str]:
    return [f"{k}: {v.get('detail') or v.get('errors') or v}" for k, v in checks.items() if not v.get("ok")]

# ---------------------------------------------------------------- session file (results/sessions/<id>.json)


def session_file(results_root: Path, session_id: str, suffix: str = "") -> Path:
    if not C.SESSION_ID_RE.fullmatch(session_id or ""):
        raise ValueError(f"session id must match {C.SESSION_ID_RE.pattern}, got {session_id!r}")
    return Path(results_root) / "sessions" / f"{session_id}{suffix}.json"


@contextlib.contextmanager
def _locked(path: Path):
    """An exclusive lock on <path>.lock: both GPU processes of a session write the same session file."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(path.name + ".lock"), "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def update_session(results_root: Path, session_id: str, fn, suffix: str = "") -> dict:
    """Read-modify-write of a session file under the lock; written to a temp file and renamed, so it is never
    torn. `fn(doc)` changes the dict in place."""
    path = session_file(results_root, session_id, suffix)
    with _locked(path):
        doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"session_id": session_id,
                                                                                    "records": []}
        fn(doc)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False, default=str) + "\n",
                       encoding="utf-8")
        os.replace(tmp, path)
    return doc


def append_session_record(results_root: Path, session_id: str, record: dict) -> Path:
    update_session(results_root, session_id, lambda d: d.setdefault("records", []).append(record))
    return session_file(results_root, session_id)


def nvidia_smi() -> dict | None:
    """GPU names, driver and CUDA version from nvidia-smi; None where there is no NVIDIA driver (the Mac)."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=60)
        full = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if q.returncode != 0:
        return None
    gpus = [dict(zip(("index", "name", "driver", "memory"), [x.strip() for x in line.split(",")]))
            for line in q.stdout.strip().splitlines() if line.strip()]
    m = re.search(r"CUDA Version:\s*([0-9.]+)", full.stdout)
    return {"gpus": gpus, "cuda_version": m.group(1) if m else None}


def pip_freeze() -> tuple[str, str]:
    """(text, sha256) of `pip freeze` in this interpreter (§4.1: logged for every eval session)."""
    p = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=300)
    return p.stdout, hashlib.sha256(p.stdout.encode("utf-8")).hexdigest()


def environment_info(freeze: bool = True) -> dict:
    """Image and machine facts of the session (§5.9 "Log the image tag, driver and CUDA version"). Which KAGGLE_*
    variable names the image tag is UNVERIFIED, so every non-secret KAGGLE_* variable is kept."""
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "nvidia_smi": nvidia_smi(), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "kaggle_env": {k: v for k, v in sorted(os.environ.items())
                          if k.startswith("KAGGLE_") and not _SECRETISH.search(k)},
           "vllm_env": {k: v for k, v in sorted(os.environ.items())
                        if k.startswith("VLLM_") and not _SECRETISH.search(k)}}
    if freeze:
        env["pip_freeze_sha256"] = pip_freeze()[1]
    return env

# ---------------------------------------------------------------- §5.9 byte-identity re-run


def byte_identity(rerun_rows: list[dict], original_rows: list[dict]) -> dict:
    """§5.9: the share of re-run outputs (N1k-s0-rerun, sample 0) identical to the original sample-0 output of the
    same problem, in both output_token_ids and output_text. "comparable" says whether the re-run is what §5.9 asks
    for (a fresh session with identical settings, C.rerun_problems); if not, the share is labelled as not measuring
    engine non-determinism across sessions."""
    orig = {r["unique_id"]: r for r in original_rows if r["sample_idx"] == 0}
    pairs = [(r, orig.get(r["unique_id"])) for r in rerun_rows if r["sample_idx"] == 0]
    have = [(r, o) for r, o in pairs if o is not None]
    same = sum(r["output_token_ids"] == o["output_token_ids"] and r["output_text"] == o["output_text"]
               for r, o in have)
    problems = C.rerun_problems(rerun_rows, original_rows)
    return {"n": len(have), "missing_original": [r["unique_id"] for r, o in pairs if o is None],
            "identical": same, "share_identical": same / len(have) if have else None,
            "identical_ids_only": sum(r["output_token_ids"] == o["output_token_ids"] for r, o in have),
            "comparable": not problems, "not_comparable_because": problems}


def check_rerun_plan(results_root: Path, session_id: str, adapter_sha256: str | None, dtype: str,
                     max_model_len: int, problems: list[C.Problem]) -> dict:
    """§5.9 before the byte-identity re-run is generated: N1k-s0's sample 0 exists on the anchor-100 problems (copy
    its raw parts into --results-root, e.g. with run_session.py --resume-from), none of those rows comes from this
    session ("a fresh session"), and the settings known before the engine loads are N1k-s0's ("identical
    settings"); the engine itself is compared once it is built (rerun_engine_check)."""
    ids = C.anchor_ids(problems)
    orig = [r for r in C.read_raw(RERUN_OF, "math500", results_root) if r["sample_idx"] == 0 and r["unique_id"] in set(ids)]
    errs = C.check_complete(orig, ids, [0])
    if errs:
        raise ValueError(f"§5.9: the byte-identity re-run repeats N1k-s0, whose sample-0 rows on the anchor-100 set "
                         f"must be in {results_root}/raw first: {errs}")
    if any(r["session_id"] == session_id for r in orig):
        raise ValueError(f"§5.9: the re-run needs a fresh session, but N1k-s0 rows already come from session {session_id}")
    want = {"adapter_sha256": adapter_sha256, "dtype": E.DTYPES[dtype], "max_model_len": max_model_len,
            "model_sha": C.model_for("student")[1], "max_tokens": C.MAX_TOKENS["student"],
            "temperature": C.SAMPLING["temperature"], "top_p": C.SAMPLING["top_p"], "top_k": C.SAMPLING["top_k"],
            "min_p": C.SAMPLING["min_p"], "logit_bias_sha256": C.logit_bias_sha256_for("student")}
    diff = sorted({f for r in orig for f, v in want.items() if C.with_legacy_nulls(r).get(f) != v})
    if diff:
        raise ValueError(f"§5.9: the re-run needs N1k-s0's settings, but {diff} differ")
    return {"original_sessions": sorted({r["session_id"] for r in orig}),
            "original_engines": sorted({r["engine"] for r in orig})}


def rerun_engine_check(info: dict, engine_name: str) -> None:
    """§5.9 "identical settings": the engine (vLLM version) of the re-run equals N1k-s0's."""
    if info["original_engines"] != [engine_name]:
        raise ValueError(f"§5.9: N1k-s0 was generated with {info['original_engines']}, this engine is {engine_name}")


def byte_identity_main(argv) -> None:
    ap = argparse.ArgumentParser(prog="generate.py byte-identity",
                                 description="§5.9 byte-identity share of N1k-s0-rerun vs N1k-s0 sample 0")
    ap.add_argument("--rerun", default="N1k-s0-rerun")
    ap.add_argument("--original", default="N1k-s0")
    ap.add_argument("--results-root", type=Path, default=C.RESULTS)
    a = ap.parse_args(argv)
    if not C.single_pass_marker(a.results_root).exists():
        sys.exit("the byte-identity share is not among the numbers §8 allows before the single scoring pass; "
                 "run this after score.py --single-pass")
    rep = byte_identity(C.read_raw(a.rerun, "math500", a.results_root), C.read_raw(a.original, "math500", a.results_root))
    print(json.dumps({"rerun": a.rerun, "original": a.original, **rep}, indent=2))

# ---------------------------------------------------------------- §5.8 fp32 fallback: keep the fp16 outputs

FP16_ARCHIVE = Path("raw") / "fp16"     # under results/raw/, so gitignored like every raw output


def fp16_archive_root(results_root: Path) -> Path:
    """The results root of the archived fp16 outputs: <results>/raw/fp16, holding raw/<run_id>.part-<gpu>.jsonl in
    the usual layout. Every reader takes it as --results-root (e.g. `score.py --health --results-root
    results/raw/fp16`), and the main readers never see it (they glob results/raw/ without recursion)."""
    return Path(results_root) / FP16_ARCHIVE


def archive_fp16(results_root: Path, runs=None) -> list[tuple[str, str]]:
    """§5.8 "Fallback": "every already-generated group ... is re-generated on the fp32 stack, and the fp16 outputs are
    kept and reported". Moves every MATH-500 part file whose rows are all float16 (of `runs`, or of every run) from
    results/raw/ to results/raw/fp16/raw/, so the fp32 re-generation starts clean under the same run ids and the
    fp16 outputs stay readable. Nothing is deleted or overwritten: a file with mixed dtypes, or one whose target
    exists, stops everything before anything moves. Returns the (source, target) pairs."""
    src_dir = Path(results_root) / "raw"
    dst_dir = fp16_archive_root(results_root) / "raw"
    want = None if runs is None else set(runs)
    moves = []
    for p in sorted(src_dir.glob("*.part-*.jsonl")):
        run_id = p.name.split(".part-")[0]
        if want is not None and run_id not in want:
            continue
        dtypes = {r.get("dtype") for r in C.read_jsonl(p)}
        if dtypes == {"float32"} or not dtypes:
            continue
        if dtypes != {"float16"}:
            raise ValueError(f"{p}: rows with dtypes {sorted(map(str, dtypes))}; sort it out by hand, nothing moved")
        if (dst_dir / p.name).exists():
            raise ValueError(f"{dst_dir / p.name} exists already; nothing moved")
        moves.append((p, dst_dir / p.name))
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src, dst in moves:
        os.replace(src, dst)
    return [(str(s), str(d)) for s, d in moves]


def archive_fp16_main(argv) -> None:
    ap = argparse.ArgumentParser(prog="generate.py archive-fp16",
                                 description="§5.8 fallback: move the fp16 MATH-500 raw parts to results/raw/fp16/raw/ "
                                             "before the fp32 re-generation (record the fallback in docs/decisions.md "
                                             "first)")
    ap.add_argument("--results-root", type=Path, default=C.RESULTS)
    ap.add_argument("--run", dest="runs", action="extend", nargs="+", help="default: every run")
    a = ap.parse_args(argv)
    moved = archive_fp16(a.results_root, a.runs)
    print(json.dumps({"archive": str(fp16_archive_root(a.results_root)), "moved": moved}, indent=2))

# ---------------------------------------------------------------- the adapter block of a run config (§5.3 hand-off)


def adapter_entry(adapter_dir: Path) -> dict:
    """sha256 of adapter_model.safetensors and of adapter_config.json, after checking the config's values."""
    errs = adapter_config_errors(read_adapter_config(adapter_dir))
    if errs:
        raise ValueError(f"{adapter_dir}/{ADAPTER_CONFIG}: " + "; ".join(errs))
    return {"sha256": adapter_file_sha256(adapter_dir), "config_sha256": C.sha256_file(Path(adapter_dir) / ADAPTER_CONFIG)}


def adapter_block_text(final_dir: Path, epoch_dirs: dict[int, Path]) -> str:
    """The `adapter:` block for configs/runs/<id>.yaml, the keys C.expected_adapter_sha256 and
    C.expected_adapter_config_sha256 read (INTERFACES.md section 4.4). Printed only: the run configs belong to the
    training line, so the block is pasted there by hand."""
    fin = adapter_entry(final_dir)
    lines = ["adapter:", f"  sha256: {fin['sha256']}", f"  config_sha256: {fin['config_sha256']}"]
    if epoch_dirs:
        eps = {e: adapter_entry(d) for e, d in sorted(epoch_dirs.items())}
        lines.append("  epoch_sha256: {" + ", ".join(f"{e}: {v['sha256']}" for e, v in eps.items()) + "}")
        lines.append("  epoch_config_sha256: {" + ", ".join(f"{e}: {v['config_sha256']}" for e, v in eps.items()) + "}")
    return "\n".join(lines) + "\n"


def adapter_block_main(argv) -> None:
    ap = argparse.ArgumentParser(prog="generate.py adapter-block",
                                 description="print the adapter: block of configs/runs/<id>.yaml (§5.3 hand-off)")
    ap.add_argument("--adapter-dir", required=True, type=Path, help="the final adapter directory")
    ap.add_argument("--epoch-dir", action="append", default=[], metavar="E=DIR", help="N1k-s0 only: 1=DIR, 2=DIR")
    a = ap.parse_args(argv)
    epochs = {}
    for item in a.epoch_dir:
        e, sep, d = item.partition("=")
        if not sep or e not in ("1", "2"):
            raise ValueError(f"--epoch-dir takes 1=DIR or 2=DIR, got {item!r}")
        epochs[int(e)] = Path(d)
    sys.stdout.write(adapter_block_text(a.adapter_dir, epochs))

# ---------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="registry run id (eval/common.py REGISTRY) or B0-anchor-<session>")
    ap.add_argument("--dataset", required=True, choices=C.DATASETS)
    ap.add_argument("--gpu", required=True, type=int, help="process index: problems with index %% n-gpus == gpu")
    ap.add_argument("--k", required=True, type=int,
                    help="the §5.7 k (docs/decisions.md); 1 for B0m and Ref; 2 for B0-sel (change 25)")
    ap.add_argument("--session-id", required=True, help="Kaggle session id, [A-Za-z0-9_-]{1,64}")
    ap.add_argument("--n-gpus", type=int, default=2)
    ap.add_argument("--prereg-commit", help="40-hex pre-registration commit; required on MATH-500 (§8)")
    ap.add_argument("--eval-commit", help="40-hex commit of this code; required where there is no .git")
    ap.add_argument("--adapter-dir", help="students: the adapter directory (adapter_model.safetensors)")
    ap.add_argument("--backend", choices=E.BACKENDS, default="vllm")
    ap.add_argument("--subset", default="all", help="all | math250 (§9.4 step 7) | first:N (DEV only)")
    ap.add_argument("--shard-size", type=int, default=SHARD_SIZE, help="§5.11: 50; deviation 8 passes 10")
    ap.add_argument("--deadline-epoch", type=float, default=None,
                    help="deviation 8: unix time by which every started shard must be projected to finish")
    ap.add_argument("--ref-seconds-per-output", type=float, default=None,
                    help="deviation 8: reference wall seconds per output of this run (needed with --deadline-epoch)")
    ap.add_argument("--dtype", choices=tuple(E.DTYPES), default="half", help="float32 only under the §5.8 fallback")
    ap.add_argument("--enforce-eager", action="store_true", help="Ref retry 1 (§5.3 Engine memory)")
    ap.add_argument("--tensor-parallel-size", type=int, default=1, help="Ref retry 2 / §5.8 fallback; needs --n-gpus 1")
    ap.add_argument("--pipeline-parallel-size", type=int, default=1, help="§5.8 fallback; needs --n-gpus 1")
    ap.add_argument("--gpu-memory-utilization", type=float, default=None,
                    help="non-Ref groups only; default: vLLM's 0.92. For the lab 3060 (INTERFACES reading 47)")
    ap.add_argument("--debug-skip-checklist", action="store_true",
                    help="debug backends on DEV only: record §5.12 failures instead of stopping")
    ap.add_argument("--data-root", type=Path, default=C.DATA)
    ap.add_argument("--hashes", type=Path, default=C.HASHES)
    ap.add_argument("--results-root", type=Path, default=C.RESULTS)
    ap.add_argument("--configs-root", type=Path, default=C.ROOT, help="folder that holds configs/runs/")
    ap.add_argument("--repo-root", type=Path, default=C.ROOT,
                    help="folder with predictions/ and, where present, the git checkout (guard i, §8)")
    ap.add_argument("--gate-record", type=Path,
                    help="students on MATH-500: the §5.3 parity summary of the N1k-s0 adapter (compare_logprobs.py)")
    return ap


def prepare(a, *, base_tok=None, ref_tok=None) -> tuple[Plan, dict, dict]:
    """Guards and everything that needs no engine. Returns (plan, checklist items 3 and 7, probes for the rest)."""
    run = C.get_run(a.run)
    C.check_generate_allowed(run, a.dataset)
    C.check_backend(a.backend, a.dataset)
    prereg = C.require_prereg_commit(a.dataset, a.prereg_commit)
    if not C.SESSION_ID_RE.fullmatch(a.session_id or ""):
        raise ValueError(f"--session-id must match {C.SESSION_ID_RE.pattern}")
    if run.priority == "anchor" and run.run_id != C.anchor_run_id(a.session_id):
        raise ValueError(f"an anchor belongs to its session: use --run {C.anchor_run_id(a.session_id)} (§5.9)")
    samples = C.sample_indices(run, a.k)
    deadline = getattr(a, "deadline_epoch", None)
    ref_s = getattr(a, "ref_seconds_per_output", None)
    if deadline is not None and (ref_s is None or ref_s <= 0):
        raise ValueError("--deadline-epoch needs --ref-seconds-per-output > 0 (deviation 8)")
    if ref_s is not None and deadline is None:
        raise ValueError("--ref-seconds-per-output only goes with --deadline-epoch (deviation 8)")
    tie = C.think_tie_entry(*C.model_for(run.group))   # deviation 3: no sampling without the manifest entry
    if a.debug_skip_checklist and (a.backend == "vllm" or a.dataset != "dev"):
        raise ValueError("--debug-skip-checklist is for debug backends on DEV only (§5.12)")
    if a.tensor_parallel_size * a.pipeline_parallel_size > 1 and a.n_gpus != 1:
        raise ValueError("a process that spans both GPUs takes every problem: pass --n-gpus 1 --gpu 0")
    if not 0 <= a.gpu < a.n_gpus:
        raise ValueError(f"--gpu must be in 0..{a.n_gpus - 1}")
    eval_commit = a.eval_commit or C.git_commit()
    if not eval_commit or not C.COMMIT_RE.fullmatch(eval_commit):
        raise ValueError("no git checkout here: pass --eval-commit <40-hex sha of this code>")
    notes: dict = {"subset": a.subset,
                   "think_tie": {"checkpoint": C.checkpoint_key(*C.model_for(run.group)), "n_class": tie["n_class"],
                                 "ids_sha256": tie["ids_sha256"],
                                 "logit_bias_sha256": C.logit_bias_sha256_for(run.group)}}
    if a.dataset == "math500":                  # guard (i), second part: the commit holds the predictions (§8)
        notes["prereg"] = C.check_prereg(prereg, a.repo_root, [eval_commit])
    notes["think_tie"].update(C.check_think_tie_for(a.dataset, hashes_path=a.hashes))   # deviations 3-4
    checks = {}
    adapter_path = adapter_sha = None
    if run.group == "student":
        adapter_path, adapter_sha, notes["adapter"] = check_adapter(run, a.adapter_dir, a.configs_root)
        checks["7_adapter_sha256"] = {"ok": True, "sha256": adapter_sha, "config": run.config,
                                      "config_sha256": notes["adapter"]["config_sha256"],
                                      "files_sha256": notes["adapter"]["files_sha256"]}
        if a.dataset == "math500":
            n1k_sha = C.expected_adapter_sha256(C.get_run(RERUN_OF), a.configs_root)
            notes["gate_record"] = check_gate_record(a.gate_record, n1k_sha, E.DTYPES[a.dtype])
    elif a.adapter_dir:
        raise ValueError(f"{run.run_id} is not a student run; it takes no adapter")

    problems = C.load_problems(a.dataset, a.data_root, a.hashes)
    dev = problems if a.dataset == "dev" else C.load_problems("dev", a.data_root, a.hashes)
    share = C.gpu_share(select_problems(run, a.dataset, problems, a.subset), a.gpu, a.n_gpus)
    if a.dataset == "math500" and run.priority != "anchor":
        errs = check_anchor(a.results_root, a.session_id, problems, a.gpu, a.n_gpus)
        if errs:
            raise ValueError(f"§5.9: generate this session's anchor first (--run {C.anchor_run_id(a.session_id)}, "
                             f"same --gpu/--n-gpus): {errs}")

    group = run.group
    if group == "Ref" and ref_tok is None:
        ref_tok = C.load_tokenizer("ref")
    if group != "Ref" and base_tok is None:
        base_tok = C.load_tokenizer("base")
    ctx = PR.make_context([group], a.dataset, problems, data_root=a.data_root, hashes_path=a.hashes,
                          base_tok=base_tok, ref_tok=ref_tok)
    errs = PR.check_prompt_hashes(problems, ctx, [group], a.hashes)
    checks["3_prompt_hashes"] = {"ok": not errs, "detail": errs}
    longest, longest_id = PR.longest_prompt(group, problems, ctx, samples=range(4) if group == "B0" else range(1))
    mml = C.max_model_len(group, longest)               # over the whole dataset, so both processes agree (§5.3)
    if run.run_id == RERUN:                             # §5.9: a fresh session with identical settings
        notes["rerun"] = check_rerun_plan(a.results_root, a.session_id, adapter_sha, a.dtype, mml, problems)

    dev_ctx = PR.PromptContext("dev", base_tok=ctx.base_tok, ref_tok=ctx.ref_tok)
    probes = {"dev_problem": dev[0],
              "cap_prompt": PR.build_prompt("Ref" if group == "Ref" else "B0z", dev[0], 0, dev_ctx),
              "first_prompt": PR.build_prompt(group, share[0], samples[0], ctx) if share else None}
    plan = Plan(run=run, dataset=a.dataset, gpu=a.gpu, n_gpus=a.n_gpus, k=a.k, samples=samples, problems=share,
                ctx=ctx, max_model_len=mml, out_path=C.raw_path(run.run_id, a.gpu, a.dataset, a.results_root),
                session_id=a.session_id, eval_commit=eval_commit, prereg_commit=prereg,
                adapter_path=adapter_path, adapter_sha256=adapter_sha, shard_size=a.shard_size,
                deadline_epoch=deadline, ref_seconds_per_output=ref_s,
                notes={**notes, "longest_prompt": {"tokens": longest, "unique_id": longest_id}})
    return plan, checks, probes


def engine_config(plan: Plan, a) -> E.EngineConfig:
    return E.EngineConfig(group=plan.group, max_model_len=plan.max_model_len, dtype=a.dtype,
                          lora_dir=plan.adapter_path, lora_name=plan.run.run_id if plan.adapter_path else None,
                          enforce_eager=a.enforce_eager, tensor_parallel_size=a.tensor_parallel_size,
                          pipeline_parallel_size=a.pipeline_parallel_size,
                          gpu_memory_utilization=a.gpu_memory_utilization)


def cuda_devices_for(a) -> str | None:
    """One T4 per process (§5.3 "Parallelism"): CUDA_VISIBLE_DEVICES = --gpu unless the launcher set it already
    (then it must agree). A process that spans both GPUs (TP/PP) sees both."""
    if a.backend != "vllm" or a.n_gpus == 1:
        return None
    have = os.environ.get("CUDA_VISIBLE_DEVICES")
    if have is not None and have != str(a.gpu):
        raise ValueError(f"CUDA_VISIBLE_DEVICES={have} but --gpu {a.gpu}")
    return str(a.gpu)


def main(argv=None, *, extract_runner=run_extract_tests, engine_factory=None, base_tok=None, ref_tok=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    subcommands = {"byte-identity": byte_identity_main, "archive-fp16": archive_fp16_main,
                   "adapter-block": adapter_block_main}
    if argv[:1] and argv[0] in subcommands:
        try:
            subcommands[argv[0]](argv[1:])
        except ValueError as e:
            sys.exit(f"generate.py {argv[0]}: {e}")
        return 0
    a = build_parser().parse_args(argv)
    started, t0 = C.utc_now(), time.time()
    try:                                  # one T4 per process, fixed before anything can touch CUDA (§5.3)
        cuda = cuda_devices_for(a)
    except ValueError as e:
        sys.exit(f"generate.py: {e}")
    if cuda is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda
    record = {"kind": "generate", "run_id": a.run, "dataset": a.dataset, "part": a.gpu, "n_gpus": a.n_gpus,
              "k": a.k, "subset": a.subset, "backend": a.backend, "argv": argv, "started": started,
              "status": "failed"}
    try:
        plan, checks, probes = prepare(a, base_tok=base_tok, ref_tok=ref_tok)
        record["checklist"] = checks                      # the same dict: items 1-6 are added below
        record["samples"], record["max_model_len"] = plan.samples, plan.max_model_len
        record["planned_outputs"] = len(plan.keys())
        for key in ("prereg", "adapter", "gate_record", "rerun", "think_tie"):   # guard (i), item 7, §5.9, dev. 3
            if key in plan.notes:
                record[key] = plan.notes[key]
        if plan.deadline_epoch is not None:                           # deviation 8, before the engine loads
            done = C.done_keys(r for p in part_files(plan) for r in C.read_jsonl(p)) if plan.out_path.parent.exists() \
                else set()
            first = next((sh for sh in shard_list(plan.problems, plan.shard_size)
                          if any((p.unique_id, j) not in done for p in sh for j in plan.samples)), None)
            n_first = 0 if first is None else sum((p.unique_id, j) not in done for p in first for j in plan.samples)
            record["deadline"] = {"deadline_epoch": plan.deadline_epoch,
                                  "ref_seconds_per_output": plan.ref_seconds_per_output, "first_shard_outputs": n_first}
            if n_first and not shard_fits(time.time(), plan.deadline_epoch, n_first, 0.0, plan.ref_seconds_per_output):
                record.update(status="deadline", checklist=checks)
                print(f"{plan.run.run_id} part {plan.gpu}: its next shard ({n_first} outputs) would not finish by the "
                      f"version deadline; not loading the engine (deviation 8)", flush=True)
                return 0
        print(f"{plan.run.run_id} on {plan.dataset}, part {plan.gpu}/{plan.n_gpus}: {len(plan.problems)} problems x "
              f"samples {plan.samples}, max_model_len {plan.max_model_len} -> {plan.out_path}", flush=True)
        if not plan.problems:
            record.update(status="nothing to do", checklist=checks)
            return 0
        checks["6_extract_tests"] = extract_runner()
        fatal = checklist_failures(checks)
        if fatal and not a.debug_skip_checklist:
            raise ValueError("§5.12 checklist failed before loading the engine: " + "; ".join(fatal))
        cfg = engine_config(plan, a)
        if engine_factory is None:
            tok = plan.ctx.ref_tok if plan.group == "Ref" else plan.ctx.base_tok
            engine = E.make_engine(a.backend, cfg, dataset=a.dataset, tokenizer=tok, cuda_visible_devices=cuda)
        else:
            engine = engine_factory(cfg)
        if plan.dataset in ("math500", C.SELECTION_DATASET) and not engine.is_real:   # guard (iii), on the engine that runs
            raise ValueError(f"engine {engine.name!r} is not the real engine and refuses MATH-500 and the "
                             f"selection pass (§5.10, change 25)")
        if "rerun" in plan.notes:
            rerun_engine_check(plan.notes["rerun"], engine.name)
        checks["1_tokenizer"] = check_engine_tokenizer(plan.group, engine.get_tokenizer(), probes["dev_problem"],
                                                       probes["first_prompt"])
        checks["4_sampling"] = sampling_check(engine, plan.group, plan.samples, plan.max_model_len)
        checks["8_logit_bias"] = logit_bias_check(engine, plan.group, plan.samples)
        checks["2_output_cap"] = output_cap_check(engine, probes["cap_prompt"].token_ids)
        checks["5_kv_cache"] = kv_check(engine)
        record.update(checklist=checks, engine=engine.info())
        fatal = checklist_failures(checks)
        if fatal and not a.debug_skip_checklist:
            raise ValueError("§5.12 checklist failed: " + "; ".join(fatal))
        record["checklist_skipped"] = bool(fatal)
        record["result"] = generate_run(plan, engine)
        keys = set(plan.keys())
        rows = [r for p in part_files(plan) for r in C.read_jsonl(p) if (r["unique_id"], r["sample_idx"]) in keys]
        record["health"] = health_numbers(rows)
        record["fp16_rule"] = fp16_rule(plan.run.run_id, plan.dataset, record["health"])
        record["status"] = "ok"
        print(json.dumps({"health": record["health"], "fp16_rule": record["fp16_rule"]}, indent=2), flush=True)
        if record["fp16_rule"] and record["fp16_rule"]["triggered"]:
            print("§5.8: an output of the first student has >= 50 consecutive token id 0. T4 fp16 is not kept; "
                  "record the fp32 fallback in docs/decisions.md before generating anything else.", file=sys.stderr)
            return EXIT_FP16_RULE
        return 0
    except ValueError as e:
        record["error"] = str(e)
        sys.exit(f"generate.py: {e}")
    except BaseException as e:
        record["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        record["finished"], record["wall_seconds"] = C.utc_now(), round(time.time() - t0, 1)
        with contextlib.suppress(Exception):
            record["environment"] = environment_info(freeze=a.backend == "vllm")
        with contextlib.suppress(ValueError):
            append_session_record(a.results_root, a.session_id, record)


if __name__ == "__main__":
    sys.exit(main())
