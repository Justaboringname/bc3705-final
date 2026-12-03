"""Shared constants, run registry, data loaders, guards and file helpers for the evaluation line.

Protocol references: §2 (run registry), §3.1 (pins), §3.2 step 3 (tokenizer checks), §3.2 step 6 and
§5.6 step 3 (gold strings), §5.3-5.5 (generation settings), §5.9 (session anchor), §5.11 (raw files,
resume), §8 (pre-registration, blind scoring), §9.4 (cut order, MATH-250), §11 (paths, row schema).

No heavy imports at module level (transformers only inside load_tokenizer, yaml only inside
expected_adapter_sha256), so the unit tests run anywhere and generate.py can import this module
before vLLM is loaded.

Import convention (see eval/INTERFACES.md): put the repo root on sys.path, then
`from eval import common as C`. Never `import common`: prep/common.py has the same module name.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"                     # gitignored; a symlink in some checkouts, so never write here by default
MANIFESTS = ROOT / "manifests"
HASHES = MANIFESTS / "hashes.json"
RESULTS = ROOT / "results"
CONFIGS = ROOT / "configs" / "runs"


def _load_by_path(alias: str, path: Path):
    """Import a repo file under a unique module name, so it never collides with another `common`."""
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


# The training template, the §3.2 step 3 assertions and the boxed / gold helpers are reused, not copied:
# training/train_common.py builds the trained-run prompt ids (§5.2), prep/common.py built the DEV gold (§3.2 step 6).
T = _load_by_path("bc3705_train_common", ROOT / "training" / "train_common.py")
P = _load_by_path("bc3705_prep_common", ROOT / "prep" / "common.py")

# ---------------------------------------------------------------- pins (§3.1)

BASE_MODEL = T.BASE_MODEL                       # Qwen/Qwen3-4B-Base
BASE_REVISION = T.BASE_REVISION                 # 906bfd4b4dc7f14ee4320094d8b41684abff8539
REF_MODEL = "Qwen/Qwen3-4B"
REF_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
MATH500 = P.MATH500                             # HuggingFaceH4/MATH-500
MATH500_REV = P.MATH500_REV
MATH500_SHA256 = P.MATH500_SHA256               # sha256 of test.jsonl

INSTR = T.INSTR
EOS_ID = T.EOS_ID                               # 151643 <|endoftext|>
IM_START_ID = 151644                            # <|im_start|>
IM_END_ID = 151645                              # <|im_end|>, ChatML turn end and the Qwen3-4B EOS
PAD_ID = T.PAD_ID                               # 151654 <|vision_pad|>
THINK_OPEN_ID = T.THINK_OPEN_ID                 # 151667 <think>
THINK_CLOSE_ID = T.THINK_CLOSE_ID               # 151668 </think>
THINK_OPEN_IDS = T.THINK_OPEN_IDS               # "<think>\n"      -> [151667, 198]
THINK_CLOSE_IDS = T.THINK_CLOSE_IDS             # "\n</think>\n\n" -> [198, 151668, 271]

# ---------------------------------------------------------------- generation settings (§5.3-5.5)

GROUPS = ("B0", "B0z", "B0m", "Ref", "student")
DATASETS = ("dev", "math500", "n3k")
# Datasets cut from the training pool: gold from `expected_answer` (§3.2 step 6), scored any time, no MATH-500
# guard. "n3k" is the 3,000 N3k problems, used only by the selection pass B0-sel (change 25).
POOL_DATASETS = ("dev", "n3k")
N_MATH500 = 500
N_DEV = P.N_DEV                                 # 200
N_N3K = 3000                                    # ranks 1-3,000 of manifests/train_order.jsonl (§3.2 step 11)

# §5.3: identical for every run, nothing tuned per model. seed = sample_idx and n = 1 are added per request.
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}
SAMPLES_PER_REQUEST = 1                         # never one request with n=k (§5.3 "Seeds")
K_CHOICES = (8, 4, 2, 1)                        # §5.7, largest first

# §5.4
MAX_TOKENS = {"B0": 8192, "B0z": 8192, "B0m": 8192, "student": 8192, "Ref": 32768}
REF_8K_CAP = 8192                               # Ref@8k: Ref outputs cut at the students' cap, at scoring time

# §5.5
STOP_TOKEN_IDS = {"B0": [EOS_ID], "B0z": [EOS_ID], "student": [EOS_ID], "B0m": [EOS_ID],
                  "Ref": [IM_END_ID, EOS_ID]}
STOP_STRINGS = {"B0": ["\n\nProblem:"], "B0z": ["\n\nProblem:"], "student": ["\n\nProblem:"],
                "B0m": ["Problem:"], "Ref": []}

# §5.3 "Engine memory"
MAX_MODEL_LEN = 12288                           # B0, B0z, B0m, students
REF_MAX_POSITION = 40960                        # Qwen3-4B max_position_embeddings
REF_GPU_MEMORY_UTILIZATION = 0.95               # Ref only; the other groups keep vLLM's default
ENGINE_KWARGS = {"generation_config": "vllm", "dtype": "half"}     # §5.3, §5.8 (fp16 on T4)
ENGINE_ENV = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}               # §5.3 determinism
LORA_KWARGS = {"enable_lora": True, "max_lora_rank": 64, "max_loras": 1}   # §5.3 serving
OUTPUT_CAP_CHECK_TOKENS = 4096                  # §5.3 output-cap assertion: ignore_eos, no stops, exactly 4,096

# §5.6 step 1: where the answer is looked for
REGION = {"B0": "whole", "B0m": "whole", "B0z": "after_think", "student": "after_think", "Ref": "after_think"}
# §5.6 step 2: last brace-balanced \boxed{} by our own matcher, except B0m (Math-Verify default, boxed priority 0)
EXTRACTION = {"B0": "last_boxed", "B0z": "last_boxed", "student": "last_boxed", "Ref": "last_boxed",
              "B0m": "math_verify_default"}
PARSE_STATUSES = ("ok", "no_box", "unbalanced", "parse_fail", "timeout")
FINISH_REASONS = ("stop", "length")

REAL_BACKENDS = ("vllm",)                       # every other backend (fake, hf, ...) is a debug backend


def model_for(group: str) -> tuple[str, str]:
    """(repo id, revision) of the weights a group generates with; students add a LoRA adapter (§5.3)."""
    _check_group(group)
    return (REF_MODEL, REF_REVISION) if group == "Ref" else (BASE_MODEL, BASE_REVISION)


def tokenizer_kind(group: str) -> str:
    """"ref" (pinned Qwen3-4B) for Ref, "base" (pinned Qwen3-4B-Base) for every other group (§5.2)."""
    _check_group(group)
    return "ref" if group == "Ref" else "base"


def sampling_kwargs(group: str, sample_idx: int, manifest_path: Path | None = None) -> dict:
    """The SamplingParams keyword arguments for sample j of a group (§5.3-5.5): one request per sample,
    seed j. Names checked against vllm/sampling_params.py at the v0.33.0 tag.
    Deviation 3 (docs/deviations.md): `logit_bias` = the tie-merge bias of the group's checkpoint, read from
    manifests/think_tie.json; the key is absent when the checkpoint's tie class is {151668} alone."""
    _check_group(group)
    if not isinstance(sample_idx, int) or isinstance(sample_idx, bool) or sample_idx < 0:
        raise ValueError(f"sample_idx must be an int >= 0, got {sample_idx!r}")
    kw = {**SAMPLING, "n": SAMPLES_PER_REQUEST, "seed": sample_idx, "max_tokens": MAX_TOKENS[group],
          "stop": list(STOP_STRINGS[group]) or None, "stop_token_ids": list(STOP_TOKEN_IDS[group])}
    bias = logit_bias_for(group, manifest_path)
    if bias:
        kw["logit_bias"] = bias
    return kw

# ---------------------------------------------------------------- deviation 3: the </think> tie-merge bias

THINK_TIE = MANIFESTS / "think_tie.json"        # written by eval/think_tie.py from the pinned safetensors
THINK_TIE_THRESHOLD = 1e-3                      # L2 distance to row 151668 (fp32 of the bf16 rows)
THINK_TIE_THRESHOLDS_REPORTED = (3e-4, 1e-3, 3e-3, 1e-2)
THINK_TIE_TENSOR = "model.embed_tokens.weight"  # tied with lm_head in both checkpoints (tie_word_embeddings)
LEGACY_NULL_FIELDS = ("logit_bias_sha256",)     # raw/score fields that rows written before deviation 3 lack: null
# manifests/think_tie.json "status": proposed (the bias runs on DEV for the deviation-4 pilot; MATH-500 refused),
# adopted (after M1-M4 pass and both of us sign; MATH-500 allowed), withdrawn (deviation 5 or its exit: no bias)
THINK_TIE_STATUSES = ("proposed", "adopted", "withdrawn")
THINK_TIE_HASH_KEY = "manifests/think_tie.json"   # its entry in hashes.json eval_files


def checkpoint_key(model: str, revision: str) -> str:
    """The key of a checkpoint in manifests/think_tie.json: "<repo>@<40-hex revision>"."""
    if not COMMIT_RE.fullmatch(revision or ""):
        raise ValueError(f"revision must be a 40-hex sha, got {revision!r}")
    return f"{model}@{revision}"


def tie_bias(n_class: int) -> dict[int, float]:
    """Deviation 3, the rule itself: {151668: ln|C|} if the tie class C of row 151668 has more than one id, else {}.
    One entry only: vLLM 0.33.0's V2 model runner caps logit_bias at 1,024 entries per request, and top-p removes
    the other ids of C anyway (each has at most |C|^(-1/T) of 151668's weight after temperature)."""
    if not isinstance(n_class, int) or isinstance(n_class, bool) or n_class < 1:
        raise ValueError(f"the tie class has at least one id (151668 itself), got {n_class!r}")
    import math
    return {THINK_CLOSE_ID: math.log(n_class)} if n_class > 1 else {}


def bias_sha256(bias) -> str | None:
    """sha256 of a logit_bias map, None for no bias: json.dumps({str(id): float(b)}, sort_keys=True, compact).
    The same encoding everywhere (manifest, raw rows, the §5.12 item 8 check), so the hashes compare."""
    if not bias:
        return None
    norm = {str(int(k)): float(v) for k, v in dict(bias).items()}
    return sha256_hex(json.dumps(norm, sort_keys=True, separators=(",", ":")))


def tie_ids_sha256(ids) -> str:
    """sha256 of the sorted tie-class ids, json.dumps with default separators (the value quoted in deviation 3)."""
    return sha256_hex(json.dumps(sorted(int(i) for i in ids)))


_TIE_CACHE: dict = {}


def load_think_tie(manifest_path: Path | None = None) -> dict:
    """manifests/think_tie.json, cached by (path, mtime, size). Raises if it is missing: no base-model group may be
    sampled without the deviation-3 rule (build it with eval/think_tie.py build)."""
    path = Path(THINK_TIE if manifest_path is None else manifest_path)
    if not path.exists():
        raise ValueError(f"{path} not found: build it with `python eval/think_tie.py build --model base --write` "
                         f"(deviation 3)")
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    if key not in _TIE_CACHE:
        _TIE_CACHE.clear()
        _TIE_CACHE[key] = json.loads(path.read_text(encoding="utf-8"))
    return _TIE_CACHE[key]


def think_tie_entry(model: str, revision: str, manifest_path: Path | None = None) -> dict:
    """The manifest entry of one checkpoint, checked for internal consistency: the ids hash, |C|, 151668 in C,
    EOS 151643 not in C, and the bias and its hash equal tie_bias(|C|). Raises if the checkpoint has no entry
    (Ref: computed on Kaggle from its own weights before its generation, deviation 3)."""
    doc = load_think_tie(manifest_path)
    key = checkpoint_key(model, revision)
    entry = (doc.get("checkpoints") or {}).get(key)
    if entry is None:
        raise ValueError(f"manifests/think_tie.json has no entry for {key}: build it from that checkpoint's weights "
                         f"(`python eval/think_tie.py build --model {'ref' if model == REF_MODEL else 'base'} "
                         f"--write`) before it is sampled (deviation 3)")
    ids = entry.get("ids") or []
    errs = []
    if entry.get("threshold") != THINK_TIE_THRESHOLD or doc.get("threshold") != THINK_TIE_THRESHOLD:
        errs.append(f"threshold {entry.get('threshold')!r}, expected {THINK_TIE_THRESHOLD}")
    if entry.get("target_id") != THINK_CLOSE_ID or THINK_CLOSE_ID not in ids:
        errs.append("151668 is not the target or not in its own class")
    if EOS_ID in ids:
        errs.append("EOS 151643 is in the class")
    if entry.get("n_class") != len(ids) or len(set(ids)) != len(ids):
        errs.append(f"n_class {entry.get('n_class')} != {len(ids)} distinct ids")
    if entry.get("ids_sha256") != tie_ids_sha256(ids):
        errs.append("ids_sha256 does not match the ids")
    want = tie_bias(len(ids)) if ids else None
    got = {int(k): float(v) for k, v in (entry.get("bias") or {}).items()}
    if want is not None and got != want:
        errs.append(f"bias {got} != the rule's {want}")
    if want is not None and entry.get("logit_bias_sha256") != bias_sha256(want):
        errs.append("logit_bias_sha256 does not match the bias")
    if errs:
        raise ValueError(f"manifests/think_tie.json entry {key} is inconsistent: " + "; ".join(errs))
    return entry


def think_tie_status(manifest_path: Path | None = None) -> str:
    """The manifest's status (THINK_TIE_STATUSES); a manifest without one is "proposed"."""
    status = load_think_tie(manifest_path).get("status", "proposed")
    if status not in THINK_TIE_STATUSES:
        raise ValueError(f"manifests/think_tie.json status {status!r}; one of {THINK_TIE_STATUSES}")
    return status


def check_think_tie_for(dataset: str, manifest_path: Path | None = None, hashes_path: Path | None = None) -> dict:
    """Deviations 3-4 before any generation. On MATH-500 the rule must be "adopted" (the pilot passed and both of us
    signed) or "withdrawn", and the manifest's sha256 must equal its hashes.json eval_files entry, so the rule
    that runs is the committed one (a Ref entry built on Kaggle is committed first). Returns what was checked."""
    path = Path(THINK_TIE if manifest_path is None else manifest_path)
    status = think_tie_status(path)
    sha = sha256_file(path)
    info = {"status": status, "manifest_sha256": sha}
    if dataset == "math500":
        if status == "proposed":
            raise ValueError("manifests/think_tie.json is still 'proposed': the deviation-3 bias may run on MATH-500 "
                             "only after the deviation-4 pilot passed and the status is 'adopted' (or the rule is "
                             "'withdrawn', deviation 5)")
        want = (eval_files(HASHES if hashes_path is None else hashes_path).get(THINK_TIE_HASH_KEY) or {}).get("sha256")
        if sha != want:
            raise ValueError(f"manifests/think_tie.json sha256 {sha[:16]} != hashes.json eval_files "
                             f"{THINK_TIE_HASH_KEY} {str(want)[:16]}: commit the manifest with --write-hashes first")
        info["hashes_json"] = "matches"
    return info


def logit_bias_for(group: str, manifest_path: Path | None = None) -> dict[int, float]:
    """The SamplingParams logit_bias of a group (deviation 3), from its checkpoint's manifest entry: {151668:
    ln|C|} or {} (then no logit_bias key is passed at all). Students use the base's entry (LoRA on the linear
    layers leaves the embedding untouched). A "withdrawn" manifest gives {} for every group (deviation 5)."""
    _check_group(group)
    entry = think_tie_entry(*model_for(group), manifest_path)
    if think_tie_status(manifest_path) == "withdrawn":
        return {}
    return {int(k): float(v) for k, v in (entry.get("bias") or {}).items()}


def logit_bias_sha256_for(group: str, manifest_path: Path | None = None) -> str | None:
    """The `logit_bias_sha256` field of a group's raw rows: bias_sha256 of its logit_bias, None for no bias."""
    return bias_sha256(logit_bias_for(group, manifest_path))


def max_model_len(group: str, longest_prompt_tokens: int) -> int:
    """§5.3 "Engine memory". 12,288 for every group but Ref, after asserting longest prompt + 8,192 <= 12,288.
    Ref: longest rendered Ref prompt + 32,768, asserted <= 40,960. Pass the longest prompt of the dataset
    being generated (so Ref's value differs between DEV and MATH-500)."""
    _check_group(group)
    need = longest_prompt_tokens + MAX_TOKENS[group]
    if group == "Ref":
        if need > REF_MAX_POSITION:
            raise ValueError(f"Ref: longest prompt {longest_prompt_tokens} + {MAX_TOKENS['Ref']} = {need} > {REF_MAX_POSITION}")
        return need
    if need > MAX_MODEL_LEN:
        raise ValueError(f"{group}: longest prompt {longest_prompt_tokens} + {MAX_TOKENS[group]} = {need} > {MAX_MODEL_LEN}")
    return MAX_MODEL_LEN


def _check_group(group: str) -> None:
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}; one of {GROUPS}")

# ---------------------------------------------------------------- run registry (§2, §9.4)


@dataclass(frozen=True)
class Run:
    """One row of the §2 registry, plus the session-anchor, re-run and Ref@8k entries of §5.4 and §5.9."""
    run_id: str
    group: str                    # B0 | B0z | B0m | Ref | student
    priority: str                 # core | control | reference | bonus | anchor | rerun | selection
    uses_core_k: bool             # True: the §5.7 k; False: k = 1 (B0m, Ref, bonus by default, anchors, re-run)
    never_cut: bool = False       # §9.4 "Never cut"
    score_pass: str = "single"    # early (B0m, Ref, any time) | single (the one blind pass) | bonus (after it), §8;
                                  # pool (B0-sel: never on MATH-500, scored on the N3k problems any time)
    train_data: str | None = None # name of data/train/<name>.jsonl for students
    train_seed: int | None = None
    config: str | None = None     # configs/runs/<id>.yaml that holds the adapter sha256 (§5.3 hand-off)
    adapter_epoch: int | None = None   # 1 or 2 for N1k-ep1/-ep2; None = the final adapter
    problems: str = "all"         # MATH-500 problem set: all | anchor100 (§5.9)
    only_sample: int | None = None     # anchors and the re-run use sample seed 0 only
    generated: bool = True        # False for Ref@8k, which score.py derives from the Ref rows
    supported: bool = True        # False: Q17-* (base not pinned yet, §3.1) and GSM8K-* (a third dataset)
    fixed_samples: tuple[int, ...] | None = None   # B0-sel: always samples 0 and 1, whatever the §5.7 k (change 25)


def _student(run_id, priority, data, seed, *, never_cut=False, score_pass="single", config=None,
             adapter_epoch=None, supported=True) -> Run:
    return Run(run_id, "student", priority, uses_core_k=(priority in ("core", "control")), never_cut=never_cut,
               score_pass=score_pass, train_data=data, train_seed=seed,
               config=config or f"configs/runs/{run_id}.yaml", adapter_epoch=adapter_epoch, supported=supported)


REGISTRY: dict[str, Run] = {r.run_id: r for r in [
    Run("B0", "B0", "core", uses_core_k=True, never_cut=True),
    Run("B0z", "B0z", "control", uses_core_k=True),
    Run("B0m", "B0m", "control", uses_core_k=False, score_pass="early"),
    _student("N100-s0", "core", "N100", 0, never_cut=True),
    _student("N100-s1", "control", "N100", 1, never_cut=True),
    _student("N100-d1", "control", "N100-d1", 0),
    _student("N300-s0", "core", "N300", 0, never_cut=True),
    _student("N300-s1", "control", "N300", 1),
    _student("N1k-s0", "core", "N1k", 0, never_cut=True),
    _student("E1-s0", "control", "N1k", 0),
    _student("C1k-s0", "core", "C1k", 0, never_cut=True),
    Run("Ref", "Ref", "reference", uses_core_k=False, score_pass="early"),
    _student("S1k-s0", "bonus", "S1k", 0, score_pass="bonus"),
    _student("N3k-s0", "control", "N3k", 0),
    # change 25: one control run on the problems the base model failed; the selection rule gives its size, and the
    # size gives its name (H_RUNS below). Only one of the two is ever trained.
    _student("H1k-s0", "control", "H1k", 0),
    _student("H300-s0", "control", "H300", 0),
    _student("N1k-ep1", "bonus", "N1k", 0, score_pass="bonus", config="configs/runs/N1k-s0.yaml", adapter_epoch=1),
    _student("N1k-ep2", "bonus", "N1k", 0, score_pass="bonus", config="configs/runs/N1k-s0.yaml", adapter_epoch=2),
    _student("Q17-N300", "bonus", "N300", 0, score_pass="bonus", supported=False),
    _student("Q17-N1k", "bonus", "N1k", 0, score_pass="bonus", supported=False),
    # derived and extra runs
    Run("Ref@8k", "Ref", "reference", uses_core_k=False, score_pass="early", generated=False),
    Run("N1k-s0-rerun", "student", "rerun", uses_core_k=False, train_data="N1k", train_seed=0,
        config="configs/runs/N1k-s0.yaml", problems="anchor100", only_sample=0),
    # change 25: the base model on the 3,000 N3k problems, B0 prompt, samples 0 and 1. Never on MATH-500 or DEV.
    Run("B0-sel", "B0", "selection", uses_core_k=False, score_pass="pool", fixed_samples=(0, 1)),
]}

ANCHOR_PREFIX = "B0-anchor-"
SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}")

# change 25: the selection pass and the run it defines
SELECTION_RUN = "B0-sel"
SELECTION_DATASET = "n3k"
H_RUNS = ("H1k-s0", "H300-s0")      # one run: H1k-s0, or H300-s0 if fewer than 1,000 problems qualify
H_SLOT = H_RUNS[0]                  # the name that stands for it in CUT_ORDER and SINGLE_PASS_RUNS
H_SIZES = {"H1k-s0": 1000, "H300-s0": 300}

# §9.4: cut in this order (bonus runs first, all of them, before any of these); E1 last
CUT_ORDER = ("N100-d1", "N300-s1", "N3k-s0", H_SLOT, "E1-s0")
# the runs the single blind pass must cover, each either scored or declared cut (§8, §9.3 gate 3)
SINGLE_PASS_RUNS = tuple(r.run_id for r in REGISTRY.values()
                         if r.score_pass == "single" and r.priority in ("core", "control")
                         and (r.run_id not in H_RUNS or r.run_id == H_SLOT))


H_STATS_NAME = "hard_stats.json"    # manifests/hard_stats.json, written by eval/select_hard.py
H_UNDECIDED = "undecided"           # no hard_stats.json: the selection rule was never applied; no H run either
H_NO_RUN = "no-run"                 # the rule was applied and fewer than 300 problems failed: there is no H run


def h_slot(run_id: str) -> str:
    """H1k-s0 and H300-s0 are the same run under two names (change 25); both map to H_SLOT."""
    return H_SLOT if run_id in H_RUNS else run_id


def h_run_for(n_failed: int) -> str | None:
    """The size rule of §3.2 step 15: H1k-s0 if at least 1,000 problems failed, H300-s0 if at least 300, else None."""
    for run_id, size in sorted(H_SIZES.items(), key=lambda kv: -kv[1]):
        if n_failed >= size:
            return run_id
    return None


def h_rule_output(manifests: Path | None = None) -> str:
    """What the selection rule gave, read from manifests/hard_stats.json: "H1k-s0", "H300-s0", H_NO_RUN, or
    H_UNDECIDED if the file does not exist. The single pass and the statistics use it, so the H run they name is
    the one the rule gave (change 25). A file whose run_id disagrees with its own W is refused."""
    path = Path(MANIFESTS if manifests is None else manifests) / H_STATS_NAME
    if not path.exists():
        return H_UNDECIDED
    stats = json.loads(path.read_text(encoding="utf-8"))
    n_failed = stats.get("n_failed")
    if not isinstance(n_failed, int) or isinstance(n_failed, bool):
        raise ValueError(f"{path}: n_failed must be an integer, got {n_failed!r}")
    want = h_run_for(n_failed)
    if stats.get("run_id") != want:
        raise ValueError(f"{path}: run_id {stats.get('run_id')!r}, but W = {n_failed} gives {want!r} (§3.2 step 15)")
    return want or H_NO_RUN


def h_stats_sha256(manifests: Path | None = None) -> str | None:
    """sha256 of manifests/hard_stats.json, or None if it does not exist. The single pass records it, and the
    statistics refuse a file that changed afterwards."""
    path = Path(MANIFESTS if manifests is None else manifests) / H_STATS_NAME
    return sha256_file(path) if path.exists() else None


def h_exists(h_rule: str | None) -> bool:
    """False when there is no H run at all: the rule gave none (H_NO_RUN) or was never applied (H_UNDECIDED)."""
    return h_rule not in (H_NO_RUN, H_UNDECIDED)


def anchor_run_id(session_id: str) -> str:
    """Run id of the §5.9 session anchor generated in Kaggle session `session_id`."""
    if not SESSION_ID_RE.fullmatch(session_id or ""):
        raise ValueError(f"session_id must match {SESSION_ID_RE.pattern}, got {session_id!r}")
    return ANCHOR_PREFIX + session_id


# ---------------------------------------------------------------- follow-up: a thinking budget (exploratory)
# docs/followup-budget-forcing.md (written after the single scoring pass; it changes no P1-P5 verdict). A derived run
# "<R>@bf<B>" is student R's single-pass output (sample 0) with its thinking cut at B tokens: an output that has no
# </think> among its first B ids and is longer than B is "forced" (its first B ids + the close sequence + a new
# continuation from the same adapter); every other output is kept unchanged. eval/budget_force.py builds the rows.
# Derived runs are resolved by get_run on the fly, like the anchors, and are not in REGISTRY, SINGLE_PASS_RUNS or
# CUT_ORDER: they are bonus runs (scored only in the bonus pass, after the single pass) and are never generated by
# generate.py (generated=False).

BF_TAG = "@bf"
BF_BUDGETS = (1024, 2048, 4096)                 # every budget of the plan; fixed before any forced output existed
BF_PRIMARY = 4096                               # the training examples' length cap: the primary budget, all ten students
BF_SOURCES = ("N100-s0", "N100-s1", "N100-d1", "N300-s0", "N300-s1", "N1k-s0", "E1-s0", "C1k-s0", "N3k-s0", "H1k-s0")
BF_GRID_SOURCES = ("N100-s0", "N300-s0", "N1k-s0")   # the P3 grid: also B = 2,048 and 1,024, for the curve
BF_CLOSE_IDS = tuple(THINK_CLOSE_IDS)           # (198, 151668, 271): "\n</think>\n\n" tokenized alone (protocol L222)


def bf_budgets_for(source: str) -> tuple[int, ...]:
    """The budgets the plan gives a source student: all three for the grid students, 4,096 for the other seven,
    none for any other run. Largest first, so a session that stops early has the primary budget done."""
    if source in BF_GRID_SOURCES:
        return tuple(sorted(BF_BUDGETS, reverse=True))
    return (BF_PRIMARY,) if source in BF_SOURCES else ()


def bf_run_id(source: str, budget: int) -> str:
    """"<source>@bf<budget>", refused unless the plan defines that pair and the budget is an int (not a bool, not a
    float such as 4096.0, which would spell "@bf4096.0")."""
    if not isinstance(budget, int) or isinstance(budget, bool) or budget not in bf_budgets_for(source):
        raise ValueError(f"no budget-forcing run {source}{BF_TAG}{budget}: the plan defines B = {BF_PRIMARY} for "
                         f"{', '.join(BF_SOURCES)} and B = 2048 / 1024 for {', '.join(BF_GRID_SOURCES)} only")
    return f"{source}{BF_TAG}{budget}"


def bf_run_ids() -> list[str]:
    """The 16 derived run ids in a fixed order: the ten <R>@bf4096 in BF_SOURCES order, then, for each grid student
    in BF_GRID_SOURCES order, <R>@bf2048 and <R>@bf1024."""
    return ([bf_run_id(s, BF_PRIMARY) for s in BF_SOURCES] +
            [bf_run_id(s, b) for s in BF_GRID_SOURCES for b in sorted(BF_BUDGETS, reverse=True) if b != BF_PRIMARY])


_BF_IDS = {f"{s}{BF_TAG}{b}": (s, b) for s in BF_SOURCES for b in bf_budgets_for(s)}


def bf_parse(run_id: str) -> tuple[str, int] | None:
    """(source run id, budget) of one of the 16 derived ids, exactly as bf_run_id spells it; None for anything else,
    including ids that contain "@bf" but are not one of the 16 (they are not runs)."""
    return _BF_IDS.get(run_id) if isinstance(run_id, str) else None


def _bf_run(run_id: str, source: str) -> Run:
    """The Run of a derived id: a student bonus run with the source's training data, seed and config (so
    expected_adapter_sha256 gives the source's adapter), generated=False (generate.py never makes it from scratch)."""
    src = REGISTRY[source]
    return Run(run_id, "student", "bonus", uses_core_k=False, score_pass="bonus", train_data=src.train_data,
               train_seed=src.train_seed, config=src.config, adapter_epoch=src.adapter_epoch, generated=False)


def bf_first_close(ids) -> int | None:
    """Index of the first </think> (151668) in a list of output ids, None if there is none."""
    for i, t in enumerate(ids):
        if t == THINK_CLOSE_ID:
            return i
    return None


def bf_is_forced(ids, budget: int) -> bool:
    """The plan's rule (§2 item 1): an output is forced at budget B iff it is longer than B ids and 151668 is not
    among its first B ids. A close at index B - 1 keeps it; an output of at most B ids is kept, closed or not (an
    output that ended before B without closing emitted EOS: not a budget event)."""
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError(f"budget must be an int >= 1, got {budget!r}")
    ids = list(ids)
    return len(ids) > budget and THINK_CLOSE_ID not in ids[:budget]


def bf_continuation_max_tokens(budget: int) -> int:
    """max_tokens of a continuation request (§2 item 3): the student cap 8,192 minus B minus the three close ids, so
    the whole forced output still fits the run's 8,192-token cap."""
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError(f"budget must be an int >= 1, got {budget!r}")
    n = MAX_TOKENS["student"] - budget - len(BF_CLOSE_IDS)
    if n < 1:
        raise ValueError(f"budget {budget} leaves no continuation room under {MAX_TOKENS['student']} tokens")
    return n


def get_run(run_id: str) -> Run:
    """Registry entry for a run id, including the per-session anchors `B0-anchor-<session_id>` (§5.9) and the 16
    budget-forcing runs `<R>@bf<B>` of docs/followup-budget-forcing.md (bf_parse)."""
    if run_id in REGISTRY:
        return REGISTRY[run_id]
    if run_id.startswith(ANCHOR_PREFIX) and SESSION_ID_RE.fullmatch(run_id[len(ANCHOR_PREFIX):]):
        return Run(run_id, "B0", "anchor", uses_core_k=False, problems="anchor100", only_sample=0)
    bf = bf_parse(run_id)
    if bf is not None:
        return _bf_run(run_id, bf[0])
    if run_id.startswith("GSM8K-"):
        raise ValueError(f"{run_id}: GSM8K runs (bonus) need a third dataset; not supported by this eval code yet")
    raise ValueError(f"unknown run id {run_id!r}; see eval/common.py REGISTRY (§2)")


def sample_indices(run: Run, k: int) -> list[int]:
    """Samples j = 0..k-1 for core and control runs at the §5.7 k; [0] for anchors and the re-run (§5.9);
    range(k) with the k given otherwise (B0m and Ref must use k = 1, bonus runs k = 1 unless budget allows)."""
    if k not in K_CHOICES:
        raise ValueError(f"k must be one of {K_CHOICES}, got {k!r}")
    if run.fixed_samples is not None:
        if k != len(run.fixed_samples):
            raise ValueError(f"{run.run_id} always uses samples {list(run.fixed_samples)} (change 25): pass --k "
                             f"{len(run.fixed_samples)}, got {k}")
        return list(run.fixed_samples)
    if run.only_sample is not None:
        return [run.only_sample]
    if run.group in ("B0m", "Ref") and k != 1:
        raise ValueError(f"{run.run_id} uses k = 1 (§2, §5.7), got {k}")
    return list(range(k))


def exemplar_set(group: str, sample_idx: int) -> int | None:
    """B0 sample j uses exemplar set E(j mod 4) (§3.2.1); None for every other group."""
    return sample_idx % P.EXEMPLAR_SETS if group == "B0" else None

# ---------------------------------------------------------------- problems (§5.1, §5.10)


@dataclass(frozen=True)
class Problem:
    """One evaluation problem, the same shape for DEV, MATH-500 and the N3k problems (change 25)."""
    dataset: str                   # "dev" | "math500" | "n3k"
    index: int                     # 0-based position in the source file; the GPU split uses its parity (§5.3)
    unique_id: str                 # MATH-500 `unique_id`; DEV and N3k: the chosen row's `uuid`
    problem: str
    answer: str                    # MATH-500 `answer`; DEV and N3k `expected_answer`, unchanged
    gold: str                      # the string handed to Math-Verify's parse() (§5.6 step 3)
    level: int | None              # MATH-500 level 1-5; None on DEV
    subject: str | None            # MATH-500 subject; None on DEV
    reasoning_content: str | None = None   # DEV and N3k: the teacher's chosen solution (§5.3 parity test, §6.3)
    content: str | None = None             # DEV and N3k


def gold_answer(dataset: str, answer: str) -> str:
    """§5.6 step 3. MATH-500: "$" + answer + "$" (§5.1). DEV: the training answer filter's rule (§3.2 step 6),
    i.e. prep/common.py::wrap_gold: as it is if it starts with \\(, \\[ or $, else wrapped in $...$.
    Nothing is stripped (16 DEV answers start with a newline and passed the filter unstripped)."""
    if dataset == "math500":
        return "$" + answer + "$"
    if dataset in POOL_DATASETS:
        return P.wrap_gold(answer)
    raise ValueError(f"unknown dataset {dataset!r}")


def data_file(dataset: str, data_root: Path = DATA) -> Path:
    if dataset == "math500":
        return Path(data_root) / "raw" / "math500-test.jsonl"
    if dataset == "dev":
        return Path(data_root) / "dev" / "DEV.jsonl"
    if dataset == "n3k":
        return Path(data_root) / "train" / "N3k.jsonl"
    raise ValueError(f"unknown dataset {dataset!r}")


def expected_sha256(dataset: str, hashes_path: Path = HASHES) -> str:
    """MATH-500: the §3.1 pin. DEV and N3k: manifests/hashes.json files[<the file>]."""
    if dataset == "math500":
        return MATH500_SHA256
    key = {"dev": "data/dev/DEV.jsonl", "n3k": "data/train/N3k.jsonl"}.get(dataset)
    if key is None:
        raise ValueError(f"unknown dataset {dataset!r}")
    return load_hashes(hashes_path)["files"][key]["sha256"]


def load_problems(dataset: str, data_root: Path = DATA, hashes_path: Path = HASHES,
                  check_sha: bool = True) -> list[Problem]:
    """All problems of a dataset in file order, after checking the file's sha256 (§3.1, §3.6)."""
    path = data_file(dataset, data_root)
    if check_sha:
        got, want = sha256_file(path), expected_sha256(dataset, hashes_path)
        if got != want:
            raise ValueError(f"{path}: sha256 {got} != pinned {want}")
    rows = read_jsonl(path)
    out = []
    for i, r in enumerate(rows):
        if dataset == "math500":
            out.append(Problem("math500", i, r["unique_id"], r["problem"], r["answer"], gold_answer("math500", r["answer"]),
                               int(r["level"]), r["subject"]))
        else:
            if dataset == "n3k" and r["rank"] != i + 1:
                raise ValueError(f"{path}: row {i} has rank {r['rank']}; N3k is ranks 1-{N_N3K} in order (§3.2)")
            out.append(Problem(dataset, i, r["uuid"], r["problem"], r["expected_answer"],
                               gold_answer(dataset, r["expected_answer"]), None, None,
                               r["reasoning_content"], r["content"]))
    want_n = {"math500": N_MATH500, "dev": N_DEV, "n3k": N_N3K}[dataset]
    if len(out) != want_n:
        raise ValueError(f"{path}: {len(out)} rows, expected {want_n}")
    if len({p.unique_id for p in out}) != len(out):
        raise ValueError(f"{path}: duplicate ids")
    return out


def gpu_share(problems: list[Problem], gpu: int, n_gpus: int = 2) -> list[Problem]:
    """The problems one process generates: index parity across the two T4s (§5.3 "Parallelism")."""
    if not 0 <= gpu < n_gpus:
        raise ValueError(f"gpu must be in 0..{n_gpus - 1}, got {gpu}")
    return [p for p in problems if p.index % n_gpus == gpu]

# ---------------------------------------------------------------- fixed selections (§5.9, §9.4 step 7)

ANCHOR_SALT = "3705:anchor:"
N_ANCHOR = 100
MATH250_SALT = "3705:"
MATH250_PER_LEVEL = {1: 21, 2: 45, 3: 53, 4: 64, 5: 67}     # half of each level, the one tie to L3 (§9.4 step 7)


def _need_full_math500(problems: list[Problem]) -> None:
    if len(problems) != N_MATH500 or any(p.dataset != "math500" for p in problems):
        raise ValueError("the anchor and MATH-250 selections are defined on all 500 MATH-500 problems")


def anchor_ids(problems: list[Problem]) -> list[str]:
    """§5.9: the first 100 MATH-500 problems sorted by sha256("3705:anchor:" + unique_id), in that order.
    Also the 100 problems of the byte-identity re-run (N1k-s0-rerun), a choice listed in INTERFACES.md."""
    _need_full_math500(problems)
    keyed = sorted(problems, key=lambda p: sha256_hex(ANCHOR_SALT + p.unique_id))
    return [p.unique_id for p in keyed[:N_ANCHOR]]


def math250_ids(problems: list[Problem]) -> list[str]:
    """§9.4 step 7: within each level, sort unique_id by sha256("3705:" + unique_id) and take the first
    L1 21, L2 45, L3 53, L4 64, L5 67. Returned level by level, each in key order."""
    _need_full_math500(problems)
    out = []
    for level, n in MATH250_PER_LEVEL.items():
        ids = sorted((p.unique_id for p in problems if p.level == level), key=lambda u: sha256_hex(MATH250_SALT + u))
        out += ids[:n]
    return out


def select(problems: list[Problem], ids) -> list[Problem]:
    """The problems whose unique_id is in `ids`, in dataset index order (so the GPU split stays by parity)."""
    want = set(ids)
    out = [p for p in problems if p.unique_id in want]
    if len(out) != len(want):
        raise ValueError(f"{len(want) - len(out)} ids are not in the dataset")
    return out


def problems_for_run(run: Run, problems: list[Problem]) -> list[Problem]:
    """All problems, or the anchor-100 set for anchors and the re-run (MATH-500 only)."""
    if run.problems == "all":
        return problems
    if problems and problems[0].dataset != "math500":
        raise ValueError(f"{run.run_id} is defined on MATH-500 only")
    return select(problems, anchor_ids(problems))

# ---------------------------------------------------------------- tokenizers (§3.2 step 3, §5.2)


def encode(tok, text: str) -> list[int]:
    """The one way every prompt is tokenized: `tok(text, add_special_tokens=False)["input_ids"]`,
    the same call training uses (training/train_common.py::encode_example, §5.2)."""
    return list(tok(text, add_special_tokens=False)["input_ids"])


def check_base_tokenizer(tok, dev_problem: str | None = None) -> None:
    """§3.2 step 3 on the base tokenizer (also `llm.get_tokenizer()` of a base or student engine):
    <think>\\n -> [151667, 198], \\n</think>\\n\\n -> [198, 151668, 271], EOS 151643 and pad <|vision_pad|> 151654
    (training/train_common.py::check_tokenizer), plus, given a DEV problem, its A.1 prompt ids end in [151667, 198]."""
    T.check_tokenizer(tok)
    if dev_problem is not None:
        ids = encode(tok, T.train_text(dev_problem, "", "")[0])
        assert ids[-2:] == THINK_OPEN_IDS, f"A.1 prompt of the DEV problem ends in {ids[-4:]}, expected ...{THINK_OPEN_IDS}"


def check_ref_tokenizer(tok) -> None:
    """The Ref tokenizer (pinned Qwen3-4B) has EOS <|im_end|> 151645, so §3.2 step 3's EOS assertion does not
    apply to it as written. Checked instead: the same two think-tag encodings, EOS 151645 and the ChatML ids."""
    got_open, got_close = encode(tok, "<think>\n"), encode(tok, "\n</think>\n\n")
    assert got_open == THINK_OPEN_IDS, f"'<think>\\n' -> {got_open}, expected {THINK_OPEN_IDS}"
    assert got_close == THINK_CLOSE_IDS, f"'\\n</think>\\n\\n' -> {got_close}, expected {THINK_CLOSE_IDS}"
    assert tok.eos_token_id == IM_END_ID, f"Ref eos id {tok.eos_token_id}, expected {IM_END_ID}"
    chatml = encode(tok, "<|im_start|>"), encode(tok, "<|im_end|>")
    assert chatml == ([IM_START_ID], [IM_END_ID]), f"ChatML ids {chatml}, expected [{IM_START_ID}], [{IM_END_ID}]"


def load_tokenizer(kind: str = "base", local_files_only: bool = False):
    """AutoTokenizer at the pinned revision (§3.1), checked (§3.2 step 3). kind: "base" or "ref".
    Raw `tokenizers.Tokenizer.from_file` is never used: it splits <think> (the §3.2 step 3 trap)."""
    from transformers import AutoTokenizer
    if kind == "base":
        tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION, local_files_only=local_files_only)
        check_base_tokenizer(tok)
    elif kind == "ref":
        tok = AutoTokenizer.from_pretrained(REF_MODEL, revision=REF_REVISION, local_files_only=local_files_only)
        check_ref_tokenizer(tok)
    else:
        raise ValueError(f"kind must be 'base' or 'ref', got {kind!r}")
    tok.model_max_length = 10 ** 9     # nothing is ever truncated; this only silences length warnings
    return tok

# ---------------------------------------------------------------- guards (§8, §5.10)


def require_prereg_commit(dataset: str, prereg_commit: str | None) -> str | None:
    """Guard (i), first part: MATH-500 generation needs the pre-registration commit (§8), a full 40-hex sha, which
    then goes into every row. DEV may run without one. check_prereg does the rest of guard (i)."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}")
    if dataset == "math500":
        if not prereg_commit or not COMMIT_RE.fullmatch(prereg_commit):
            raise ValueError("MATH-500 generation needs --prereg-commit <40-hex sha of the pre-registration commit> (§8)")
    elif prereg_commit is not None and not COMMIT_RE.fullmatch(prereg_commit):
        raise ValueError(f"--prereg-commit must be a 40-hex sha, got {prereg_commit!r}")
    return prereg_commit


# §8 item 2 and §11: predictions/YYYY-MM-DD-distillation.md, committed in the pre-registration commit
PREDICTIONS_RE = re.compile(r"\d{4}-\d{2}-\d{2}-distillation\.md")


def predictions_files(root: Path = ROOT) -> list[Path]:
    """The dated predictions files predictions/YYYY-MM-DD-distillation.md of a checkout (§8 item 2, §11)."""
    d = Path(root) / "predictions"
    if not d.is_dir():
        return []
    return sorted(p for p in d.iterdir() if p.is_file() and PREDICTIONS_RE.fullmatch(p.name))


def _git(root: Path, *args: str) -> subprocess.CompletedProcess | None:
    """Run a read-only git command in `root`; None if git cannot run at all."""
    try:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None


def is_git_checkout(root: Path = ROOT) -> bool:
    """True if `root` is the top folder of a git checkout. Asked of git itself, because in a worktree `.git` is a
    file, not a folder, and a Kaggle copy may have none."""
    p = _git(root, "rev-parse", "--show-toplevel")
    return p is not None and p.returncode == 0 and Path(p.stdout.strip()).resolve() == Path(root).resolve()


def git_is_commit(root: Path, sha: str) -> bool:
    """`git cat-file -e <sha>^{commit}`: the sha names a commit of this repository."""
    p = _git(root, "cat-file", "-e", f"{sha}^{{commit}}")
    return p is not None and p.returncode == 0


def git_tree_names(root: Path, sha: str, folder: str) -> list[str]:
    """`git ls-tree --name-only <sha> <folder>/`: the paths directly under `folder` in that commit."""
    p = _git(root, "ls-tree", "--name-only", sha, folder.rstrip("/") + "/")
    if p is None or p.returncode != 0:
        raise ValueError(f"git ls-tree {sha} {folder}/ failed: {(p.stderr if p else 'git not found').strip()}")
    return [line for line in p.stdout.splitlines() if line]


def git_is_ancestor(root: Path, ancestor: str, commit: str) -> bool | None:
    """`git merge-base --is-ancestor`: True if `ancestor` is `commit` or one of its ancestors, False if not, None if
    git cannot tell (e.g. `commit` is not in this repository; pull first)."""
    p = _git(root, "merge-base", "--is-ancestor", ancestor, commit)
    if p is None or p.returncode not in (0, 1):
        return None
    return p.returncode == 0


def check_prereg(prereg_commit: str, root: Path = ROOT, eval_commits=(), *, require_git: bool = False) -> dict:
    """Guard (i), second part (§8: one commit holding the protocol and predictions/<date>-distillation.md is pushed
    before the first MATH-500 generation of any model, B0 included). Raises ValueError; returns what was checked.
      (a) always: this checkout's predictions/ holds a dated *-distillation.md. Their sha256 values are returned for
          the session record and the single-pass marker. This also works on a Kaggle copy without .git.
      (b) where `root` is a git checkout: the sha names a commit of this repository, that commit's tree lists a dated
          predictions/*-distillation.md, and it is an ancestor of (or equal to) every eval commit given.
    require_git=True (the scoring Mac) refuses when (b) cannot run.
    What (b) cannot tell: a later commit that also contains the predictions file passes too. The protocol records
    the pre-registration sha nowhere the code could compare against (Protocol question)."""
    if not prereg_commit or not COMMIT_RE.fullmatch(prereg_commit):
        raise ValueError(f"the pre-registration commit must be a 40-hex sha, got {prereg_commit!r} (§8)")
    files = predictions_files(root)
    if not files:
        raise ValueError(f"{Path(root) / 'predictions'} holds no dated <YYYY-MM-DD>-distillation.md: the "
                         f"pre-registration commit (§8 item 2) is not in this checkout, so MATH-500 stays closed")
    info = {"prereg_commit": prereg_commit,
            "predictions": {f"predictions/{p.name}": sha256_file(p) for p in files}}
    if not is_git_checkout(root):
        if require_git:
            raise ValueError(f"{root} is not a git checkout: guard (i) needs git to check the pre-registration "
                             f"commit {prereg_commit} (run this from the repository on the Mac)")
        info["git"] = "not checked: no git checkout here (e.g. a Kaggle copy); score.py checks it on the Mac"
        return info
    if not git_is_commit(root, prereg_commit):
        raise ValueError(f"{prereg_commit} is not a commit of this repository (pull, or pass the pre-registration "
                         f"commit, §8)")
    in_commit = [n for n in git_tree_names(root, prereg_commit, "predictions")
                 if PREDICTIONS_RE.fullmatch(n.rsplit("/", 1)[-1])]
    if not in_commit:
        raise ValueError(f"commit {prereg_commit} holds no predictions/<YYYY-MM-DD>-distillation.md, so it is not the "
                         f"pre-registration commit (§8 item 2)")
    for ec in dict.fromkeys(eval_commits):
        anc = git_is_ancestor(root, prereg_commit, ec)
        if anc is None:
            raise ValueError(f"git cannot relate eval commit {ec} to {prereg_commit}: is {ec} in this repository?")
        if not anc:
            raise ValueError(f"eval commit {ec} does not descend from the pre-registration commit {prereg_commit}: "
                             f"that code predates the pre-registration (§8)")
    info.update(git="checked", predictions_in_commit=in_commit, eval_commits=sorted(set(eval_commits)))
    return info


def check_backend(backend: str, dataset: str) -> None:
    """Guard (iii): only the real engine (vLLM) may generate on MATH-500; debug backends are DEV/toy only (§5.10).
    The same holds for the selection pass on the N3k problems: its outputs decide a training set (change 25)."""
    if dataset == "math500" and backend not in REAL_BACKENDS:
        raise ValueError(f"backend {backend!r} is a debug backend and refuses MATH-500 (§5.10); use DEV")
    if dataset == SELECTION_DATASET and backend not in REAL_BACKENDS:
        raise ValueError(f"backend {backend!r} is a debug backend and refuses the selection pass (change 25); "
                         f"debug it on --dataset dev")


def check_generate_allowed(run: Run, dataset: str) -> None:
    if not run.supported:
        raise ValueError(f"{run.run_id} is not supported by this eval code (see REGISTRY)")
    if not run.generated:
        raise ValueError(f"{run.run_id} is derived at scoring time and is never generated")
    if run.problems != "all" and dataset != "math500":
        raise ValueError(f"{run.run_id} is defined on MATH-500 only (§5.9)")
    check_pool_pairing(run, dataset)


SUBSETS = ("all", "math250")


def validate_single_pass(runs, cut, subset: str = "all", k: int | None = None, h_rule: str | None = None) -> list[str]:
    """Guard (ii), the declaration of the single blind scoring pass (§8, §9.3 gate 3): every core and control
    run is either scored or declared cut, never-cut runs and B0z are not cut, and the cuts follow §9.4's order.
    MATH-250 is §9.4 step 7, the last resort: it is reached only after steps 2-5 (every run of CUT_ORDER cut) and
    step 6 (k lowered 8 -> 4 -> 2 -> 1 "for every checkpoint at once"), so subset "math250" needs every CUT_ORDER
    run cut and k = 1 (literal reading of the ordered list; Protocol question). k None skips the k check.
    H1k-s0 and H300-s0 fill one place (change 25): exactly one of them is listed, scored or cut, and CUT_ORDER
    names that place H1k-s0. `h_rule` is h_rule_output(): with it, the H run listed must be the one the selection
    rule gave. With H_NO_RUN (fewer than 300 failed problems) or H_UNDECIDED (the selection pass never finished, so
    the rule was never applied) there is no H run: none is listed, scored or cut, and the place drops out of the
    required runs and of the cut order, so no other run is affected (§9.4 step 4). h_rule None checks the names
    only (library callers and tests).
    Returns a list of problems (empty = valid). Anchors and the re-run are added by score.py, not listed here."""
    runs, cut = list(runs), list(cut)
    errs = []
    named = [r for r in runs + cut if r in H_RUNS]
    if len(set(named)) > 1:
        errs.append(f"{' and '.join(H_RUNS)} are one run under two names (change 25): list exactly one of them")
    if h_rule == H_NO_RUN:
        if named:
            errs.append(f"fewer than 300 problems failed in the selection pass, so there is no H run (change 25): "
                        f"{sorted(set(named))} may be neither scored nor cut")
    elif h_rule == H_UNDECIDED:
        if named:
            errs.append(f"no manifests/{H_STATS_NAME}: the selection rule has not been applied, so there is no H "
                        f"run (change 25): {sorted(set(named))} may be neither scored nor cut")
    elif h_rule in H_RUNS:
        wrong = sorted({r for r in named if r != h_rule})
        if wrong:
            errs.append(f"the selection rule gave {h_rule} (manifests/{H_STATS_NAME}), not {wrong} (change 25)")
    elif h_rule is not None:
        errs.append(f"unknown h_rule {h_rule!r}")
    no_h = not h_exists(h_rule)
    required = tuple(r for r in SINGLE_PASS_RUNS if not (no_h and r == H_SLOT))
    order = tuple(r for r in CUT_ORDER if not (no_h and r == H_SLOT))
    runs, cut = [h_slot(r) for r in runs], [h_slot(r) for r in cut]
    if subset not in SUBSETS:
        errs.append(f"subset must be one of {SUBSETS}, got {subset!r}")
    elif subset == "math250":
        not_cut = [r for r in order if r not in cut]
        if not_cut:
            errs.append(f"MATH-250 is §9.4 step 7: steps 2-5 come first, but {not_cut} are not declared cut")
        if k is not None and k != 1:
            errs.append(f"MATH-250 is §9.4 step 7: step 6 lowers k to 1 first, but k = {k}")
    for r in runs + cut:
        if r not in required:
            errs.append(f"{r} is not a core or control run of the single pass ({', '.join(required)})")
    if set(runs) & set(cut):
        errs.append(f"both scored and cut: {sorted(set(runs) & set(cut))}")
    if len(set(runs)) != len(runs) or len(set(cut)) != len(cut):
        errs.append("a run is listed twice")
    missing = [r for r in required if r not in runs and r not in cut]
    if missing:
        errs.append(f"neither scored nor declared cut: {missing}")
    for r in cut:
        if r in REGISTRY and (REGISTRY[r].never_cut or r == "B0z"):
            errs.append(f"{r} may not be cut (§9.4)")
    ordered = [r for r in order if r in cut]
    if ordered != list(order[:len(ordered)]):
        errs.append(f"cuts must follow §9.4's order {order}; got {ordered}")
    return errs


def check_pool_pairing(run: Run, dataset: str) -> None:
    """Change 25: B0-sel belongs to the dataset "n3k", and nothing else does. For generation and for scoring."""
    if (run.run_id == SELECTION_RUN) != (dataset == SELECTION_DATASET):
        raise ValueError(f"{SELECTION_RUN} runs on --dataset {SELECTION_DATASET} only, and nothing else runs "
                         f"there (change 25); got {run.run_id} on {dataset}")


def check_score_allowed(dataset: str, run_ids, mode: str, cut=(), single_pass_done: bool = False,
                        subset: str = "all", k: int | None = None, single_pass: dict | None = None,
                        h_rule: str | None = None) -> None:
    """Guard (ii) for eval/score.py. DEV and the N3k problems (training-pool data): always allowed. MATH-500:
      mode "early":  only B0m, Ref and Ref@8k (§8: in no contrast, may be scored at gate 1b);
      mode "single": the one blind pass, declared with the full run list, the cuts, the subset and k
                     (validate_single_pass); refused if it already ran (single_pass_done): MATH-500 is scored once;
      mode "bonus":  only after the single pass (§8 "Bonus runs are scored in a second pass"): bonus runs, plus a
                     session anchor or the byte-identity re-run generated after the pass, i.e. one the single pass
                     did not score whose session has no row in it (§5.9: "report D ... for every session").
                     `single_pass` is the content of results/scores/single_pass.json.
    Raises ValueError. The score-free health mode (score.py --health) needs no permission and never calls this."""
    run_ids = list(run_ids)
    if dataset in POOL_DATASETS:
        for r in run_ids:
            check_pool_pairing(get_run(r), dataset)
        return
    if dataset != "math500":
        raise ValueError(f"unknown dataset {dataset!r}")
    runs = [get_run(r) for r in run_ids]
    if mode == "early":
        bad = [r.run_id for r in runs if r.score_pass != "early"]
        if bad:
            raise ValueError(f"MATH-500 scoring of {bad} is blind (§8): only B0m, Ref and Ref@8k may be scored "
                             f"before the single pass; declare that pass with --single-pass")
    elif mode == "single":
        if single_pass_done:
            raise ValueError("the single MATH-500 scoring pass already ran (§8); a re-score needs a logged deviation")
        main = [r.run_id for r in runs if r.priority in ("core", "control")]
        extra = [r.run_id for r in runs if r.priority not in ("core", "control", "anchor", "rerun")]
        if extra:
            raise ValueError(f"not part of the single pass: {extra}")
        errs = validate_single_pass(main, cut, subset, k, h_rule)
        if errs:
            raise ValueError("single-pass declaration rejected: " + "; ".join(errs))
    elif mode == "bonus":
        if not single_pass_done:
            raise ValueError("bonus runs are scored only after the single pass (§8)")
        sp = single_pass or {}
        scored = set(sp.get("anchors", [])) | set(sp.get("rerun", [])) | set(sp.get("dropped_anchors", []))
        sessions = set(sp.get("sessions", []))
        bad = []
        for r in runs:
            if r.score_pass == "bonus":
                continue
            if r.priority == "anchor" and r.run_id not in scored and r.run_id[len(ANCHOR_PREFIX):] not in sessions:
                continue                  # a session that started after the single pass
            if r.priority == "rerun" and r.run_id not in scored:
                continue                  # generated after the single pass; its sessions are checked by score.py
            bad.append(r.run_id)
        if bad:
            raise ValueError(f"not bonus runs, nor anchors or a re-run generated after the single pass: {bad}")
    else:
        raise ValueError(f"mode must be early, single or bonus, got {mode!r}")


# §5.9 byte-identity re-run: the settings that must be identical to N1k-s0's ("identical settings")
RERUN_FIELDS = ("model_sha", "adapter_sha256", "engine", "dtype", "max_tokens", "max_model_len", "temperature",
                "top_p", "top_k", "min_p", "logit_bias_sha256")


def rerun_problems(rerun_rows: list[dict], original_rows: list[dict]) -> list[str]:
    """§5.9 "Re-run N1k-s0, sample seed 0, ... in a fresh session with identical settings": what makes a re-run not
    such a re-run, comparing each re-run row (sample 0) with N1k-s0's sample-0 row of the same problem. Empty =
    a fresh-session, identical-settings re-run. Works on raw and on score rows (both keep these fields)."""
    orig = {r["unique_id"]: r for r in original_rows if r["sample_idx"] == 0}
    pairs = [(r, orig.get(r["unique_id"])) for r in rerun_rows if r["sample_idx"] == 0]
    errs = []
    missing = [r["unique_id"] for r, o in pairs if o is None]
    if missing:
        errs.append(f"{len(missing)} re-run problems have no N1k-s0 sample-0 row, e.g. {missing[:3]}")
    have = [(r, o) for r, o in pairs if o is not None]
    have = [(with_legacy_nulls(r), with_legacy_nulls(o)) for r, o in have]
    shared = sorted({r.get("session_id") for r, _ in have} & {o.get("session_id") for _, o in have}, key=str)
    if shared:
        errs.append(f"not a fresh session: the re-run and N1k-s0 share session(s) {shared}")
    diff = sorted({f for r, o in have for f in RERUN_FIELDS if r.get(f) != o.get(f)})
    if diff:
        errs.append(f"settings differ from N1k-s0 in {diff}")
    return errs


def check_complete(rows: list[dict], unique_ids, samples) -> list[str]:
    """A run is complete when every (unique_id, sample_idx) of the required set has exactly one row (§8 "all core
    and control runs have been generated"). Extra rows (more samples after k was lowered, §5.7; more problems
    than MATH-250, §9.4) are allowed. Returns a list of problems (empty = complete)."""
    seen: dict[tuple[str, int], int] = {}
    for r in rows:
        key = (r["unique_id"], r["sample_idx"])
        seen[key] = seen.get(key, 0) + 1
    errs = [f"duplicate row {k}" for k, n in seen.items() if n > 1]
    need = [(u, j) for u in unique_ids for j in samples]
    miss = [k for k in need if k not in seen]
    if miss:
        errs.append(f"{len(miss)} of {len(need)} (unique_id, sample_idx) pairs missing, e.g. {miss[:3]}")
    return errs

# ---------------------------------------------------------------- paths (§5.11, §11)


def raw_path(run_id: str, gpu: int, dataset: str, results_root: Path = RESULTS) -> Path:
    """results/raw/<run_id>.part-<gpu>.jsonl for MATH-500 (§5.11); results/raw/dev/<run_id>.part-<gpu>.jsonl for DEV;
    results/raw/n3k/... for the selection pass (change 25)."""
    base = Path(results_root) / "raw"
    return (base if dataset == "math500" else base / _dev(dataset)) / f"{run_id}.part-{gpu}.jsonl"


def raw_paths(run_id: str, dataset: str, results_root: Path = RESULTS) -> list[Path]:
    """Every existing part file of a run, sorted by gpu index."""
    base = Path(results_root) / "raw"
    d = base if dataset == "math500" else base / _dev(dataset)
    return sorted(d.glob(f"{glob_escape(run_id)}.part-*.jsonl"))


def score_path(run_id: str, dataset: str, results_root: Path = RESULTS) -> Path:
    """results/scores/<run_id>.jsonl for MATH-500 (§11, committed); results/raw/scores-dev/<run_id>.jsonl for DEV.
    DEV score rows carry gold_answer, the training dataset's expected_answer (§5.6 step 3, §3.2 step 6), and dataset
    text is never committed (§3.6, §3.7), so they live under the gitignored results/raw/. Their per-run reports
    (results/summary/scoring/dev/, counts and accuracies only) stay committable."""
    if dataset == "math500":
        return Path(results_root) / "scores" / f"{run_id}.jsonl"
    return Path(results_root) / "raw" / f"scores-{_dev(dataset)}" / f"{run_id}.jsonl"


def single_pass_marker(results_root: Path = RESULTS) -> Path:
    """Written by score.py when the single MATH-500 pass finishes; its existence means "already scored" (§8)."""
    return Path(results_root) / "scores" / "single_pass.json"


def summary_dir(results_root: Path = RESULTS) -> Path:
    return Path(results_root) / "summary"


def b0m_prompts_path(dataset: str, data_root: Path = DATA) -> Path:
    """The rendered B0m prompts (§4.1, Appendix A.3), written on the Mac by eval/render_b0m.py."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}")
    return Path(data_root) / "eval" / f"b0m_prompts_{dataset}.jsonl"


def b0m_hash_key(dataset: str) -> str:
    """Key of the rendered file under manifests/hashes.json["eval_files"]."""
    return f"data/eval/b0m_prompts_{dataset}.jsonl"


def _dev(dataset: str) -> str:
    """Sub-folder name of a training-pool dataset under results/raw/ ("dev" or "n3k")."""
    if dataset not in POOL_DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}")
    return dataset


def glob_escape(s: str) -> str:
    return re.sub(r"([*?\[\]])", r"[\1]", s)

# ---------------------------------------------------------------- JSONL and hashes


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_hex_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str | Path) -> str:
    return P.sha256_file(path)


def prompt_sha256(ids) -> str:
    """§5.2 `prompt_sha256`: sha256 of the token id list serialised as compact JSON, e.g. "[151667,198]"."""
    ids = list(ids)
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        raise ValueError("prompt ids must be ints")
    return sha256_hex(json.dumps(ids, separators=(",", ":")))


def group_prompt_hash(per_problem_hashes) -> str:
    """One value per group for the §5.12 item 3 check: sha256 of the per-problem prompt_sha256 values,
    in dataset index order, joined by "\\n"."""
    return sha256_hex("\n".join(per_problem_hashes))


def append_jsonl(path: str | Path, rows) -> int:
    """Append rows (one JSON object per line, UTF-8, "\\n") and fsync, so a finished shard survives a
    killed session (§5.11). Repairs a torn last line first. Returns the number of rows written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    repair_tail(path)
    n = 0
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
        f.flush()
        os.fsync(f.fileno())
    return n


def repair_tail(path: str | Path) -> int:
    """Cut an incomplete last line (a write interrupted mid-line). Returns the number of bytes removed."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return 0
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return 0
    keep = data.rfind(b"\n") + 1
    with open(path, "r+b") as f:
        f.truncate(keep)
        f.flush()
        os.fsync(f.fileno())
    return len(data) - keep


def read_jsonl(path: str | Path) -> list[dict]:
    """Every row of a JSONL file. A torn last line (no final newline) is ignored; any other bad line raises."""
    data = Path(path).read_bytes()
    lines = data.split(b"\n")
    if lines and lines[-1] and not data.endswith(b"\n"):
        lines = lines[:-1]
    return [json.loads(line) for line in lines if line.strip()]


def write_jsonl(path: str | Path, rows) -> int:
    """Whole-file write in prep's byte layout (prep/common.py::write_jsonl): ensure_ascii=False, "\\n"."""
    return P.write_jsonl(path, rows)


def write_json(path: str | Path, obj) -> None:
    """prep/common.py::write_json: indent 2, sorted keys, final newline (the layout of manifests/hashes.json)."""
    P.write_json(path, obj)


def read_raw(run_id: str, dataset: str, results_root: Path = RESULTS) -> list[dict]:
    """All raw rows of a run across its part files."""
    rows = []
    for p in raw_paths(run_id, dataset, results_root):
        rows += read_jsonl(p)
    return rows


def done_keys(rows) -> set[tuple[str, int]]:
    """(unique_id, sample_idx) pairs already generated; generate.py skips them on restart (§5.11)."""
    return {(r["unique_id"], r["sample_idx"]) for r in rows}


def load_hashes(hashes_path: Path = HASHES) -> dict:
    return json.loads(Path(hashes_path).read_text(encoding="utf-8"))


def eval_files(hashes_path: Path = HASHES) -> dict:
    """manifests/hashes.json["eval_files"]: the eval line's entries (prep/materialize.py keeps this key)."""
    return load_hashes(hashes_path).get("eval_files", {}) or {}


def update_eval_files(hashes_path: Path, key: str, value) -> None:
    """Set hashes.json["eval_files"][key] and change nothing else (prep/materialize.py keeps eval_files when it
    rebuilds the file). Adding the B0m entry also drops the "B0m prompts" item from "pending", which that entry
    resolves. Written with prep's write_json, so untouched keys keep their bytes. Only render_b0m.py,
    prompts.py and select_hard.py call this, and only with an explicit --write-hashes path."""
    h = load_hashes(hashes_path)
    h.setdefault("eval_files", {})[key] = value
    if key.startswith("data/eval/b0m_prompts_") and isinstance(h.get("pending"), list):
        h["pending"] = [p for p in h["pending"] if "B0m" not in p]
    write_json(hashes_path, h)

# ---------------------------------------------------------------- run metadata


def utc_now() -> str:
    """Row timestamps: UTC, ISO 8601, seconds, e.g. 2026-11-18T18:04:05Z."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_commit(root: Path = ROOT) -> str | None:
    """HEAD of the checkout, or None (e.g. a Kaggle copy without .git; then pass --eval-commit)."""
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    sha = out.stdout.strip()
    return sha if COMMIT_RE.fullmatch(sha) else None


def expected_adapter_sha256(run: Run, configs_root: Path = ROOT) -> str:
    """The adapter sha256 that generate.py checks before loading (§5.3 "Hand-off", §5.12 item 7): the sha256 of
    adapter_model.safetensors, from the run config's `adapter:` block (`sha256`, or `epoch_sha256: {1: .., 2: ..}`
    for N1k-ep1/-ep2). The block is filled after training; until then this raises."""
    if run.group != "student" or not run.config:
        raise ValueError(f"{run.run_id} has no adapter")
    import yaml
    cfg = yaml.safe_load((Path(configs_root) / run.config).read_text(encoding="utf-8")) or {}
    block = cfg.get("adapter") or {}
    sha = (block.get("epoch_sha256") or {}).get(run.adapter_epoch) if run.adapter_epoch else block.get("sha256")
    if sha is None and run.adapter_epoch:
        sha = (block.get("epoch_sha256") or {}).get(str(run.adapter_epoch))
    if not sha or not re.fullmatch(r"[0-9a-f]{64}", str(sha)):
        raise ValueError(f"{run.config}: no adapter sha256 for {run.run_id} (adapter.sha256 / adapter.epoch_sha256)")
    return str(sha)


def expected_adapter_config_sha256(run: Run, configs_root: Path = ROOT) -> str | None:
    """Optional: the sha256 of adapter_config.json from the run config's `adapter:` block (`config_sha256`, or
    `epoch_config_sha256: {1: .., 2: ..}` for N1k-ep1/-ep2). None if the block does not give one; generate.py then
    checks the config's values only (generate.adapter_config_errors)."""
    if run.group != "student" or not run.config:
        raise ValueError(f"{run.run_id} has no adapter")
    import yaml
    cfg = yaml.safe_load((Path(configs_root) / run.config).read_text(encoding="utf-8")) or {}
    block = cfg.get("adapter") or {}
    if run.adapter_epoch:
        by_epoch = block.get("epoch_config_sha256") or {}
        sha = by_epoch.get(run.adapter_epoch, by_epoch.get(str(run.adapter_epoch)))
    else:
        sha = block.get("config_sha256")
    if sha is None:
        return None
    if not re.fullmatch(r"[0-9a-f]{64}", str(sha)):
        raise ValueError(f"{run.config}: adapter config sha256 for {run.run_id} is not a 64-hex sha256: {sha!r}")
    return str(sha)

# ---------------------------------------------------------------- row schema (§11 plus extensions)

# (field, allowed types, nullable, who computes it). "generate" fields are in raw and score rows;
# "score" and "markers" fields only in score rows (markers.py computes, score.py writes, §6.2).
# Fields not in §11 are marked "ext" and listed in eval/INTERFACES.md.
_FIELDS = [
    ("run_id", str, False, "generate"),
    ("group", str, False, "generate"),                 # ext
    ("dataset", str, False, "generate"),               # ext: "dev" | "math500"
    ("unique_id", str, False, "generate"),
    ("level", int, True, "generate"),                  # null on DEV
    ("subject", str, True, "generate"),                # null on DEV
    ("sample_idx", int, False, "generate"),
    ("sample_seed", int, False, "generate"),           # = sample_idx (§5.3)
    ("exemplar_set", int, True, "generate"),           # 0-3 = E0-E3 for B0, null otherwise
    ("prompt_sha256", str, False, "generate"),
    ("n_prompt_tokens", int, False, "generate"),       # ext
    ("output_text", str, False, "generate"),           # raw only
    ("output_token_ids", list, False, "generate"),     # raw only; without the final stop token
    ("n_gen_tokens", int, False, "generate"),          # = len(output_token_ids)
    ("finish_reason", str, False, "generate"),         # stop | length
    ("stop_reason", (int, str), True, "generate"),     # ext: vLLM CompletionOutput.stop_reason
    ("model_sha", str, False, "generate"),             # base or Ref revision
    ("adapter_path", str, True, "generate"),
    ("adapter_sha256", str, True, "generate"),
    ("engine", str, False, "generate"),                # e.g. "vllm==0.33.0"
    ("dtype", str, False, "generate"),                 # float16 | float32
    ("gpu", str, False, "generate"),                   # device name, e.g. "Tesla T4"
    ("part", int, False, "generate"),                  # ext: process index, the <gpu> of the file name
    ("max_tokens", int, False, "generate"),
    ("max_model_len", int, False, "generate"),
    ("temperature", float, False, "generate"),
    ("top_p", float, False, "generate"),
    ("top_k", int, False, "generate"),
    ("min_p", float, False, "generate"),               # ext
    ("logit_bias_sha256", str, True, "generate"),      # ext, deviation 3: C.bias_sha256 of the logit_bias; null = none
    ("session_id", str, False, "generate"),
    ("prereg_commit", str, True, "generate"),          # ext; required on MATH-500 (guard i)
    ("eval_commit", str, False, "generate"),
    ("timestamp", str, False, "generate"),
    ("extracted_answer", str, True, "score"),
    ("gold_answer", str, False, "score"),              # the g handed to Math-Verify (§5.6 step 3)
    ("parse_status", str, False, "score"),
    ("correct", int, False, "score"),
    ("correct_strict", int, False, "score"),
    ("boxed", bool, False, "score"),                   # ext: §5.6 step 2 found a complete \boxed{} (boxed rate)
    ("think_closed", bool, False, "markers"),
    ("n_reasoning_tokens", int, True, "markers"),
    ("n_reflection", int, False, "markers"),
    ("n_reflection_li", int, False, "markers"),        # ext: Li et al.'s keyword bank, §6.2 secondary variant
    ("n_retok_tokens", int, False, "markers"),         # ext: length of the re-tokenized decoded text (§6.2)
    ("rep4", float, True, "markers"),                  # null when the re-tokenized length is < 4
    ("score_commit", str, False, "score"),             # ext
]
FIELD_TYPES = {f: (t, nullable) for f, t, nullable, _ in _FIELDS}
FILLED_BY = {f: who for f, _, _, who in _FIELDS}
SECTION_11_FIELDS = (
    "run_id", "unique_id", "level", "subject", "sample_idx", "sample_seed", "exemplar_set", "prompt_sha256",
    "output_text", "output_token_ids", "n_gen_tokens", "n_reasoning_tokens", "finish_reason", "think_closed",
    "extracted_answer", "gold_answer", "parse_status", "correct", "correct_strict", "n_reflection", "rep4",
    "model_sha", "adapter_path", "adapter_sha256", "engine", "dtype", "gpu", "max_tokens", "max_model_len",
    "temperature", "top_p", "top_k", "session_id", "eval_commit", "timestamp")
EXTENSION_FIELDS = tuple(f for f, *_ in _FIELDS if f not in SECTION_11_FIELDS)
RAW_ONLY_FIELDS = ("output_text", "output_token_ids")
RAW_FIELDS = tuple(f for f, *_ in _FIELDS if FILLED_BY[f] == "generate")
SCORE_FIELDS = tuple(f for f, *_ in _FIELDS if f not in RAW_ONLY_FIELDS)
MARKER_FIELDS = tuple(f for f, *_ in _FIELDS if FILLED_BY[f] == "markers")


def with_legacy_nulls(row: dict) -> dict:
    """A row with every LEGACY_NULL_FIELDS key present: rows written before deviation 3 lack logit_bias_sha256,
    which then reads as null (no bias was applied when they were generated)."""
    missing = [f for f in LEGACY_NULL_FIELDS if f not in row]
    return {**row, **{f: None for f in missing}} if missing else row


def validate_row(row: dict, kind: str) -> list[str]:
    """Problems with a raw ("raw") or score ("score") row: missing or extra fields, wrong types, bad enums."""
    fields = RAW_FIELDS if kind == "raw" else SCORE_FIELDS if kind == "score" else None
    if fields is None:
        raise ValueError("kind must be 'raw' or 'score'")
    # rows written before deviation 3 have no logit_bias_sha256: absent reads as null (with_legacy_nulls). No MATH-500
    # row predates it, so a MATH-500 row must carry the field.
    legacy_ok = row.get("dataset") != "math500"
    errs = [f"missing {f}" for f in fields if f not in row and not (legacy_ok and f in LEGACY_NULL_FIELDS)]
    errs += [f"unexpected field {f}" for f in row if f not in fields]
    for f in fields:
        if f not in row:
            continue
        v, (types, nullable) = row[f], FIELD_TYPES[f]
        if v is None:
            if not nullable:
                errs.append(f"{f} is null")
            continue
        types = types if isinstance(types, tuple) else (types,)
        ok = isinstance(v, types) and not (isinstance(v, bool) and bool not in types)
        if float in types and isinstance(v, int) and not isinstance(v, bool):
            ok = True
        if not ok:
            errs.append(f"{f} has type {type(v).__name__}")
    if row.get("dataset") not in DATASETS:
        errs.append(f"dataset {row.get('dataset')!r}")
    if row.get("group") not in GROUPS:
        errs.append(f"group {row.get('group')!r}")
    if row.get("finish_reason") not in FINISH_REASONS:
        errs.append(f"finish_reason {row.get('finish_reason')!r}")
    if kind == "score" and row.get("parse_status") not in PARSE_STATUSES:
        errs.append(f"parse_status {row.get('parse_status')!r}")
    if row.get("dataset") == "math500" and not row.get("prereg_commit"):
        errs.append("MATH-500 row without prereg_commit")
    if kind == "raw" and isinstance(row.get("output_token_ids"), list) and row.get("n_gen_tokens") != len(row["output_token_ids"]):
        errs.append("n_gen_tokens != len(output_token_ids)")
    return errs
