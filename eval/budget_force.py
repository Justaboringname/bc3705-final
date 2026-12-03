#!/usr/bin/env python
"""A maximum thinking budget for the students (docs/followup-budget-forcing.md: exploratory, after s1 §3.1, written
after the single scoring pass; it changes no P1-P5 verdict). Run from the repo root.

  # how many outputs the rule forces, from the source's token ids only; writes nothing:
  python eval/budget_force.py plan --source N1k-s0 --dataset math500 [--budgets 4096 2048 1024]
  # Kaggle T4 x2, one process per GPU (eval/kaggle/bf_math500.py starts both, after the session anchor):
  CUDA_VISIBLE_DEVICES=0 python eval/budget_force.py generate --source N1k-s0 --dataset math500 --gpu 0 \
      --session-id k1205-bf-n1k-s0-v1 --prereg-commit <40-hex> --eval-commit <40-hex> --adapter-dir DIR \
      --gate-record results/summary/logprobs/parity-n1k-s0.json --source-root /kaggle/input/<source output>
  # DEV (the §6 mechanics pilot; the fake and hf-debug backends are allowed on DEV only):
  python eval/budget_force.py generate --source N1k-s0 --dataset dev --limit 50 --gpu 0 --session-id mac-bf-1 \
      --backend fake --adapter-dir DIR --source-root results/raw/row3 --eval-commit <40-hex>
  # Mac: the derived run from the source rows and the forced rows; then the DEV-pilot mechanics tests M1-M5:
  python eval/budget_force.py compose --source N1k-s0 --budget 4096 --dataset math500
  python eval/budget_force.py check --source N1k-s0 --budget 4096 --dataset dev --limit 50 --source-root results/raw/row3

The rule (plan §2). For a source student R, a budget B and R's single-pass output of a problem (sample 0, ids t[0..n)):
the output is forced iff n > B and </think> (151668) is not among t[0..B) (C.bf_is_forced); otherwise it is kept
unchanged. A forced output is re-generated from the A.1 prompt ids + t[0..B) + the close sequence [198, 151668, 271],
with R's adapter and R's sampling (C.sampling_kwargs("student", 0): seed 0, the stop string and stop token, the
deviation-3 logit bias) and max_tokens = 8,192 - B - 3 (C.bf_continuation_max_tokens). The forced row is
t[0..B) + close + the continuation (its final stop token stripped as generate.py does), and its text is the decoded
t[0..B) + close (pinned base tokenizer, skip_special_tokens=True) followed by the engine's own continuation text.
Derived run id: <R>@bf<B> (C.bf_run_ids, 16 runs).

`generate`, in order (one GPU process, like generate.py):
1. Guards, before anything is loaded; each is a hard stop: the source and budgets are the plan's; guard (iii) (only
   vLLM on MATH-500); guard (i) (--prereg-commit, C.check_prereg), the follow-up pre-registration
   (predictions/<date>-budget-forcing.md, FOLLOWUP_PREDICTIONS_RE) and the passed DEV pilot (the three check
   records DEV_PILOT_CHECKS, check_dev_pilot) on MATH-500; deviation 3 adopted (C.check_think_tie_for); the adapter's
   sha256 equals the source run's config (§5.12 item 7, G.check_adapter); on MATH-500 the N1k-s0 parity record
   (--gate-record) and this session's B0 anchor complete for this part (§5.9); --limit on DEV only.
2. The source rows (--source-root, default the results root): all of run R on this dataset, sample 0 only, no
   duplicate, complete for this part, one logit_bias equal to the manifest's, R's settings (adapter, model,
   max_tokens, sampling), and the GPU layout of this process (--gpu/--n-gpus give the source's parts). Each forced
   item's A.1 prompt ids are rebuilt as generate.py builds them and their sha256 must equal the source row's
   prompt_sha256. Every request must fit: prompt + B + 3 + max_tokens <= max_model_len.
3. The engine loads; the §5.12 checklist runs as in generate.py (items 1-8, generate.py's functions), plus
   "4_continuation_requests": the SamplingParams actually built for each budget equal the canonical ones except
   max_tokens, and carry the manifest's logit bias.
4. Per budget (largest first), shards of --shard-size forced outputs: one engine call per shard; the forced rows
   go to results/raw/bf/<R>@bf<B>.forced.part-<gpu>.jsonl and their side records to
   results/raw/bf/<R>@bf<B>.side.part-<gpu>.jsonl (DEV: results/raw/dev/bf/), appended and fsynced per shard, rows
   first. A restart skips the keys already written, refuses rows made with other settings, and writes the side
   record of a row whose side record a killed process did not write (it is derived from the row; this repair also
   runs, without an engine, when nothing is left to generate). With --deadline-epoch no shard starts unless it is
   projected to end by then (deviation 8, generate.py's rule).
5. A record of kind "budget_force" in results/sessions/<session_id>.json.

`compose` (Mac) writes results/raw/<R>@bf<B>.part-<gpu>.jsonl: the source's rows in the source's order, each kept row
unchanged except run_id, each forced row from the forced parts, after checking the derivation (compose_rows; it
needs the pinned tokenizer, and on MATH-500 R's score rows and results/scores/single_pass.json), and a count-only
report results/summary/bf/<R>@bf<B>.compose.json. `check` runs the mechanics tests M1-M5 of plan §6 on a composed
run (on DEV for the pilot, and on MATH-500 before the bonus pass).

Nothing here scores, extracts or prints output text. The choices the plan leaves open are listed in
eval/INTERFACES.md section 17.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import engines as E  # noqa: E402
from eval import generate as G  # noqa: E402
from eval import prompts as PR  # noqa: E402

DATASETS = ("math500", "dev")         # MATH-500 for the follow-up, DEV for the plan's §6 mechanics pilot
GROUP = "student"
SAMPLE = 0                            # the rule takes each source output's sample 0 (the students ran at k = 1)
# the follow-up's own dated predictions file (plan, status note (3)); MATH-500 generation is refused without it
FOLLOWUP_PREDICTIONS_RE = re.compile(r"\d{4}-\d{2}-\d{2}-budget-forcing\.md")
PART_RE = re.compile(r"\.part-(\d+)\.jsonl$")
# fields of a forced row that are the source row's (the continuation re-uses the problem, the prompt, the adapter
# and the sampling of the source output; max_tokens is the run's 8,192 total cap)
FROM_SOURCE = ("group", "dataset", "unique_id", "level", "subject", "sample_idx", "sample_seed", "exemplar_set",
               "prompt_sha256", "n_prompt_tokens", "model_sha", "adapter_path", "adapter_sha256", "max_tokens",
               "temperature", "top_p", "top_k", "min_p")
SIDE_FIELDS = ("unique_id", "sample_idx", "budget", "first_close_in_source", "source_session_id",
               "source_n_gen_tokens", "source_finish_reason", "continuation_prompt_sha256", "n_continuation_tokens",
               "continuation_finish_reason", "max_tokens_request")
CLASSES = ("forced_no_close", "forced_late_close", "kept_closed", "kept_short")
CLOSE_TEXT = "</think>"
# the raw fields a score row copies (score.py's RAW_COPIED, mirrored: score.py is not imported on Kaggle); compose
# checks every MATH-500 source row against R's committed score row on these
RAW_COPIED = tuple(f for f in C.SCORE_FIELDS if C.FILLED_BY[f] == "generate")
# the DEV mechanics pilot (plan §6): MATH-500 generation is refused until these three check records of N1k-s0 on the
# 50 DEV problems, each with all_pass true and M2 actually run, are in the checkout (and, with git, in the eval commit)
DEV_PILOT_SOURCE = "N1k-s0"
DEV_PILOT_CHECKS = tuple(f"results/summary/bf/dev/{C.bf_run_id(DEV_PILOT_SOURCE, b)}.check.json"
                         for b in C.bf_budgets_for(DEV_PILOT_SOURCE))           # = report_path(..., "dev", "check")
PROBLEM_TEXT = "Problem:"     # the student stop string "\n\nProblem:" minus the "\n\n" that ends a continuation prompt

# ---------------------------------------------------------------- the rule and the requests (pure)


def parse_budgets(source: str, budgets=None) -> tuple[int, ...]:
    """The budgets to run for a source: all the plan gives it (C.bf_budgets_for) or the subset asked for, largest
    first. Refuses a source outside the plan and a budget the plan does not give that source."""
    valid = C.bf_budgets_for(source)
    if not valid:
        raise ValueError(f"{source} is not a source of the plan; one of {C.BF_SOURCES}")
    if not budgets:
        return valid
    budgets = list(budgets)
    bad = [b for b in budgets if b not in valid]
    if bad or len(set(budgets)) != len(budgets):
        raise ValueError(f"{source}: budgets {budgets}; the plan gives it {list(valid)}, each at most once")
    return tuple(sorted(budgets, reverse=True))


def classify(ids, budget: int) -> str:
    """One of CLASSES: forced with no </think> at all, forced with its first </think> at index >= B, kept because
    it closed before B, kept because it ended within B ids without closing (EOS)."""
    first = C.bf_first_close(ids)
    if C.bf_is_forced(ids, budget):
        return "forced_no_close" if first is None else "forced_late_close"
    return "kept_closed" if first is not None else "kept_short"


def continuation_ids(prompt_ids, source_ids, budget: int) -> tuple[int, ...]:
    """The continuation prompt (§2 item 2): A.1 prompt ids + the source's first B output ids + the close ids."""
    return tuple(prompt_ids) + tuple(list(source_ids)[:budget]) + C.BF_CLOSE_IDS


def continuation_sampling(sample_idx: int, budget: int) -> dict:
    """§2 item 3: the student's SamplingParams for sample j (seed j, stops, deviation-3 bias) with only max_tokens
    changed to 8,192 - B - 3."""
    kw = C.sampling_kwargs(GROUP, sample_idx)
    kw["max_tokens"] = C.bf_continuation_max_tokens(budget)
    return kw


def request_length(n_prompt: int, budget: int) -> int:
    """Positions a continuation may use: prompt + B + 3 + max_tokens."""
    return n_prompt + budget + len(C.BF_CLOSE_IDS) + C.bf_continuation_max_tokens(budget)


def check_fits(n_prompt: int, budget: int, max_model_len: int, what: str = "a continuation") -> None:
    need = request_length(n_prompt, budget)
    if need > max_model_len:
        raise ValueError(f"{what}: prompt {n_prompt} + B {budget} + 3 + max_tokens "
                         f"{C.bf_continuation_max_tokens(budget)} = {need} > max_model_len {max_model_len}")


def continuation_request(prompt_ids, source_ids, budget: int, sample_idx: int, max_model_len: int,
                         what: str = "a continuation") -> E.GenRequest:
    """The request for one forced output, refused if the output is not forced or the request does not fit."""
    if not C.bf_is_forced(source_ids, budget):
        raise ValueError(f"{what}: the rule does not force this output at B = {budget}")
    check_fits(len(prompt_ids), budget, max_model_len, what)
    return E.GenRequest(continuation_ids(prompt_ids, source_ids, budget), continuation_sampling(sample_idx, budget))

# ---------------------------------------------------------------- paths


def _check_dataset(dataset: str) -> None:
    if dataset not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {dataset!r}")


def bf_dir(dataset: str, results_root: Path = C.RESULTS) -> Path:
    """results/raw/bf/ (MATH-500) or results/raw/dev/bf/ (DEV): the forced rows and side records, gitignored."""
    _check_dataset(dataset)
    base = Path(results_root) / "raw"
    return (base if dataset == "math500" else base / dataset) / "bf"


def forced_path(run_id: str, gpu: int, dataset: str, results_root: Path = C.RESULTS) -> Path:
    return bf_dir(dataset, results_root) / f"{run_id}.forced.part-{gpu}.jsonl"


def side_path(run_id: str, gpu: int, dataset: str, results_root: Path = C.RESULTS) -> Path:
    return bf_dir(dataset, results_root) / f"{run_id}.side.part-{gpu}.jsonl"


def part_files(run_id: str, kind: str, dataset: str, results_root: Path = C.RESULTS) -> list[Path]:
    """Every existing "forced" or "side" part file of a derived run, sorted."""
    if kind not in ("forced", "side"):
        raise ValueError(f"kind must be forced or side, got {kind!r}")
    return sorted(bf_dir(dataset, results_root).glob(f"{C.glob_escape(run_id)}.{kind}.part-*.jsonl"))


def read_parts(paths) -> list[dict]:
    return [r for p in paths for r in C.read_jsonl(p)]


def part_of(path: Path) -> int:
    m = PART_RE.search(Path(path).name)
    if not m:
        raise ValueError(f"{path}: not a .part-<gpu>.jsonl file")
    return int(m.group(1))


def report_path(run_id: str, dataset: str, kind: str, results_root: Path = C.RESULTS) -> Path:
    """results/summary/bf/<run>.<kind>.json (MATH-500) or results/summary/bf/dev/<run>.<kind>.json: counts only."""
    _check_dataset(dataset)
    d = C.summary_dir(results_root) / "bf"
    return (d if dataset == "math500" else d / dataset) / f"{run_id}.{kind}.json"

# ---------------------------------------------------------------- source rows


def source_index(rows: list[dict], source: str, dataset: str) -> dict[tuple[str, int], dict]:
    """The source rows by (unique_id, 0): every row is of run `source` on `dataset`, sample 0, no key twice."""
    index = {}
    for r in rows:
        if r.get("run_id") != source or r.get("dataset") != dataset:
            raise ValueError(f"source rows of {source}/{dataset} hold a row of {r.get('run_id')}/{r.get('dataset')}")
        if r.get("sample_idx") != SAMPLE:
            raise ValueError(f"{source}: a source row with sample_idx {r.get('sample_idx')!r}; the rule takes "
                             f"sample {SAMPLE} of a k = 1 run")
        key = (r.get("unique_id"), SAMPLE)
        if key in index:
            raise ValueError(f"{source}: duplicate source row {key}")
        index[key] = r
    return index


def source_settings() -> dict:
    """The settings every source row must have: the student group's model, cap and sampling (§5.3-5.4)."""
    return {"group": GROUP, "model_sha": C.model_for(GROUP)[1], "max_tokens": C.MAX_TOKENS[GROUP],
            **{k: C.SAMPLING[k] for k in ("temperature", "top_p", "top_k", "min_p")}}


def check_source(rows: list[dict], source: str, dataset: str, keys, *, bias: str | None,
                 adapter_sha256: str | None = None) -> dict[tuple[str, int], dict]:
    """The source rows a part needs (plan §2): all of run `source` on `dataset` at sample 0, complete for `keys`,
    decoded with one logit_bias equal to `bias` (the manifest's, which the continuation uses), with R's settings
    and, given, R's adapter. Returns the index of every source row."""
    if not rows:
        raise ValueError(f"no raw rows of {source} on {dataset} under the source root")
    index = source_index(rows, source, dataset)
    vals = {C.with_legacy_nulls(r).get("logit_bias_sha256") for r in rows}
    if vals != {bias}:
        raise ValueError(f"{source}: source rows decoded with logit_bias {sorted(map(str, vals))}, the manifest gives "
                         f"{bias}; the continuation is decoded with the manifest's bias, so the source must be too "
                         f"(deviation 3)")
    keys = list(keys)
    errs = C.check_complete(list(index.values()), [u for u, _ in keys], [SAMPLE])
    if errs:
        raise ValueError(f"{source}: the source rows of this part are incomplete: {errs}")
    want = source_settings()
    if adapter_sha256 is not None:
        want["adapter_sha256"] = adapter_sha256
    diff = sorted({f for k in keys for f, v in want.items() if index[k].get(f) != v})
    if diff:
        raise ValueError(f"{source}: source rows differ from this run's settings in {diff}")
    return index


def rule_keys(index: dict, keys, budget: int) -> set[tuple[str, int]]:
    """The keys the rule forces at B among `keys`."""
    return {k for k in keys if C.bf_is_forced(index[k]["output_token_ids"], budget)}

# ---------------------------------------------------------------- forced rows and side records (pure)


def prefix_text(decode, source_ids, budget: int) -> str:
    """The text of t[0..B) + close: decode(ids, skip_special_tokens=True) with the pinned base tokenizer."""
    return decode(list(source_ids)[:budget] + list(C.BF_CLOSE_IDS))


def composite_output(out: E.GenOutput, source_ids, budget: int, decode) -> E.GenOutput:
    """The engine's continuation turned into the whole forced output (§2 item 4): ids t[0..B) + close + the
    continuation's ids, text = prefix_text + the engine's continuation text, finish and stop reasons the
    continuation's. generate.make_row then strips the continuation's final stop token as for any output."""
    ids = list(source_ids)[:budget] + list(C.BF_CLOSE_IDS) + list(out.token_ids)
    return E.GenOutput(prefix_text(decode, source_ids, budget) + out.text, ids, out.finish_reason, out.stop_reason,
                       out.logit_bias_sha256)


def source_field_errors(row: dict, source_row: dict) -> list[str]:
    return [f"{f} {row.get(f)!r} != source {source_row.get(f)!r}" for f in FROM_SOURCE if row.get(f) != source_row.get(f)]


def forced_row(base: dict, item: "Item", budget: int, out: E.GenOutput, eos_id: int | None, decode) -> dict:
    """One forced raw row in the §11 schema (no new field), built by generate.make_row from this process's settings
    (`base`, G.settings: run_id, session, commits, engine, dtype, gpu, max_model_len, logit bias, max_tokens 8,192)
    and the source row's adapter_path; every FROM_SOURCE field must then equal the source row's."""
    src = item.source
    comp = composite_output(out, src["output_token_ids"], budget, decode)
    row = G.make_row({**base, "adapter_path": src["adapter_path"]}, item.problem, SAMPLE, item.prompt, comp, eos_id)
    errs = source_field_errors(row, src)
    if errs:
        raise ValueError(f"{item.problem.unique_id}: forced row differs from its source row: {errs}")
    return row


def side_record(source_row: dict, forced: dict, budget: int, request: E.GenRequest) -> dict:
    """The side record of one forced row (plan §4). Every field follows from the source row, the forced row, B and
    the request actually sent (its prompt ids and its max_tokens); n_continuation_tokens counts the stored
    continuation ids (final stop token stripped)."""
    return {"unique_id": forced["unique_id"], "sample_idx": forced["sample_idx"], "budget": budget,
            "first_close_in_source": C.bf_first_close(source_row["output_token_ids"]),
            "source_session_id": source_row["session_id"], "source_n_gen_tokens": source_row["n_gen_tokens"],
            "source_finish_reason": source_row["finish_reason"],
            "continuation_prompt_sha256": C.prompt_sha256(list(request.prompt_ids)),
            "n_continuation_tokens": forced["n_gen_tokens"] - budget - len(C.BF_CLOSE_IDS),
            "continuation_finish_reason": forced["finish_reason"],
            "max_tokens_request": request.sampling["max_tokens"]}


def side_errors(side: dict, source_row: dict, forced: dict, budget: int) -> list[str]:
    """A side record against its rows: the exact field set, and every field but continuation_prompt_sha256 equal to
    what side_record derives, with max_tokens_request = C.bf_continuation_max_tokens(B) (the hash needs the A.1
    prompt ids, so only its form is checked here)."""
    errs = [] if tuple(side) == SIDE_FIELDS else [f"fields {list(side)}"]
    want = side_record(source_row, forced, budget,
                       E.GenRequest((), {"max_tokens": C.bf_continuation_max_tokens(budget)}))
    errs += [f"{f} {side.get(f)!r} != {want[f]!r}" for f in SIDE_FIELDS
             if f != "continuation_prompt_sha256" and side.get(f) != want[f]]
    if not re.fullmatch(r"[0-9a-f]{64}", str(side.get("continuation_prompt_sha256"))):
        errs.append("continuation_prompt_sha256 is not a sha256")
    return errs


def forced_row_errors(row: dict, src: dict, budget: int, run_id: str, source_sessions: set, decode,
                      taken_sessions=frozenset()) -> list[str]:
    """What makes a forced row not the derivation of its source row (compose's checks on one row). `decode` is the
    pinned base tokenizer's decode(ids, skip_special_tokens=True), the call generate uses for the prefix text;
    `taken_sessions` are sessions of other runs (on MATH-500 every session of single_pass.json)."""
    errs = list(C.validate_row(row, "raw"))
    ids = row.get("output_token_ids") or []
    cap = C.MAX_TOKENS[GROUP]
    if row.get("run_id") != run_id:
        errs.append(f"run_id {row.get('run_id')!r}")
    if list(ids[:budget]) != list(src["output_token_ids"][:budget]):
        errs.append(f"its first {budget} ids are not the source's")
    if tuple(ids[budget:budget + len(C.BF_CLOSE_IDS)]) != C.BF_CLOSE_IDS:
        errs.append("the close ids do not follow the first B ids")
    if row.get("n_gen_tokens") != len(ids):
        errs.append("n_gen_tokens != len(output_token_ids)")
    if len(ids) > cap:
        errs.append(f"{len(ids)} tokens > {cap}")
    if (row.get("finish_reason") == "length") != (row.get("n_gen_tokens") == cap):
        errs.append(f"finish_reason {row.get('finish_reason')!r} with {row.get('n_gen_tokens')} ids: a length stop "
                    f"ends at exactly {cap} ids, and only a length stop does")
    if CLOSE_TEXT not in str(row.get("output_text")):
        errs.append('no "</think>" in its text')
    if not str(row.get("output_text")).startswith(prefix_text(decode, src["output_token_ids"], budget)):
        errs.append("its text does not start with decode(the source's first B ids + the close ids)")
    if C.with_legacy_nulls(row).get("logit_bias_sha256") != C.with_legacy_nulls(src).get("logit_bias_sha256"):
        errs.append("logit_bias_sha256 differs from the source's")
    errs += source_field_errors(row, src)
    errs += [f"{f} differs from the source's" for f in C.RERUN_FIELDS
             if f not in FROM_SOURCE and C.with_legacy_nulls(row).get(f) != C.with_legacy_nulls(src).get(f)]
    if row.get("part") != src.get("part"):
        errs.append(f"part {row.get('part')} != the source row's {src.get('part')}")
    if row.get("prereg_commit") != src.get("prereg_commit"):
        errs.append("prereg_commit differs from the source's")
    if row.get("session_id") in source_sessions:
        errs.append(f"session {row.get('session_id')} is a session of the source run")
    elif row.get("session_id") in taken_sessions:
        errs.append(f"session {row.get('session_id')} is a session of the single pass (single_pass.json)")
    return errs


def source_score_errors(index: dict, score_rows: list[dict]) -> list[str]:
    """The source rows against R's committed score rows (MATH-500): one score row per source row, equal on every
    field score.py copies from the raw row (RAW_COPIED), and think_closed == (151668 in the source's ids). Text-only
    changes are not visible here (score rows hold neither output_text nor output_token_ids)."""
    errs, scores = [], {}
    for s in score_rows:
        k = _key(s)
        if k in scores:
            errs.append(f"duplicate score row {k}")
        scores[k] = C.with_legacy_nulls(s)
    extra = sorted(set(scores) - set(index), key=str)
    if extra:
        errs.append(f"{len(extra)} score rows without a source row (e.g. {extra[:3]})")
    for k, r in index.items():
        s = scores.get(k)
        if s is None:
            errs.append(f"{k}: no score row")
            continue
        raw = C.with_legacy_nulls(r)
        diff = [f for f in RAW_COPIED if s.get(f) != raw.get(f)]
        if diff:
            errs.append(f"{k}: the source row differs from its score row in {diff}")
        if s.get("think_closed") != (C.THINK_CLOSE_ID in r["output_token_ids"]):
            errs.append(f"{k}: think_closed {s.get('think_closed')!r} of the score row does not match the source's ids")
    return errs

# ---------------------------------------------------------------- compose (pure)


def _key(r: dict) -> tuple:
    return (r.get("unique_id"), r.get("sample_idx"))


def _stop(errs: list[str], what: str) -> None:
    if errs:
        raise ValueError(f"{what}:\n  " + "\n  ".join(errs[:20]) + ("\n  ..." if len(errs) > 20 else ""))


def compose_rows(source_parts: list[tuple[int, list[dict]]], forced_rows: list[dict], side_rows: list[dict], *,
                 source: str, budget: int, dataset: str, keys, decode, score_rows: list[dict] | None = None,
                 single_pass_sessions=None) -> tuple[dict[int, list[dict]], dict]:
    """The derived run <source>@bf<budget> from the source's part files (gpu, rows in file order), the forced rows and
    their side records. Hard stops: the source is complete for `keys` at sample 0 and has one logit bias; on
    MATH-500 every source row matches R's committed score row (`score_rows`, source_score_errors); exactly the
    rule's keys are forced; every forced row is the derivation of its source row (forced_row_errors: the first B ids
    then the close ids, <= 8,192 tokens, finish_reason length iff 8,192 ids, text starting with decode(first B ids +
    close), n_gen_tokens = len(ids), the source's logit bias, settings, part and prereg commit, a session that is not
    the source's nor, on MATH-500, any of `single_pass_sessions`); one side record per forced row, matching it.
    Returns ({gpu: rows in the source file's order}, counts). Kept rows are the source rows with run_id replaced and
    nothing else changed."""
    run_id = C.bf_run_id(source, budget)
    index = source_index([r for _, rows in source_parts for r in rows], source, dataset)
    keys = list(keys)
    keyset = set(keys)
    _stop(C.check_complete(list(index.values()), [u for u, _ in keys], [SAMPLE]), f"{source}: source rows")
    biases = {C.with_legacy_nulls(r).get("logit_bias_sha256") for r in index.values()}
    if len(biases) != 1:
        raise ValueError(f"{source}: source rows with different logit_bias_sha256 {sorted(map(str, biases))}")
    if dataset == "math500":
        if score_rows is None or single_pass_sessions is None:
            raise ValueError(f"{run_id}: on MATH-500 compose needs {source}'s score rows and the single pass's "
                             f"sessions (results/scores/)")
        _stop(source_score_errors(index, score_rows), f"{source}: source rows that are not the rows the single pass "
                                                      f"scored")
    taken = frozenset(single_pass_sessions or ())
    forced: dict[tuple, dict] = {}
    errs = []
    for r in forced_rows:
        k = _key(r)
        if k in forced:
            errs.append(f"duplicate forced row {k}")
        if r.get("dataset") != dataset:
            errs.append(f"{k}: dataset {r.get('dataset')!r}")
        forced[k] = r
    _stop(errs, f"{run_id}: forced rows")
    want = rule_keys(index, keys, budget)
    if set(forced) != want:
        raise ValueError(f"{run_id}: the forced rows are not the rule's set at B = {budget}: "
                         f"{len(want - set(forced))} outputs the rule forces have no forced row (e.g. "
                         f"{sorted(want - set(forced))[:3]}), {len(set(forced) - want)} forced rows are of outputs "
                         f"the rule keeps or of other problems (e.g. {sorted(set(forced) - want, key=str)[:3]})")
    sessions = {r["session_id"] for r in index.values()}
    for k, r in forced.items():
        errs += [f"{k}: {e}" for e in forced_row_errors(r, index[k], budget, run_id, sessions, decode, taken)]
    _stop(errs, f"{run_id}: forced rows that are not the derivation of their source rows")
    sides: dict[tuple, dict] = {}
    for s in side_rows:
        k = _key(s)
        if k in sides:
            errs.append(f"duplicate side record {k}")
        sides[k] = s
    if set(sides) != set(forced):
        errs.append(f"side records for {len(set(sides) - set(forced))} keys without a forced row and none for "
                    f"{len(set(forced) - set(sides))} forced rows")
    errs += [f"{k}: side record {e}" for k, s in sides.items() if k in forced
             for e in side_errors(s, index[k], forced[k], budget)]
    _stop(errs, f"{run_id}: side records that do not match the forced rows")
    out: dict[int, list[dict]] = {}
    for gpu, rows in sorted(source_parts, key=lambda x: x[0]):
        if gpu in out:
            raise ValueError(f"{source}: two source part files for part {gpu}")
        part = []
        for r in rows:
            k = _key(r)
            if k not in keyset:
                continue
            part.append(forced[k] if k in want else {**r, "run_id": run_id})
        out[gpu] = part
    for gpu, rows in out.items():
        errs += [f"part {gpu} {_key(r)}: {e}" for r in rows for e in C.validate_row(r, "raw")]
        errs += [f"part {gpu} {_key(r)}: {r['n_gen_tokens']} tokens > {C.MAX_TOKENS[GROUP]}" for r in rows
                 if r["n_gen_tokens"] > C.MAX_TOKENS[GROUP] or r["n_gen_tokens"] != len(r["output_token_ids"])]
    _stop(errs, f"{run_id}: composed rows")
    fr = [forced[k] for k in sorted(want)]
    counts = {"run_id": run_id, "source": source, "budget": budget, "dataset": dataset,
              "n_rows": sum(len(v) for v in out.values()), "n_forced": len(want), "n_kept": len(keyset) - len(want),
              "parts": {str(g): {"rows": len(v), "forced": sum(_key(r) in want for r in v)} for g, v in out.items()},
              "forced_classes": dict(Counter(classify(index[k]["output_token_ids"], budget) for k in want)),
              "forced_finish_reason": dict(Counter(r["finish_reason"] for r in fr)),
              "forced_stop_reason_kind": dict(Counter(type(r["stop_reason"]).__name__ for r in fr)),
              "forced_sessions": sorted({r["session_id"] for r in fr}), "source_sessions": sorted(sessions),
              "forced_n_gen_tokens_max": max((r["n_gen_tokens"] for r in fr), default=None)}
    return out, counts


def jsonl_text(rows) -> str:
    """The byte layout of C.append_jsonl / C.write_jsonl: one json.dumps(row, ensure_ascii=False) per line."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

# ---------------------------------------------------------------- the DEV-pilot mechanics tests (plan §6)


def mechanics(source_rows: list[dict], forced_rows: list[dict], *, source: str, budget: int, dataset: str, keys,
              decode, composed: list[dict] | None = None) -> dict:
    """M1-M5 of plan §6 on the source and forced rows, counts only:
      M1: every forced row's first B ids are the source's and the next three are the close ids;
      M2: no forced row for an output the rule keeps, and every kept row of the composed run is its source row with
          only run_id changed. M2 needs the composed rows: with none (compose has not run) or with a kept key
          missing from them, M2 is "not run" (ran false, pass false), so all_pass is false;
      M3: every output the rule forces has a forced row (the engine took every prefixed prompt), every forced row
          has finish_reason stop or length, no decoded prefix holds a stop string, and no continuation stopped on a
          stop string with an empty text (a stop-string hit inside the prefix). Reported, not a pass condition: how
          many continuations start with "Problem:" (vLLM matches the stop string "\\n\\nProblem:" in generated text
          only, and the continuation prompt ends in "\\n\\n", so one uninterrupted generation would have stopped
          there);
      M4: no output (kept or forced) is longer than 8,192 tokens, and "</think>" is in every forced row's text;
      M5: every forced row's text starts with decode(its first B + 3 ids), so the scored region (after the last
          "</think>") is the engine's own continuation text. Reported beside it, not a pass condition: how many
          continuation texts equal the decoded continuation ids."""
    run_id = C.bf_run_id(source, budget)
    index = source_index(source_rows, source, dataset)
    keys = list(keys)
    _stop(C.check_complete(list(index.values()), [u for u, _ in keys], [SAMPLE]), f"{source}: source rows")
    want = rule_keys(index, keys, budget)
    forced = {_key(r): r for r in forced_rows}
    stops = C.STOP_STRINGS[GROUP]
    n_pre = budget + len(C.BF_CLOSE_IDS)
    m1 = [k for k, r in forced.items() if k in index and (
        list(r["output_token_ids"][:budget]) != list(index[k]["output_token_ids"][:budget])
        or tuple(r["output_token_ids"][budget:n_pre]) != C.BF_CLOSE_IDS)]
    m2_forced_kept = sorted(set(forced) - want, key=str)
    m2_diff = []
    kept_keys = [k for k in keys if k not in want]
    m2_missing = list(kept_keys)
    if composed is not None:
        for r in composed:
            k = _key(r)
            if k in want or k not in index:
                continue
            if {**index[k], "run_id": run_id} != r:
                m2_diff.append(k)
        seen = {_key(r) for r in composed}
        m2_missing = [k for k in kept_keys if k not in seen]
    m2_ran = composed is not None and not m2_missing
    texts = {k: (prefix_text(decode, index[k]["output_token_ids"], budget), r) for k, r in forced.items() if k in index}
    m3_missing = sorted(want - set(forced))
    m3_finish = [k for k, r in forced.items() if r.get("finish_reason") not in C.FINISH_REASONS]
    m3_prefix_stop = [k for k, (p, _) in texts.items() if any(s in p for s in stops)]
    m3_empty_stop = [k for k, (p, r) in texts.items() if isinstance(r.get("stop_reason"), str)
                     and r["output_text"].startswith(p) and r["output_text"][len(p):] == ""]
    every = [index[k] for k in keys if k not in want] + list(forced.values())
    m4_long = [_key(r) for r in every if len(r["output_token_ids"]) > C.MAX_TOKENS[GROUP]]
    m4_close = [k for k, r in forced.items() if CLOSE_TEXT not in r["output_text"]]
    m5 = [k for k, (p, r) in texts.items() if not r["output_text"].startswith(p)]
    started = [(p, r) for p, r in texts.values() if r["output_text"].startswith(p)]
    conts = [r["output_text"][len(p):] for p, r in started]       # the continuation texts (never printed)
    same = sum(c == decode(list(r["output_token_ids"][n_pre:])) for c, (_, r) in zip(conts, started))
    res = {
        "M1": {"pass": not m1 and bool(forced), "n_forced_rows": len(forced), "prefix_mismatch": len(m1)},
        "M2": {"pass": m2_ran and not m2_forced_kept and not m2_diff, "ran": m2_ran,
               "forced_rows_of_kept_outputs": len(m2_forced_kept), "composed_rows_checked": composed is not None,
               "kept_rows_missing_from_composed": len(m2_missing), "kept_rows_differing": len(m2_diff)},
        "M3": {"pass": not (m3_missing or m3_finish or m3_prefix_stop or m3_empty_stop),
               "forced_by_rule": len(want), "missing_forced_rows": len(m3_missing),
               "bad_finish_reason": len(m3_finish), "prefix_holds_stop_string": len(m3_prefix_stop),
               "empty_continuation_stopped_by_string": len(m3_empty_stop),
               "continuation_starts_with_problem": sum(c.startswith(PROBLEM_TEXT) for c in conts),
               "finish_reason": dict(Counter(r.get("finish_reason") for r in forced.values()))},
        "M4": {"pass": not m4_long and not m4_close, "outputs_over_cap": len(m4_long),
               "forced_without_close_text": len(m4_close),
               "max_n_gen_tokens": max((len(r["output_token_ids"]) for r in every), default=None)},
        "M5": {"pass": not m5 and bool(forced), "text_not_prefix_plus_continuation": len(m5),
               "continuation_text_equals_decoded_ids": same, "of": len(texts) - len(m5)},
    }
    return {"run_id": run_id, "source": source, "budget": budget, "dataset": dataset, "n_keys": len(keys),
            "tests": res, "all_pass": all(v["pass"] for v in res.values())}

# ---------------------------------------------------------------- the follow-up pre-registration guard


def check_followup_prereg(root: Path = C.ROOT, eval_commit: str | None = None) -> dict:
    """MATH-500 generation of a derived run needs the follow-up's dated predictions file
    (predictions/<YYYY-MM-DD>-budget-forcing.md, FOLLOWUP_PREDICTIONS_RE; plan, status note (3)) in this checkout,
    and, where `root` is a git checkout, in the tree of the eval commit. Raises ValueError; returns what it checked."""
    d = Path(root) / "predictions"
    files = sorted(p for p in d.iterdir() if p.is_file() and FOLLOWUP_PREDICTIONS_RE.fullmatch(p.name)) \
        if d.is_dir() else []
    if not files:
        raise ValueError(f"{d} holds no dated <YYYY-MM-DD>-budget-forcing.md: the follow-up's predictions are not "
                         f"committed, so MATH-500 generation of a budget-forcing run stays closed "
                         f"(docs/followup-budget-forcing.md)")
    info = {"predictions": {f"predictions/{p.name}": C.sha256_file(p) for p in files}}
    if C.is_git_checkout(root):
        if not eval_commit:
            raise ValueError("the follow-up guard needs the eval commit to look in")
        names = [n.rsplit("/", 1)[-1] for n in C.git_tree_names(root, eval_commit, "predictions")]
        if not any(FOLLOWUP_PREDICTIONS_RE.fullmatch(n) for n in names):
            raise ValueError(f"eval commit {eval_commit} holds no predictions/<date>-budget-forcing.md: commit it first")
        info["git"] = "checked"
    else:
        info["git"] = "not checked: no git checkout here (e.g. a Kaggle copy)"
    return info


def dev_pilot_errors(rel: str, rec: dict) -> list[str]:
    """What keeps one check record of DEV_PILOT_CHECKS from showing a passed pilot: it must be the record of its run
    on DEV, with all_pass true, every test M1-M5 passed, and M2 run on the composed rows."""
    run_id = Path(rel).name[:-len(".check.json")]
    tests = rec.get("tests") if isinstance(rec.get("tests"), dict) else {}
    errs = []
    if rec.get("run_id") != run_id or rec.get("dataset") != "dev":
        errs.append(f"{rel} is not the check record of {run_id} on DEV")
    if rec.get("all_pass") is not True or sorted(tests) != [f"M{i}" for i in range(1, 6)] or \
            any(not isinstance(t, dict) or t.get("pass") is not True for t in tests.values()):
        errs.append(f"{rel}: not every mechanics test passed")
    if not isinstance(tests.get("M2"), dict) or tests["M2"].get("ran") is not True:
        errs.append(f"{rel}: M2 did not run on the composed rows")
    return errs


def check_dev_pilot(root: Path = C.ROOT, eval_commit: str | None = None) -> dict:
    """MATH-500 generation of a derived run needs the DEV mechanics pilot passed (plan §6, status note (4)): the
    three check records DEV_PILOT_CHECKS (N1k-s0 at B = 4,096 / 2,048 / 1,024) in this checkout, each passing
    dev_pilot_errors, and, where `root` is a git checkout, each in the tree of the eval commit with the same bytes.
    Raises ValueError; returns their sha256."""
    errs, info = [], {}
    for rel in DEV_PILOT_CHECKS:
        p = Path(root) / rel
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            errs.append(f"{rel} is missing or not JSON")
            continue
        errs += dev_pilot_errors(rel, rec if isinstance(rec, dict) else {})
        info[rel] = C.sha256_file(p)
    if errs:
        raise ValueError("the DEV mechanics pilot (plan §6) has not passed in this checkout, so MATH-500 generation of a "
                         "budget-forcing run stays closed: " + "; ".join(errs))
    out = {"checks": info}
    if C.is_git_checkout(root):
        if not eval_commit:
            raise ValueError("the DEV-pilot guard needs the eval commit to look in")
        for rel in DEV_PILOT_CHECKS:
            p = C._git(root, "show", f"{eval_commit}:{rel}")
            if p is None or p.returncode != 0 or p.stdout != (Path(root) / rel).read_text(encoding="utf-8"):
                raise ValueError(f"eval commit {eval_commit} does not hold {rel} as it is in this checkout: commit it")
        out["git"] = "checked"
    else:
        out["git"] = "not checked: no git checkout here (e.g. a Kaggle copy)"
    return out

# ---------------------------------------------------------------- generate: plan


@dataclass(eq=False)
class Item:
    """One forced output to generate: the problem, its source row, its A.1 prompt and the continuation request."""
    problem: C.Problem
    source: dict
    prompt: PR.Prompt
    request: E.GenRequest

    @property
    def key(self) -> tuple[str, int]:
        return (self.problem.unique_id, SAMPLE)


@dataclass
class BudgetPlan:
    budget: int
    run: C.Run
    items: list[Item]
    out_path: Path
    side_path: Path

    @property
    def run_id(self) -> str:
        return self.run.run_id


@dataclass
class BfPlan:
    """Everything one process generates, fixed before the engine loads."""
    source: str
    dataset: str
    gpu: int
    n_gpus: int
    share: list[C.Problem]
    budgets: list[BudgetPlan]
    ctx: PR.PromptContext
    max_model_len: int
    session_id: str
    eval_commit: str
    results_root: Path
    index: dict
    prereg_commit: str | None = None
    adapter_dir: str | None = None
    adapter_sha256: str | None = None
    shard_size: int = G.SHARD_SIZE
    deadline_epoch: float | None = None
    ref_seconds_per_output: float | None = None
    notes: dict = field(default_factory=dict)

    def decode(self, ids) -> str:
        return self.ctx.base_tok.decode(list(ids), skip_special_tokens=True)


def build_items(problems: list[C.Problem], index: dict, budget: int, ctx: PR.PromptContext,
                max_model_len: int) -> list[Item]:
    """The forced outputs of these problems at B, in dataset order. Each A.1 prompt is rebuilt as generate.py builds
    it (PR.build_prompt) and must hash to the source row's prompt_sha256 with its n_prompt_tokens."""
    items = []
    for p in problems:
        src = index[(p.unique_id, SAMPLE)]
        if not C.bf_is_forced(src["output_token_ids"], budget):
            continue
        pr = PR.build_prompt(GROUP, p, SAMPLE, ctx)
        if pr.sha256 != src["prompt_sha256"] or len(pr.token_ids) != src["n_prompt_tokens"]:
            raise ValueError(f"{p.unique_id}: the A.1 prompt ids rebuilt here differ from the source row's "
                             f"prompt_sha256 / n_prompt_tokens")
        items.append(Item(p, src, pr, continuation_request(pr.token_ids, src["output_token_ids"], budget, SAMPLE,
                                                           max_model_len, what=f"{p.unique_id} at B = {budget}")))
    return items


def _deadline_args(a) -> tuple[float | None, float | None]:
    deadline, ref_s = a.deadline_epoch, a.ref_seconds_per_output
    if deadline is not None and (ref_s is None or ref_s <= 0):
        raise ValueError("--deadline-epoch needs --ref-seconds-per-output > 0 (deviation 8)")
    if ref_s is not None and deadline is None:
        raise ValueError("--ref-seconds-per-output only goes with --deadline-epoch (deviation 8)")
    return deadline, ref_s


def prepare(a, *, base_tok=None, problems=None, dev_problems=None) -> tuple[BfPlan, dict, dict]:
    """Guards and everything that needs no engine. Returns (plan, checklist items 3 and 7, probes). `problems`,
    `dev_problems` and `base_tok` replace the pinned files and tokenizer in the tests."""
    budgets = parse_budgets(a.source, a.budgets)
    runs = {b: C.get_run(C.bf_run_id(a.source, b)) for b in budgets}
    C.check_backend(a.backend, a.dataset)                                  # guard (iii)
    prereg = C.require_prereg_commit(a.dataset, a.prereg_commit)          # guard (i), first part
    if not C.SESSION_ID_RE.fullmatch(a.session_id or ""):
        raise ValueError(f"--session-id must match {C.SESSION_ID_RE.pattern}")
    if a.limit is not None and (a.dataset != "dev" or a.limit < 1):
        raise ValueError("--limit N (N >= 1) is for DEV only: the first N DEV problems (the plan's §6 pilot)")
    deadline, ref_s = _deadline_args(a)
    tie = C.think_tie_entry(*C.model_for(GROUP))                          # deviation 3: the manifest entry exists
    if a.debug_skip_checklist and (a.backend == "vllm" or a.dataset != "dev"):
        raise ValueError("--debug-skip-checklist is for debug backends on DEV only (§5.12)")
    if a.n_gpus < 1 or not 0 <= a.gpu < a.n_gpus:
        raise ValueError(f"--gpu must be in 0..{a.n_gpus - 1}")
    if a.shard_size < 1:
        raise ValueError("--shard-size must be >= 1")
    eval_commit = a.eval_commit or C.git_commit()
    if not eval_commit or not C.COMMIT_RE.fullmatch(eval_commit):
        raise ValueError("no git checkout here: pass --eval-commit <40-hex sha of this code>")
    notes: dict = {"think_tie": {"checkpoint": C.checkpoint_key(*C.model_for(GROUP)), "n_class": tie["n_class"],
                                 "ids_sha256": tie["ids_sha256"], "logit_bias_sha256": C.logit_bias_sha256_for(GROUP)},
                   "limit": a.limit}
    if a.dataset == "math500":
        notes["prereg"] = C.check_prereg(prereg, a.repo_root, [eval_commit])          # guard (i), §8
        notes["followup_prereg"] = check_followup_prereg(a.repo_root, eval_commit)   # the follow-up's own
        notes["dev_pilot"] = check_dev_pilot(a.repo_root, eval_commit)               # plan §6: the pilot passed
    notes["think_tie"].update(C.check_think_tie_for(a.dataset, hashes_path=a.hashes))  # deviations 3-4
    adapter_dir, adapter_sha, notes["adapter"] = G.check_adapter(C.get_run(a.source), a.adapter_dir, a.configs_root)
    checks = {"7_adapter_sha256": {"ok": True, "sha256": adapter_sha, "config": C.get_run(a.source).config,
                                   "config_sha256": notes["adapter"]["config_sha256"],
                                   "files_sha256": notes["adapter"]["files_sha256"]}}
    if a.dataset == "math500":
        n1k_sha = C.expected_adapter_sha256(C.get_run(G.RERUN_OF), a.configs_root)
        notes["gate_record"] = G.check_gate_record(a.gate_record, n1k_sha, E.DTYPES["half"])

    problems = problems if problems is not None else C.load_problems(a.dataset, a.data_root, a.hashes)
    if a.dataset == "dev":
        dev = problems
    else:
        dev = dev_problems if dev_problems is not None else C.load_problems("dev", a.data_root, a.hashes)
    share = C.gpu_share(problems[:a.limit] if a.limit else problems, a.gpu, a.n_gpus)
    if a.dataset == "math500":                                           # §5.9, as for every non-anchor run
        errs = G.check_anchor(a.results_root, a.session_id, problems, a.gpu, a.n_gpus)
        if errs:
            raise ValueError(f"§5.9: generate this session's anchor first (--run {C.anchor_run_id(a.session_id)}, "
                             f"same --gpu/--n-gpus): {errs}")
    ctx = PR.make_context([GROUP], a.dataset, problems, data_root=a.data_root, hashes_path=a.hashes,
                          base_tok=base_tok if base_tok is not None else C.load_tokenizer("base"))
    errs = PR.check_prompt_hashes(problems, ctx, [GROUP], a.hashes)
    checks["3_prompt_hashes"] = {"ok": not errs, "detail": errs}
    longest, longest_id = PR.longest_prompt(GROUP, problems, ctx, samples=range(1))
    mml = C.max_model_len(GROUP, longest)

    source_root = Path(a.source_root) if a.source_root else Path(a.results_root)
    src_files = C.raw_paths(a.source, a.dataset, source_root)
    index = check_source(read_parts(src_files), a.source, a.dataset, [(p.unique_id, SAMPLE) for p in share],
                         bias=C.logit_bias_sha256_for(GROUP), adapter_sha256=adapter_sha)
    parts = sorted({r["part"] for r in index.values()})
    off = [p.unique_id for p in share if index[(p.unique_id, SAMPLE)]["part"] != a.gpu]
    if parts != list(range(a.n_gpus)) or off:       # compose requires each forced row's part to be its source row's
        raise ValueError(f"{a.source}'s source rows are in parts {parts}, and {len(off)} problems of this process "
                         f"(part {a.gpu} of {a.n_gpus}) are in another part: run with the source's GPU layout")
    notes["source_rows"] = {"root": str(source_root), "files": {p.name: C.sha256_file(p) for p in src_files},
                            "sessions": sorted({r["session_id"] for r in index.values()}), "n_rows": len(index)}
    if a.session_id in notes["source_rows"]["sessions"]:   # forced rows are told apart from kept rows by their session
        raise ValueError(f"session {a.session_id} generated source rows of {a.source}: the continuations need a fresh "
                         f"session")
    notes["longest_prompt"] = {"tokens": longest, "unique_id": longest_id}
    bplans = [BudgetPlan(b, runs[b], build_items(share, index, b, ctx, mml),
                         forced_path(runs[b].run_id, a.gpu, a.dataset, a.results_root),
                         side_path(runs[b].run_id, a.gpu, a.dataset, a.results_root)) for b in budgets]
    dev_ctx = PR.PromptContext("dev", base_tok=ctx.base_tok)
    probes = {"dev_problem": dev[0], "cap_prompt": PR.build_prompt("B0z", dev[0], 0, dev_ctx),
              "first_prompt": PR.build_prompt(GROUP, share[0], SAMPLE, ctx) if share else None}
    plan = BfPlan(source=a.source, dataset=a.dataset, gpu=a.gpu, n_gpus=a.n_gpus, share=share, budgets=bplans,
                  ctx=ctx, max_model_len=mml, session_id=a.session_id, eval_commit=eval_commit,
                  results_root=Path(a.results_root), index=index, prereg_commit=prereg, adapter_dir=adapter_dir,
                  adapter_sha256=adapter_sha, shard_size=a.shard_size, deadline_epoch=deadline,
                  ref_seconds_per_output=ref_s, notes=notes)
    return plan, checks, probes

# ---------------------------------------------------------------- generate: the loop


def row_settings(plan: BfPlan, bp: BudgetPlan, engine: E.Engine) -> dict:
    """generate.settings for the derived run: run_id <R>@bf<B>, this process's session, commits, engine, dtype, gpu,
    part, max_model_len and logit bias; max_tokens 8,192 and the §5.3 sampling values."""
    gp = G.Plan(run=bp.run, dataset=plan.dataset, gpu=plan.gpu, n_gpus=plan.n_gpus, k=1, samples=[SAMPLE],
                problems=[it.problem for it in bp.items], ctx=plan.ctx, max_model_len=plan.max_model_len,
                out_path=bp.out_path, session_id=plan.session_id, eval_commit=plan.eval_commit,
                prereg_commit=plan.prereg_commit, adapter_path=plan.adapter_dir, adapter_sha256=plan.adapter_sha256)
    return G.settings(gp, engine)


def check_existing(rows: list[dict], sides: list[dict], bp: BudgetPlan, plan: BfPlan, base: dict | None) -> None:
    """Resume safety: the forced part files of a derived run hold that run on this dataset, without duplicate keys,
    one logit bias, only outputs the rule forces; rows of this part's items were made from the same prompt, carry the
    source's first B ids and the close ids, and (given `base`, which needs the engine) have this run's settings
    (generate.py's RESUME_FIELDS). Every side record has a forced row and no key has two. Raises on any difference."""
    mine = {it.key: it for it in bp.items}
    seen = set()
    bias = base["logit_bias_sha256"] if base is not None else C.logit_bias_sha256_for(GROUP)
    for r in map(C.with_legacy_nulls, rows):
        k = _key(r)
        if r.get("run_id") != bp.run_id or r.get("dataset") != plan.dataset:
            raise ValueError(f"{bp.out_path}: the forced parts hold a row of {r.get('run_id')}/{r.get('dataset')}")
        if k in seen:
            raise ValueError(f"forced parts of {bp.run_id}: duplicate row {k}")
        seen.add(k)
        if r.get("logit_bias_sha256") != bias:
            raise ValueError(f"forced parts of {bp.run_id}: row {k} has logit_bias_sha256 {r.get('logit_bias_sha256')}, "
                             f"this run {bias} (deviation 3)")
        src = plan.index.get(k)
        if src is None or not C.bf_is_forced(src["output_token_ids"], bp.budget):
            raise ValueError(f"forced parts of {bp.run_id}: row {k} is not an output the rule forces at B = {bp.budget}")
        if k not in mine:
            continue
        if r.get("prompt_sha256") != src["prompt_sha256"]:
            raise ValueError(f"{bp.out_path}: row {k} was made from different prompt ids")
        pre = list(src["output_token_ids"][:bp.budget]) + list(C.BF_CLOSE_IDS)
        if list(r.get("output_token_ids", [])[:len(pre)]) != pre:
            raise ValueError(f"{bp.out_path}: row {k} does not start with the source's first {bp.budget} ids + close")
        diff = [f for f in G.RESUME_FIELDS if r.get(f) != base[f]] if base is not None else []
        if diff:
            raise ValueError(f"{bp.out_path}: row {k} differs in {diff} from this run's settings; resume only with "
                             f"identical settings (§5.11)")
    side_seen = set()
    for s in sides:
        k = _key(s)
        if k in side_seen:
            raise ValueError(f"side parts of {bp.run_id}: duplicate side record {k}")
        side_seen.add(k)
        if k not in seen:
            raise ValueError(f"side parts of {bp.run_id}: side record {k} has no forced row")


def missing_sides(part_rows: list[dict], sides: list[dict], bp: BudgetPlan) -> list[dict]:
    """Side records of this part's forced rows that have none (a process killed between the two appends)."""
    have = {_key(s) for s in sides}
    mine = {it.key: it for it in bp.items}
    out = []
    for r in part_rows:
        k = _key(r)
        if k in have:
            continue
        if k not in mine:
            raise ValueError(f"{bp.out_path}: row {k} is not an item of this part")
        it = mine[k]
        out.append(side_record(it.source, r, bp.budget, it.request))
    return out


def repair_sides(plan: BfPlan, bp: BudgetPlan, base: dict | None) -> tuple[int, int, list[dict]]:
    """Needs no engine: cut torn tails of this part's forced and side files, check what is there (check_existing;
    the row-settings part only given `base`), and append the side record of every forced row of this part that has
    none (a process killed between the two appends). Runs before generating and also when nothing is left to
    generate, so a run whose last side records were lost is completed by the next version. Returns (bytes cut, side
    records written, every forced row of the run)."""
    cut = C.repair_tail(bp.out_path) + C.repair_tail(bp.side_path)
    rows = read_parts(part_files(bp.run_id, "forced", plan.dataset, plan.results_root))
    sides = read_parts(part_files(bp.run_id, "side", plan.dataset, plan.results_root))
    check_existing(rows, sides, bp, plan, base)
    fix = missing_sides(C.read_jsonl(bp.out_path) if bp.out_path.exists() else [], sides, bp)
    if fix:
        C.append_jsonl(bp.side_path, fix)
    return cut, len(fix), rows


def done_keys(bp: BudgetPlan, plan: BfPlan) -> set:
    return C.done_keys(read_parts(part_files(bp.run_id, "forced", plan.dataset, plan.results_root)))


def remaining(plan: BfPlan) -> dict[str, int]:
    """Forced outputs of this part not written yet, per derived run."""
    return {bp.run_id: sum(it.key not in done_keys(bp, plan) for it in bp.items) for bp in plan.budgets}


def first_shard_outputs(plan: BfPlan) -> int:
    """Outputs of the first shard that still has work (deviation 8's check before the engine loads)."""
    for bp in plan.budgets:
        done = done_keys(bp, plan)
        for shard in G.shard_list(bp.items, plan.shard_size):
            n = sum(it.key not in done for it in shard)
            if n:
                return n
    return 0


def force_budget(plan: BfPlan, bp: BudgetPlan, engine: E.Engine, state: dict, log=print, clock=None) -> dict:
    """§5.11 loop for one budget: cut torn tails, check what is there and write missing side records (repair_sides),
    then for every shard of forced items one engine call, the forced rows appended and fsynced, then their side
    records. `state` carries the longest shard and the deadline stop across budgets."""
    clock = clock or time.time
    base = row_settings(plan, bp, engine)
    cut, n_fix, rows = repair_sides(plan, bp, base)
    done = C.done_keys(rows)
    shards = G.shard_list(bp.items, plan.shard_size)
    written = skipped = 0
    stopped_at = None
    t0 = clock()
    for si, shard in enumerate(shards):
        todo = [it for it in shard if it.key not in done]
        skipped += len(shard) - len(todo)
        if not todo:
            continue
        if state.get("stopped") or not G.shard_fits(clock(), plan.deadline_epoch, len(todo), state["longest"],
                                                     plan.ref_seconds_per_output):
            stopped_at, state["stopped"] = si, True
            log(f"[{bp.run_id} part {plan.gpu}] deadline: shard {si + 1}/{len(shards)} ({len(todo)} outputs) would "
                f"not finish by the version deadline; stopping here, the next version resumes", flush=True)
            break
        ts = clock()
        outs = engine.generate([it.request for it in todo])
        if len(outs) != len(todo):
            raise ValueError(f"engine returned {len(outs)} outputs for {len(todo)} requests")
        if engine.is_real and any(o.logit_bias_sha256 == E.UNREPORTED for o in outs):
            raise ValueError("the real engine did not report the logit_bias it submitted (deviation 3)")
        new = [forced_row(base, it, bp.budget, o, engine.eos_token_id, plan.decode) for it, o in zip(todo, outs)]
        C.append_jsonl(bp.out_path, new)
        C.append_jsonl(bp.side_path, [side_record(it.source, r, bp.budget, it.request)
                                      for it, r in zip(todo, new)])
        done |= {it.key for it in todo}
        written += len(new)
        state["longest"] = max(state["longest"], clock() - ts)
        log(f"[{bp.run_id} part {plan.gpu}] shard {si + 1}/{len(shards)}: {len(new)} rows ({written} new, "
            f"{skipped} already present, {clock() - t0:.0f} s)", flush=True)
    out = {"path": str(bp.out_path), "side_path": str(bp.side_path), "written": written, "skipped": skipped,
           "planned": len(bp.items), "torn_bytes_cut": cut, "side_records_repaired": n_fix}
    if plan.deadline_epoch is not None:
        out.update(deadline_epoch=plan.deadline_epoch, stopped_by_deadline=stopped_at is not None,
                   stopped_at_shard=stopped_at, longest_shard_seconds=round(state["longest"], 1))
    return out


def force_all(plan: BfPlan, engine: E.Engine, log=print, clock=None) -> dict:
    """Every budget of the plan, largest first, in one engine load."""
    state = {"longest": 0.0, "stopped": False}
    return {bp.run_id: force_budget(plan, bp, engine, state, log=log, clock=clock) for bp in plan.budgets}


def continuation_request_check(engine: E.Engine, plan: BfPlan) -> dict:
    """§5.12 item 4 on the requests actually sent (item 4 of generate.py checks the canonical kwargs): per budget, the
    continuation kwargs equal C.sampling_kwargs("student", 0) except max_tokens = 8,192 - B - 3, every request of
    the budget carries exactly those kwargs, the SamplingParams the engine builds from them equal them, their
    logit_bias hashes to the manifest's, and the longest request fits the engine's max_model_len."""
    canon = {k: v for k, v in C.sampling_kwargs(GROUP, SAMPLE).items() if k != "max_tokens"}
    want_bias = C.logit_bias_sha256_for(GROUP)
    errs, views, caps = [], {}, {}
    for bp in plan.budgets:
        kw = continuation_sampling(SAMPLE, bp.budget)
        caps[bp.run_id] = kw["max_tokens"]
        if {k: v for k, v in kw.items() if k != "max_tokens"} != canon:
            errs.append(f"{bp.run_id}: kwargs differ from the canonical ones beyond max_tokens")
        if kw["max_tokens"] != C.bf_continuation_max_tokens(bp.budget):
            errs.append(f"{bp.run_id}: max_tokens {kw['max_tokens']}")
        if any(it.request.sampling != kw for it in bp.items):
            errs.append(f"{bp.run_id}: a request carries other kwargs")
        v = engine.sampling_view(kw)
        views[bp.run_id] = v["repr"]
        bad = [k for k in kw if G._norm_stop(k, v.get(k)) != G._norm_stop(k, kw[k])]
        if bad:
            errs.append(f"{bp.run_id}: the built SamplingParams differ in {bad}")
        if v.get("logit_bias_sha256") != want_bias:
            errs.append(f"{bp.run_id}: logit_bias_sha256 {v.get('logit_bias_sha256')} != manifest {want_bias}")
        need = max((len(it.request.prompt_ids) + kw["max_tokens"] for it in bp.items), default=0)
        if need > engine.max_model_len:
            errs.append(f"{bp.run_id}: a request needs {need} positions > engine max_model_len {engine.max_model_len}")
    return {"ok": not errs, "errors": errs, "sampling_params": views, "max_tokens": caps}

# ---------------------------------------------------------------- CLI


def _common(p: argparse.ArgumentParser, *, budgets: str) -> None:
    p.add_argument("--source", required=True, help=f"the source student, one of {', '.join(C.BF_SOURCES)}")
    if budgets == "many":
        p.add_argument("--budgets", type=int, nargs="+", default=None,
                       help="default: every budget the plan gives the source (C.bf_budgets_for)")
    else:
        p.add_argument("--budget", type=int, required=True)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--limit", type=int, default=None, help="DEV only: the first N DEV problems (plan §6: 50)")
    p.add_argument("--results-root", type=Path, default=C.RESULTS)
    p.add_argument("--source-root", type=Path, default=None,
                   help="results root that holds raw/<source>.part-*.jsonl (DEV: raw/dev/); default --results-root")
    p.add_argument("--data-root", type=Path, default=C.DATA)
    p.add_argument("--hashes", type=Path, default=C.HASHES)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="budget_force.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="count the outputs the rule forces, per budget; writes nothing")
    _common(p, budgets="many")
    g = sub.add_parser("generate", help="one GPU process: the continuations of this part's forced outputs")
    _common(g, budgets="many")
    g.add_argument("--gpu", required=True, type=int, help="process index: problems with index %% n-gpus == gpu")
    g.add_argument("--n-gpus", type=int, default=2)
    g.add_argument("--session-id", required=True, help="Kaggle session id, [A-Za-z0-9_-]{1,64}")
    g.add_argument("--prereg-commit", help="40-hex pre-registration commit (§8); required on MATH-500")
    g.add_argument("--eval-commit", help="40-hex commit of this code; required where there is no .git")
    g.add_argument("--adapter-dir", help="the source student's adapter directory (adapter_model.safetensors)")
    g.add_argument("--gate-record", type=Path, help="MATH-500: the §5.3 parity summary of the N1k-s0 adapter")
    g.add_argument("--backend", choices=E.BACKENDS, default="vllm")
    g.add_argument("--shard-size", type=int, default=G.SHARD_SIZE, help="forced outputs per engine call")
    g.add_argument("--deadline-epoch", type=float, default=None,
                   help="deviation 8: unix time by which every started shard must be projected to finish")
    g.add_argument("--ref-seconds-per-output", type=float, default=None,
                   help="deviation 8: reference wall seconds per output (needed with --deadline-epoch)")
    g.add_argument("--debug-skip-checklist", action="store_true",
                   help="debug backends on DEV only: record §5.12 failures instead of stopping")
    g.add_argument("--configs-root", type=Path, default=C.ROOT, help="folder that holds configs/runs/")
    g.add_argument("--repo-root", type=Path, default=C.ROOT,
                   help="folder with predictions/ and, where present, the git checkout (guard i, the follow-up guard)")
    c = sub.add_parser("compose", help="Mac: write results/raw/<R>@bf<B>.part-<gpu>.jsonl after checking the derivation")
    _common(c, budgets="one")
    c.add_argument("--local-files-only", action="store_true", help="the pinned tokenizer from the Hugging Face cache")
    k = sub.add_parser("check", help="the mechanics tests M1-M5 (plan §6), after compose; counts only")
    _common(k, budgets="one")
    k.add_argument("--local-files-only", action="store_true", help="the pinned tokenizer from the Hugging Face cache")
    return ap


def _keys(a, problems) -> list[tuple[str, int]]:
    """The (unique_id, 0) keys of the derived run: every problem, or the first --limit DEV problems."""
    if a.limit is not None and (a.dataset != "dev" or a.limit < 1):
        raise ValueError("--limit N (N >= 1) is for DEV only")
    chosen = problems[:a.limit] if a.limit else problems
    return [(p.unique_id, SAMPLE) for p in chosen]


def _source_root(a) -> Path:
    return Path(a.source_root) if a.source_root else Path(a.results_root)


def plan_counts(rows: list[dict], source: str, dataset: str, budgets, keys=None) -> dict:
    """Per budget, how many of the source's outputs the rule forces (and why) or keeps, overall and per part. Token
    ids only: no text is read."""
    index = source_index(rows, source, dataset)
    keys = list(index) if keys is None else [k for k in keys if k in index]
    out = {"source": source, "dataset": dataset, "n_outputs": len(keys), "budgets": {}}
    for b in budgets:
        cls = {k: classify(index[k]["output_token_ids"], b) for k in keys}
        by_part: dict[str, Counter] = {}
        for k, c in cls.items():
            by_part.setdefault(str(index[k]["part"]), Counter())[c] += 1
        n = Counter(cls.values())
        out["budgets"][str(b)] = {"run_id": C.bf_run_id(source, b),
                                  "forced": n["forced_no_close"] + n["forced_late_close"],
                                  **{c: n[c] for c in CLASSES},
                                  "by_part": {p: {"forced": v["forced_no_close"] + v["forced_late_close"]}
                                              for p, v in sorted(by_part.items())}}
    return out


def plan_main(a, *, problems=None) -> int:
    budgets = parse_budgets(a.source, a.budgets)
    rows = read_parts(C.raw_paths(a.source, a.dataset, _source_root(a)))
    if not rows:
        raise ValueError(f"no raw rows of {a.source} on {a.dataset} under {_source_root(a)}")
    keys = None
    if a.limit is not None:
        keys = _keys(a, problems if problems is not None else C.load_problems(a.dataset, a.data_root, a.hashes))
    print(json.dumps(plan_counts(rows, a.source, a.dataset, budgets, keys), indent=2))
    return 0


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def single_pass_record(results_root: Path) -> dict:
    """results/scores/single_pass.json; compose on MATH-500 stops without it."""
    path = C.single_pass_marker(results_root)
    if not path.exists():
        raise ValueError(f"{path} not found: compose on MATH-500 runs after the single scoring pass (§8)")
    return json.loads(path.read_text(encoding="utf-8"))


def source_score_rows(source: str, results_root: Path) -> list[dict]:
    """R's committed score rows, results/scores/<R>.jsonl; compose on MATH-500 stops without them."""
    path = C.score_path(source, "math500", results_root)
    if not path.exists():
        raise ValueError(f"{path} not found: compose on MATH-500 checks the source rows against {source}'s score rows")
    return C.read_jsonl(path)


def _decode_with(tok):
    return lambda ids: tok.decode(list(ids), skip_special_tokens=True)


def compose_main(a, *, problems=None, base_tok=None) -> int:
    run_id = C.bf_run_id(a.source, a.budget)
    problems = problems if problems is not None else C.load_problems(a.dataset, a.data_root, a.hashes)
    keys = _keys(a, problems)
    src_files = C.raw_paths(a.source, a.dataset, _source_root(a))
    if not src_files:
        raise ValueError(f"no raw part file of {a.source} on {a.dataset} under {_source_root(a)}")
    score_rows = sp_sessions = None
    if a.dataset == "math500":
        score_rows = source_score_rows(a.source, a.results_root)
        sp_sessions = single_pass_record(a.results_root).get("sessions") or []
    tok = base_tok if base_tok is not None else C.load_tokenizer("base", local_files_only=a.local_files_only)
    f_files = part_files(run_id, "forced", a.dataset, a.results_root)
    s_files = part_files(run_id, "side", a.dataset, a.results_root)
    parts, counts = compose_rows([(part_of(p), C.read_jsonl(p)) for p in src_files], read_parts(f_files),
                                 read_parts(s_files), source=a.source, budget=a.budget, dataset=a.dataset, keys=keys,
                                 decode=_decode_with(tok), score_rows=score_rows, single_pass_sessions=sp_sessions)
    texts = {g: jsonl_text(rows) for g, rows in parts.items()}
    targets = {g: C.raw_path(run_id, g, a.dataset, a.results_root) for g in parts}
    stray = [p for p in C.raw_paths(run_id, a.dataset, a.results_root) if p not in targets.values()]
    if stray:
        raise ValueError(f"composed part files {stray} exist for parts the source does not have; nothing written")
    differ = [str(p) for g, p in targets.items() if p.exists() and p.read_bytes() != texts[g].encode("utf-8")]
    if differ:
        raise ValueError(f"composed files exist with other content: {differ}; nothing written (a derived run is "
                         f"composed once; a change needs a logged deviation)")
    written = []
    for g, p in targets.items():
        if not p.exists():
            _write_atomic(p, texts[g])
            written.append(p.name)
    rel = lambda p: str(Path(p).relative_to(a.results_root)) if Path(p).is_relative_to(a.results_root) else str(p)
    score_inputs = [C.score_path(a.source, "math500", a.results_root),
                    C.single_pass_marker(a.results_root)] if a.dataset == "math500" else []
    report = {**counts, "limit": a.limit, "written": written,
              "unchanged": [p.name for p in targets.values() if p.name not in written],
              "files": {rel(p): C.sha256_file(p) for p in targets.values()},
              "inputs": {rel(p): C.sha256_file(p) for p in [*src_files, *f_files, *s_files, *score_inputs]},
              "compose_commit": C.git_commit(), "timestamp": C.utc_now()}
    C.write_json(report_path(run_id, a.dataset, "compose", a.results_root), report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("inputs", "files")}, indent=2))
    return 0


def check_main(a, *, problems=None, base_tok=None) -> int:
    run_id = C.bf_run_id(a.source, a.budget)
    problems = problems if problems is not None else C.load_problems(a.dataset, a.data_root, a.hashes)
    keys = _keys(a, problems)
    tok = base_tok if base_tok is not None else C.load_tokenizer("base", local_files_only=a.local_files_only)
    src = read_parts(C.raw_paths(a.source, a.dataset, _source_root(a)))
    if not src:
        raise ValueError(f"no raw rows of {a.source} on {a.dataset} under {_source_root(a)}")
    forced = read_parts(part_files(run_id, "forced", a.dataset, a.results_root))
    composed_files = C.raw_paths(run_id, a.dataset, a.results_root)
    composed = read_parts(composed_files) if composed_files else None
    res = mechanics(src, forced, source=a.source, budget=a.budget, dataset=a.dataset, keys=keys,
                    decode=_decode_with(tok), composed=composed)
    res.update(limit=a.limit, check_commit=C.git_commit(), timestamp=C.utc_now())
    C.write_json(report_path(run_id, a.dataset, "check", a.results_root), res)
    for name, t in res["tests"].items():
        verdict = "pass" if t["pass"] else "NOT RUN (no complete composed file: run compose first)" \
            if t.get("ran") is False else "FAIL"
        print(f"{name}: {verdict}  " + json.dumps({k: v for k, v in t.items() if k != 'pass'}))
    print(f"{run_id} on {a.dataset}: {'all mechanics tests pass' if res['all_pass'] else 'not every mechanics test passed'}")
    return 0 if res["all_pass"] else 1


def generate_main(a, argv, *, extract_runner=G.run_extract_tests, engine_factory=None, base_tok=None,
                  problems=None, dev_problems=None) -> int:
    started, t0 = C.utc_now(), time.time()
    try:                                  # one T4 per process, fixed before anything can touch CUDA (§5.3)
        cuda = G.cuda_devices_for(a)
    except ValueError as e:
        sys.exit(f"budget_force.py generate: {e}")
    if cuda is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda
    record = {"kind": "budget_force", "plan": "docs/followup-budget-forcing.md", "source": a.source,
              "dataset": a.dataset, "part": a.gpu, "n_gpus": a.n_gpus, "backend": a.backend, "argv": argv,
              "started": started, "status": "failed"}
    try:
        plan, checks, probes = prepare(a, base_tok=base_tok, problems=problems, dev_problems=dev_problems)
        record["checklist"] = checks                     # the same dict: the other items are added below
        record.update(budgets=[bp.budget for bp in plan.budgets], run_ids=[bp.run_id for bp in plan.budgets],
                      planned={bp.run_id: len(bp.items) for bp in plan.budgets}, max_model_len=plan.max_model_len,
                      adapter_dir=plan.adapter_dir)
        for key in ("prereg", "followup_prereg", "dev_pilot", "adapter", "gate_record", "think_tie", "source_rows",
                    "limit", "longest_prompt"):
            if key in plan.notes:
                record[key] = plan.notes[key]
        todo = remaining(plan)
        record["remaining_at_start"] = todo
        if plan.deadline_epoch is not None:                          # deviation 8, before the engine loads
            n_first = first_shard_outputs(plan)
            record["deadline"] = {"deadline_epoch": plan.deadline_epoch, "first_shard_outputs": n_first,
                                  "ref_seconds_per_output": plan.ref_seconds_per_output}
            if n_first and not G.shard_fits(time.time(), plan.deadline_epoch, n_first, 0.0,
                                            plan.ref_seconds_per_output):
                record["status"] = "deadline"
                print(f"{plan.source} part {plan.gpu}: its next shard ({n_first} outputs) would not finish by the "
                      f"version deadline; not loading the engine (deviation 8)", flush=True)
                return 0
        print(f"{plan.source} on {plan.dataset}, part {plan.gpu}/{plan.n_gpus}: forced outputs "
              f"{record['planned']}, still to generate {todo}, max_model_len {plan.max_model_len} -> "
              f"{bf_dir(plan.dataset, plan.results_root)}", flush=True)
        if not sum(todo.values()):                # no engine; side records a killed process lost are written now
            record["side_repair"] = {}
            for bp in plan.budgets:
                cut, n_fix, _ = repair_sides(plan, bp, None)
                record["side_repair"][bp.run_id] = {"torn_bytes_cut": cut, "side_records_repaired": n_fix}
            record["status"] = "nothing to do"
            print(f"{plan.source} part {plan.gpu}: nothing left to generate; side records "
                  f"{json.dumps(record['side_repair'])}", flush=True)
            return 0
        checks["6_extract_tests"] = extract_runner()
        fatal = G.checklist_failures(checks)
        if fatal and not a.debug_skip_checklist:
            raise ValueError("§5.12 checklist failed before loading the engine: " + "; ".join(fatal))
        cfg = E.EngineConfig(group=GROUP, max_model_len=plan.max_model_len, lora_dir=plan.adapter_dir,
                             lora_name=plan.source)
        if engine_factory is None:
            engine = E.make_engine(a.backend, cfg, dataset=a.dataset, tokenizer=plan.ctx.base_tok,
                                   cuda_visible_devices=cuda)
        else:
            engine = engine_factory(cfg)
        if plan.dataset == "math500" and not engine.is_real:          # guard (iii), on the engine that runs
            raise ValueError(f"engine {engine.name!r} is not the real engine and refuses MATH-500 (§5.10)")
        checks["1_tokenizer"] = G.check_engine_tokenizer(GROUP, engine.get_tokenizer(), probes["dev_problem"],
                                                         probes["first_prompt"])
        checks["4_sampling"] = G.sampling_check(engine, GROUP, [SAMPLE], plan.max_model_len)
        checks["4_continuation_requests"] = continuation_request_check(engine, plan)
        checks["8_logit_bias"] = G.logit_bias_check(engine, GROUP, [SAMPLE])
        checks["2_output_cap"] = G.output_cap_check(engine, probes["cap_prompt"].token_ids)
        checks["5_kv_cache"] = G.kv_check(engine)
        record.update(checklist=checks, checklist_ran=sorted(checks), engine=engine.info())
        fatal = G.checklist_failures(checks)
        if fatal and not a.debug_skip_checklist:
            raise ValueError("§5.12 checklist failed: " + "; ".join(fatal))
        record["checklist_skipped"] = bool(fatal)
        record["result"] = force_all(plan, engine)
        record["health"] = {}
        for bp in plan.budgets:
            mine = {it.key for it in bp.items}
            rows = [r for r in read_parts(part_files(bp.run_id, "forced", plan.dataset, plan.results_root))
                    if _key(r) in mine]
            record["health"][bp.run_id] = G.health_numbers(rows)
        record["status"] = "ok"
        print(json.dumps({"result": record["result"], "health": record["health"]}, indent=2), flush=True)
        return 0
    except ValueError as e:
        record["error"] = str(e)
        sys.exit(f"budget_force.py generate: {e}")
    except BaseException as e:
        record["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        record["finished"], record["wall_seconds"] = C.utc_now(), round(time.time() - t0, 1)
        with contextlib.suppress(Exception):
            record["environment"] = G.environment_info(freeze=a.backend == "vllm")
        with contextlib.suppress(ValueError):
            G.append_session_record(a.results_root, a.session_id, record)


def main(argv=None, **inject) -> int:
    """`inject` (tests only): problems, dev_problems, base_tok, engine_factory, extract_runner."""
    argv = list(sys.argv[1:] if argv is None else argv)
    a = build_parser().parse_args(argv)
    if a.cmd == "generate":
        return generate_main(a, argv, **inject)
    try:
        if a.cmd == "plan":
            return plan_main(a, problems=inject.get("problems"))
        if a.cmd == "compose":
            return compose_main(a, problems=inject.get("problems"), base_tok=inject.get("base_tok"))
        return check_main(a, problems=inject.get("problems"), base_tok=inject.get("base_tok"))
    except ValueError as e:
        sys.exit(f"budget_force.py {a.cmd}: {e}")


if __name__ == "__main__":
    sys.exit(main())
