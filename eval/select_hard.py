#!/usr/bin/env python
"""The H1k selection (protocol change 25, §3.2 step 15): which N3k problems the base model failed, and the training
file made from them. Run from the repo root.

  # 1. the selection pass: the base model, B0 prompt, samples 0 and 1, on the 3,000 N3k problems (real engine only)
  python eval/kaggle/run_session.py run --session-id <id> --dataset n3k --k 2 --runs B0-sel --eval-commit <40-hex> ...
  # 2. score it like DEV (gold from expected_answer, §3.2 step 6); allowed at any time, it uses no MATH-500 problem
  python eval/score.py --dataset n3k --run B0-sel --k 2
  # 3. apply the rule; without --write it only prints the summary
  python eval/select_hard.py select [--write] [--write-hashes manifests/hashes.json]
  # 4. on another machine (Emily's): rebuild the training file from the committed manifest and check its sha256
  python eval/select_hard.py build

The rule, fixed before the selection pass runs:
- A problem counts as failed if both samples (j = 0 with exemplar set E0, j = 1 with E1) score 0 under §5.6. An
  output with no parsable answer scores 0, as everywhere else. An output cut at the token cap is scored like any
  other: on its last \\boxed{}, if it has one.
- The whole pass comes from one kind of machine and one code commit: one engine version, one dtype, one GPU model,
  one eval_commit. That commit must already hold this script, so the rule existed before the pass ran.
- W is the number of failed problems among the 3,000.
  W >= 1,000: the run is H1k-s0, on the first 1,000 failed problems in rank order; it is compared with N1k-s0.
  300 <= W < 1,000: the run is H300-s0, on the first 300; it is compared with N300-s0.
  W < 300: no run; W is reported.
- Each problem keeps the solution it has in N3k, so the training file is a subset of the lines of
  data/train/N3k.jsonl, in rank order, byte for byte.

`select --write` writes:
  manifests/hard_select.jsonl   one row per rank 1-3,000: the two scores, their parse_status and finish_reason,
                                `failed` and `selected` (ids, numbers and flags only; no dataset text, §3.6)
  manifests/hard_stats.json     W, the size, the run id, the training file's sha256, and the numbers the report
                                puts next to the comparison (length and source of the selected and the same-size
                                random set, their overlap, how the failed samples failed)
  data/train/<H1k|H300>.jsonl   the training file (gitignored)
The list is made once. A later harness change does not redo it (change 25). After `select --write`, record W, the
size, the run id and the machine in docs/decisions.md (§8), and commit it with the two manifests.
The single scoring pass and analysis/stats.py read manifests/hard_stats.json (C.h_rule_output), so the H run they
name is the one this rule gave.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

RUN = C.SELECTION_RUN                                   # B0-sel
DATASET = C.SELECTION_DATASET                           # n3k
SAMPLES = C.get_run(RUN).fixed_samples                  # (0, 1)
SIZES = tuple(sorted(((n, r) for r, n in C.H_SIZES.items()), reverse=True))   # ((1000, H1k-s0), (300, H300-s0))
BASELINE = {"H1k-s0": "N1k-s0", "H300-s0": "N300-s0"}   # the random-problem run of the same size
REAL_ENGINE_PREFIX = "vllm=="
SELECT_NAME = "hard_select.jsonl"
STATS_NAME = C.H_STATS_NAME                             # hard_stats.json
ONE_VALUE_FIELDS = ("engine", "dtype", "gpu", "eval_commit", "logit_bias_sha256")   # §3.2 step 15 "Machine"
RULE_FILE = "select_hard.py"                            # in eval/ of the pass's eval_commit: the rule came first
ORDER_FIELDS = ("rank", "problem_id", "uuid", "source", "n_tokens")


def train_file_name(run_id: str) -> str:
    """data/train/<name>.jsonl of an H run: its registry train_data (H1k or H300)."""
    return f"{C.get_run(run_id).train_data}.jsonl"


def choose_size(n_failed: int) -> tuple[int, str | None]:
    """The size rule: the largest of 1,000 and 300 that W reaches, with its run id; (0, None) below 300."""
    run_id = C.h_run_for(n_failed)
    return (C.H_SIZES[run_id], run_id) if run_id else (0, None)


def check_order(order: list[dict], n3k_rows: list[dict]) -> list[str]:
    """manifests/train_order.jsonl ranks 1-3,000 and data/train/N3k.jsonl describe the same problems, in order."""
    errs = []
    if len(n3k_rows) != C.N_N3K:
        errs.append(f"N3k has {len(n3k_rows)} rows, expected {C.N_N3K}")
    if len(order) < C.N_N3K:
        return errs + [f"train_order has {len(order)} rows, fewer than {C.N_N3K}"]
    for i, r in enumerate(n3k_rows[:C.N_N3K]):
        o = order[i]
        if o["rank"] != i + 1 or any(o[f] != r[f] for f in ORDER_FIELDS):
            errs.append(f"rank {i + 1}: train_order and N3k differ in {[f for f in ORDER_FIELDS if o[f] != r[f]]}")
            if len(errs) > 5:
                break
    return errs


def check_score_rows(rows: list[dict], uuids: list[str], golds: dict[str, str] | None = None,
                     prompt_ids: dict[str, str] | None = None) -> list[str]:
    """The score rows are the complete selection pass and nothing else: run B0-sel on the N3k problems, the real
    engine, the pinned base model without an adapter, the §5.3-5.4 settings, and exactly samples 0 and 1 (exemplar
    sets E0 and E1, seeds 0 and 1) for each of the 3,000 problems, all from one kind of machine and one commit.
    golds: {uuid: the gold built from expected_answer}; prompt_ids: hashes.json eval_files["prompt_ids"]["n3k"].
    With them, every row was scored against this file's gold and made from the committed B0 prompts.
    Returns a list of problems (empty = fine)."""
    errs = []
    want = {(u, j) for u in uuids for j in SAMPLES}
    seen: Counter = Counter()
    for n, r in enumerate(rows):
        bad = C.validate_row(r, "score")
        for field, value in (("run_id", RUN), ("dataset", DATASET), ("group", "B0"), ("model_sha", C.BASE_REVISION),
                             ("adapter_sha256", None), ("max_tokens", C.MAX_TOKENS["B0"]),
                             ("max_model_len", C.MAX_MODEL_LEN),
                             ("temperature", C.SAMPLING["temperature"]), ("top_p", C.SAMPLING["top_p"]),
                             ("top_k", C.SAMPLING["top_k"]), ("min_p", C.SAMPLING["min_p"])):
            if r.get(field) != value:
                bad.append(f"{field} {r.get(field)!r}, expected {value!r}")
        if not str(r.get("engine", "")).startswith(REAL_ENGINE_PREFIX):
            bad.append(f"engine {r.get('engine')!r}: only the real engine may decide a training set (change 25)")
        if r.get("logit_bias_sha256") is not None:
            bad.append("logit_bias_sha256 is set: the selection pass ran without the deviation-3 bias, and the H1k "
                       "list is kept as it was made (L268)")
        j = r.get("sample_idx")
        if r.get("sample_seed") != j or r.get("exemplar_set") != C.exemplar_set("B0", j if isinstance(j, int) else 0):
            bad.append(f"sample {j}: seed {r.get('sample_seed')!r}, exemplar set {r.get('exemplar_set')!r}")
        if r.get("correct") not in (0, 1):
            bad.append(f"correct {r.get('correct')!r}")
        if golds is not None and r.get("unique_id") in golds and r.get("gold_answer") != golds[r["unique_id"]]:
            bad.append("gold_answer is not this N3k file's expected_answer (§3.2 step 6)")
        seen[(r.get("unique_id"), j)] += 1
        if bad:
            errs.append(f"score row {n}: " + "; ".join(bad))
            if len(errs) > 10:
                return errs + ["..."]
    for field in ONE_VALUE_FIELDS:
        values = sorted({str(r.get(field)) for r in rows})
        if len(values) > 1:
            errs.append(f"{field} has {len(values)} values {values}: the whole pass runs on one kind of machine "
                        f"and one code commit (§3.2 step 15)")
    extra = [k for k in seen if k not in want]
    missing = [k for k in want if k not in seen]
    dup = [k for k, c in seen.items() if c > 1]
    if extra:
        errs.append(f"{len(extra)} rows outside the selection pass (unknown problem or sample), e.g. {extra[:3]}")
    if missing:
        errs.append(f"{len(missing)} of {len(want)} (uuid, sample) pairs missing, e.g. {sorted(missing)[:3]}")
    if dup:
        errs.append(f"{len(dup)} duplicate (uuid, sample) pairs, e.g. {dup[:3]}")
    if prompt_ids is not None and not (extra or missing or dup):
        by = {(r["unique_id"], r["sample_idx"]): r["prompt_sha256"] for r in rows}
        for j in SAMPLES:                       # §5.12 item 3, from the rows themselves: no tokenizer needed
            key = f"B0/E{C.exemplar_set('B0', j)}"
            got = C.group_prompt_hash(by[(u, j)] for u in uuids)
            if prompt_ids.get(key) != got:
                errs.append(f"sample {j}: the rows' prompt hashes give {got[:16]}…, hashes.json {key} is "
                            f"{str(prompt_ids.get(key))[:16]}…: not the committed B0 prompts")
    return errs


def check_eval_commits(commits, root: Path = C.ROOT) -> list[str]:
    """ "The rule is fixed before the selection pass runs" (change 25): the code commit the pass ran on is a commit
    of this repository that already holds this script. Needs the git checkout. Returns a list of problems."""
    if not C.is_git_checkout(root):
        return [f"{root} is not a git checkout: run `select` where the pass's eval_commit can be checked"]
    errs = []
    for sha in sorted(set(commits)):
        if not C.COMMIT_RE.fullmatch(str(sha)) or not C.git_is_commit(root, sha):
            errs.append(f"eval_commit {sha} is not a commit of this repository")
        elif f"eval/{RULE_FILE}" not in C.git_tree_names(root, sha, "eval"):
            errs.append(f"eval_commit {sha} does not hold eval/{RULE_FILE}: the pass ran before the rule was committed")
    return errs


def check_gold_parse(report_path: Path, score_path: Path) -> list[str]:
    """score.py's report of this score file lists no gold that Math-Verify could not parse. Such a problem would
    score 0 twice whatever the model wrote, and so be "failed" by construction. N3k passed the answer filter
    (§3.2 step 6), so the list should be empty."""
    if not Path(report_path).exists():
        return [f"{report_path} not found: it is written by score.py with the score file"]
    rep = C.load_hashes(report_path)
    if rep.get("score_sha256") != C.sha256_file(score_path):
        return [f"{report_path} does not describe {score_path} (sha256 differs): score the pass again"]
    bad = rep.get("gold_parse_failures") or []
    return [f"{len(bad)} golds could not be parsed, e.g. {bad[:3]}"] if bad else []


def apply_rule(order: list[dict], score_rows: list[dict]) -> tuple[list[dict], dict]:
    """The rule itself. `order`: train_order rows of ranks 1-3,000. `score_rows`: checked with check_score_rows.
    Returns (one manifest row per rank, the counts)."""
    by = {(r["unique_id"], r["sample_idx"]): r for r in score_rows}
    rows = []
    for o in order:
        pair = [by[(o["uuid"], j)] for j in SAMPLES]
        rows.append({**{f: o[f] for f in ORDER_FIELDS},
                     "b0_correct": [int(s["correct"]) for s in pair],
                     "b0_parse_status": [s["parse_status"] for s in pair],
                     "b0_finish_reason": [s["finish_reason"] for s in pair],
                     "failed": all(s["correct"] == 0 for s in pair), "selected": False})
    failed = [r for r in rows if r["failed"]]
    size, run_id = choose_size(len(failed))
    for r in failed[:size]:                    # `rows` is in rank order, so this is the first `size` failed ranks
        r["selected"] = True
    n_samples = len(rows) * len(SAMPLES)
    counts = {"n_problems": len(rows), "n_failed": len(failed),
              "n_failed_once": sum(1 for r in rows if sum(r["b0_correct"]) == 1),
              "b0_accuracy": sum(sum(r["b0_correct"]) for r in rows) / n_samples if n_samples else None,
              "size": size, "run_id": run_id, "baseline": BASELINE.get(run_id)}
    return rows, counts


def describe(rows: list[dict]) -> dict:
    """Length and source of a set of manifest rows: what the report puts next to the comparison (change 25)."""
    lens = [r["n_tokens"] for r in rows]
    return {"rows": len(rows), "source": dict(sorted(Counter(r["source"] for r in rows).items())),
            "mean_n_tokens": statistics.fmean(lens) if lens else None,
            "median_n_tokens": statistics.median(lens) if lens else None}


def make_stats(rows: list[dict], counts: dict) -> dict:
    """hard_stats.json without the file hashes and the provenance, which the CLI adds."""
    sel = [r for r in rows if r["selected"]]
    size = counts["size"]
    base = rows[:size]                         # ranks 1..size: N1k for H1k, N300 for H300 (§3.2 step 11)
    status = Counter(s for r in sel for s in r["b0_parse_status"])
    finish = Counter(s for r in sel for s in r["b0_finish_reason"])
    out = {"rule": {"run": RUN, "dataset": DATASET, "samples": list(SAMPLES),
                    "failed": "correct == 0 on every sample (§5.6)", "sizes": [n for n, _ in SIZES],
                    "order": "the first `size` failed problems by rank (manifests/train_order.jsonl)"},
           **counts,
           "selected": {**describe(sel), "last_rank": sel[-1]["rank"] if sel else None,
                        "also_in_baseline": sum(1 for r in sel if r["rank"] <= size),
                        "samples_by_parse_status": dict(sorted(status.items())),
                        "samples_by_finish_reason": dict(sorted(finish.items())),
                        "problems_with_two_parsed_wrong_answers":
                            sum(1 for r in sel if all(s == "ok" for s in r["b0_parse_status"]))},
           "baseline_set": describe(base) if size else None,
           "all_n3k": describe(rows), "all_failed": describe([r for r in rows if r["failed"]])}
    return out


def check_manifest(rows: list[dict], stats: dict) -> list[str]:
    """The committed list still follows the rule: `failed` and `selected` are what the two scores give, and
    hard_stats.json states the same W, size and run id. Returns a list of problems (empty = consistent)."""
    errs = []
    failed = [r for r in rows if all(c == 0 for c in r["b0_correct"])]
    if any(len(r["b0_correct"]) != len(SAMPLES) or any(c not in (0, 1) for c in r["b0_correct"]) for r in rows):
        errs.append(f"b0_correct must hold {len(SAMPLES)} scores of 0 or 1 in every row")
    if [r["rank"] for r in rows if r["failed"]] != [r["rank"] for r in failed]:
        errs.append("`failed` is not \"both scores are 0\" in some row")
    size, run_id = choose_size(len(failed))
    if [r["rank"] for r in rows if r["selected"]] != [r["rank"] for r in failed[:size]]:
        errs.append(f"`selected` is not the first {size} failed ranks")
    for key, want in (("n_failed", len(failed)), ("size", size), ("run_id", run_id), ("n_problems", len(rows))):
        if stats.get(key) != want:
            errs.append(f"{STATS_NAME} {key} = {stats.get(key)!r}, the list gives {want!r}")
    return errs


def provenance(score_rows: list[dict]) -> dict:
    def uniq(field):
        return sorted({str(r.get(field)) for r in score_rows})
    return {f: uniq(f) for f in ("engine", "dtype", "gpu", "session_id", "eval_commit", "score_commit", "model_sha")}


def selected_lines(n3k_path: Path, manifest_rows: list[dict]) -> list[bytes]:
    """The lines of data/train/N3k.jsonl of the selected ranks, unchanged, in rank order."""
    data = Path(n3k_path).read_bytes()
    if not data.endswith(b"\n"):
        raise ValueError(f"{n3k_path} does not end in a newline: not the file prep/ wrote")
    lines = data.split(b"\n")[:-1]
    if len(lines) != C.N_N3K:
        raise ValueError(f"{n3k_path}: {len(lines)} lines, expected {C.N_N3K}")
    return [lines[r["rank"] - 1] for r in manifest_rows if r["selected"]]


def train_bytes(lines: list[bytes]) -> tuple[bytes, str]:
    """The training file's bytes and their sha256."""
    data = b"\n".join(lines) + b"\n"
    return data, hashlib.sha256(data).hexdigest()


def write_train_file(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def stale_other_size(a, run_id: str | None) -> list[str]:
    """Training files and eval_files entries of the H size this list does not give, left from an earlier list. They
    are looked for in --hashes and in --write-hashes."""
    found = []
    for other in C.H_RUNS:
        if other == run_id:
            continue
        name = train_file_name(other)
        if (Path(a.data_root) / "train" / name).exists():
            found.append(str(Path(a.data_root) / "train" / name))
        for hp in {Path(p) for p in (a.hashes, getattr(a, "write_hashes", None)) if p}:
            if hp.exists() and f"data/train/{name}" in C.eval_files(hp):
                found.append(f"{hp} eval_files[data/train/{name}]")
    return found


def load_inputs(a) -> tuple[list[dict], list[dict], Path]:
    """train_order ranks 1-3,000 and the N3k rows, checked against each other and against hashes.json."""
    n3k_path = C.data_file(DATASET, a.data_root)
    C.load_problems(DATASET, a.data_root, a.hashes)                 # sha256, row count, rank order, unique ids
    n3k_rows = C.read_jsonl(n3k_path)
    order = C.read_jsonl(Path(a.manifests) / "train_order.jsonl")
    errs = check_order(order, n3k_rows)
    if errs:
        raise ValueError("train_order.jsonl and N3k.jsonl disagree: " + "; ".join(errs))
    return order[:C.N_N3K], n3k_rows, n3k_path


def S_report_path(results_root: Path) -> Path:
    """score.py's per-run report of the selection pass (results/summary/scoring/n3k/B0-sel.json)."""
    return C.summary_dir(results_root) / "scoring" / DATASET / f"{RUN}.json"


def cmd_select(a) -> int:
    order, _, n3k_path = load_inputs(a)
    score_path = C.score_path(RUN, DATASET, a.results_root)
    if not score_path.exists():
        raise ValueError(f"{score_path} not found: run `python eval/score.py --dataset {DATASET} --run {RUN} --k "
                         f"{len(SAMPLES)}` first")
    score_rows = C.read_jsonl(score_path)
    golds = {p.unique_id: p.gold for p in C.load_problems(DATASET, a.data_root, a.hashes, check_sha=False)}
    prompt_ids = (C.eval_files(a.hashes).get("prompt_ids") or {}).get(DATASET) or {}
    errs = check_score_rows(score_rows, [o["uuid"] for o in order], golds, prompt_ids)
    if not errs:
        errs = check_gold_parse(S_report_path(a.results_root), score_path)
    if not errs:
        errs = check_eval_commits({r["eval_commit"] for r in score_rows}, a.repo_root)
    if errs:
        raise ValueError("the selection pass is not usable:\n  " + "\n  ".join(errs))
    rows, counts = apply_rule(order, score_rows)
    stats = make_stats(rows, counts)
    run_id = counts["run_id"]
    print(f"{RUN}: accuracy {counts['b0_accuracy']:.4f} over {counts['n_problems']} problems x {len(SAMPLES)} samples; "
          f"failed on both: W = {counts['n_failed']}; failed on one: {counts['n_failed_once']}")
    if run_id is None:
        print(f"W < {SIZES[-1][0]}: no H run (change 25). Report W.")
    else:
        print(f"-> {run_id}: the first {counts['size']} failed problems (last rank {stats['selected']['last_rank']}), "
              f"compared with {counts['baseline']}; mean n_tokens {stats['selected']['mean_n_tokens']:.0f} vs "
              f"{stats['baseline_set']['mean_n_tokens']:.0f}; {stats['selected']['also_in_baseline']} problems are in both")
    if not a.write:
        print("dry run: nothing written (pass --write)")
        return 0
    manifests = Path(a.manifests)
    have = [p for p in (manifests / SELECT_NAME, manifests / STATS_NAME) if p.exists()]
    if have and not a.overwrite:
        raise ValueError(f"{', '.join(map(str, have))} exist: the list is made once (change 25). Redoing it is a "
                         f"logged deviation; then pass --overwrite")
    if a.write_hashes and not Path(a.write_hashes).exists():
        raise ValueError(f"--write-hashes {a.write_hashes} does not exist")
    stale = stale_other_size(a, run_id)       # a list of the other size would leave these behind
    if stale:
        raise ValueError(f"this list gives {run_id or 'no run'}, but an earlier list left {stale}: remove them by "
                         f"hand first")
    stats["inputs"] = {"scores_sha256": C.sha256_file(score_path), "n3k_sha256": C.sha256_file(n3k_path),
                       "train_order_sha256": C.sha256_file(manifests / "train_order.jsonl")}
    stats["provenance"] = provenance(score_rows)
    stats["select_commit"] = C.git_commit()
    stats["written"] = C.utc_now()
    if run_id is not None:
        rel = f"data/train/{train_file_name(run_id)}"
        data, sha = train_bytes(selected_lines(n3k_path, rows))
        write_train_file(Path(a.data_root) / "train" / train_file_name(run_id), data)
        stats.update(train_file=rel, train_file_sha256=sha)
        if a.write_hashes:
            C.update_eval_files(a.write_hashes, rel, {"sha256": sha, "rows": counts["size"],
                                                      "source": stats["selected"]["source"],
                                                      "selection": f"manifests/{STATS_NAME}"})
        print(f"wrote {rel} (sha256 {sha})")
    C.write_jsonl(manifests / SELECT_NAME, rows)
    C.write_json(manifests / STATS_NAME, stats)
    print(f"wrote {manifests / SELECT_NAME} and {manifests / STATS_NAME}. Record W = {counts['n_failed']}, the size, "
          f"the run id and the machine in docs/decisions.md (§8), and commit all three before "
          f"{run_id or 'the single scoring pass'}{' trains' if run_id else ''}.")
    return 0


def cmd_build(a) -> int:
    """Rebuild the training file from the committed manifest (no score rows needed) and check its sha256."""
    order, _, n3k_path = load_inputs(a)
    manifests = Path(a.manifests)
    rows = C.read_jsonl(manifests / SELECT_NAME)
    stats = C.load_hashes(manifests / STATS_NAME)
    if [tuple(r[f] for f in ORDER_FIELDS) for r in rows] != [tuple(o[f] for f in ORDER_FIELDS) for o in order]:
        raise ValueError(f"{manifests / SELECT_NAME} does not list ranks 1-{C.N_N3K} of train_order.jsonl")
    errs = check_manifest(rows, stats)
    if errs:
        raise ValueError(f"{manifests / SELECT_NAME} and {STATS_NAME} do not follow the rule: " + "; ".join(errs))
    run_id = stats.get("run_id")
    if run_id is None:
        print(f"W = {stats['n_failed']} < {SIZES[-1][0]}: no H run (change 25); nothing to build")
        return 0
    lines = selected_lines(n3k_path, rows)
    if len(lines) != stats["size"] or stats["size"] != C.H_SIZES[run_id]:
        raise ValueError(f"{len(lines)} selected rows, {STATS_NAME} says size {stats['size']} for {run_id}")
    out = Path(a.data_root) / "train" / train_file_name(run_id)
    data, sha = train_bytes(lines)             # checked before anything is written
    if sha != stats.get("train_file_sha256"):
        raise ValueError(f"{out}: sha256 {sha} != {STATS_NAME} {stats.get('train_file_sha256')}; nothing written")
    entry = C.eval_files(a.hashes).get(f"data/train/{out.name}")
    if entry is not None and entry.get("sha256") != sha:
        raise ValueError(f"{a.hashes} eval_files[data/train/{out.name}] has sha256 {entry.get('sha256')}, the list "
                         f"gives {sha}; nothing written")
    stale = stale_other_size(a, run_id)
    if stale:
        raise ValueError(f"the list gives {run_id}, but an earlier list left {stale}: remove them by hand first")
    write_train_file(out, data)
    T = C.T
    steps = 3 * T.steps_per_epoch(stats["size"])
    print(f"wrote {out} (sha256 {sha}, {len(lines)} rows)")
    print(f"configs/runs/{run_id}.yaml: kind control, train_file data/train/{out.name}, train_file_sha256 {sha}, "
          f"n_examples {stats['size']}, epochs 3, max_steps {steps}, warmup_steps {T.warmup_steps(steps)}, seed 0")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("select", cmd_select), ("build", cmd_build)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--data-root", type=Path, default=C.DATA)
        p.add_argument("--manifests", type=Path, default=C.MANIFESTS)
        p.add_argument("--hashes", type=Path, default=C.HASHES)
        if name == "select":
            p.add_argument("--results-root", type=Path, default=C.RESULTS)
            p.add_argument("--repo-root", type=Path, default=C.ROOT,
                           help="the git checkout in which the pass's eval_commit is looked up")
            p.add_argument("--write", action="store_true", help="write the two manifests and the training file")
            p.add_argument("--overwrite", action="store_true", help="replace an existing list (a logged deviation)")
            p.add_argument("--write-hashes", type=Path, help="also record the training file in this hashes.json")
    a = ap.parse_args(argv)
    try:
        return a.fn(a)
    except ValueError as e:
        sys.exit(str(e))
    except (KeyError, FileNotFoundError, json.JSONDecodeError) as e:     # a malformed or missing input file
        sys.exit(f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    sys.exit(main())
