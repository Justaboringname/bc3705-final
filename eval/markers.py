#!/usr/bin/env python
"""Style markers per output (protocol §6.2), their per-problem and per-run aggregation (§6.2, §6.4, §7.8),
and the teacher reference values (§6.3).

  python eval/markers.py teacher                                   # writes results/summary/teacher_markers.json
  python eval/markers.py teacher --out /some/where/teacher_markers.json

Per output (§6.2). eval/score.py calls marker_fields once per raw row and writes the six fields into the score
row (INTERFACES §1, §8.1):
  think_closed        151668 (</think>) is in output_token_ids
  n_reasoning_tokens  the number of output_token_ids before the last 151668; None if there is none
                      ("tokens before </think>", INTERFACES Protocol question 6)
  n_reflection        non-overlapping matches of R1 in the lower-cased, whitespace-collapsed output_text
  n_reflection_li     the same with Li et al.'s longer keyword bank: §6.2's "secondary, descriptive variant", for
                      every run (not only the teacher), never in P3
  n_retok_tokens      len(C.encode(tok, output_text)): the decoded text re-tokenized with the pinned base
                      tokenizer, for every group, Ref included (§6.2 "Token ids")
  rep4                1 - distinct 4-grams / (L - 3) over those re-tokenized ids; None if L < 4
The other markers come from fields the score row already has:
  length              n_gen_tokens = len(output_token_ids), which already excludes a final stop token
  reflection rate     1,000 * n_reflection / n_retok_tokens (the Li variant: 1,000 * n_reflection_li / n_retok_tokens)
  hit-limit           finish_reason == "length"
  boxed               §5.6 step 2 found a complete \\boxed{} (the `boxed` field, from eval/extract.py via score.py)

Aggregation (§6.2 title): per output, then the mean over a problem's samples (sample_idx < k), then the mean over
problems. The two P3 markers, length and reflection rate, use outputs with finish_reason == "stop" only; run_summary
reports the run's hit-limit rate next to them (§6.2 "P3 markers", §6.4). The other markers use every output.

Teacher (§6.3): the teacher "output" of a training row is its target without EOS,
reasoning_content + "\\n</think>\\n\\n" + content (training/train_common.py::train_text), and its ids are
C.encode(base tok, target). The same marker_fields, per_output, per_problem and run_value code then runs on it.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

# ---------------------------------------------------------------- definitions (§6.2)

# The proposal's five terms [P], exactly as §6.2 writes them. Python `re`, default (Unicode) flags.
R1_PATTERN = r"\b(?:wait|hmm+|let me check|alternatively|verify)\b"
R1 = re.compile(R1_PATTERN)

# §6.2: "Li et al.'s longer keyword bank [M] is reported as a secondary, descriptive variant." The bank as quoted in
# docs/research/research-methods.md §1.2 (Li et al., arXiv 2502.07374, Appendix B), in that order. The protocol
# does not say how to match it, so it is matched like R1: lower-cased phrases, whole words (\b...\b), on the
# lower-cased, whitespace-collapsed text, longest phrase first. "Hmm" matches "hmm" only (R1 has hmm+), and
# "But" also matches a mid-sentence "but" (see the Protocol questions in the builder's report).
LI_KEYWORDS = ("Alternatively", "Wait", "Just to be thorough", "Just to make sure", "Let me just double-check",
               "Let me try another", "Let me verify", "Let me check", "Hmm", "But", "Maybe I should consider",
               "Maybe I can consider")
LI_PATTERN = r"\b(?:" + "|".join(re.escape(k.lower()) for k in sorted(LI_KEYWORDS, key=len, reverse=True)) + r")\b"
LI = re.compile(LI_PATTERN)

_WHITESPACE_RUN = re.compile(r"\s+")

# INTERFACES §8.2. stats.py may iterate over these, so they hold exactly the §6.2 markers.
MARKERS = ("length", "reflection_rate", "hit_limit", "boxed", "think_closed", "rep4")
P3_MARKERS = ("length", "reflection_rate")              # §6.4, Changes item 16; finish_reason == "stop" only
# Logged next to the markers, never in P3: reasoning length (§6.2 "Reasoning length ... is also logged") and the
# reflection rate with Li et al.'s keyword bank (§6.2 "secondary, descriptive variant"), on stop outputs like R1.
DESCRIPTIVE = ("reasoning_length", "reflection_rate_li")
STOP_ONLY = P3_MARKERS + DESCRIPTIVE                    # the markers read on finish_reason == "stop" outputs
# §6.2: the think-closure rate is reported for template runs only (Appendix A.1 prompt: B0z and the students).
TEMPLATE_GROUPS = ("B0z", "student")

TEACHER_KEYS = ("length", "reflection_rate", "rep4", "boxed", "think_closed")   # §6.3, INTERFACES §8.3

# ---------------------------------------------------------------- per output (§6.2)


def normalize_for_match(text: str) -> str:
    """§6.2 "Reflection rate": lower-case the decoded output and collapse whitespace runs to one space.
    Used only for matching; the denominator re-tokenizes the original text."""
    return _WHITESPACE_RUN.sub(" ", text.lower())


def count_matches(text: str, pattern: re.Pattern = R1) -> int:
    """Non-overlapping matches of `pattern` (default R1) in the normalized text (§6.2)."""
    return sum(1 for _ in pattern.finditer(normalize_for_match(text)))


def n_reflection(text: str) -> int:
    """§6.2: non-overlapping R1 matches in the lower-cased, whitespace-collapsed decoded output."""
    return count_matches(text, R1)


def n_reflection_li(text: str) -> int:
    """§6.2 secondary, descriptive variant: matches of Li et al.'s keyword bank, normalized and matched like R1."""
    return count_matches(text, LI)


def reflection_rate(n_matches: int, n_retok_tokens: int) -> float | None:
    """§6.2: matches per 1,000 tokens of the decoded text re-tokenized with the pinned tokenizer.
    None when the re-tokenized text is empty (no tokens to divide by); such an output is left out of the means."""
    if n_retok_tokens == 0:
        return None
    return 1000.0 * n_matches / n_retok_tokens


def think_closed(output_token_ids) -> bool:
    """§6.2 "Think-closure rate": the generated ids (not the re-tokenized text) contain 151668 (</think>)."""
    return C.THINK_CLOSE_ID in output_token_ids


def reasoning_tokens(output_token_ids) -> int | None:
    """§6.2 "Reasoning length (tokens before </think>)": the number of generated ids before the last 151668,
    matching the §5.6 region "after the last </think>" (INTERFACES Protocol question 6). None without one."""
    ids = list(output_token_ids)
    for i in range(len(ids) - 1, -1, -1):
        if ids[i] == C.THINK_CLOSE_ID:
            return i
    return None


def rep4(token_ids) -> float | None:
    """§6.2 "4-gram repetition" over token ids t_1..t_L with L >= 4: 1 - (distinct 4-grams) / (L - 3).
    None for L < 4 (such outputs are excluded). Called on the re-tokenized ids (§6.2 "Token ids")."""
    ids = list(token_ids)
    n = len(ids) - 3
    if n < 1:
        return None
    distinct = {tuple(ids[i:i + 4]) for i in range(n)}
    return 1.0 - len(distinct) / n


def gen_length(output_token_ids) -> int:
    """§6.2 "Length": the number of generated ids excluding a final stop token. A raw row's output_token_ids are
    vLLM's token_ids minus their last id iff finish_reason == "stop" and that id is a stop id or the EOS
    (generate.py, INTERFACES §5), so the length is their count, i.e. n_gen_tokens. A "length" output never ends in
    a stop id: vLLM 0.33.0 checks the EOS and stop ids before the length cap (vllm/v1/core/sched/utils.py
    check_stop), so a stop id drawn at the cap still finishes as "stop"."""
    return len(output_token_ids)


def load_marker_tokenizer(local_files_only: bool = False):
    """§6.2 "the pinned tokenizer": the pinned Qwen3-4B-Base tokenizer, checked (§3.2 step 3). Every group, Ref
    included, is re-tokenized with it, so reflection rate and repetition share one token unit with the teacher."""
    return C.load_tokenizer("base", local_files_only=local_files_only)


def marker_fields(output_text: str, output_token_ids, tok) -> dict:
    """The six per-row marker fields of a score row (§6.2, §11; INTERFACES §8.1), keys exactly C.MARKER_FIELDS
    in that order. `tok` must be the pinned base tokenizer (load_marker_tokenizer) for every group.

    Generated ids decide think closure and reasoning length; the decoded text, re-tokenized once, decides the
    reflection count's denominator and the 4-gram repetition (§6.2 "Token ids").
    Raises ValueError if the ids still end in the EOS 151643, a stop id of every group (§5.5), which generate.py
    must have removed (§6.2 "excluding a final stop token")."""
    ids = list(output_token_ids)
    if ids and ids[-1] == C.EOS_ID:
        raise ValueError(f"output_token_ids end in the stop token {C.EOS_ID}; generate.py must remove it (§6.2, §11)")
    retok = C.encode(tok, output_text)
    return {
        "think_closed": think_closed(ids),
        "n_reasoning_tokens": reasoning_tokens(ids),
        "n_reflection": n_reflection(output_text),
        "n_reflection_li": n_reflection_li(output_text),
        "n_retok_tokens": len(retok),
        "rep4": rep4(retok),
    }

# ---------------------------------------------------------------- aggregation (§6.2, §6.4, §7.8)


def per_output(row: dict) -> dict:
    """Every marker of one score row (or teacher pseudo-row), keys MARKERS + DESCRIPTIVE. None = undefined for
    this output, so it is left out of the means (reflection rate of an empty text, rep4 with L < 4, reasoning
    length without </think>). Booleans stay booleans; the means turn them into shares."""
    if row["finish_reason"] not in C.FINISH_REASONS:
        raise ValueError(f"finish_reason {row['finish_reason']!r} not in {C.FINISH_REASONS}")
    return {
        # score rows drop output_token_ids; n_gen_tokens = gen_length(output_token_ids), never recomputed (§8.1)
        "length": row["n_gen_tokens"],
        "reflection_rate": reflection_rate(row["n_reflection"], row["n_retok_tokens"]),
        "hit_limit": row["finish_reason"] == "length",
        "boxed": row["boxed"],
        "think_closed": row["think_closed"],
        "rep4": row["rep4"],
        "reasoning_length": row["n_reasoning_tokens"],
        "reflection_rate_li": reflection_rate(row["n_reflection_li"], row["n_retok_tokens"]),
    }


def _check_rows(rows: list[dict]) -> None:
    runs = {(r["run_id"], r.get("dataset")) for r in rows}
    if len(runs) > 1:
        raise ValueError(f"rows of more than one run or dataset: {sorted(runs, key=str)}")
    seen = set()
    for r in rows:
        key = (r["unique_id"], r["sample_idx"])
        if key in seen:
            raise ValueError(f"duplicate row {key}")
        seen.add(key)


def per_problem(rows: list[dict], marker: str, *, stop_only: bool, k: int | None) -> dict[str, float]:
    """unique_id -> the mean of `marker` over that problem's samples with sample_idx < k (all samples if k is None)
    that have a defined value; with stop_only, over its outputs with finish_reason == "stop" only.
    Problems with no such sample are omitted. Rows must come from one run and one dataset.

    §6.2: P3 markers (P3_MARKERS) use stop_only=True. stop_only=False on them is for exploratory use only
    (§7.9 "Accuracy against output length"). hit_limit with stop_only=True is refused: it would always be 0."""
    if marker not in MARKERS + DESCRIPTIVE:
        raise ValueError(f"unknown marker {marker!r}; one of {MARKERS + DESCRIPTIVE}")
    if stop_only and marker == "hit_limit":
        raise ValueError("hit_limit over stop outputs only is always 0; use stop_only=False")
    if k is not None and (not isinstance(k, int) or isinstance(k, bool) or k < 1):
        raise ValueError(f"k must be a positive int or None, got {k!r}")
    _check_rows(rows)
    values: dict[str, list[float]] = {}
    for r in rows:
        if k is not None and r["sample_idx"] >= k:
            continue
        if stop_only and r["finish_reason"] != "stop":
            continue
        v = per_output(r)[marker]
        if v is None:
            continue
        values.setdefault(r["unique_id"], []).append(float(v))
    # fsum: the mean does not depend on the order of the rows (part 0 then part 1, or a resumed file)
    return {u: math.fsum(vs) / len(vs) for u, vs in values.items()}


def run_value(per_problem_values: dict[str, float], ids=None) -> float:
    """The mean over problems of per_problem's output (§6.2: "then over problems"). With `ids`, over those
    problems only (e.g. MATH-250, §9.4 step 7); ids without a defined value are skipped, as per_problem omits them.
    Raises ValueError when no problem has a value."""
    vals = list(per_problem_values.values()) if ids is None else [per_problem_values[u] for u in ids
                                                                  if u in per_problem_values]
    if not vals:
        raise ValueError("no problem has a defined value for this marker")
    return math.fsum(vals) / len(vals)


def per_problem_vector(per_problem_values: dict[str, float], ids) -> list[float]:
    """per_problem's output as a list in the order of `ids` (e.g. dataset index order), NaN where a problem has
    no defined value. For the §7.2 bootstrap with one shared index matrix: a replicate's mean is the NaN-skipping
    mean over its resampled problems."""
    return [per_problem_values.get(u, math.nan) for u in ids]


def run_summary(rows: list[dict], *, k: int | None, ids=None) -> dict:
    """One run's markers as §6.2-§6.4 report them: the two P3 markers over stop outputs, with the run's hit-limit
    rate over all outputs next to them, then the descriptive markers over all outputs. Counts say how many outputs
    and problems each value rests on. think_closed is None for non-template groups (§6.2: template runs only)."""
    _check_rows(rows)
    keep = None if ids is None else set(ids)
    use = [r for r in rows if (k is None or r["sample_idx"] < k) and (keep is None or r["unique_id"] in keep)]
    if not use:
        raise ValueError("no rows to summarise")
    group = use[0].get("group")

    def value(marker: str, stop_only: bool) -> tuple[float | None, int]:
        pp = per_problem(use, marker, stop_only=stop_only, k=k)
        return (run_value(pp) if pp else None), len(pp)

    out = {"run_id": use[0]["run_id"], "group": group, "dataset": use[0].get("dataset"), "k": k,
           "n_outputs": len(use), "n_stop": sum(r["finish_reason"] == "stop" for r in use),
           "n_problems": len({r["unique_id"] for r in use})}
    for m in P3_MARKERS:
        out[m], out[f"n_problems_{m}"] = value(m, stop_only=True)
    out["hit_limit"], _ = value("hit_limit", stop_only=False)
    for m in ("boxed", "rep4"):
        out[m], out[f"n_problems_{m}"] = value(m, stop_only=False)
    if group in TEMPLATE_GROUPS:
        out["think_closed"], _ = value("think_closed", stop_only=False)
    else:
        out["think_closed"] = None
    # descriptive, next to length: reasoning length over the same stop outputs, where </think> was generated
    out["reasoning_length"], out["n_problems_reasoning_length"] = value("reasoning_length", stop_only=True)
    # descriptive, next to the reflection rate: Li et al.'s keyword bank, on the same stop outputs (§6.2)
    out["reflection_rate_li"], out["n_problems_reflection_rate_li"] = value("reflection_rate_li", stop_only=True)
    return out

# ---------------------------------------------------------------- teacher reference values (§6.3)


def teacher_target(row: dict) -> str:
    """§6.3: reasoning + "\\n</think>\\n\\n" + content, without EOS (Appendix A.1 target, training's own builder)."""
    return C.T.train_text(row["problem"], row["reasoning_content"], row["content"])[1]


def teacher_boxed(target: str) -> bool:
    """§6.2 "Boxed-answer rate" for a teacher target: §5.6 steps 1-2 by eval/extract.py, the code that fills the
    students' `boxed` field. A target has the shape of a template-run output (A.1), so it is extracted as the
    "student" group: the region after the last </think>, then the last brace-balanced \\boxed{} (prep's matcher)."""
    from eval import extract as X        # imported here so the per-row marker code does not depend on it
    return X.extract(target, "student").boxed


def teacher_pseudo_row(row: dict, tok, index: int) -> dict:
    """A training row as a score-shaped row, so the students' code runs on it unchanged (§6.3 "the same code"):
    one complete output (finish_reason "stop") per problem, sample 0."""
    target = teacher_target(row)
    ids = C.encode(tok, target)
    return {"run_id": "teacher", "dataset": "teacher", "unique_id": row["uuid"], "index": index, "sample_idx": 0,
            "finish_reason": "stop", "n_gen_tokens": gen_length(ids), "boxed": teacher_boxed(target),
            **marker_fields(target, ids, tok)}


def teacher_values(rows: list[dict], tok) -> tuple[dict, dict]:
    """§6.3 values over training rows: (the contracted dict {length, reflection_rate, rep4, boxed, think_closed, n},
    a descriptive dict {reasoning_length, reflection_rate_li}). Same per_problem / run_value code as the students;
    the P3 markers use stop outputs, which every teacher target is."""
    pseudo = [teacher_pseudo_row(r, tok, i) for i, r in enumerate(rows)]
    main = {m: run_value(per_problem(pseudo, m, stop_only=m in P3_MARKERS, k=None)) for m in TEACHER_KEYS}
    main["n"] = len(pseudo)
    # one output per problem, so the plain mean over rows is "per problem, then over problems"
    extra = {m: run_value(per_problem(pseudo, m, stop_only=True, k=None)) for m in DESCRIPTIVE}
    return main, extra


def _checked_rows(path: Path, key: str, hashes_path: Path) -> tuple[list[dict], dict]:
    """Rows of a training-format file, after checking its sha256 and row count against hashes.json["files"][key]."""
    entry = C.load_hashes(hashes_path).get("files", {}).get(key)
    if not entry:
        raise ValueError(f"no files[{key!r}] entry in {hashes_path}")
    got = C.sha256_file(path)
    if got != entry["sha256"]:
        raise ValueError(f"{path}: sha256 {got} != {hashes_path} files[{key!r}] {entry['sha256']}")
    rows = C.T.load_rows(path)
    if len(rows) != entry["rows"]:
        raise ValueError(f"{path}: {len(rows)} rows, {hashes_path} says {entry['rows']}")
    return rows, {"path": key, "sha256": got, "rows": len(rows)}


def teacher_report(train: Path, dev: Path, hashes_path: Path, tok, eval_commit: str | None) -> dict:
    """The teacher_markers.json object (INTERFACES §8.3): per set the §6.3 values, plus sources, tokenizer and
    commit. The secondary keyword variant and reasoning length sit under "descriptive", outside the contracted
    per-set dicts."""
    import transformers
    out = {"sources": {}, "descriptive": {"li_keywords": list(LI_KEYWORDS), "li_pattern": LI_PATTERN,
                                          "r1_pattern": R1_PATTERN},
           "tokenizer": f"{C.BASE_MODEL}@{C.BASE_REVISION}", "transformers": transformers.__version__,
           "eval_commit": eval_commit}
    for label, path, folder in ((Path(train).stem, Path(train), "train"), ("dev", Path(dev), "dev")):
        rows, src = _checked_rows(path, f"data/{folder}/{path.name}", hashes_path)
        out[label], out["descriptive"][label] = teacher_values(rows, tok)
        out["sources"][label] = src
    return out

# ---------------------------------------------------------------- CLI


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("teacher", help="§6.3 teacher reference values -> results/summary/teacher_markers.json")
    t.add_argument("--data-root", type=Path, default=C.DATA)
    t.add_argument("--train", type=Path, help="default: <data-root>/train/N1k.jsonl (the 1,000 clean N1k targets)")
    t.add_argument("--dev", type=Path, help="default: <data-root>/dev/DEV.jsonl (the 200 DEV teacher solutions)")
    t.add_argument("--hashes", type=Path, default=C.HASHES)
    t.add_argument("--out", type=Path, default=C.summary_dir() / "teacher_markers.json")
    t.add_argument("--eval-commit", help="default: git HEAD of this checkout")
    t.add_argument("--local-files-only", action="store_true", help="load the pinned tokenizer from the HF cache only")
    a = ap.parse_args(argv)

    train = a.train or Path(a.data_root) / "train" / "N1k.jsonl"
    dev = a.dev or Path(a.data_root) / "dev" / "DEV.jsonl"
    try:
        tok = load_marker_tokenizer(local_files_only=a.local_files_only)
        report = teacher_report(train, dev, a.hashes, tok, a.eval_commit or C.git_commit())
    except ValueError as e:
        sys.exit(str(e))
    C.write_json(a.out, report)
    for label in report["sources"]:
        vals = ", ".join(f"{m} {report[label][m]:.4f}" for m in TEACHER_KEYS)
        print(f"{label} (n = {report[label]['n']}): {vals}")
    print(f"wrote {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
