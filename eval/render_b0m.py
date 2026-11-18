#!/usr/bin/env python
"""Render the B0m prompts (Minerva 4-shot) once, on the Mac (protocol §4.1, §5.2, Appendix A.3).

  python eval/render_b0m.py                                       # MATH-500 -> data/eval/b0m_prompts_math500.jsonl
  python eval/render_b0m.py --write-hashes manifests/hashes.json  # also store the entry under eval_files
  python eval/render_b0m.py --dataset dev                         # optional DEV rendering, for harness debugging
  python eval/render_b0m.py --count-tokens                        # prep env: token counts of the rendered file

Two environments, because lm-eval is never installed in the Kaggle env and is not in the prep lock (§4.1):
  render          needs lm-eval[math]==0.4.13 (a side env). It does not import transformers.
  --count-tokens  needs transformers and the pinned base tokenizer (the prep env). It does not import lm-eval.

What the render does (contract: eval/INTERFACES.md section 4.3):
  1. Checks lm-eval 0.4.13, task minerva_math500, task version 3.1.
  2. Builds every doc from OUR pinned file (sha256 checked), passed through the task's own process_docs, never
     from lm-eval's download of the dataset. For MATH-500 it first asserts that lm-eval's task.test_docs() has the
     same 500 problem strings in the same order (Protocol question 18).
  3. prompt = task.fewshot_context(doc=doc, num_fewshot=4) for each problem, in file order.
  4. Writes one row per problem with C.write_jsonl and prints the hashes.json eval_files entry as the last line
     of stdout. Everything else (lm-eval's own messages included) goes to stderr.
Only with --write-hashes PATH does it change hashes.json (C.update_eval_files, eval_files only).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import prompts as PR  # noqa: E402

LM_EVAL_VERSION = PR.B0M_META["lm_eval_version"]    # 0.4.13 (§4.1)
TASK = PR.B0M_META["task"]                          # minerva_math500
TASK_VERSION = PR.B0M_META["task_version"]          # 3.1
NUM_FEWSHOT = PR.B0M_META["num_fewshot"]            # 4
DOC0_TOKENS = 690                                   # §5.2: MATH-500 doc 0, Qwen3-4B-Base tokenizer [T]

# ---------------------------------------------------------------- lm-eval task


def check_task(task, lm_eval_version: str) -> None:
    """Step 1: the exact lm-eval release, task and task version of §4.1 (scores and prompts changed in v3.1)."""
    if lm_eval_version != LM_EVAL_VERSION:
        raise ValueError(f"lm-eval {lm_eval_version} installed; §4.1 pins lm-eval[math]=={LM_EVAL_VERSION}")
    name = getattr(task, "task_name", None) or getattr(getattr(task, "config", None), "task", None)
    if name != TASK:
        raise ValueError(f"task {name!r}, expected {TASK!r}")
    if str(getattr(task, "VERSION", None)) != TASK_VERSION:
        raise ValueError(f"{TASK} version {getattr(task, 'VERSION', None)!r}, expected {TASK_VERSION} (§4.1)")


def load_task():
    """The minerva_math500 task object of the installed lm-eval (TaskManager.load, the 0.4.13 API;
    get_task_dict is deprecated there). Building the task downloads MATH-500 at lm-eval's default revision,
    which only the cross-check of step 2 reads."""
    import lm_eval
    from lm_eval.tasks import TaskManager
    with contextlib.redirect_stdout(sys.stderr):
        task = TaskManager().load(TASK)["tasks"][TASK]
    check_task(task, lm_eval.__version__)
    return task

# ---------------------------------------------------------------- docs from the pinned rows


def pinned_rows(dataset: str, data_root: Path = C.DATA, hashes_path: Path = C.HASHES) -> tuple[list[C.Problem], list[dict]]:
    """The problems of `dataset` (sha256 checked by C.load_problems) and, aligned with them, the raw rows that
    become lm-eval docs. MATH-500: the pinned test.jsonl rows as they are. DEV (optional, harness debugging only):
    the problem with its chosen write-up as `solution`, the field Minerva's process_docs reads."""
    problems = C.load_problems(dataset, data_root, hashes_path)
    if dataset == "math500":
        rows = C.read_jsonl(C.data_file(dataset, data_root))
    else:
        rows = [{"problem": p.problem, "solution": p.content, "answer": p.answer} for p in problems]
    if [r["problem"] for r in rows] != [p.problem for p in problems]:
        raise ValueError(f"{dataset}: raw rows and problems are not aligned")
    return problems, rows


def make_docs(task, rows: list[dict]) -> list[dict]:
    """Step 2: our rows through the task's own process_docs, so each doc has exactly the fields lm-eval's
    test_docs() would give it. Without a process_docs the rows are the docs."""
    proc = getattr(getattr(task, "config", None), "process_docs", None)
    if proc is None:
        return [dict(r) for r in rows]
    import datasets
    return [dict(d) for d in proc(datasets.Dataset.from_list(rows))]


def check_same_problems(lm_eval_problems: list[str], problems: list[C.Problem]) -> None:
    """Step 2, Protocol question 18: lm-eval's own test_docs() must list the same problem strings, in the same
    order, as our pinned file. Then "lm-eval's prompt" and "our pinned rows" cannot silently differ."""
    ours = [p.problem for p in problems]
    if len(lm_eval_problems) != len(ours):
        raise ValueError(f"lm-eval test_docs() has {len(lm_eval_problems)} problems, the pinned file {len(ours)}")
    for i, (a, b) in enumerate(zip(lm_eval_problems, ours)):
        if a != b:
            raise ValueError(f"problem {i} differs between lm-eval's test_docs() and the pinned file "
                             f"({problems[i].unique_id})")

# ---------------------------------------------------------------- rendering


def render_prompt(task, doc: dict) -> str:
    """Step 3: task.fewshot_context(doc, num_fewshot=4), keywords only. Appendix A.3: four fixed Minerva blocks,
    then "Problem:\\n{problem}\\n\\nSolution:", with nothing after the colon."""
    with contextlib.redirect_stdout(sys.stderr):      # keep any lm-eval message off stdout (the entry goes there)
        prompt = task.fewshot_context(doc=doc, num_fewshot=NUM_FEWSHOT)
    if not isinstance(prompt, str):
        raise ValueError(f"fewshot_context returned {type(prompt).__name__}, expected str")
    if not (prompt.startswith("Problem:\n") and prompt.endswith("Solution:")):
        raise ValueError(f"not an Appendix A.3 prompt: {prompt[:40]!r} ... {prompt[-40:]!r}")
    return prompt


def render_rows(task, problems: list[C.Problem], docs: list[dict]) -> list[dict]:
    """One row per problem in file order, with keys in the order of PR.B0M_ROW_KEYS (INTERFACES.md section 4.3)."""
    if len(docs) != len(problems):
        raise ValueError(f"{len(docs)} docs for {len(problems)} problems")
    rows = []
    for p, d in zip(problems, docs):
        if d.get("problem") != p.problem:
            raise ValueError(f"doc {p.index} is not problem {p.unique_id}")
        rows.append({"index": p.index, "unique_id": p.unique_id, "prompt": render_prompt(task, d), **PR.B0M_META})
    return rows


def hash_entry(path: Path, n_rows: int) -> dict:
    """The manifests/hashes.json eval_files entry of the rendered file (INTERFACES.md section 11)."""
    return {"sha256": C.sha256_file(path), "rows": n_rows, "lm_eval_version": LM_EVAL_VERSION, "task": TASK,
            "task_version": TASK_VERSION}


def check_out_path(out: Path, dataset: str) -> Path:
    """The file must sit at <root>/eval/b0m_prompts_<dataset>.jsonl, the layout prompts.py reads
    (C.b0m_prompts_path) and the name the hashes.json key uses. Returns <root>."""
    out = Path(out)
    if out.name != Path(C.b0m_hash_key(dataset)).name or out.parent.name != "eval":
        raise ValueError(f"--out must end in eval/{Path(C.b0m_hash_key(dataset)).name}, got {out}")
    return out.parent.parent


def write_rendered(rows: list[dict], out: Path, problems: list[C.Problem], dataset: str,
                   overwrite: bool = False) -> dict:
    """Step 4: write the file, read it back through the consumer (PR.load_b0m_prompts) and return its entry."""
    root = check_out_path(out, dataset)
    if Path(out).exists() and not overwrite:
        raise ValueError(f"{out} exists; its sha256 may already be committed. Pass --overwrite to replace it")
    C.write_jsonl(out, rows)
    back = PR.load_b0m_prompts(dataset, problems, root, require_hash=False)
    if list(back.values()) != [r["prompt"] for r in rows]:
        raise ValueError(f"{out}: read-back differs from what was written")
    return hash_entry(Path(out), len(rows))

# ---------------------------------------------------------------- token counts (prep env)


def token_report(prompts: dict[str, str], tok, dataset: str) -> dict:
    """Prompt lengths with the pinned base tokenizer (C.encode, as prompts.py tokenizes B0m). MATH-500 doc 0 must
    be 690 tokens (§5.2); the longest prompt + 8,192 must fit max_model_len 12,288 (§5.3, C.max_model_len)."""
    lengths = {u: len(C.encode(tok, text)) for u, text in prompts.items()}
    first = next(iter(lengths))
    longest = max(lengths, key=lambda u: (lengths[u], u))
    rep = {"dataset": dataset, "n": len(lengths), "doc0_unique_id": first, "doc0_tokens": lengths[first],
           "longest_tokens": lengths[longest], "longest_unique_id": longest,
           "max_model_len": C.max_model_len("B0m", lengths[longest])}
    if dataset == "math500" and lengths[first] != DOC0_TOKENS:
        raise ValueError(f"MATH-500 doc 0 is {lengths[first]} tokens; §5.2 says {DOC0_TOKENS}: the rendering differs "
                         "from the research notes")
    return rep

# ---------------------------------------------------------------- CLI


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=C.DATASETS, default="math500")
    ap.add_argument("--out", type=Path, help="default: data/eval/b0m_prompts_<dataset>.jsonl")
    ap.add_argument("--write-hashes", type=Path, help="store the entry in this hashes.json under eval_files")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing rendered file")
    ap.add_argument("--count-tokens", action="store_true",
                    help="do not render: report token counts of the rendered file (prep env, pinned tokenizer)")
    ap.add_argument("--data-root", type=Path, default=C.DATA)
    ap.add_argument("--hashes", type=Path, default=C.HASHES)
    a = ap.parse_args(argv)
    out = a.out or C.b0m_prompts_path(a.dataset, a.data_root)
    try:
        if a.count_tokens:
            problems = C.load_problems(a.dataset, a.data_root, a.hashes)
            prompts = PR.load_b0m_prompts(a.dataset, problems, check_out_path(out, a.dataset), require_hash=False)
            print(json.dumps(token_report(prompts, C.load_tokenizer("base"), a.dataset), indent=2))
            return
        check_out_path(out, a.dataset)
        problems, raw = pinned_rows(a.dataset, a.data_root, a.hashes)
        task = load_task()
        if a.dataset == "math500":
            with contextlib.redirect_stdout(sys.stderr):
                check_same_problems([d["problem"] for d in task.test_docs()], problems)
        rows = render_rows(task, problems, make_docs(task, raw))
        entry = write_rendered(rows, out, problems, a.dataset, a.overwrite)
    except ValueError as e:
        sys.exit(f"render_b0m: {e}")
    key = C.b0m_hash_key(a.dataset)
    print(f"wrote {len(rows)} prompts to {out}", file=sys.stderr)
    if a.write_hashes:
        C.update_eval_files(a.write_hashes, key, entry)
        print(f"stored eval_files[{key!r}] in {a.write_hashes}", file=sys.stderr)
    print(json.dumps({key: entry}, ensure_ascii=False))


if __name__ == "__main__":
    main()
