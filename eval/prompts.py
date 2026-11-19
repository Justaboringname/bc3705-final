#!/usr/bin/env python
"""Prompt token ids and prompt_sha256 for every group (protocol §5.2, Appendix A).

  python eval/prompts.py hashes --dataset math500            # per-group prompt hashes + longest prompts (JSON)
  python eval/prompts.py hashes --dataset dev --write-hashes manifests/hashes.json
  python eval/prompts.py hashes --dataset n3k --write-hashes manifests/hashes.json   # B0 only (change 25)
                                                             # also store them under eval_files["prompt_ids"]
  python eval/prompts.py show --dataset dev --group B0 --index 0 --sample 1

Groups:
  B0       Appendix A.2: data/exemplars/b0_prefix_E{j mod 4}.txt + the test block, ending in "Solution:\\n".
           The prefix files already end in the "\\n\\n" separator (prep/materialize.py::b0_prefix).
  B0z, student
           Appendix A.1, built by training/train_common.py::train_text, the same code as training, so the
           ids end in [151667, 198] and equal the prompt part of encode_example (§5.2 "byte-identical").
  B0m      Appendix A.3: read from data/eval/b0m_prompts_<dataset>.jsonl (written by eval/render_b0m.py).
  Ref      Appendix A.4: the pinned Qwen/Qwen3-4B chat template, enable_thinking=True, tokenized with
           the pinned Qwen3-4B tokenizer.

Every prompt is turned into ids by common.encode (`tok(text, add_special_tokens=False)["input_ids"]`), with the
pinned base tokenizer for every group but Ref (§5.2 "Token ids, not strings"). prompt_sha256 hashes the id list.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

B0M_META = {"lm_eval_version": "0.4.13", "task": "minerva_math500", "task_version": "3.1", "num_fewshot": 4}
B0M_ROW_KEYS = ("index", "unique_id", "prompt", *B0M_META)

# ---------------------------------------------------------------- prompt text (Appendix A)


def a1_prompt_text(problem: str) -> str:
    """Appendix A.1 prompt for B0z and every trained run: training/train_common.py::train_text, prompt part."""
    return C.T.train_text(problem, "", "")[0]


def b0_test_block(problem: str) -> str:
    """Appendix A.2 test block: the exemplar block format with nothing after "Solution:\\n"."""
    return f"Problem:\n{problem}{C.INSTR}\n\nSolution:\n"


def b0_prompt_text(problem: str, prefix: str) -> str:
    """Appendix A.2: four exemplar blocks (the prefix file, which ends in "\\n\\n") then the test block."""
    return prefix + b0_test_block(problem)


def ref_messages(problem: str) -> list[dict]:
    """Appendix A.4: the user message is the problem plus the instruction line."""
    return [{"role": "user", "content": problem + C.INSTR}]


def ref_prompt_text(problem: str, ref_tok) -> str:
    """Appendix A.4, exactly: apply_chat_template(..., tokenize=False, add_generation_prompt=True,
    enable_thinking=True) on the pinned Qwen3-4B tokenizer. Needs jinja2."""
    return ref_tok.apply_chat_template(ref_messages(problem), tokenize=False, add_generation_prompt=True,
                                       enable_thinking=True)

# ---------------------------------------------------------------- inputs


def load_b0_prefixes(data_root: Path = C.DATA, hashes_path: Path = C.HASHES) -> dict[int, str]:
    """The four B0 prefixes, read as bytes, checked against manifests/hashes.json, decoded as UTF-8 (§3.6)."""
    want = C.load_hashes(hashes_path)["files"]
    out = {}
    for e in range(C.P.EXEMPLAR_SETS):
        rel = f"data/exemplars/b0_prefix_E{e}.txt"
        raw = (Path(data_root) / "exemplars" / f"b0_prefix_E{e}.txt").read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        if got != want[rel]["sha256"]:
            raise ValueError(f"{rel}: sha256 {got} != manifests/hashes.json {want[rel]['sha256']}")
        text = raw.decode("utf-8")
        if not (text.startswith("Problem:\n") and text.endswith("\n\n")):
            raise ValueError(f"{rel}: not an Appendix A.2 prefix")
        out[e] = text
    return out


def load_b0m_prompts(dataset: str, problems: list[C.Problem], data_root: Path = C.DATA,
                     hashes_path: Path = C.HASHES, require_hash: bool = True) -> dict[str, str]:
    """Rendered B0m prompts by unique_id. The file must cover `problems` in dataset order, with the lm-eval
    metadata of §4.1, every prompt starting "Problem:\\n" and ending "Solution:". With require_hash, its sha256
    must equal manifests/hashes.json["eval_files"][<key>]["sha256"]."""
    path = C.b0m_prompts_path(dataset, data_root)
    if require_hash:
        entry = C.eval_files(hashes_path).get(C.b0m_hash_key(dataset))
        if not entry:
            raise ValueError(f"no eval_files entry {C.b0m_hash_key(dataset)!r} in {hashes_path}; render B0m first")
        got = C.sha256_file(path)
        if got != entry["sha256"]:
            raise ValueError(f"{path}: sha256 {got} != hashes.json {entry['sha256']}")
    rows = C.read_jsonl(path)
    if [r.get("unique_id") for r in rows] != [p.unique_id for p in problems]:
        raise ValueError(f"{path}: unique_ids differ from the {dataset} file order")
    out = {}
    for r, p in zip(rows, problems):
        if tuple(r) != B0M_ROW_KEYS or r["index"] != p.index:
            raise ValueError(f"{path} row {p.index}: keys {tuple(r)} / index {r.get('index')}, expected {B0M_ROW_KEYS}")
        if any(r[k] != v for k, v in B0M_META.items()):
            raise ValueError(f"{path} row {p.index}: rendered with {[r[k] for k in B0M_META]}, expected {B0M_META}")
        if not (r["prompt"].startswith("Problem:\n") and r["prompt"].endswith("Solution:")):
            raise ValueError(f"{path} row {p.index}: not an Appendix A.3 prompt")
        out[p.unique_id] = r["prompt"]
    return out

# ---------------------------------------------------------------- prompts


@dataclass(frozen=True)
class Prompt:
    token_ids: tuple[int, ...]     # pass as TokensPrompt(prompt_token_ids=list(token_ids)) (§5.2)
    sha256: str                    # C.prompt_sha256(token_ids), the row's prompt_sha256
    exemplar_set: int | None       # B0 only: j mod 4
    text: str


@dataclass
class PromptContext:
    """Everything build_prompt needs for one dataset. Build it with make_context."""
    dataset: str
    base_tok: object | None = None
    ref_tok: object | None = None
    b0_prefixes: dict[int, str] | None = None
    b0m: dict[str, str] | None = None
    _cache: dict = field(default_factory=dict, repr=False)


def make_context(groups, dataset: str, problems: list[C.Problem], *, data_root: Path = C.DATA,
                 hashes_path: Path = C.HASHES, base_tok=None, ref_tok=None,
                 require_b0m_hash: bool = True) -> PromptContext:
    """Load what the groups need: tokenizers (pinned and checked unless passed in), B0 prefixes, B0m prompts."""
    groups = set(groups)
    for g in groups:
        C._check_group(g)
    ctx = PromptContext(dataset)
    if groups - {"Ref"}:
        ctx.base_tok = base_tok if base_tok is not None else C.load_tokenizer("base")
    if "Ref" in groups:
        ctx.ref_tok = ref_tok if ref_tok is not None else C.load_tokenizer("ref")
    if "B0" in groups:
        ctx.b0_prefixes = load_b0_prefixes(data_root, hashes_path)
    if "B0m" in groups:
        ctx.b0m = load_b0m_prompts(dataset, problems, data_root, hashes_path, require_b0m_hash)
    return ctx


def build_prompt(group: str, problem: C.Problem, sample_idx: int, ctx: PromptContext) -> Prompt:
    """The prompt of sample j of a problem for a group (§5.2). Only B0 depends on j (exemplar set j mod 4)."""
    C._check_group(group)
    if problem.dataset != ctx.dataset:
        raise ValueError(f"problem from {problem.dataset}, context for {ctx.dataset}")
    e = C.exemplar_set(group, sample_idx)
    builder = "A1" if group in ("B0z", "student") else group
    key = (builder, problem.unique_id, e)
    if key not in ctx._cache:
        if builder == "A1":
            text, tok = a1_prompt_text(problem.problem), ctx.base_tok
        elif builder == "B0":
            text, tok = b0_prompt_text(problem.problem, ctx.b0_prefixes[e]), ctx.base_tok
        elif builder == "B0m":
            text, tok = ctx.b0m[problem.unique_id], ctx.base_tok
        else:
            text, tok = ref_prompt_text(problem.problem, ctx.ref_tok), ctx.ref_tok
        if tok is None:
            raise ValueError(f"context has no tokenizer for {group}")
        ids = tuple(C.encode(tok, text))
        if builder == "A1" and list(ids[-2:]) != C.THINK_OPEN_IDS:
            raise ValueError(f"{problem.unique_id}: A.1 prompt does not end in <think>\\n ids")
        ctx._cache[key] = Prompt(ids, C.prompt_sha256(ids), e, text)
    return ctx._cache[key]


def hash_keys(group: str) -> list[str]:
    """Keys of the per-group prompt hashes: B0/E0..B0/E3, B0z (students share it), B0m, Ref."""
    if group == "B0":
        return [f"B0/E{e}" for e in range(C.P.EXEMPLAR_SETS)]
    return ["B0z" if group == "student" else group]


def group_hashes(problems: list[C.Problem], ctx: PromptContext, groups) -> dict[str, str]:
    """§5.12 item 3: one hash per group (per exemplar set for B0) over all problems of the dataset, in order."""
    out = {}
    for g in groups:
        for key in hash_keys(g):
            j = int(key[-1]) if g == "B0" else 0          # sample j = e gives exemplar set E(e)
            out[key] = C.group_prompt_hash(build_prompt(g, p, j, ctx).sha256 for p in problems)
    return out


def longest_prompt(group: str, problems: list[C.Problem], ctx: PromptContext, samples=range(4)) -> tuple[int, str]:
    """(token count, unique_id) of the longest prompt of a group over the problems and the given samples
    (for B0, the exemplar sets j mod 4 of those samples). For the §5.3 max_model_len assertion."""
    js = sorted({C.exemplar_set(group, j) or 0 for j in samples}) if group == "B0" else [0]
    best = (-1, "")
    for p in problems:
        for j in js:
            best = max(best, (len(build_prompt(group, p, j, ctx).token_ids), p.unique_id))
    return best


def check_prompt_hashes(problems: list[C.Problem], ctx: PromptContext, groups,
                        hashes_path: Path = C.HASHES) -> list[str]:
    """§5.12 item 3 at the start of a session: recomputed group hashes vs hashes.json eval_files["prompt_ids"].
    Returns a list of problems (empty = all equal)."""
    want = (C.eval_files(hashes_path).get("prompt_ids") or {}).get(ctx.dataset) or {}
    errs = []
    for key, got in group_hashes(problems, ctx, groups).items():
        if key not in want:
            errs.append(f"{ctx.dataset} {key}: no committed prompt hash")
        elif want[key] != got:
            errs.append(f"{ctx.dataset} {key}: prompt hash {got[:16]}… != committed {want[key][:16]}…")
    return errs

# ---------------------------------------------------------------- CLI


def _summary(dataset: str, groups, data_root: Path, hashes_path: Path) -> dict:
    if "Ref" in groups:
        import importlib.util
        if importlib.util.find_spec("jinja2") is None:
            sys.exit("Ref prompts need jinja2 for the Qwen3 chat template (the vLLM env has it; the prep venv does not). "
                     "Pass --groups without Ref, or run in an env with jinja2.")
    problems = C.load_problems(dataset, data_root, hashes_path)
    ctx = make_context(groups, dataset, problems, data_root=data_root, hashes_path=hashes_path)
    longest = {g: longest_prompt(g, problems, ctx) for g in groups}
    import transformers
    return {
        "dataset": dataset,
        "prompt_ids": group_hashes(problems, ctx, groups),
        "longest_prompt_tokens": {g: {"tokens": n, "unique_id": u} for g, (n, u) in longest.items()},
        "max_model_len": {g: C.max_model_len(g, longest[g][0]) for g in groups},
        "tokenizers": {"base": f"{C.BASE_MODEL}@{C.BASE_REVISION}", "ref": f"{C.REF_MODEL}@{C.REF_REVISION}"},
        "transformers": transformers.__version__,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hashes", help="per-group prompt hashes, longest prompts and max_model_len")
    h.add_argument("--dataset", choices=C.DATASETS, required=True)
    h.add_argument("--groups", nargs="+", choices=["B0", "B0z", "B0m", "Ref"])
    h.add_argument("--write-hashes", type=Path, help="store the hashes in this hashes.json under eval_files")
    s = sub.add_parser("show", help="print one prompt")
    s.add_argument("--dataset", choices=C.DATASETS, required=True)
    s.add_argument("--group", choices=C.GROUPS, required=True)
    s.add_argument("--index", type=int, default=0)
    s.add_argument("--sample", type=int, default=0)
    for p in (h, s):
        p.add_argument("--data-root", type=Path, default=C.DATA)
        p.add_argument("--hashes", type=Path, default=C.HASHES)
    a = ap.parse_args(argv)

    if a.cmd == "hashes":
        if a.dataset == C.SELECTION_DATASET:        # the selection pass uses the B0 prompt only (change 25)
            groups = a.groups or ["B0"]
        else:
            groups = a.groups or (["B0", "B0z", "Ref"] + (["B0m"] if C.b0m_prompts_path(a.dataset, a.data_root).exists() else []))
        out = _summary(a.dataset, groups, a.data_root, a.hashes)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        if a.write_hashes:
            pid = dict(C.eval_files(a.write_hashes).get("prompt_ids") or {})
            pid[a.dataset] = {**(pid.get(a.dataset) or {}), **out["prompt_ids"]}
            pid["tokenizers"], pid["transformers"] = out["tokenizers"], out["transformers"]
            C.update_eval_files(a.write_hashes, "prompt_ids", pid)
            print(f"wrote eval_files['prompt_ids'][{a.dataset!r}] to {a.write_hashes}", file=sys.stderr)
    else:
        problems = C.load_problems(a.dataset, a.data_root, a.hashes)
        ctx = make_context([a.group], a.dataset, problems, data_root=a.data_root, hashes_path=a.hashes)
        pr = build_prompt(a.group, problems[a.index], a.sample, ctx)
        print(pr.text, end="")
        print(f"\n---\n{len(pr.token_ids)} tokens, prompt_sha256 {pr.sha256}, exemplar_set {pr.exemplar_set}",
              file=sys.stderr)


if __name__ == "__main__":
    main()
