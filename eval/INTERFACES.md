# Evaluation line: interface contract

_Last updated: 2026-11-18_

This file is the contract between the foundation (`eval/common.py`, `eval/prompts.py`, done) and the five builders who work in parallel on top of it. The protocol is `docs/protocol-distillation.md`. Where this file and the protocol differ, the protocol wins: report the conflict and do not change either file yourself. "§" means a protocol section.

Hard rules for every builder, the same as for the foundation:
- Write only to your own files (table in section 1).
- Never write under `~/Projects`. `data/` in this worktree is a symlink into it, so every default path under `data/` is read-only for you. Tests use `tmp_path`.
- No git commit, checkout, stash, reset or push. No `rm -rf`. Do not kill processes.
- Never run a model, never download weights, never generate on or score MATH-500. Tests use toy strings, DEV rows and synthetic scores.
- Python: the prep env (`~/venvs/bc3705-prep`, see `prep/README.md`). Never `pip install` into it.
- vLLM, torch, PEFT, Math-Verify and lm-eval are imported inside the function that needs them, never at module level.

## 1. Modules and owners

| Owner | Files |
|---|---|
| foundation (done) | `eval/__init__.py`, `eval/common.py`, `eval/prompts.py`, `eval/tests/test_common.py`, `eval/tests/test_prompts.py`, `eval/requirements-eval.txt`, `analysis/__init__.py`, `analysis/tests/` (folder), this file |
| extract-score builder | `eval/extract.py`, `eval/score.py`, `eval/grader_audit.py`, `eval/tests/test_extract.py`, `eval/tests/test_score.py` |
| markers builder | `eval/markers.py`, `eval/tests/test_markers.py` |
| generate builder | `eval/generate.py`, `eval/engines.py`, `eval/k_rule.py`, `eval/measure_r.py`, `eval/kaggle/` (day-1 check and run scripts), `eval/tests/test_generate.py` |
| stats builder | `analysis/stats.py`, `analysis/tests/test_stats.py` |
| aux builder | `eval/render_b0m.py`, `eval/logprob_ref.py`, `eval/logprob_vllm.py`, `eval/compare_logprobs.py`, `eval/make_random_adapter.py`, `eval/tests/test_aux.py`, `eval/README.md` |

Never edit another owner's file. If you need something from `common.py` or `prompts.py` that is not there, write it as a private helper in your own module and list it in your report.

### Who computes which per-row field

| Field(s) | Defined in | Written by |
|---|---|---|
| every raw field (section 5) | `eval/generate.py` | `eval/generate.py` |
| `extracted_answer`, `gold_answer`, `parse_status`, `correct`, `correct_strict`, `boxed`, `score_commit` | `eval/extract.py` (extraction, parse status), `eval/score.py` (verify) | `eval/score.py` |
| `think_closed`, `n_reasoning_tokens`, `n_reflection`, `n_retok_tokens`, `rep4` | `eval/markers.py::marker_fields` | `eval/score.py`, which calls `markers.marker_fields` once per row |

`generate.py` never computes a marker or a score. `markers.py` never reads raw files or writes score files. `score.py` never re-implements a marker. `analysis/stats.py` reads only `results/scores/`, `results/summary/teacher_markers.json` and `manifests/hard_stats.json` (§11 step 4; section 15).

## 2. Conventions

**Imports.** `eval/` and `analysis/` are packages. Every script and test starts with these lines:

```python
ROOT = Path(__file__).resolve().parents[1]          # parents[2] in eval/tests/ and analysis/tests/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C                         # analysis: also `from eval import markers as M` etc.
```

- Never write a bare `import common`: `prep/common.py` has the same module name.
- `common.py` loads `training/train_common.py` as `C.T` and `prep/common.py` as `C.P`, by file path under unique module names. Use `C.T.train_text`, `C.T.encode_example`, `C.P.wrap_gold` and `C.P.last_boxed_span` from there; do not copy them.
- Scripts run from the repo root, e.g. `python eval/score.py ...`.

**Tests.** The suite runs as `python -m pytest -q eval/tests analysis/tests`, and also together with `prep/tests` and `training/tests`.
- Test files have no `__init__.py`, so basenames must be unique across `eval/tests` and `analysis/tests`.
- A test that needs the pinned tokenizer skips when it cannot load (see `test_prompts.py::_tok`).
- A test that needs `data/` skips when the folder is absent.
- Ref prompts need jinja2. Use `pytest.importorskip("jinja2")`, because the prep venv does not have it.

**Style.** Plain Python 3.11, type hints, small pure functions. Docstrings cite protocol sections ("§5.6 step 2"). Plain English comments. CLIs use argparse. Every path is a flag whose default is the protocol path.

**Errors.** Library functions raise `ValueError`. A CLI turns that into `sys.exit(message)`. A guard failure is never a warning.

## 3. Paths

All paths are relative to the repo root. Each CLI takes `--data-root` (default `data`), `--results-root` (default `results`) and `--hashes` (default `manifests/hashes.json`) where relevant.

| Path | What | Written by |
|---|---|---|
| `data/raw/math500-test.jsonl` | MATH-500, sha256 pinned in §3.1 | prep (read-only) |
| `data/dev/DEV.jsonl` | DEV, sha256 in `hashes.json` `files` | prep (read-only) |
| `data/exemplars/b0_prefix_E{0..3}.txt` | B0 prefixes, sha256 in `hashes.json` `files` | prep (read-only) |
| `data/eval/b0m_prompts_math500.jsonl` | the 500 rendered B0m prompts (section 4.3) | `render_b0m.py` (Mac) |
| `data/eval/b0m_prompts_dev.jsonl` | optional DEV rendering, for harness debugging of B0m | `render_b0m.py --dataset dev` |
| `results/raw/<run_id>.part-<gpu>.jsonl` | MATH-500 raw rows, gitignored (§5.11) | `generate.py` |
| `results/raw/dev/<run_id>.part-<gpu>.jsonl` | DEV raw rows, gitignored | `generate.py` |
| `results/raw/n3k/B0-sel.part-<gpu>.jsonl` | raw rows of the selection pass (change 25), gitignored | `generate.py` |
| `results/raw/scores-n3k/B0-sel.jsonl` | its score rows, gitignored for the same reason as DEV's | `score.py` |
| `data/train/N3k.jsonl` | the 3,000 N3k problems, sha256 in `hashes.json` `files`; the dataset `"n3k"` | prep (read-only) |
| `manifests/hard_select.jsonl`, `manifests/hard_stats.json` | the H1k list and its numbers (section 15), committed | `select_hard.py select --write` |
| `data/train/H1k.jsonl` (or `H300.jsonl`) | the H training file, gitignored; sha256 in `hard_stats.json` | `select_hard.py` |
| `results/scores/<run_id>.jsonl` | MATH-500 score rows, committed (§11) | `score.py` |
| `results/raw/scores-dev/<run_id>.jsonl` | DEV score rows, gitignored: `gold_answer` is DEV dataset text (§3.6; changed 2026-11-18 after review) | `score.py` |
| `results/scores/single_pass.json` | marker that the single MATH-500 pass ran (section 7.3) | `score.py` |
| `results/summary/health/<dataset>/<run_id>.json` | score-free health numbers (section 7.4) | `score.py --health` |
| `results/summary/teacher_markers.json` | teacher reference values, §6.3 (section 8.3) | `markers.py teacher` |
| `results/summary/` | every table and figure, each naming its run ids and commits (§11) | `stats.py`; `compare_logprobs.py` writes `results/summary/logprobs/` |
| `results/sessions/<session_id>.json` | one per Kaggle session: image tag, driver, CUDA, vLLM KV-cache and max-concurrency lines, pip-freeze sha256, §5.12 checklist results, quota hours | `generate.py` / `eval/kaggle/` |
| `results/raw/logprobs/<tag>.jsonl` | per-token log-probs, gitignored (section 10) | `logprob_ref.py`, `logprob_vllm.py` |
| `checkpoints/random-r64/` | the random r = 64 adapter of the week-1 parity test, gitignored | `make_random_adapter.py` |

Path helpers in `common.py`:
- `raw_path(run_id, gpu, dataset, results_root)`, `raw_paths(run_id, dataset, results_root)`
- `score_path(run_id, dataset, results_root)`, `single_pass_marker(results_root)`, `summary_dir(results_root)`
- `b0m_prompts_path(dataset, data_root)`, `b0m_hash_key(dataset)`

## 4. Datasets, groups and runs

### 4.1 Datasets

Three datasets: `"dev"`, `"math500"`, and `"n3k"` (the 3,000 N3k problems, used only by the selection pass of change 25; section 15). `C.POOL_DATASETS = ("dev", "n3k")` are the two cut from the training pool: same `Problem` shape, gold from `expected_answer`, scored any time. GSM8K (bonus) is not supported yet. Load them with `C.load_problems(dataset, data_root=C.DATA, hashes_path=C.HASHES, check_sha=True) -> list[C.Problem]`, which checks the file's sha256 first.

```python
@dataclass(frozen=True)
class Problem:
    dataset: str            # "dev" | "math500" | "n3k"
    index: int              # 0-based position in the file; the GPU split is by index parity (§5.3)
    unique_id: str          # MATH-500 unique_id (e.g. "test/precalculus/807.json"); DEV and N3k: the row's uuid
    problem: str
    answer: str             # MATH-500 `answer`; DEV and N3k `expected_answer`, unchanged
    gold: str               # the g handed to Math-Verify: parse(g) (§5.6 step 3)
    level: int | None       # 1-5 on MATH-500, None on DEV and N3k
    subject: str | None     # None on DEV and N3k
    reasoning_content: str | None = None   # DEV and N3k: the teacher's chosen solution
    content: str | None = None             # DEV and N3k
```

`C.gold_answer(dataset, answer)` builds the gold string:
- MATH-500: `"$" + answer + "$"`, always (§5.1, §5.6 step 3). Three golds contain `\$`.
- DEV: `C.P.wrap_gold(expected_answer)`, the training answer filter's rule (§3.2 step 6). An answer already starting with `\(`, `\[` or `$` is kept as it is; anything else gets `$…$`. Nothing is stripped: 16 DEV answers start with a newline.

Fixed selections, MATH-500 only, all 500 problems required:
- `C.anchor_ids(problems) -> list[str]`: §5.9, the first 100 by `sha256("3705:anchor:" + unique_id)`.
- `C.math250_ids(problems) -> list[str]`: §9.4 step 7. Within each level, sort by `sha256("3705:" + unique_id)` and take L1 21, L2 45, L3 53, L4 64, L5 67.
- `C.select(problems, ids) -> list[Problem]` returns them in dataset index order.
- `C.gpu_share(problems, gpu, n_gpus=2)` gives one process's half.

Both selections are frozen by digests in `test_common.py`.

DEV sub-samples ("50 DEV problems" in §5.4, §5.7 and §5.8; "20 DEV targets" in §5.3; "20 DEV examples" in §4.5) are the first N problems in DEV file order: `problems[:N]`.

### 4.2 Groups

| Group | Prompt (section 4.3) | Tokenizer | Weights | stop_token_ids / stop | max_tokens | max_model_len | Region / extraction (§5.6) |
|---|---|---|---|---|---|---|---|
| `B0` | A.2: prefix E(j mod 4) + test block, ends `Solution:\n` | base | base | [151643] / `"\n\nProblem:"` | 8,192 | 12,288 | whole output / last `\boxed{}` |
| `B0z` | A.1, ends ids [151667, 198] | base | base | [151643] / `"\n\nProblem:"` | 8,192 | 12,288 | after last `</think>`, else whole / last `\boxed{}` |
| `student` | A.1 (same ids as B0z) | base | base + LoRA adapter | [151643] / `"\n\nProblem:"` | 8,192 | 12,288 | as B0z |
| `B0m` | A.3: rendered file | base | base | [151643] / `"Problem:"` | 8,192 | 12,288 | whole output / Math-Verify default extraction, `boxed_match_priority=0` |
| `Ref` | A.4: Qwen3-4B chat template, `enable_thinking=True` | ref | Qwen3-4B | [151645, 151643] / none | 32,768 | longest Ref prompt + 32,768, ≤ 40,960 | as B0z |

- "base" is `Qwen/Qwen3-4B-Base` @ `906bfd4b…` and "ref" is `Qwen/Qwen3-4B` @ `1cfa9a72…` (§3.1). Both are loaded with `C.load_tokenizer("base" | "ref")`.
- In code, read the table's values from `C.MAX_TOKENS`, `C.STOP_TOKEN_IDS`, `C.STOP_STRINGS`, `C.REGION`, `C.EXTRACTION`, `C.model_for(group)` and `C.tokenizer_kind(group)`. Never retype them.
- `C.max_model_len(group, longest_prompt_tokens)` returns the engine value and raises if the longest prompt does not fit. Pass the longest prompt over the **whole dataset** being generated, not one GPU's half, so both processes agree. Measured on 2026-11-18:

| Longest prompt (tokens) | B0 (any set) | B0z / students | Ref | max_model_len, Ref |
|---|---|---|---|---|
| DEV | 1,559 | 241 | 242 | 33,010 |
| MATH-500 | 2,131 | 813 | 814 | 33,582 |

  B0m is not measured yet; `test_prompts.py` checks it once the rendered file exists.
- Sampling (§5.3) is `C.sampling_kwargs(group, sample_idx)`. It gives the exact `SamplingParams` keyword arguments:
  - temperature 0.6, top_p 0.95, top_k 20, min_p 0.0, presence_penalty 0.0;
  - `n=1` and `seed=sample_idx`;
  - max_tokens, `stop` (`None` for Ref) and `stop_token_ids` per group.

  Names are checked against `vllm/sampling_params.py` at v0.33.0. Never one request with `n=k`.
- Engine constants:
  - `C.ENGINE_KWARGS = {"generation_config": "vllm", "dtype": "half"}`;
  - `C.ENGINE_ENV = {"VLLM_ENABLE_V1_MULTIPROCESSING": "0"}`;
  - `C.LORA_KWARGS = {"enable_lora": True, "max_lora_rank": 64, "max_loras": 1}`, students only;
  - `C.REF_GPU_MEMORY_UTILIZATION = 0.95`, Ref only; the other groups keep vLLM's default.

  The `EngineArgs` names (`generation_config`, `max_model_len`, `enable_lora`, `max_lora_rank`, `max_loras`, `tokenizer_revision`, `enforce_eager`, `tensor_parallel_size`, `pipeline_parallel_size`) exist in `vllm/engine/arg_utils.py` at v0.33.0.

### 4.3 Prompts (`eval/prompts.py`)

```python
@dataclass(frozen=True)
class Prompt:
    token_ids: tuple[int, ...]   # pass to vLLM as TokensPrompt(prompt_token_ids=list(token_ids))
    sha256: str                  # C.prompt_sha256(token_ids): the row's prompt_sha256
    exemplar_set: int | None     # B0: j mod 4; None otherwise
    text: str

PR.make_context(groups, dataset, problems, *, data_root=C.DATA, hashes_path=C.HASHES,
                base_tok=None, ref_tok=None, require_b0m_hash=True) -> PR.PromptContext
PR.build_prompt(group, problem, sample_idx, ctx) -> PR.Prompt                       # cached per (builder, id, set)
PR.longest_prompt(group, problems, ctx, samples=range(4)) -> tuple[int, str]       # (tokens, unique_id)
PR.group_hashes(problems, ctx, groups) -> dict[str, str]                           # keys B0/E0..B0/E3, B0z, B0m, Ref
PR.check_prompt_hashes(problems, ctx, groups, hashes_path=C.HASHES) -> list[str]   # §5.12 item 3; [] = pass
PR.load_b0_prefixes(data_root, hashes_path) -> dict[int, str]                      # sha256 checked at load
PR.load_b0m_prompts(dataset, problems, data_root, hashes_path, require_hash=True) -> dict[str, str]
PR.a1_prompt_text(problem), PR.b0_prompt_text(problem, prefix), PR.ref_prompt_text(problem, ref_tok)
```

- Every prompt is tokenized by `C.encode(tok, text)`, which is `tok(text, add_special_tokens=False)["input_ids"]`. It is the same call as training, applied to the whole string in one call.
- `prompt_sha256` is the sha256 of the id list serialised as compact JSON (`json.dumps(ids, separators=(",", ":"))`, UTF-8). Test vector: `[151667,198]` → `29feda09ec1e6eebbb07b9152ce58166fa0bf6f6161bc0098c73dcd85c051051`.
- A group hash is `C.group_prompt_hash(per_problem_hashes)`: the sha256 of the per-problem `prompt_sha256` values, in dataset index order, joined by `"\n"`.
- The B0 hash for set e uses sample j = e. Students share the `B0z` key.
- `C.check_base_tokenizer(tok, dev_problem=None)` runs §3.2 step 3 on the base tokenizer, and on `llm.get_tokenizer()` of a base or student engine:
  - `<think>\n` and `\n</think>\n\n` give the protocol ids;
  - EOS is 151643 and `<|vision_pad|>` is 151654;
  - with a DEV problem, its A.1 ids end in [151667, 198].
- `C.check_ref_tokenizer(tok)` checks the Ref tokenizer: the same two think encodings, EOS 151645, and the ChatML ids 151644 and 151645. The §3.2 step 3 EOS assertion does not hold for Qwen3-4B (Protocol question 1).

**B0m rendered file** (written by `render_b0m.py`, read by `prompts.py`). It is JSONL in prep's byte layout (`C.write_jsonl`), with one row per problem in dataset file order and keys in exactly this order:

```json
{"index": 0, "unique_id": "test/precalculus/807.json", "prompt": "Problem:\n...\n\nSolution:", "lm_eval_version": "0.4.13", "task": "minerva_math500", "task_version": "3.1", "num_fewshot": 4}
```

Each `prompt` is `task.fewshot_context(doc, num_fewshot=4)`, with `doc` built from **our pinned** MATH-500 row, never lm-eval's own download of the dataset. It starts with `Problem:\n` and ends with `Solution:`, with no trailing space or newline. For MATH-500 doc 0 it should tokenize to 690 tokens (§5.2). The aux builder confirms this against lm-eval 0.4.13 before the first render. Before writing, `render_b0m.py` also asserts that lm-eval's own `task.test_docs()` gives the same 500 `problem` strings, in the same order, as the pinned file. The two readings ("lm-eval's prompt" and "our pinned rows") then cannot silently differ (Protocol question 18).

### 4.4 Run registry (`C.REGISTRY`, `C.get_run(run_id) -> C.Run`)

| run_id | group | priority | k | score pass | problems | adapter from |
|---|---|---|---|---|---|---|
| `B0` | B0 | core, never cut | core k | single | all | – |
| `B0z` | B0z | control (not cuttable, Protocol question 12) | core k | single | all | – |
| `B0m` | B0m | control | 1 | early | all | – |
| `N100-s0`, `N300-s0`, `N1k-s0`, `C1k-s0` | student | core, never cut | core k | single | all | `configs/runs/<id>.yaml` |
| `N100-s1` | student | control, never cut | core k | single | all | `configs/runs/N100-s1.yaml` |
| `N100-d1`, `N300-s1`, `E1-s0`, `N3k-s0` | student | control | core k | single | all | `configs/runs/<id>.yaml` |
| `H1k-s0`, `H300-s0` | student | control; **one run under two names** (change 25, section 15) | core k | single | all | `configs/runs/<id>.yaml` |
| `B0-sel` | B0 | selection (change 25); **dataset `n3k` only** | samples 0 and 1, always (`--k 2`) | never on MATH-500 (`score_pass = "pool"`) | all 3,000 N3k problems | – |
| `Ref` | Ref | reference | 1 | early | all | – |
| `Ref@8k` | Ref | reference, **derived by score.py, never generated** | 1 | early | all | – |
| `S1k-s0` | student | bonus | 1 (more only if budget allows) | bonus | all | `configs/runs/S1k-s0.yaml` |
| `N1k-ep1`, `N1k-ep2` | student | bonus | 1 | bonus | all | `configs/runs/N1k-s0.yaml`, epoch 1 / 2 |
| `Q17-N300`, `Q17-N1k` | student | bonus, **unsupported** (base not pinned) | – | – | – | – |
| `B0-anchor-<session_id>` | B0 | anchor (§5.9), one per Kaggle session that generates on MATH-500 (Protocol question 26) | sample 0 only (E0, seed 0) | single | anchor-100 | – |
| `N1k-s0-rerun` | student | rerun (§5.9 byte-identity) | sample 0 only | single | anchor-100 (Protocol question 7) | `configs/runs/N1k-s0.yaml` |
| `GSM8K-*` | – | **unsupported** (needs a third dataset) | – | – | – | – |

Helpers:
- `C.sample_indices(run, k)` gives the j's to generate. It raises if k ∉ {8, 4, 2, 1}, or if B0m or Ref get k ≠ 1. Anchors and the re-run always get `[0]`.
- `C.exemplar_set(group, j)` gives `j % 4` for B0 and `None` otherwise.
- `C.problems_for_run(run, problems)` gives all problems, or the anchor-100 set.
- `C.anchor_run_id(session_id)`: session ids match `[A-Za-z0-9_-]{1,64}`.
- `C.SINGLE_PASS_RUNS` = the 12 core and control runs the single pass must account for. The H run appears once, as `H1k-s0`.
- `C.CUT_ORDER = ("N100-d1", "N300-s1", "N3k-s0", "H1k-s0", "E1-s0")` (§9.4; all bonus runs are cut first).
- `C.H_RUNS = ("H1k-s0", "H300-s0")`, `C.H_SLOT = "H1k-s0"`, `C.h_slot(run_id)`: a single-pass declaration lists exactly one of the two, scored or cut, and `validate_single_pass` treats either as `H1k-s0`.
- `C.h_run_for(W)` is the size rule. `C.h_rule_output(manifests)` reads `manifests/hard_stats.json` and returns `"H1k-s0"`, `"H300-s0"`, `C.H_NO_RUN` (W < 300) or `C.H_UNDECIDED` (no file); it refuses a file whose `run_id` disagrees with its own W. `C.h_exists(h_rule)` is False for the last two; `C.h_stats_sha256(manifests)` is the file's sha256 or `None`. `C.validate_single_pass(runs, cut, subset, k, h_rule)` and `C.check_score_allowed(..., h_rule=...)` take it; `h_rule=None` checks the names only.

The core k is chosen once by the §5.7 rule and recorded in `docs/decisions.md`; it is never a constant in code. Every CLI takes `--k`.

**Adapter hand-off (§5.3).** Proposed for Emily's run configs; not there yet, so `generate.py` stops with a clear message until it is:

```yaml
adapter:                         # filled after training; read by C.expected_adapter_sha256(run)
  sha256: <sha256 of adapter_model.safetensors of the final adapter>
  epoch_sha256: {1: <sha256>, 2: <sha256>}      # N1k-s0.yaml only, for N1k-ep1 / N1k-ep2
  kaggle_dataset: <owner>/<slug>                 # informative
  kaggle_version: <int>                          # informative
```

## 5. Raw rows (written by `generate.py`)

One row per problem × run × sample (§11). The authoritative field list is `C.RAW_FIELDS`, with the types in `C.FIELD_TYPES`; `C.validate_row(row, "raw")` must return `[]` for every row written. "ext" marks a field that is not in §11.

| Field | Type | Value |
|---|---|---|
| `run_id` | str | registry id |
| `group` (ext) | str | `C.get_run(run_id).group` |
| `dataset` (ext) | str | `dev` / `math500` / `n3k` |
| `unique_id`, `level`, `subject` | str, int\|null, str\|null | from `Problem` |
| `sample_idx`, `sample_seed` | int, int | j and j |
| `exemplar_set` | int\|null | 0–3 for B0 (E0–E3), null otherwise |
| `prompt_sha256` | str | `Prompt.sha256` |
| `n_prompt_tokens` (ext) | int | `len(Prompt.token_ids)` |
| `output_text` | str | `CompletionOutput.text` as returned (raw only) |
| `output_token_ids` | list[int] | `CompletionOutput.token_ids`, minus its last id **iff** `finish_reason == "stop"` and that id is in the group's `stop_token_ids` or is the engine EOS. Nothing else is removed (raw only). |
| `n_gen_tokens` | int | `len(output_token_ids)` |
| `finish_reason` | str | `stop` / `length` |
| `stop_reason` (ext) | int\|str\|null | `CompletionOutput.stop_reason` |
| `model_sha` | str | revision of `C.model_for(group)` |
| `adapter_path`, `adapter_sha256` | str\|null | students: the adapter directory and the sha256 of its `adapter_model.safetensors`, checked equal to `C.expected_adapter_sha256(run)` before loading (§5.12 item 7) |
| `engine` | str | `"vllm==<version>"`; debug backends use their own name, e.g. `"fake"` |
| `dtype` | str | `float16` (or `float32` under the §5.8 fallback) |
| `gpu` | str | device name, e.g. `Tesla T4` |
| `part` (ext) | int | process index, the `<gpu>` in the file name |
| `max_tokens`, `max_model_len` | int, int | the values actually used |
| `temperature`, `top_p`, `top_k`, `min_p` (ext) | float, float, int, float | from `C.SAMPLING` |
| `session_id` | str | `--session-id` |
| `prereg_commit` (ext) | str\|null | `--prereg-commit`; required on MATH-500 |
| `eval_commit` | str | `C.git_commit()` or `--eval-commit` (required where there is no `.git`, e.g. Kaggle) |
| `timestamp` | str | `C.utc_now()`, e.g. `2026-11-20T10:00:00Z` |

Raw rows never contain a score, a gold answer or a marker.

## 6. `generate.py` (generate builder)

```
python eval/generate.py --run RUN_ID --dataset {dev,math500,n3k} --gpu {0,1} --k K --session-id ID
                        [--n-gpus 2] [--prereg-commit SHA40] [--eval-commit SHA40] [--adapter-dir DIR]
                        [--backend {vllm,fake}] [--subset {all,math250,first:N}] [--shard-size 50]
                        [--data-root data] [--hashes manifests/hashes.json] [--results-root results]
```

**Guards** (all from `common.py`; a failure stops the run before the engine loads):
- (i) `C.require_prereg_commit(dataset, value)`. MATH-500 needs a 40-hex `--prereg-commit`, and it goes into every row.
- (iii) `C.check_backend(backend, dataset)`. Every backend except `vllm` refuses MATH-500, and also `n3k`: the selection pass decides a training set.
- `C.check_generate_allowed(run, dataset)` refuses `Ref@8k`, Q17 runs, and anchors or the re-run on DEV. It also refuses `B0-sel` anywhere but `n3k`, and every other run on `n3k`.
- `--subset math250` is only for §9.4 step 7. `first:N` is for DEV only. On `n3k` the subset is always `all`.

**Startup** (§5.12, logged to `results/sessions/<session_id>.json`):
1. `C.check_base_tokenizer(llm.get_tokenizer(), dev_problem=<DEV row 0 problem>)`. For Ref, use `C.check_ref_tokenizer`.
2. The output-cap assertion: one request with `max_tokens=4096, ignore_eos=True` and no stops returns exactly 4,096 tokens, and the "Default … sampling parameters have been overridden" line is absent.
3. `PR.check_prompt_hashes(...) == []` for the groups in use.
4. The logged `SamplingParams`, stops, `max_tokens` and `max_model_len` equal section 4.2.
5. Log the KV-cache-size and maximum-concurrency lines.
6. The extraction tests pass. Run `pytest eval/tests/test_extract.py` in the session.
7. The adapter sha256 matches the config.

**Loop** (§5.11):
- The problems are `C.gpu_share(C.problems_for_run(run, subset), gpu)`.
- Work in shards of 50 problems × the run's samples.
- Before the first shard, call `C.repair_tail(path)`. Skip every key in `C.done_keys(C.read_jsonl(path))`.
- After each shard, call `C.append_jsonl(path, rows)` (it fsyncs).
- One request per (problem, j): `TokensPrompt(prompt_token_ids=list(ids))` with `SamplingParams(**C.sampling_kwargs(group, j))`, plus `LoRARequest(name, 1, adapter_dir)` for students.

**Engines** (`eval/engines.py`):
- A `vllm` engine. Its `import vllm` stays inside the factory.
- A deterministic `fake` engine for tests, with the same output shape: text, token_ids, finish_reason, stop_reason.
- `logprob_vllm.py` does not import `engines.py`. It builds its own `LLM` from the same `C.ENGINE_KWARGS` / `C.LORA_KWARGS`.

**k rule and R** (`k_rule.py`, `measure_r.py`): §5.7.
- `measure_r.py` runs on Kaggle: base model, 200 DEV prompts in the A.1 template, k = 4, `min_tokens = max_tokens = L̄`, `ignore_eos=True`, wall-clock from process start. It writes `results/sessions/<session_id>-R.json`.
- `k_rule.py` is pure arithmetic. It prints H(k) for k ∈ {8, 4, 2, 1} and the chosen k, for Yihan to copy into `docs/decisions.md`.

**Still to verify at the v0.33.0 tag before relying on it** (the foundation did not):
- Does `CompletionOutput.token_ids` contain the tokens of a matched **stop string**? `v1/core/sched/utils.py::check_stop` appends a stop-token id before checking, so a stop id is included. The stop-string path is in the output processor and was not traced. The row rule above holds either way, but report what you find.
- Does `llm.get_tokenizer()` support `tok(s, add_special_tokens=False)["input_ids"]`, `.eos_token_id` and `.convert_tokens_to_ids`?
- Which `eos_token_id` does the Ref engine use under `generation_config="vllm"`?
- Is jinja2 present in the Kaggle image (it normally arrives with torch)? Check it on day 1.
- Pass `tokenizer_revision` together with `revision`, because `output_text` comes from vLLM's own detokenizer.

## 7. `extract.py`, `score.py`, `grader_audit.py` (extract-score builder)

### 7.1 Extraction (§5.6)

- Region:
  - `C.REGION[group] == "after_think"`: the text after the last `</think>`, or the whole output if there is none (primary rule).
  - The strict variant scores 0 when there is no `</think>`.
  - `"whole"` (B0, B0m): the whole output. Here `correct_strict = correct`, because the strict variant does not apply (Protocol question 5).
- Answer:
  - The last brace-balanced `\boxed{…}` in the region, by `C.P.last_boxed_span` (the same matcher as prep). Hand Math-Verify only the string `\boxed{X}`.
  - B0m: `parse(whole output, extraction_config=[LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()])`. The builder checks the exact config against Math-Verify 0.9.0.
- `parse_status` ∈ `C.PARSE_STATUSES`: ok, no_box, unbalanced, parse_fail, timeout. Anything other than `ok` with `verify == True` scores 0.
- `boxed` (ext) is True iff step 2 found a complete `\boxed{}`. It feeds the boxed-answer rate.
- Verify: `verify(parse(gold), parse("\boxed{X}"))`, gold first. Run it in the main thread of a process-pool worker with Math-Verify's 5-second timeouts. A timeout gives `timeout` and 0.

### 7.2 Score rows

- Fields: `C.SCORE_FIELDS` = every raw field except `output_text` and `output_token_ids`, plus `extracted_answer` (str|null), `gold_answer` (str, the g handed to `parse`), `parse_status`, `correct` (0/1), `correct_strict` (0/1), `boxed` (bool), the five marker fields, and `score_commit` (str).
- `C.validate_row(row, "score") == []` must hold for every row.
- Rows are written with `C.write_jsonl` in raw-row order (part 0, then part 1).

**Ref@8k** (§5.4) is derived from the Ref rows:
- Keep `output_token_ids[:8192]`. A row with `n_gen_tokens >= 8192` gets `finish_reason = "length"` (an exactly-8,192-token output stopped only at token 8,193).
- Decode the kept ids with the Ref tokenizer, `skip_special_tokens=True`, which matches vLLM's default. Use that text for extraction and markers.
- Re-decoding is not byte-identical to vLLM's incremental text in every case (UNVERIFIED). List it as a limitation.

### 7.3 CLI and guard (ii)

```
python eval/score.py --dataset dev --run RUN_ID [--run ...] [--k K]                    # DEV: any time
python eval/score.py --dataset n3k --run B0-sel --k 2                                  # selection pass: any time
python eval/score.py --dataset math500 --run B0m [--run Ref --run Ref@8k]             # early, §8 / gate 1b
python eval/score.py --dataset math500 --single-pass --k K --runs <every scored core/control run> \
                     [--cut <runs declared cut>] [--subset {all,math250}]               # the one blind pass
python eval/score.py --dataset math500 --bonus-pass --run S1k-s0 [...]                 # after the single pass
python eval/score.py --health --dataset {dev,math500,n3k} --run RUN_ID                 # score-free, any time
common flags: [--workers N] [--data-root] [--hashes] [--results-root] [--manifests]
```

- Permission: call `C.check_score_allowed(dataset, run_ids, mode, cut, single_pass_done=C.single_pass_marker(root).exists())`, with mode `early` | `single` | `bonus`.
  - On MATH-500, `early` admits only B0m, Ref and Ref@8k.
  - On `dev` and `n3k` everything is allowed except a wrong pairing: `B0-sel` is scored on `n3k` only, and nothing else is (`C.check_pool_pairing`).
  - `single` needs `runs ∪ cut == C.SINGLE_PASS_RUNS`, with the H place filled as `h_rule = C.h_rule_output(--manifests)` says (section 15): `H1k-s0` or `H300-s0` by the rule's own output, and no H run at all, scored or cut, for `C.H_NO_RUN` and `C.H_UNDECIDED`. `single_pass.json` records `h_rule` and the sha256 of `hard_stats.json`; `stats.py` refuses a marker without `h_rule` and a file that changed since. Never-cut runs and B0z cannot be cut, and the cuts must follow `C.CUT_ORDER`. It is refused if the marker exists ("scored once"; a re-score after a grader bug needs a logged deviation and a new flag, out of scope now).
  - `bonus` needs the marker.
- The single pass also scores, without listing them, every `B0-anchor-*` run and `N1k-s0-rerun` found under `results/raw/`.
- Completeness: before scoring anything, `C.check_complete(rows, ids, samples) == []` for every run in the pass.
  - ids: all 500, or `C.math250_ids` under `--subset math250`, or anchor-100 for anchors and the re-run.
  - samples: `range(K)` for core-k runs, `[0]` for B0m, Ref, anchors and the re-run.
  - If any run fails, nothing is scored and nothing is written.
- At the end it writes `results/scores/single_pass.json`: `{"runs", "cut", "anchors", "rerun", "dropped_anchors", "k", "subset", "prereg_commit", "h_rule", "h_stats_sha256", "prereg", "sessions", "score_commit", "timestamp"}`.
- Rows beyond the k in use (k lowered after generation, §5.7) are scored and kept. Analyses use `sample_idx < k`.

### 7.4 Health mode (§8, §9.3 gate 1b)

These are the only numbers that may be looked at before the single pass. They come from the raw rows of one run, and are written to `results/summary/health/<dataset>/<run_id>.json`:
- `parse_status` counts from extraction and `parse()` of the prediction only (no gold, no `verify`);
- hit-limit rate;
- `n_gen_tokens` mean, median and max;
- the share of outputs cut by the stop string before any `\boxed{}` (B0, B0z);
- the §5.8 token-id check: the count of outputs with ≥ 50 consecutive token id 0.

No marker, no `correct`, no gold string.

### 7.5 Grader audit (§5.6 step 6)

Run after the single pass:
- 100 outputs, 50 correct and 50 wrong, stratified across runs.
- Blind sheet with problem, gold and output text only, in random order: `results/audit/grader_audit_sheet.md`.
- The unblinding key goes to `results/raw/grader_audit_key.json` (gitignored), opened only after both verdict files `results/audit/verdicts_{yihan,emily}.jsonl` exist.

## 8. `markers.py` (markers builder)

### 8.1 Per row (§6.2), called by `score.py`

```python
M.marker_fields(output_text: str, output_token_ids: list[int], tok) -> dict
# keys exactly C.MARKER_FIELDS:
#   think_closed: bool            151668 in output_token_ids
#   n_reasoning_tokens: int|None  number of output_token_ids before the LAST 151668; None if there is none (Protocol question 6)
#   n_reflection: int             non-overlapping matches of R1 in the lower-cased, whitespace-collapsed text
#   n_retok_tokens: int           len(C.encode(tok, output_text)) with the pinned base tokenizer
#   rep4: float|None              1 - distinct 4-grams / (L - 3) over the re-tokenized ids; None if L < 4
R1 = r"\b(?:wait|hmm+|let me check|alternatively|verify)\b"
```

- Re-tokenization uses the pinned base tokenizer for every group, Ref included (§6.2 "the pinned tokenizer").
- Generated length is `n_gen_tokens` from the raw row; it is not recomputed.

### 8.2 Aggregation (used by `stats.py`)

```python
M.MARKERS = ("length", "reflection_rate", "hit_limit", "boxed", "think_closed", "rep4")
M.P3_MARKERS = ("length", "reflection_rate")
M.per_output(row: dict) -> dict          # length = n_gen_tokens; reflection_rate = 1000 * n_reflection / n_retok_tokens (None if 0);
                                         # hit_limit = finish_reason == "length"; boxed; think_closed; rep4
M.per_problem(rows, marker: str, *, stop_only: bool, k: int | None) -> dict[str, float]
                                         # unique_id -> mean over that problem's samples (sample_idx < k) with a defined value;
                                         # problems with none are omitted. P3 markers use stop_only=True (§6.2)
M.run_value(per_problem: dict[str, float], ids=None) -> float   # mean over problems (over `ids` if given)
```

- Order of averaging (§6.2): per output, then per problem, then over problems.
- The think-closure rate is reported for template runs only (B0z, students). `think_closed` is still filled on every row.

### 8.3 Teacher values (§6.3)

```
python eval/markers.py teacher [--train data/train/N1k.jsonl] [--dev data/dev/DEV.jsonl] [--out results/summary/teacher_markers.json]
```

- The teacher "output" of a row is the target without EOS: `reasoning_content + "\n</think>\n\n" + content`, i.e. `C.T.train_text(...)[1]`. Its ids are `C.encode(base_tok, target)`. The same `marker_fields` code runs on them.
- Output:

```json
{"N1k": {"length": float, "reflection_rate": float, "rep4": float, "boxed": float, "think_closed": float, "n": 1000},
 "dev": {...the same over the 200 DEV teacher solutions...},
 "sources": {"N1k": {"path": ..., "sha256": ...}, "dev": {...}}, "tokenizer": "Qwen/Qwen3-4B-Base@906bfd4b…", "eval_commit": ...}
```

## 9. `analysis/stats.py` (stats builder)

- Inputs: `results/scores/*.jsonl` (MATH-500), `results/raw/scores-dev/*.jsonl` (DEV), `results/summary/teacher_markers.json`, and `--k K` (analyse `sample_idx < k`).
- Problem order: dataset index order, by `C.load_problems("math500")`, or ids only via a `unique_id → index` map built from the score rows. With `--subset math250`, only `C.math250_ids` and n = 250.
- Per-problem score: `s(r, i) = mean of correct` (or `correct_strict`) over `sample_idx < k` (§6.1).
- Bootstrap (§7.2): one matrix, `numpy.random.default_rng(3705).integers(0, n, size=(10_000, n))`, shared by every run, contrast and marker.
- Sign-flip (§7.3): `numpy.random.default_rng(3706)`, signs `rng.integers(0, 2, size=(10_000, n)) * 2 - 1`, p = (1 + #{|mean d*| ≥ |D|}) / 10,001.
- The numpy calls above are the recommended exact forms; the stats builder may choose others but must write them down, because "statistics are bit-exact" (§11).
- Also: TOST for P5 on ū and l̄ (§7.3), Holm with m = 4 fixed (§7.4), McNemar on sample 0, seed-inflated SEs (§7.6), P3 crossings (§6.4), robustness labels (§7.10, including strict extraction, B0z anchor, and session drift via `B0-anchor-*` against B0 sample 0 on anchor-100), MATH-250 mode (§9.4 step 7).
- Outputs go to `results/summary/`. Every file records the run ids, `score_commit`s, the `prereg_commit`, the manifest hash (`hashes.json["manifest_sha256"]`) and k.

## 10. Aux builder

- **`render_b0m.py`** (Mac only; needs `lm-eval[math]==0.4.13`, never installed in the prep venv, so use a separate lm-eval venv).
  - `python eval/render_b0m.py [--dataset math500] [--out data/eval/b0m_prompts_math500.jsonl] [--write-hashes PATH]` writes the file of section 4.3.
  - It prints the `eval_files` entry `{"sha256", "rows", "lm_eval_version", "task", "task_version"}` under key `C.b0m_hash_key(dataset)`.
  - Only with an explicit `--write-hashes PATH` does it call `C.update_eval_files(PATH, key, entry)`, which changes nothing but `eval_files` (and drops the B0m item from `pending`).
  - Tests write to `tmp_path` only.
- **Log-prob files** (`results/raw/logprobs/<tag>.jsonl`) have one row per DEV example:

  ```json
  {"uuid": str, "n_prompt": int, "target_ids": [int], "logprobs": [float], "model": "Qwen/Qwen3-4B-Base@906bfd4b…", "adapter_sha256": str|null, "dtype": "float32|float16", "engine": "transformers==… / vllm==…", "device": str}
  ```

  - `logprobs[t]` is log p(`target_ids[t]` | prefix), teacher-forced. `prompt + target` = `C.T.encode_example(base_tok, row)["input_ids"]`, EOS included.
  - Examples are the first N DEV rows (50 for the dtype check, §5.8; 20 for the parity test, §5.3).
  - `logprob_vllm.py` uses `SamplingParams(max_tokens=1, prompt_logprobs=0)`. `logprob_ref.py` uses transformers + PEFT in fp32 on MPS, or on CPU if MPS fails.
- **`compare_logprobs.py A B --base-ref ... --out results/summary/logprobs/<tag>.json`** reports the non-finite count and the max and mean |Δ|. It also applies the parity pass rule of §5.3: mean |Δ| ≤ 2× the base fp16-vs-fp32 value, **and** the adapter moves the mean log-prob away from the bare base by more than that tolerance.
- **`make_random_adapter.py`**: an r = 64 PEFT adapter on the 7 target modules (`C.T.FIXED["target_modules"]`), alpha 64, B ~ N(0, 0.02), base = the pinned revision, saved as safetensors to `checkpoints/random-r64/` with its sha256 printed.
- **`eval/README.md`**: how to run the eval line, from the Mac renders through the Kaggle sessions to the single pass.

## 11. `manifests/hashes.json` `eval_files`

`prep/materialize.py` keeps this key untouched when it rebuilds the file. The eval line writes it only through `C.update_eval_files(path, key, value)`, from an explicit CLI flag. Committed form:

```json
"eval_files": {
  "data/eval/b0m_prompts_math500.jsonl": {"sha256": "...", "rows": 500, "lm_eval_version": "0.4.13", "task": "minerva_math500", "task_version": "3.1"},
  "prompt_ids": {
    "dev":     {"B0/E0": "...", "B0/E1": "...", "B0/E2": "...", "B0/E3": "...", "B0z": "...", "Ref": "..."},
    "math500": {"B0/E0": "...", "B0/E1": "...", "B0/E2": "...", "B0/E3": "...", "B0z": "...", "B0m": "...", "Ref": "..."},
    "tokenizers": {"base": "Qwen/Qwen3-4B-Base@906bfd4b…", "ref": "Qwen/Qwen3-4B@1cfa9a72…"},
    "transformers": "<version that computed them>"
  }
}
```

- Written by `python eval/prompts.py hashes --dataset {dev,math500,n3k} --write-hashes manifests/hashes.json`. Without the flag it only prints.
- `prompt_ids.n3k` holds `B0/E0` … `B0/E3` only (committed 2026-11-18; the selection pass uses E0 and E1). Longest B0 prompt on the N3k problems: 1,823 tokens.
- `select_hard.py select --write-hashes` adds `"data/train/H1k.jsonl": {"sha256", "rows", "source", "selection"}` (or `H300.jsonl`).
- The Ref hashes need jinja2. Compute them in an env that has it, and commit before the first MATH-500 generation (§8 item 4).
- Values computed on 2026-11-18 (transformers 5.23.0) for B0/B0z/Ref are in the foundation report. They are not written anywhere yet.

## 12. Open items for builders

- The Kaggle transformers (5.16.1–5.20.x under vLLM 0.33.0's pins) may render the Ref chat template differently from the Mac's 5.23.0. `PR.check_prompt_hashes` catches that at session start; if it fires, log it and do not "fix" it silently.
- The adapter block in the run configs (section 4.4) needs Emily's agreement before `generate.py` can load any student.

## 13. Protocol questions

The foundation implemented the most literal reading of each point below and left the protocol unchanged. The numbers are referred to above.

**Agreement.** Emily agreed to readings 1–26 below and to those in section 14 on 2026-11-18, and to readings 27–29 on 2026-11-19. They count as agreed once Yihan confirms them, together with the protocol, in the pre-registration commit (protocol §8).

1. **The §3.2 step 3 EOS assertion fails on the Ref tokenizer.** Qwen3-4B's EOS is `<|im_end|>` 151645, so the assertion as written fails on it. Ref gets `check_ref_tokenizer` instead (think ids, EOS 151645, ChatML ids).
2. **No dataset field in §11.** DEV and MATH-500 generations of the same run would share `results/raw/<run_id>.part-<gpu>.jsonl`. Added the `dataset` field, and DEV files live under `results/raw/dev/` and `results/scores/dev/`.
3. **Fields not in §11:** `group`, `dataset`, `n_prompt_tokens`, `stop_reason`, `part`, `min_p`, `prereg_commit` (guard i), `boxed` (boxed rate), `n_retok_tokens` (reflection rate denominator), `score_commit`.
4. **`exemplar_set` type.** §11 says "int or null" and "E0–E3", and the manifests use the strings "E0"–"E3". Stored as int 0–3.
5. **Strict extraction for B0 and B0m.** Read literally, "no `</think>` → wrong" makes every B0 and B0m output wrong. For groups whose region is the whole output, `correct_strict = correct`.
6. **`n_reasoning_tokens`.** "Tokens before `</think>`": counted before the **last** `</think>`, matching the §5.6 region. Null when there is none.
7. **Byte-identity re-run (§5.9).** The protocol says "100 MATH-500 problems" without naming them. The re-run uses anchor-100.
8. **DEV sub-samples** of 50 (§5.4, §5.7, §5.8) and 20 (§4.5, §5.3) are the first N in DEV file order.
9. **Stop strings and token ids.** §6.2 excludes only "a final stop token". If vLLM's `token_ids` include the tokens of a matched stop string, those tokens stay in `output_token_ids` and count in `n_gen_tokens`, while `output_text` excludes the string.
10. **Where the prompt hashes live.** §5.12 item 3 compares "the manifest values", but §3.6 lists no prompt-hash manifest. They go under `hashes.json["eval_files"]["prompt_ids"]`, one aggregate hash per group per dataset (section 11).
11. **Health numbers.** §8's list of what may be inspected early is read as exhaustive, so markers are not computed in health mode. The gate-1b "share cut by the stop string before any `\boxed{}`" is included, from §9.3.
12. **B0z and cuts.** §9.4 says "B0z and Ref are kept unless step 7 is reached". B0z is never cut. At step 7 it is evaluated on MATH-250 like every arm.
13. **Ref@8k text.** It is made by re-decoding the first 8,192 ids, which approximates vLLM's own text. §5.4 already notes the result is exact only up to vLLM non-determinism.
14. **Ref `max_model_len`.** "Longest rendered Ref prompt" is taken per dataset generated: DEV 33,010, MATH-500 33,582.
15. **Mac environments.** The Mac env for the fp32 reference passes (torch, transformers, PEFT) is not pinned in §4.1. lm-eval 0.4.13 is in §4.1's "prep" row but not in `prep/requirements-prep.lock`.
16. **jinja2.** The Ref prompt (`apply_chat_template`) needs jinja2, which is not in the prep lock. The Ref prompt hashes must be computed in an env that has it.
17. **Bonus k.** For "Bonus runs use k = 1 unless the budget leaves room", any k ∈ {8, 4, 2, 1} is accepted for bonus runs.
18. **Source of the B0m docs.** lm-eval's own `test_docs()` download uses the dataset's default revision, not the pinned one. B0m prompts are rendered from the pinned rows, after asserting that lm-eval's docs have the same problems in the same order.
19. **Unsupported runs.** Q17-* (base not pinned yet, §3.1) and GSM8K-* (a third dataset) are not supported.
20. **Adapter sha256 key.** §5.3 says the adapter sha256 "goes into `configs/runs/<id>.yaml`" but names no key. Proposed: the `adapter:` block of section 4.4.
21. **Session-anchor run ids.** They are named `B0-anchor-<session_id>` and scored in the single pass, because they hold B0 outputs.
22. **`hashes.json` "pending".** When the B0m entry is added to `eval_files`, `update_eval_files` drops the "B0m prompts" item from `pending` (prep's field).
23. **Lowered k.** When k is lowered after generation, every row is scored and analyses use `sample_idx < k` ("analysed using their first k samples", §5.7).
24. **MATH-500 gold wrapping.** The gold is always `"$" + answer + "$"`, including the three answers that contain `\$`.
25. **Ref@8k as a run.** Ref@8k is scored early with Ref. It is a scoring variant, not a generation.
26. **Session anchors versus guard (i).** §5.9 says "in every Kaggle eval session", but sessions before the pre-registration commit, and DEV-only sessions, may not generate on MATH-500 (§8, guard i). Anchors are generated only in sessions that generate on MATH-500.
27. **P1 replicate with D exactly 0.** §7.6 downgrades P1 on "the opposite sign"; the §7.8 row needs the replicate to "also have D < 0". A replicate D of exactly 0 counts as a disagreement, so P1 is inconclusive (`decide_p1`).
28. **Marker drop under the B0z anchor.** §7.10 computes every P3 quantity "with B0z in place of B0". The §6.4 drop rule is therefore applied again against m(B0z) for the anchor check (`p3_for_anchor`). Both markers dropped under B0 gives "not tested". Any other difference between the two anchors' verdicts, including both markers dropped under B0z only, gives "anchor-dependent" (`combine_p3`).
29. **"Significance" in the anchor wording check.** §7.10 says D(N100, ·) and D(N1k, ·) are compared between B0 and B0z "in sign or significance". Significance is the unadjusted sign-flip p < 0.05 on both sides, so like is compared with like (`anchor_wording`). The alternative, Holm with the B0z p in place of the B0 p, is not used.

## 14. Review fixes (2026-11-18)

Three reviewers' findings were fixed in `eval/` and `analysis/`; the points below are readings the code now takes, listed as protocol questions in the fix report.

Emily agreed to these readings on 2026-11-18 (see the agreement note in section 13).

- **Guard (i)** is `C.require_prereg_commit` (syntax) plus `C.check_prereg`: a dated `predictions/<YYYY-MM-DD>-distillation.md` in the checkout, and with git the commit exists, lists that file and is an ancestor of every eval commit. `score.py` requires one `prereg_commit` on every MATH-500 row and runs the git checks (`--repo-root`); `single_pass.json` records `prereg_commit`, `prereg` (predictions sha256) and `sessions`; `stats.py` checks every row against it. A later commit that also contains the predictions file cannot be told apart (no recorded pre-registration sha).
- **Adapters (§5.12 item 7):** the safetensors sha256 as before, plus `adapter_config.json` values (r, lora_alpha, target_modules, base model, no rsLoRA / patterns / DoRA / bias / modules_to_save), an optional `adapter.config_sha256` (`epoch_config_sha256`) in the run config, and the directory manifest in the session record. `generate.py adapter-block` prints the block.
- **Students on MATH-500** need `--gate-record`: the `compare_logprobs.py` parity summary of the N1k-s0 adapter (§5.3, §5.8). Gates 1b and 2 have no machine record.
- **Score schema:** new marker field `n_reflection_li` (Li keyword bank, §6.2 descriptive); `stats.py` reports `reflection_rate_li` per run on stop outputs.
- **MATH-250** (`--subset math250`) needs every `CUT_ORDER` run cut and k = 1 (§9.4 steps 2–6 first).
- **Anchors:** an incomplete anchor may be left out with `score.py --single-pass --drop-anchor <sid>` (recorded as `dropped_anchors`); anchors and a re-run of sessions after the single pass may be scored in the bonus pass and are reported apart from the drift label.
- **fp32 fallback (§5.8):** `generate.py archive-fp16` moves fp16 MATH-500 parts to `results/raw/fp16/raw/`.
- **§11 schema departures (finding, left as a protocol question):** nullable fields (`level`/`subject` on DEV, `adapter_path`/`adapter_sha256` for non-students, `n_reasoning_tokens` without `</think>`, `extracted_answer` for no_box/unbalanced, `rep4` when L < 4) and the raw/score split (raw rows hold the generate fields only; score rows hold the rest, without the text).

## 15. Selection pass and H1k (change 25, protocol §3.2 step 15)

```
python eval/select_hard.py select [--write] [--overwrite] [--write-hashes manifests/hashes.json]
python eval/select_hard.py build
common flags: [--data-root] [--manifests] [--hashes]; select also takes [--results-root]
```

- `select` reads `results/raw/scores-n3k/B0-sel.jsonl`, `manifests/train_order.jsonl` and `data/train/N3k.jsonl`. Without `--write` it prints W and the size and writes nothing.
- `H.check_score_rows(rows, uuids)` must return `[]`: every row validates as a score row of `B0-sel` on `n3k`, from the real engine, the pinned base model, no adapter, the §5.3–5.4 values, and the rows are exactly samples 0 and 1 of each of the 3,000 problems. `engine`, `dtype`, `gpu` and `eval_commit` each have one value over the whole pass ("one kind of machine", one code commit), and `max_model_len` is 12,288. Given the N3k golds and `prompt_ids.n3k`, it also checks every `gold_answer` and recomputes the `B0/E0` and `B0/E1` group hashes from the rows' `prompt_sha256` (no tokenizer needed).
- `H.check_gold_parse(report, score_file)`: `score.py`'s report describes this score file and lists no unparsable gold. `H.check_eval_commits(commits, repo_root)`: the pass's commit is in this repository and holds `eval/select_hard.py`. `H.stale_other_size(args, run_id)`: nothing of the other H size is left in `data/train/` or in `eval_files` of `--hashes` / `--write-hashes`.
- `H.check_manifest(rows, stats)` must return `[]` before `build` writes anything: `failed` and `selected` follow from `b0_correct`, and `hard_stats.json` states the same W, size and run id.
- `H.apply_rule(order, score_rows) -> (manifest_rows, counts)`; `H.choose_size(W) -> (size, run_id)`; `H.make_stats(rows, counts)`.
- `manifests/hard_select.jsonl`, one row per rank, keys in this order: `rank`, `problem_id`, `uuid`, `source`, `n_tokens`, `b0_correct` ([c0, c1]), `b0_parse_status`, `b0_finish_reason`, `failed`, `selected`.
- `manifests/hard_stats.json`: `rule`, `n_problems`, `n_failed` (W), `n_failed_once`, `b0_accuracy`, `size`, `run_id`, `baseline`, `selected`, `baseline_set`, `all_n3k`, `all_failed`, `inputs` (three sha256s), `provenance`, `select_commit`, `written`, and, when there is a run, `train_file` and `train_file_sha256`.
- `build` needs no score rows. It rebuilds the training file from `hard_select.jsonl` in memory, refuses a sha256 that differs from `hard_stats.json` or from the file's `eval_files` entry before writing anything, and prints the values for the run config.
- `generate.py` refuses to resume a selection pass whose existing rows (any part file) differ in `engine`, `dtype`, `gpu` or `eval_commit` (`G.SELECTION_ONE_VALUE_FIELDS`).
- `analysis/stats.py` reports `D(H1k-s0, N1k-s0)` and `D(H1k-s0, B0)` (or `D(H300-s0, N300-s0)` and `D(H300-s0, B0)`) under `exploratory.contrasts`. The H run is in no verdict.

Readings the code takes where the protocol leaves a choice open (Emily agreed to 30–46 on 2026-11-19):

30. **"Failed"** uses the primary `correct`. B0's region is the whole output, so the strict variant is the same.
31. **Exactly two samples.** `B0-sel` takes `--k 2` and nothing else, and `select` refuses a score file with a third sample or a missing one. The protocol says "twice"; it does not say what to do with extra samples.
32. **Guard (iii) covers the selection pass.** A debug backend refuses `--dataset n3k`, and `score.py` and `select_hard.py` refuse rows whose `engine` is not `vllm==…`. The protocol says "on vLLM only".
33. **No anchor, no pre-registration commit.** The selection pass uses no MATH-500 problem, so `generate.py` asks for neither.
34. **The H run fills one place in the single pass.** The declaration lists `H1k-s0` or `H300-s0`, scored or cut, and the cut order names that place `H1k-s0`, after `N3k-s0` and before `E1-s0` (§9.4 step 4).
35. **The single pass names the H run the rule gave.** `score.py --single-pass` and `stats.py` read `manifests/hard_stats.json`. With W < 300, or with no file at all (the selection pass never finished, so the rule was never applied), there is no H run: none may be listed, scored or cut, and the place drops out of the required runs and of the cut order, so N3k and the other runs are unaffected (§9.4 step 4). A cut of the H run is declared only when the list exists. The single pass records the file's sha256 and the statistics refuse a file that changed afterwards. The protocol says only that the list is a rule output; tying the declaration to the file is our reading.
36. **The list is made once.** `select --write` refuses to replace an existing `hard_select.jsonl`; `--overwrite` is for a logged deviation.
37. **Per-problem scores are committed.** `hard_select.jsonl` holds the two B0-sel scores of each N3k problem with ids and flags, and no dataset text (§3.6).
38. **No a′ or m′ for the H run.** §6.4 puts it in the per-run tables only; `stats.py` adds the two contrasts and nothing else.
39. **Capped samples.** The rule reads `correct` only. A sample cut at the token cap is scored on its last `\boxed{}` like any other (§5.6), so a capped sample with the right answer does not make its problem "failed".
40. **"One kind of machine"** is checked as one value each of `engine`, `dtype`, `gpu` and `eval_commit` over all 6,000 rows, at resume time in `generate.py` and again in `select`. Two Kaggle T4s report the same GPU name. A `--n-gpus 1` process on a two-T4 box records a joined name, so one pass uses one process layout. A pass resumed after any new commit, even a documentation-only one, is refused; redo it or log a deviation.
41. **A list of the other size is never left behind.** `select --write` stops if the other H training file, or its `eval_files` entry, exists from an earlier list.
42. **`B0-sel` is tied to `n3k` for scoring too**, not only for generation: `score.py` refuses any other run on `n3k`, and `B0-sel` on DEV.
43. **"The rule is fixed before the selection pass runs"** is checked as: the pass's single `eval_commit` is a commit of this repository that already holds `eval/select_hard.py`. `select` therefore runs in the git checkout (`--repo-root`).
44. **Prompt and gold provenance.** `select` recomputes the two B0 group hashes from the rows' own `prompt_sha256` and compares them with `prompt_ids.n3k`, and compares every `gold_answer` with the N3k file. It trusts the rows' `prompt_sha256`, which `generate.py` wrote.
45. **Unparsable golds stop the selection.** A gold that Math-Verify cannot parse would make its problem "failed" whatever the model wrote. N3k passed the answer filter (§3.2 step 6), so we expect none; `select` refuses the pass if `score.py`'s report lists one.
46. **`--health` follows the same pairing** as scoring: `B0-sel` on `n3k` only.
47. **The selection pass on the lab RTX 3060 (added by Emily's side, 2026-11-19).** At vLLM's default `gpu_memory_utilization` of 0.92 the engine asks for 11.04 GiB, while the 3060 has about 10.9 GiB free at startup, because its display holds about 1 GiB under Windows. So `run_session.py run` and `generate.py` take `--gpu-memory-utilization` for non-Ref runs. Without the flag the engine keeps vLLM's default, so Kaggle runs are unchanged, and Ref keeps 0.95 (§5.3). The value only sizes the KV cache; the sampling parameters, seeds, token cap and stop rules are unchanged. At 0.88, vLLM 0.33's CUDA-graph memory estimate left 1.58 GiB of KV cache, below the 1.69 GiB one request at `max_model_len` 12,288 needs, and 0.90 needed more memory than was free (10.77 GiB). So in this lab mode `run_session.py` also passes `--enforce-eager`. Without CUDA graphs that memory goes to the KV cache. Generation is slower. The sampling distribution is the same, but the drawn samples are not bit-identical to a Kaggle run of the same problems. On the lab PC, vLLM also needs `VLLM_USE_FLASHINFER_SAMPLER=0`: without nvcc, FlashInfer's top-k/top-p sampler cannot be JIT-compiled, so vLLM uses its PyTorch sampler with the same SamplingParams. The session record keeps every `VLLM_*` variable (`environment.vllm_env`). The §5.12 extraction tests need `pytest` in the eval env, which Kaggle images ship and the lab env installs. The code enforces one value of `engine`, `dtype`, `gpu` and `eval_commit` over the whole pass (reading 40). The memory share, `--enforce-eager` and the `VLLM_*` variables are recorded but not enforced; the B0-sel pass used one value of each (`docs/decisions.md`).

## 16. The `</think>` tie-merge bias and the pilot (deviations 3–8, `docs/deviations.md`)

**Status: adopted on 2026-11-22.** Both of us confirmed deviation rows 3–8 on 2026-11-21 (commit `aec75c5`), the row-4 pilot passed M1–M4, and the manifest's status is `adopted` (`docs/decisions.md`, 2026-11-22, "Row 3 adopted"). The code enforces the gate: `generate.py` refuses MATH-500 while the status is `proposed`.

```
python eval/think_tie.py build --model base|ref [--write [--replace]] [--write-hashes manifests/hashes.json] [--download]
python eval/think_tie.py check [--m1 [--rebuild [--download]]]
python eval/think_tie.py status adopted|withdrawn --note "<decisions.md entry>" --write-hashes manifests/hashes.json
python eval/close_probe.py run --tag T --adapter-dir DIR [--attempt A]        # Kaggle, one T4
python eval/close_probe.py check-p0 --dir results/raw/close_probe/T
python eval/close_probe.py check-p1 --results-root results/raw/row3
python eval/close_probe.py tc --logprobs results/raw/logprobs/<tag>.jsonl
python eval/k_rule.py choose-measured --budget-hours 120 --session <sessions/X.json> [--session ...] [--setup-1]
```

**The manifest.** `manifests/think_tie.json` holds a `status`, a `status_history`, and one entry per checkpoint, keyed `"<repo>@<revision>"`.
- `C.think_tie_entry` checks these fields before every use: `threshold`, `target_id`, 151668 is in C, EOS 151643 is not, `n_class` = the number of ids, `ids_sha256`, `bias` = the rule, and `logit_bias_sha256`.
- Recorded but not checked at use: `n_class_at`, `n_bit_identical`, `row_sha256`, `row_norm`, `eos_distance`, `shard`, `shard_sha256`, `shape`, `builder_sha256`, `built_at_head`, `tree_dirty`. `check --m1 --rebuild` compares `ids_sha256`, `n_class`, `row_sha256`, `shard_sha256` and the bias against a fresh build.
- Its sha256 and status sit in hashes.json `eval_files["manifests/think_tie.json"]`.

**Sampling.** `C.sampling_kwargs` adds `logit_bias` from the manifest.
- A checkpoint with no entry is refused. The committed manifest has no Ref entry, so Ref cannot be sampled until `build --model ref --write --write-hashes` has run.
- A `withdrawn` manifest gives no bias to any group.

**Rows.** Raw and score rows gain `logit_bias_sha256` (ext; null = no bias).
- The value is the bias of the request object the engine submitted (`GenOutput.logit_bias_sha256`). `make_row` refuses it if it differs from the manifest.
- It is in `RESUME_FIELDS` and `RERUN_FIELDS`. `check_existing` requires one value over every part file of a run.
- §5.12 item 8 is `checklist["8_logit_bias"]`.
- `engine.info()["model_runner"]` records V1 or V2 from vLLM's log line.

Readings the code takes:

48. **The tie class** is every row within L2 1e-3 of row 151668. The rows are compared in fp32, widened exactly from the bf16 safetensors bytes; no torch is needed. The ids hash is `sha256(json.dumps(sorted ids))` with default separators.
49. **`logit_bias_sha256`** is `sha256(json.dumps({str(id): float(b)}, sort_keys=True, separators=(",", ":")))`, null when there is no bias. Item 8 and the rows hash the submitted object's `logit_bias`, because vLLM's repr omits it.
50. **One entry.** The map is `{151668: ln|C|}`. `check_sampling` refuses more than 1,024 entries (the V2 runner's cap) and any non-int key.
51. **Legacy rows.** Rows written before deviation 3 have no `logit_bias_sha256`, and the field is read as null. This holds for non-MATH-500 rows only, because no MATH-500 row predates the field.
    - A score row made from such a row also leaves the field out, so re-scoring setup-1 files reproduces their bytes.
    - A run never mixes values: `generate.py` resume, `score.py` (one value per run; on MATH-500, the manifest's value) and `stats.py` (one value over all base-model runs) each refuse a mix.
    - B0-sel rows must have a null value (`select_hard.py`).
52. **The adoption gate.** On MATH-500 the manifest's status must be `adopted` or `withdrawn`, and its sha256 must equal its hashes.json entry. This compares two working-tree files, not git, so commit both together.
    - On DEV, `proposed` runs the bias, which is what the pilot needs.
    - `status` never goes back to `proposed`, `withdrawn` is final, and each change is logged with a note.
    - Item 8 and the rows compare against the status-aware value, so a withdrawn rule wants null.
53. **The hf-debug engine** applies the bias through transformers' `sequence_bias`, a logits processor that runs before the warpers.
54. **P0 seeds.** In attempt a, draw j of prefix i uses seed 10,000·(a+1) + 5,000·[no bias] + 100·i + j, with i < 50 and j < 100. The full log-prob request uses 1,000,000 + 10,000·a + i. No seed repeats within an attempt.
    - Attempt numbers are unique across the P0 directories next to each other: `run` refuses a used number, and `check-p0` flags one.
55. **The P0 prefix** is the training prompt ids plus `target_ids` up to the index of 151668, not including it.
    - The full log-prob request runs alone, because V2 sizes a batch's log-prob output by its widest request. The 200 draws then follow in one `generate` call that hits its cached prefix.
    - Every P0 request has `detokenize=False`.
    - `meta.json` records the runner, `has_triton`, `max_num_seqs`, `max_num_batched_tokens` and the sha256 of `raw_logprobs.npy`.
56. **The replica and its interval.** The replica applies vLLM's own `apply_top_k_top_p`, on the same GPU, to (raw log-probs + b)/T. That function is the Triton kernel: it keeps exactly k tokens and breaks ties by index.
    - Each expected p gets an interval [lo, hi] (`prob_interval`) that holds for any per-token noise up to δ = 0.05 nats on the raw log-probs.
    - For every token that could enter the top k, kept-set membership is decided at its two extreme perturbations (it and every lower token +δ/T, the rest −δ/T, and the reverse). This gives K_min ⊆ every reachable kept set ⊆ K_max.
    - Then hi = w_t e^{s} / (w_t e^{s} + Σ_{K_min−t} w e^{−s}), or 0 if t is never kept. lo = w_t e^{−s} / (w_t e^{−s} + Σ_{K_max−t} w e^{s}), or 0 if t can be dropped. Here s = δ/T.
    - Every draw also asks for `logprobs = 0`. Its own raw log-prob must lie within δ of the full request's value for the drawn token; otherwise M3 fails as a mechanics failure.
    - `np_top_k_top_p` is the numpy copy of the Triton semantics, used in the tests and in `check-p0`'s reported cross-check. `np_top_k_top_p_ties` is the PyTorch reference, which keeps every tie. `check-p0` requires runner V2 and Triton.
57. **The M3 tests are exact, against the interval:**
    - A count is too low only if P(X ≤ count) < α/2 at the lo probabilities. It is too high only if P(X ≥ count) < α/2 at the hi probabilities.
    - Pooled over prefixes: a Poisson-binomial at α = 0.001. Per prefix: a binomial at α = 0.01/50.
    - (i) is one-sided at 0.001 against the replica's own mass on the other ids of C, which is in practice 0.
    - The negative control is the no-bias arm's modal token. A failed control fails M3.
    - `check-p0` also requires: the full 50 × 2 × 100 grid with the declared seeds; the N1k-s0 adapter of its run config; this checkout's tie class and bias (the entry's hashes, so a later status change does not break the check); runner V2 with Triton; and the recorded `raw_logprobs.npy`.
58. **c(run), deviation 6.** For each invocation, take (last part `finished` − first part `started`); sum these over the invocations and divide by the outputs written, with q = 1.
    - An invocation is the parts of a run in one session that start within 5 minutes of each other, with status ok and on DEV. Failed or killed invocations wrote nothing and are left out.
    - Two session files with the same id are refused. Only records that ran with the manifest's bias count, except with `--setup-1` (deviation 5's exit). Students use N1k-s0's c.
59. **When no k fits:** k = 1, then `C.CUT_ORDER` is walked with H(1) recomputed after each cut, then MATH-250 (250 problems). With no H run, its place drops out. `recompute_measured` is the L656 recompute: over the remaining runs and the subset, k is only ever lowered.
60. **Deadline guard.** `--deadline-epoch` and `--ref-seconds-per-output` are optional, and the defaults are unchanged (shards of 50, no deadline). A shard starts only if now + 1.25 × max(longest shard so far, reference seconds × outputs) is no later than the deadline. If the first shard does not fit, the engine is not loaded and the record's status is `deadline`. `run_session.py` records `shard_size` and `deadline_epoch` in the session-start record, and notes it when a MATH-500 session runs without them.
61. **T_C** is |C| × p(151668) at the gold close position, from a teacher-forced logprob file of exactly the 50 DEV targets. On the lab 3060 it comes from `logprob_vllm.py --gpu-memory-utilization 0.88 --enforce-eager` (reading 47) and then `close_probe.py tc`.

## 17. The thinking-budget follow-up (docs/followup-budget-forcing.md, exploratory)

_Added 2026-12-02. The plan is a draft and nothing under it has run. It was written after the single scoring pass and changes no P1–P5 verdict._

```
python eval/budget_force.py plan     --source R --dataset {math500,dev} [--budgets B ...] [--source-root DIR] [--limit N]
python eval/budget_force.py generate --source R --dataset {math500,dev} --gpu G --session-id ID [--budgets B ...]
                                     [--prereg-commit SHA40] [--eval-commit SHA40] --adapter-dir DIR [--gate-record F]
                                     [--backend {vllm,fake,hf-debug}] [--source-root DIR] [--limit N] [--shard-size S]
                                     [--deadline-epoch T --ref-seconds-per-output S]
python eval/budget_force.py compose  --source R --budget B --dataset {math500,dev} [--source-root DIR] [--limit N]
                                     [--local-files-only]
python eval/budget_force.py check    --source R --budget B --dataset {math500,dev} [--source-root DIR] [--limit N]
                                     [--local-files-only]
python analysis/budget_forcing.py    [--results-root results] [--out-dir results/summary] [--replicate-root results-bfrep]
```

**Run ids.** `C.bf_run_ids()` gives the 16 derived runs in a fixed order: the ten `<R>@bf4096` in `C.BF_SOURCES` order, then `<R>@bf2048` and `<R>@bf1024` for N100-s0, N300-s0 and N1k-s0. `C.bf_parse(id)` returns `(R, B)` for these 16 and `None` for anything else.

**Files.**
- Forced rows: `results/raw/bf/<R>@bf<B>.forced.part-<gpu>.jsonl`. Side records: `results/raw/bf/<R>@bf<B>.side.part-<gpu>.jsonl`. On DEV both go to `results/raw/dev/bf/`. All of these are gitignored.
- The composed run is `results/raw/<R>@bf<B>.part-<gpu>.jsonl` (DEV: `results/raw/dev/`). `score.py` reads it like any other run.
- Count-only reports: `results/summary/bf/<R>@bf<B>.compose.json` and `.check.json` (DEV: `results/summary/bf/dev/`).
- The DEV pilot's three check records, `results/summary/bf/dev/N1k-s0@bf{4096,2048,1024}.check.json` (`budget_force.DEV_PILOT_CHECKS`), are committed. MATH-500 generation reads them (reading 70).
- Statistics: `results/summary/budget_forcing.json` and `.md`.

Readings the code takes where the plan leaves a choice open:

62. **Derived runs are resolved on the fly.** `C.get_run` builds the Run of a derived id, as it does for anchors. It is not added to `REGISTRY`, `SINGLE_PASS_RUNS` or `CUT_ORDER`. The Run is group `student`, priority `bonus`, `score_pass` `bonus` and `generated=False`, so `generate.py` refuses it. It copies the source's config, training data and seed, so `C.expected_adapter_sha256` gives the source's adapter. The bonus pass accepts it as the code stands. An id that contains `@bf` but is not one of the 16 gets the usual "unknown run id" error.
63. **The rule is the text of plan §2 item 1.** It is `C.bf_is_forced(ids, B)`: forced iff `len(ids) > B` and 151668 is not among `ids[:B]`. It applies to sample 0 only. Source rows of another sample are refused.
    - The plan's table of forced counts does not follow this rule for three students. Counted from the raw ids with the rule, N100-s0 is 137 / 94 / 76 (the table says 139 / 101 / 85), N100-s1 is 75 (78) and N100-d1 is 47 (48).
    - In each case the difference is exactly the outputs that ended by EOS within B ids without closing. The rule keeps them. The table appears to count every output with no close among its first B ids.
    - The other seven students match the table exactly.
64. **The cut is literal.** It is at `t[0..B)`, even when B splits a multi-byte character. The decoded prefix then ends in U+FFFD, inside the thinking region, which is not scored.
    - The review (2026-12-02) counted with the pinned tokenizer 13 forced prefixes that end in U+FFFD, over all ten students at all three budgets: N100-s0@4096; N100-s1@1024 and @2048; N100-d1@2048 and @4096; N300-s1@1024 (two) and @2048; N1k-s0@1024 and @4096; C1k-s0@1024 and @4096; H1k-s0@4096.
    - N100-s1, N100-d1, N300-s1, C1k-s0 and H1k-s0 run at B = 4,096 only, so 6 of the 13 are in the 16 planned runs: N100-s0@4096, N100-d1@4096, N1k-s0@1024, N1k-s0@4096, C1k-s0@4096 and H1k-s0@4096. The other 7 are at budgets the plan does not run.
    - The DEV pilot holds one such case (B = 1,024). Every forced prefix still decodes to exactly one `</think>` and ends in `\n</think>\n\n`.
    - The forced row's text is `decode(t[0..B) + close)` with the pinned base tokenizer (`skip_special_tokens=True`), followed by the engine's own continuation text.
    - Like Ref@8k (section 7.2), this text is not byte-identical to what one uninterrupted generation would have produced.
65. **The continuation request.**
    - The A.1 prompt ids are rebuilt with `PR.build_prompt`. Their sha256 and length must equal the source row's `prompt_sha256` and `n_prompt_tokens`.
    - Sampling is `C.sampling_kwargs("student", 0)` with only `max_tokens` changed, to `C.bf_continuation_max_tokens(B)` = 8,192 − B − 3.
    - The LoRA name is the source run id, for every budget.
    - `max_model_len` is 12,288, from `C.max_model_len` over the dataset's A.1 prompts, as for the source run. A request is refused if prompt + B + 3 + `max_tokens` > `max_model_len`. On MATH-500 the longest case is 813 + 8,192 = 9,005, so this never happens there.
66. **Forced-row fields.** `generate.make_row` builds the row from `generate.settings`:
    - These fields are this process's: `run_id`, `session_id`, `eval_commit`, `prereg_commit`, `engine`, `dtype`, `gpu`, `part`, `max_model_len`, `logit_bias_sha256` and `timestamp`.
    - The `FROM_SOURCE` fields are the source row's, and the code checks them equal. They include `adapter_path`, `prompt_sha256`, `n_prompt_tokens`, `sample_seed` (0) and `max_tokens`. `max_tokens` is the run's total cap of 8,192, not the request's; the request's value is in the side record.
    - `part` is this process's GPU index, and compose requires it to equal the source row's part.
    - The adapter directory actually loaded is in the session record (`adapter_dir`), not in the row.
67. **The final stop token.** Only the continuation's final EOS or stop-token id is stripped (`strip_final_stop`); stop-string tokens stay. `n_continuation_tokens` counts the stored continuation ids.
68. **Side records.**
    - There is one per forced row, with the fields `budget_force.SIDE_FIELDS`, written after the shard's rows.
    - `max_tokens_request` is the `max_tokens` of the request actually sent. Compose requires it to equal 8,192 − B − 3.
    - On resume, a row without a side record (a process killed between the two appends) gets one derived from the row. A side record without a row stops the run.
    - This repair needs no engine. It also runs when a part has nothing left to generate, so a later version still writes the side records a killed process lost; the session record lists them under `side_repair`. Without it, compose would refuse the run and no later version could complete it.
    - Compose checks every side field except `continuation_prompt_sha256`. That one needs the A.1 prompt ids, so only its form is checked.
69. **Order and shards.**
    - One process runs every budget of its source in one engine load, largest first, so a deadline stop leaves the smaller budgets for the next version.
    - A shard is `--shard-size` forced outputs of one budget, cut from that budget's items in dataset order.
    - A part with nothing left to generate does not load the engine.
70. **Guards on MATH-500.**
    - The follow-up's own predictions file (`budget_force.FOLLOWUP_PREDICTIONS_RE`, `predictions/<YYYY-MM-DD>-budget-forcing.md`) must be in the checkout. Where git is available, it must also be in the eval commit's tree. It is not committed today, so MATH-500 generation is refused by construction.
    - The DEV pilot must have passed (plan §6, `budget_force.check_dev_pilot`). The checkout must hold the three records `budget_force.DEV_PILOT_CHECKS`. Each must be the check record of its run on DEV, with `all_pass` true, every test M1–M5 passed, and M2 run on the composed rows. Where git is available, each must also be in the eval commit with the same bytes. The predictions file is committed before the pilot (plan §6 steps 2–3), so the predictions guard alone does not show that the pilot passed. `bf_math500.py` checks the same three records before pip and the anchor, so a closed gate costs no quota.
    - The GPU layout must be the source's. The source rows' parts must be exactly 0 … n-gpus − 1, and every problem of this process's share must be in source part `--gpu`. Any other layout would write rows that compose refuses on `part`.
    - `--prereg-commit` stays the §8 commit (`2a81e0e…`). The bonus pass requires one pre-registration commit over every row of the call, and the kept rows carry that one.
    - The session must be fresh: not one of the source's sessions. The analysis tells forced rows from kept rows by their session.
    - The source rows must carry the manifest's logit bias and R's adapter sha256 and settings.
    - The anchor rule is the one `generate.prepare` applies.
71. **The §5.12 checklist** uses `generate.py`'s functions for items 1–8.
    - Item 2, the 4,096-token cap check, runs as for every run (about 10 minutes per process with LoRA).
    - Item 4 runs twice: on the canonical kwargs (`4_sampling`) and on the requests actually sent (`4_continuation_requests`).
    - The session record keeps `checklist_ran`.
72. **Compose is all-or-nothing.** It refuses an existing composed file with other bytes, and a composed part file that the source does not have.
    - Beyond the checks the task lists, it also requires the forced rows' settings (`C.RERUN_FIELDS`), part and pre-registration commit to equal the source's, a forced session that is not a source session, a complete source with one bias, and a valid raw row everywhere.
    - It loads the pinned base tokenizer (`--local-files-only` reads it from the Hugging Face cache). Every forced row's text must start with `decode(the source's first B ids + the close ids, skip_special_tokens=True)`, the call `generate` uses. A text that only contains `"</think>"` somewhere is refused.
    - A forced row has `finish_reason` "length" exactly when it has 8,192 ids. The continuation's `max_tokens` is 8,192 − B − 3, so a length stop fills the cap. A stop-string stop that completes exactly at the 8,192nd id would also be refused (fail closed). In the ten sources' 5,000 rows (counted 2026-12-02), every "length" row has 8,192 ids, every row of 8,192 ids is "length", and no row stopped on a stop string.
    - On MATH-500 every source row (kept or forced) must be the row the single pass scored. It is checked against R's committed `results/scores/<R>.jsonl`: one score row per source row, equal on every field a score row copies from the raw row (`budget_force.RAW_COPIED`, equal to `score.py`'s `RAW_COPIED`), and `think_closed` equal to "151668 is in the source's ids". Score rows hold neither `output_text` nor `output_token_ids`, so a change to a source row's text alone, with ids and fields unchanged, is not visible to this check. A missing score file is a hard stop. On DEV this check is skipped.
    - On MATH-500 a forced row's session must also be none of the sessions in `results/scores/single_pass.json` (e.g. B0's), not only none of the source's. A missing `single_pass.json` is a hard stop.
    - Kept lines are byte-identical to the source lines except `run_id`.
    - `--limit N` (DEV) composes the first N DEV problems only.
73. **The mechanics tests (`check`).** `check` runs after compose: on DEV for the pilot, and on MATH-500 on every derived run before the bonus pass. It prints and writes counts only.
    - M2 compares every kept row of the composed run with its source row, and checks that no kept output has a forced row. Without a composed file, or with a composed file that lacks a kept row, M2 is "not run" (`ran` false, `pass` false). `all_pass` is then false and `check` exits 1. There is no flag for a check before compose: a record that opens the MATH-500 gate must show M2 run.
    - In M3, "a stop-string hit inside the prefix" means either a decoded prefix that contains a stop string, or a continuation stopped by a stop string with empty text.
    - M3 also reports, as a count and not a pass condition, how many continuations start with "Problem:". vLLM matches the stop string `"\n\nProblem:"` in generated text only, and the continuation prompt ends in `\n\n`. One uninterrupted generation would have stopped there.
    - M5 means the text starts with `decode(first B + 3 ids)`. The number of continuation texts equal to `decode(continuation ids)` is reported but is not a pass condition, because stop-string stops and incremental detokenization legitimately differ from it.
74. **The analysis.**
    - Every run is read at sample 0.
    - The cascade is computed with fallback B0 and again with B0z. It reports D(cascade, R) and D(cascade, fallback) with the pinned matrices of `analysis/stats.py`.
    - Forced rows are the rows whose session is none of R's. Every kept row must have R's `correct` and `correct_strict`, or the script stops.
    - The "none" point of the grid is R's own accuracy. Students the single pass cut are left out.
    - There is no Holm family: every p-value is unadjusted.
75. **The Kaggle kernel** (`eval/kaggle/bf_math500.py`).
    - It runs the session anchor through `run_session.py run --runs B0-anchor-<session>`, which `run_session.py` supports as it stands.
    - It copies earlier versions' `raw/bf/` files, anchors and session files itself, because `--resume-from` does not look in `raw/bf/`. It never attaches the source run's output as `--resume-from`.
    - It passes no `--budgets`, so `budget_force.py` takes the budgets from `C.bf_budgets_for`.
    - For deviation 8 it uses the students' 242 s per output. A continuation is at most 4,093 tokens, so this value is conservative.
    - The DEV pilot fetches the base weights once before the two processes start.
    - On MATH-500 it refuses to start, before pip and the anchor, unless the code input holds the three DEV-pilot records with `all_pass` true and M2 run (reading 70). The pilot itself (`DATASET = "dev"`) needs none.
    - The DEV pilot's source input is the k1122-row3 output (`raw/dev/N1k-s0.part-*.jsonl`, sample 0). The k1122-row3b output also holds `raw/dev/N1k-s0.part-*.jsonl`, but with samples 0–3; `check_source` refuses it, and attaching both is refused by the cell (`one()`).
76. **`stats.*` after the bonus pass.** Each budget-forcing session generates its own B0 anchor (`B0-anchor-<session>`), which is scored in the bonus pass with the derived run. `analysis/stats.py` reads every scored `B0-anchor-*` file as a post-pass session.
    - After such an anchor is scored, a fresh `analysis/stats.py` run differs from the committed `results/summary/stats.json` in `meta.run_ids` and `meta.score_commits`, and gains `sessions.post_pass_sessions` (written only when a post-pass anchor exists, so absent today); `meta.stats_commit` changes too. Every verdict stays equal. The derived runs themselves never enter `stats.py`.
    - `stats.*` is then regenerated and committed, with a `docs/decisions.md` entry that says why it changed and that no verdict changed.
77. **Replicates** (_added 2026-12-04_; plan §5, deviation row 20). N300-s1@bf4096 and N3k-s0@bf4096 were generated twice. The copy under `results/` is the derived run. The other copy is the replicate.
    - **Where.** The replicate lives in a results root of its own, `results-bfrep/` next to `results/` (`analysis/budget_forcing.py --replicate-root`, default `<results root>/../results-bfrep`). It never goes into `results/`: both N300-s1 sessions are `k1203-bf-n300-s1-v1`, so the forced files, the side records, the anchor and the session record have the same names in both copies.
    - **Tools.** `budget_force.py` and `score.py` are unchanged. `compose` and `check` run with `--results-root results-bfrep --source-root results`, and the bonus pass with `--results-root results-bfrep`. Both read `scores/single_pass.json` and `scores/<R>.jsonl` in their results root, so the replicate root holds byte copies of those two files. The analysis stops if a copy is missing or differs from the original.
    - **Which runs.** Only `budget_forcing.REPLICATE_RUNS` (these two ids). A score file of another derived id in the replicate root stops the analysis: a further replicate needs a logged deviation.
    - **Checks.** Forced rows are told from kept rows by session, as for the derived run. In both copies every kept row must score as R's row. The two copies must force the same problems. If every forced row has the same `timestamp` in both copies, the analysis stops: the replicate root then holds the derived run's own rows. Session ids cannot show this, because the two N300-s1 sessions share one.
    - **What is reported** (the "Replicates" table of `budget_forcing.md`, `replicates` in the JSON): the accuracy of each copy; replicate − derived; the forced rows correct in each copy; the forced problems whose `correct` differs, and in which direction. There is no interval, no test and no average, and `correct_strict` is not compared (plan §3).
    - **One number more than plan §5 names:** `n_forced_same_output_fields`, the forced problems whose two score rows agree on every field of `budget_forcing.OUTPUT_FIELDS` (token counts, finish reason, extracted answer, parse status, scores, markers). Score rows hold no token ids, so this is the closest a score row comes to "the same output".
    - **The seed.** Both copies were requested with seed 0 (`C.sampling_kwargs("student", 0)`, reading 65). The replicate is therefore not an independent sample. The copies differ only where the two sessions' arithmetic differed, which protocol §5.9 calls engine non-determinism. The comparison shows how reproducible a derived run is across sessions.
    - **Order.** A replicate whose derived run has no score file is listed as "not compared", with no number. The replicate enters no other part of the analysis; a test checks that the derived runs' section and the cascade are equal with and without it.
    - **Which copy is which** is not checked by code: no row field names the Kaggle account. The table's footnotes print each copy's forced-row timestamps and sessions. The `justaboringname` continuations ran from 2026-12-03 22:21Z (N300-s1) and from 2026-12-04 01:00Z (N3k-s0), by their session records.
    - **Its anchor.** The replicate session's anchor is scored in the replicate root with the replicate. Neither `analysis/stats.py` nor this analysis reads it; its accuracy is in `results-bfrep/summary/scoring/math500/B0-anchor-<session>.json` only. Whether it should be reported is open.
    - **Not tried on real files.** Tested with toy rows only (`analysis/tests/test_budget_forcing.py`, and `test_a_replicate_in_a_results_root_of_its_own` in `eval/tests/test_budget_force.py`). The replicate outputs have not reached this repo. _Update 2026-12-04 at 21:34Z:_ `compose` and `check` ran on both real replicates in `results-bfrep/` (N3k-s0 at 21:34Z, N300-s1 at 21:39Z) and pass (decisions.md, 2026-12-04). The bonus pass on the replicates and this analysis's replicate section ran on real files at 21:43Z (decisions.md, 2026-12-04).

Not verified without the DEV pilot (vLLM 0.33.0; the pilot's M1–M5 test them):
- vLLM accepts a token prompt that ends in [198, 151668, 271] and applies the LoRA to its prefill as for any prompt.
- Stop strings are matched on generated text only, never across the prompt (M3).
- `CompletionOutput.text` is the continuation only, detokenized cleanly after the prompt's last ids (M5).
- On an EOS stop the EOS id is in `token_ids`, as for every other run.
- `max_tokens` counts new tokens only, and a request whose prompt + `max_tokens` fits `max_model_len` gets all of them.
- The deviation-3 bias applies from the continuation's first token, so a continuation may write another `</think>`. The scored region is after the last one.
- Seed 0 with the new prompt is a fresh random stream, not the continuation of the source's stream (plan §3).
