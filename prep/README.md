# Data line

Owner: Yihan (roles can swap). Machine: Mac Studio. Protocol: [§3](../docs/protocol-distillation.md#3-data-pipeline) and the week-1 checklist in [§12](../docs/protocol-distillation.md#12-roles-and-week-1-checklist).

Dataset text is never committed. `data/` is gitignored; [`manifests/`](../manifests/) holds ids, counts and hashes only.

| File | What it does | Protocol |
|---|---|---|
| `download.py` | Shards 0–7 and GSM8K test (sha256 = LFS oid at the pinned revision) and MATH-500 (protocol pin) | §3.1, §3.2 step 1 |
| `build_pool.py scan` | Every COT row: assertions, template, exact token count, length filter | §3.2 steps 2–5, 7 |
| `build_pool.py verify` | Answer filter: exactly one `\boxed{}`, Math-Verify against `expected_answer` | §3.2 step 6 |
| `decontam.py` | 13-gram, 8-gram and fuzzy checks against MATH-500 and GSM8K → `manifests/blocklist.jsonl` | §3.3 steps 1–4, 6 |
| `make_subsets.py` | Fixed order, one solution per problem, DEV, exemplars, reserve pool, nested subsets → id manifests | §3.2 steps 8–11 |
| `materialize.py` | Builds every data file from the manifests, C1k and S1k, and `manifests/hashes.json` | §3.2 steps 13–14, §3.4–3.6 |
| `audit.py` | TF-IDF paraphrase audit: the sheet and one verdict file per rater; blocks confirmed pairs | §3.3 step 5 |
| `corrupt.py` | C1k number corruption and S1k step shuffle | §3.4, §3.5 |
| `tests/` | Unit tests (`python -m pytest -q prep/tests`) | §12 |

## Environment

Python 3.11 and the pins in `requirements-prep.lock`:

```bash
python3.11 -m venv ~/venvs/bc3705-prep && ~/venvs/bc3705-prep/bin/pip install -r prep/requirements-prep.lock
```

The numpy build matters: C1k and S1k draw from `numpy.random.Generator`, whose streams are only guaranteed for the same numpy version (§3.6).

## Full build (Yihan's Mac, about 25 minutes)

```bash
python prep/download.py
python prep/build_pool.py all
python prep/decontam.py
python prep/make_subsets.py
python prep/audit.py sheet
python prep/materialize.py
```

`decontam.py` stops if its n-gram counts differ from the research-phase measurement (`docs/research/ngram8_report.txt`).

## Paraphrase audit (both of us)

`audit.py sheet` writes the pairs with their text to `data/audit/pass<k>.md` and one verdict file per rater, `manifests/audit_pass<k>_yihan.jsonl` and `manifests/audit_pass<k>_emily.jsonl`. Each of us sets `same` to `true` or `false` in our own file, without looking at the other's, and commits it. Then:

```bash
python prep/audit.py apply
```

A pair is blocked if either of us says `true`. If the pass confirms a leak, `apply` prints the two commands that regenerate the subsets and write the next pass, which covers only the newly entered problems. The audit is complete when a pass confirms no leak. The training files built before that are provisional; the reserve-pool files can be used for smoke tests at any time.

## Freezing (before the pre-registration commit, §8)

1. Commit `prep/`. `manifests/hashes.json` records the commit and tree hash of `prep/`, so the code must be committed before the files are built.
2. Run `python prep/materialize.py` again. It warns while `prep/` has uncommitted changes.
3. Commit `manifests/`. After the pre-registration commit they are frozen.

Still open: the 500 rendered B0m prompts (§4.1). The eval line renders them and adds their hash under `eval_files` in `hashes.json`; `materialize.py` keeps that key.

## Rebuilding the data files on another machine (lab PC)

The answer filter depends on Math-Verify's wall-clock timeouts, so the pool is not rebuilt elsewhere. The committed manifests name every row, and the text comes straight from the pinned shards:

```bash
python prep/download.py
python prep/materialize.py --from shards --check
```

`--check` exits with an error if any built file differs from `manifests/hashes.json`. Do not train on a file that fails it (§3.6). It needs the committed manifests, the eight shards, and the pinned tokenizer (downloaded from Hugging Face on first use).

## Built files

All JSONL rows have the fields `rank, uuid, problem_id, source, license, url, user_url, username, problem, reasoning_content, content, expected_answer, n_tokens`. `training/train_common.py::load_rows` reads them as they are.

| File | Rows | For |
|---|---|---|
| `data/train/N100.jsonl`, `N300.jsonl`, `N1k.jsonl`, `N3k.jsonl` | ranks 1–100 / 300 / 1,000 / 3,000 | N-sweep runs; E1 trains on `N1k.jsonl` |
| `data/train/N100-d1.jsonl` | ranks 3,001–3,100 | data-draw replicate |
| `data/train/C1k.jsonl`, `S1k.jsonl` | the N1k rows, same order and uuids | corruption and shuffle controls |
| `data/dev/DEV.jsonl` | the last 200 problems of the order | DEV (§5.10); gold is `expected_answer` |
| `data/exemplars/exemplars.jsonl`, `b0_prefix_E0..3.txt` | 16 | B0 4-shot prompts (Appendix A.2) |
| `data/reserve/smoke300.jsonl` | the first 300 reserve-pool problems | smoke runs (never a reported run) |
| `data/reserve/longest240.jsonl` | the 240 longest reserve-pool examples, longest first | §4.5 memory test |

The run configs take `train_file_sha256` from `files` in `manifests/hashes.json`, and `manifest_sha256` from the key of that name.

MSE rows are CC BY-SA 4.0 and AoPS rows CC BY 4.0 (§3.7). The `url`, `user_url` and `username` fields carry the attribution.
