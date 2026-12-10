# Evaluation line

Owner: Yihan (roles can swap). Machines: the Mac Studio for prompts, reference passes, scoring and statistics; Kaggle T4 ×2 for every generation. Protocol: [§5](../docs/protocol-distillation.md#5-evaluation-procedure) (evaluation), §6 (metrics), §7 (statistics), §8 (blind scoring) and the week-1 checklist in §12.

Every script runs from the repo root (`python eval/score.py ...`), and every path flag defaults to the protocol path. Unit tests: `python -m pytest -q eval/tests analysis/tests`.

## Files

| File | What it does | Runs on | Protocol |
|---|---|---|---|
| `common.py` | Pins, generation settings, run registry, data loaders, the three guards, paths, row schema | (library) | §2, §5.3–5.5, §8, §11 |
| `prompts.py` | Prompt token ids and hashes of every group; `hashes --write-hashes` stores them in `manifests/hashes.json` | Mac | §5.2, §5.12 item 3, App. A |
| `render_b0m.py` | Renders the 500 Minerva 4-shot B0m prompts with lm-eval 0.4.13; `--count-tokens` checks doc 0 = 690 tokens | Mac | §4.1, App. A.3 |
| [`kaggle/README.md`](kaggle/README.md) | How to run a Kaggle session: the datasets to upload, notebook settings, resume | Kaggle | §5.11, §12 |
| `kaggle/day1_check.py` | Python, GPUs, install, tokenizer and output-cap assertions, a 10-prompt generate, the seed check | Kaggle | §12, §5.3 |
| `kaggle/run_session.py` | One Kaggle session: the session anchor, then both T4 processes of `generate.py` per run; `measure-r`; `record-quota` | Kaggle | §5.3, §5.9, §5.11 |
| `make_random_adapter.py` | The random r = 64 adapter (B ~ N(0, 0.02)) for the week-1 parity test | Mac | §5.3 |
| `logprob_ref.py` | Per-token log-probs of DEV targets, transformers fp32 (+ PEFT adapter) | Mac | §5.8 (b), §5.3 |
| `logprob_vllm.py` | The same log-probs through vLLM fp16 (+ LoRA), `prompt_logprobs=0` | Kaggle | §5.8 (a), §5.3 |
| `compare_logprobs.py` | Non-finite count, max and mean \|Δ log-prob\|, and the parity pass rule | Mac | §5.8, §5.3 |
| `measure_r.py` | R, the aggregate tokens/s of one T4 ×2 session | Kaggle | §5.7 |
| `k_rule.py` | L̄, H(k) and the chosen k (and the recomputation after N1k-s0) | Mac | §5.7 |
| `think_tie.py` | The `</think>` tie class of a checkpoint from its safetensors, and `manifests/think_tie.json` (deviation 3, adopted 2026-11-22) | Mac / Kaggle | INTERFACES §16 |
| `close_probe.py` | The deviation-4 pilot: P0 close-point probe (Kaggle), M3 / M4 checks and T_C (anywhere) | Kaggle / Mac | INTERFACES §16 |
| `engines.py` | The vLLM engine, plus a fake and an HF-debug engine for DEV only | (library) | §5.3, §5.10 |
| `generate.py` | Raw outputs of one run on one GPU: guards, the §5.12 checklist, shards of 50, resume | Kaggle (DEV debugging: Mac) | §5.2–5.5, §5.9, §5.11 |
| `extract.py` | Answer region, last `\boxed{}`, parse status, the Math-Verify calls | (library) | §5.6 |
| `score.py` | Scores DEV, the early B0m/Ref pass, the single MATH-500 pass, the bonus pass; `--health` is score-free | Mac | §5.6, §8 |
| `select_hard.py` | The H1k rule: reads the scored selection pass (B0-sel on the N3k problems), writes `manifests/hard_select.jsonl`, `manifests/hard_stats.json` and the training file; `build` rebuilds the file from the manifest | Mac (`build`: lab PC) | §3.2 step 15, change 25 |
| `markers.py` | Style markers per output (called by `score.py`) and the teacher values | Mac | §6.2, §6.3 |
| `grader_audit.py` | The blinded 100-output hand audit | Mac | §5.6 step 6 |
| `../analysis/stats.py` | Every pre-registered test and table | Mac | §7 |
| `../analysis/figures.py` | The accuracy-against-N figure of the report, from `stats.json` only | Mac | §11 |
| `requirements-eval.txt` | The Kaggle pins: `vllm==0.33.0`, `math-verify[antlr4_11_0]==0.9.0` | Kaggle | §4.1 |

## Environments

- **Mac, prep env** (`~/venvs/bc3705-prep`, Python 3.11, `prep/requirements-prep.lock`): `score.py`, `markers.py`, `compare_logprobs.py`, `make_random_adapter.py`, `k_rule.py`, `grader_audit.py`, `analysis/stats.py`, `render_b0m.py --count-tokens`, the tests.
- **Mac, figure env** (`~/venvs/bc3705-fig`): matplotlib only, for `analysis/figures.py`. It is not in the prep lock, so the prep env's numpy stays as pinned.
- **Mac, lm-eval env**: `lm-eval[math]==0.4.13` only, for `render_b0m.py`. It is never installed on Kaggle (§4.1).
- **Mac, fp32 reference env**: torch, transformers and peft for `logprob_ref.py`. §4.1 does not pin it; the versions are written into every row (`engine`).
- **Ref prompt hashes** need jinja2 (the Qwen3 chat template), which the prep env lacks.
- **Kaggle**: `pip install -r eval/requirements-eval.txt`. Commit its `pip freeze` as `eval/requirements-eval.lock`.

## Order of work

**1. Day-1 check (Kaggle).** Run `kaggle/day1_check.py` in a "Save & Run All" version, set up as in [`kaggle/README.md`](kaggle/README.md). Read the quota meter before and after, and record it with `run_session.py record-quota` (§5.7). If vLLM 0.33.0 fails, pin the fallback release (§4.1). The scripts that run on Kaggle below also take `--data-root /kaggle/input/bc3705-data --results-root /kaggle/working/results`.

**2. B0m rendering and prompt hashes (Mac).** In the lm-eval env:
```bash
python eval/render_b0m.py --write-hashes manifests/hashes.json
```
It asserts that lm-eval's own `test_docs()` lists the same 500 problems as our pinned file, renders from the pinned rows, and prints the `eval_files` entry last. Then, in the prep env:
```bash
python eval/render_b0m.py --count-tokens          # doc 0 must be 690 tokens; longest + 8,192 <= 12,288
python eval/prompts.py hashes --dataset math500 --groups B0 B0z B0m --write-hashes manifests/hashes.json
python eval/prompts.py hashes --dataset dev --groups B0 B0z --write-hashes manifests/hashes.json
```
The Ref hashes need transformers and jinja2 together. The prep env has no jinja2 and the lm-eval env has no transformers. The fp32 reference env has both, because torch brings jinja2. There, run the same two commands with `--groups Ref`. The runs merge per dataset, and the `transformers` field records the version of the last run. Commit `hashes.json` before the first MATH-500 generation (§8).

**3. DEV checks (Mac and Kaggle; gate 1b).**
- **Harness debugging** on DEV only, with `generate.py --backend fake` on the Mac or vLLM on Kaggle. `score.py --dataset dev` may run any time.
- **Dtype check** (§5.8), on 50 DEV targets:
  ```bash
  python eval/logprob_vllm.py --tag vllm-base-fp16 --n 50                         # Kaggle
  python eval/logprob_ref.py --tag ref-base-fp32 --n 50                           # Mac
  python eval/compare_logprobs.py results/raw/logprobs/vllm-base-fp16.jsonl results/raw/logprobs/ref-base-fp32.jsonl \
      --out results/summary/logprobs/dtype-base.json
  ```
  Copy the Kaggle log-prob files into `results/raw/logprobs/` on the Mac before comparing. Any non-finite vLLM value (`rule_5_8a`) triggers the fp32 fallback. The other trigger, a run of ≥ 50 token id 0, is checked on N1k-s0's first generation.
- **LoRA parity test** (§5.3), with the random adapter. Build it on the Mac and upload it as a private Kaggle Dataset:
  ```bash
  python eval/make_random_adapter.py                                              # prints the sha256
  python eval/logprob_vllm.py --tag vllm-random-r64-fp16 --n 20 --adapter-dir <dir> --adapter-sha256 <sha>   # Kaggle
  python eval/logprob_ref.py --tag ref-random-r64-fp32 --n 20 --adapter-dir checkpoints/random-r64 --adapter-sha256 <sha>
  python eval/compare_logprobs.py results/raw/logprobs/vllm-random-r64-fp16.jsonl results/raw/logprobs/ref-random-r64-fp32.jsonl \
      --base-ref results/summary/logprobs/dtype-base.json \
      --bare-a results/raw/logprobs/vllm-base-fp16.jsonl --bare-b results/raw/logprobs/ref-base-fp32.jsonl \
      --out results/summary/logprobs/parity-random-r64.json
  ```
  It passes if mean |Δ| ≤ 2 × the base value, and the adapter moves the fp32 mean log-prob by more than that. Repeat both checks with the N1k-s0 adapter before any student is generated on MATH-500. One 50-row file per side serves both: compare them without `--base-ref` for §5.8, and with it for the parity rule, which always uses the first 20 targets. The N1k-s0 parity summary (e.g. `results/summary/logprobs/parity-n1k-s0.json`) is the `--gate-record` that every student generation on MATH-500 requires (`generate.py` and `run_session.py run`): it must say `parity.pass: true` and carry N1k-s0's adapter sha256, and if its `rule_5_8a` fired, only `--dtype float32` may generate.
- **Speed and length** of B0, B0z and Ref on 50 DEV problems, and B0 on DEV for the gate-2 comparison (§5.10).

**4. Measure R and choose k (Kaggle, then Mac).** Run `k_rule.py lbar`, then `run_session.py measure-r --lbar <L̄>`, then `k_rule.py choose`. Copy the printed k into `docs/decisions.md` before B0's first MATH-500 generation. After N1k-s0 has been generated, run `k_rule.py recompute`: k may go down, never up.

**4b. The selection pass for H1k (protocol §3.2 step 15, change 25).** It may run once change 25 is agreed and committed. It uses no MATH-500 problem, so it needs no `--prereg-commit` and has no session anchor.
```bash
python eval/prompts.py hashes --dataset n3k --write-hashes manifests/hashes.json      # Mac, once (already committed)
python eval/kaggle/run_session.py run --session-id <id> --dataset n3k --k 2 --runs B0-sel \
    --eval-commit <40-hex> --data-root <data> --results-root <results>                # real engine only
python eval/score.py --dataset n3k --run B0-sel --k 2                                 # Mac; may be looked at any time
python eval/select_hard.py select                                                     # prints W and the size; writes nothing
python eval/select_hard.py select --write --write-hashes manifests/hashes.json        # once; then commit manifests/
python eval/select_hard.py build                                                      # lab PC: rebuilds data/train/H1k.jsonl
```
The rule is fixed in the protocol: a problem is failed if both samples score 0, and H1k is the first 1,000 failed problems by rank (H300, the first 300, if fewer than 1,000 fail; no run below 300).
- **On the lab 3060** (one GPU), the same `run_session.py run` command takes `--n-gpus 1`, and it runs in fp16 as on the T4. Use one layout for the whole pass: on a two-T4 box, a `--n-gpus 1` process records a different GPU name than the two-process layout.
- The whole pass must come from one kind of machine and one code commit: `generate.py` refuses to resume a pass on another, and `select` refuses rows with more than one engine version, dtype, GPU model or `eval_commit`. That commit must already hold `eval/select_hard.py`, so run `select` in the git checkout.
- `select` also checks that the rows were made from the committed B0 prompts (`prompt_ids.n3k`), scored against this N3k file's golds, and that `score.py`'s report lists no gold that could not be parsed.
- `select --write` refuses to replace an existing list. After it, record W, the size, the run id and the machine in `docs/decisions.md` (§8) and commit that with `manifests/hard_select.jsonl` and `manifests/hard_stats.json`.
- `build` re-checks that the committed list follows the rule, rebuilds the file, checks its sha256 and prints the values for `configs/runs/H1k-s0.yaml`.
- The single scoring pass and `analysis/stats.py` read `manifests/hard_stats.json` (`--manifests`). They accept only the H run the rule gave: `H1k-s0`, `H300-s0`, or none if fewer than 300 problems failed. Without the file (the selection pass never finished) there is no H run either: none may be listed, scored or cut, and no other run is affected. The single pass records the file's sha256, and the statistics refuse a file that changed afterwards.

**5. Generation (Kaggle).** It starts after the pre-registration commit and gate 1b, with B0, B0z, B0m and Ref. (Ref was cut on 2026-12-05 by deviation row 22 and is not generated.) Students follow once gate 2 has passed, in the §9.5 order (students on MATH-500 also need `--gate-record`, step 3). For each adapter, print the `adapter:` block of its run config with `python eval/generate.py adapter-block --adapter-dir <dir> [--epoch-dir 1=<dir> --epoch-dir 2=<dir>]` and paste it into `configs/runs/<id>.yaml` (the training line's file):
```bash
python eval/kaggle/run_session.py run --session-id <id> --dataset math500 --k <k> --runs B0 B0z \
    --prereg-commit <40-hex> --eval-commit <40-hex> --data-root <data> --results-root <results>
```
Each session generates its B0 anchor first (§5.9). Before the single pass, only `score.py --health` (score-free) may be looked at, and only B0m, Ref and Ref@8k may be scored (`score.py --dataset math500 --run B0m --run Ref --run Ref@8k`).
- **Byte-identity re-run (§5.9).** `N1k-s0-rerun` runs in a session that generated no N1k-s0 row, with N1k-s0's raw parts copied in (`--resume-from`) and N1k-s0's settings; `generate.py` refuses otherwise.
- **§5.8 fp32 fallback.** After recording it in `docs/decisions.md`, run `python eval/generate.py archive-fp16` on the merged `results/`. It moves (never deletes) every fp16 MATH-500 part to `results/raw/fp16/raw/`, which every reader takes as `--results-root results/raw/fp16` (e.g. `score.py --health`). Then re-generate with `run_session.py run --dtype float32 --n-gpus 1 --pipeline-parallel-size 2`.

**6. The single scoring pass (Mac, after gate 3).**
```bash
python eval/score.py --dataset math500 --single-pass --k <k> --runs <every scored core and control run> [--cut <runs>] \
    [--subset math250] [--drop-anchor <session id>] [--local-files-only]
```
It runs once: it refuses if `results/scores/single_pass.json` exists. Before it writes anything it checks guard (i) with git (below), that every MATH-500 row comes from the real engine, and that every run is complete. `--subset math250` (§9.4 step 7) needs every `CUT_ORDER` run declared cut and `--k 1`. `--drop-anchor` leaves out an anchor a failed process left incomplete (only an incomplete one), and records it. A grading worker that dies twice on one output stops the pass: a dead worker is not a Math-Verify timeout. A script that calls `score.main` needs an `if __name__ == "__main__":` guard, because every spawned worker imports it. `--local-files-only` keeps the tokenizers off the Hub (an HTTP 429 once stalled a pass for 239 s). Then `grader_audit.py draw` and `report` (§5.6 step 6; `draw` ran on 2026-12-02, and deviation row 21 cuts the audit, so `report` is not run), then the bonus runs with `--bonus-pass`, which also takes the anchors of sessions after the single pass and a re-run made after it.

**7. Markers (Mac).** `score.py` writes the six marker fields into every score row (`n_reflection_li` is the Li et al. keyword-bank variant, §6.2, descriptive). The teacher values come from `python eval/markers.py teacher` (N1k and DEV targets only, so it may run any time).

**8. Statistics (Mac).** `python analysis/stats.py` reads only `results/scores/`, `results/summary/teacher_markers.json` and `manifests/hard_stats.json` (and, for the §6.3 DEV crossings, the DEV score rows). It refuses to run before the single pass.

**8b. The main figure (Mac, figure env).** `python analysis/figures.py` reads `results/summary/stats.json` and writes `results/figures/accuracy_vs_n.{pdf,png,json}`. The JSON holds the plotted values, the run ids and the commits. The intervals are each run's accuracy ± 1.96 × its SE from `stats.json`; they are not paired.

**DEV score rows** are written to `results/raw/scores-dev/<run_id>.jsonl`, under the gitignored `results/raw/`: they carry `gold_answer`, the DEV `expected_answer`, which is dataset text (§3.6). Their per-run reports in `results/summary/scoring/dev/` hold counts and accuracies only.

**9. The thinking-budget follow-up (exploratory, after the single pass; [docs/followup-budget-forcing.md](../docs/followup-budget-forcing.md)).** It changes no P1–P5 verdict. Its gates are in plan §6: agreement, a deviation row, a committed `predictions/<date>-budget-forcing.md`, and the DEV pilot.
```bash
python eval/budget_force.py plan --source N1k-s0 --dataset math500          # forced counts from token ids; writes nothing
# DEV pilot on Kaggle: eval/kaggle/bf_math500.py with DATASET = "dev" (kaggle/README.md section 7). Then on the Mac,
# for each B in 4096 2048 1024 (compose first: check needs the composed run for M2):
python eval/budget_force.py compose --source N1k-s0 --budget B --dataset dev --limit 50 --source-root results/raw/row3
python eval/budget_force.py check   --source N1k-s0 --budget B --dataset dev --limit 50 --source-root results/raw/row3
# commit results/summary/bf/dev/N1k-s0@bf{4096,2048,1024}.check.json once all three pass (the MATH-500 gate reads them)
# after the pilot passes: one Kaggle version per student (bf_math500.py), then for each derived run:
python eval/budget_force.py compose --source N1k-s0 --budget 4096 --dataset math500
python eval/budget_force.py check   --source N1k-s0 --budget 4096 --dataset math500   # must pass before scoring
python eval/score.py --dataset math500 --bonus-pass --run N1k-s0@bf4096 --run B0-anchor-<session>
python analysis/budget_forcing.py                                          # results/summary/budget_forcing.{json,md}
# the two replicates (N300-s1@bf4096, N3k-s0@bf4096; deviation row 20) live in a results root of their own:
mkdir -p results-bfrep/scores
cp -n results/scores/single_pass.json results/scores/N300-s1.jsonl results/scores/N3k-s0.jsonl results-bfrep/scores/
python eval/budget_force.py compose --source N300-s1 --budget 4096 --dataset math500 --results-root results-bfrep --source-root results
python eval/budget_force.py check   --source N300-s1 --budget 4096 --dataset math500 --results-root results-bfrep --source-root results
python eval/score.py --dataset math500 --bonus-pass --results-root results-bfrep --run N300-s1@bf4096 --run B0-anchor-<its session>
python analysis/budget_forcing.py                                          # now with the "Replicates" table
```
- `generate` refuses MATH-500 until the follow-up's predictions file is committed and the DEV pilot has passed: the three check records above must be in the checkout (and in the eval commit), each with `all_pass` true and M2 run on the composed rows. It also needs guard (i) with the §8 commit, this session's anchor, the N1k-s0 parity record and the source's GPU layout.
- `compose` checks the derivation before it writes anything, and never overwrites a composed file with other content. It loads the pinned tokenizer (add `--local-files-only` to use the cache). Every forced row's text must start with the decoded prefix, and a "length" stop must have exactly 8,192 ids. On MATH-500 every source row must equal R's committed score row on the fields score rows copy, and a forced row may carry no session of `single_pass.json`.
- `check --dataset math500` runs on every derived run before its bonus pass and must pass (exit 0). It prints counts only.
- `analysis/budget_forcing.py` computes the cascade section from the single-pass scores today. Its budget-forcing section fills in as derived runs are scored.
- **Replicates** (_added 2026-12-04_; plan §5, deviation row 20, INTERFACES reading 77). The second copy of N300-s1@bf4096 and of N3k-s0@bf4096 goes into `results-bfrep/` (its `raw/` is gitignored), never into `results/`: both N300-s1 sessions are `k1203-bf-n300-s1-v1`, so the files have the same names. The Kaggle output's `results/raw/bf/`, anchor parts, `results/raw/logs/` and `results/sessions/` go to the same places under `results-bfrep/`. `compose` and the bonus pass read `scores/single_pass.json` and `scores/<R>.jsonl` in their results root, hence the two `cp -n` copies; the analysis stops if a copy differs from the original. `budget_force.py` and `score.py` are unchanged. The analysis reads `results-bfrep/scores/` by itself (`--replicate-root` names another folder) and shows the two copies side by side; the replicate enters no other number. Both copies were requested with seed 0, so the replicate is not an independent sample.
- **`stats.*` after the bonus pass.** Once a budget-forcing session's anchor (`B0-anchor-<session>`) is scored, a fresh `analysis/stats.py` run differs from the committed `results/summary/stats.json` in `meta.run_ids` and `meta.score_commits`, and gains `sessions.post_pass_sessions` (absent today); `meta.stats_commit` changes too. Every verdict stays equal. Regenerate `stats.*` then and commit it with a `docs/decisions.md` entry.
- The readings the code takes are INTERFACES.md section 17.

## The three guard rails

Each one is a hard stop, never a warning (`common.py`).
1. **Pre-registration (guard i).** `generate.py` refuses MATH-500 without `--prereg-commit <40-hex>`, and that commit goes into every row (§8). The checkout must hold a dated `predictions/<YYYY-MM-DD>-distillation.md`; where it is a git checkout, the commit must exist, contain that file and precede the eval commit. On Kaggle's `git archive` copy only the file is checked, and `score.py` repeats the git checks on the Mac, refusing unless every MATH-500 row carries one and the same such commit. `stats.py` checks that every row carries the commit recorded in `single_pass.json`.
2. **Blind scoring (guard ii).** `score.py` scores MATH-500 only as follows:
   - B0m, Ref and Ref@8k early;
   - every other core and control run in the single declared pass. Each run must be scored, or declared cut in the §9.4 order, and every run must be complete. The pass runs once;
   - bonus runs only after the single pass.

   DEV may be scored any time (§5.10).
3. **Real engine only (guard iii).** Only the vLLM backend may generate on MATH-500. The fake and HF-debug backends refuse it (§5.10). `generate.py` also checks the engine it actually built (`is_real`), and `score.py` refuses MATH-500 rows whose `engine` is not `vllm==…`.

The earlier direction's code (cross-layer KV sharing) is [`vartrack.py`](vartrack.py); it stays as it is.
