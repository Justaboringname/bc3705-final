# Kaggle sessions for the eval line

_Last updated: 2026-11-26_

How to run generation on Kaggle T4 ×2 (protocol §4.1, §5.3, §5.7, §5.11, §12). Every session runs as a **"Save & Run All" version**, never interactively (§5.11). Kaggle's menu names below are as we expect them; where the UI differs, follow its equivalent.

## 0. Once, on the Mac: upload three private Kaggle Datasets

| Dataset | Contents | When to make a new version |
|---|---|---|
| `bc3705-code` | the repo at one commit: `git archive --format=zip -o /tmp/bc3705-code.zip HEAD` | whenever the eval code changes. Note the commit sha: it is `--eval-commit`, because the upload has no `.git`. |
| `bc3705-data` | the gitignored inputs, with this layout: `raw/math500-test.jsonl`, `dev/DEV.jsonl`, `exemplars/b0_prefix_E0.txt` … `E3.txt`, `eval/b0m_prompts_math500.jsonl` (and `eval/b0m_prompts_dev.jsonl` if rendered), and `train/N3k.jsonl` for the selection pass (change 25) | when a file changes. Every file is sha256-checked against `manifests/hashes.json` at load. |
| one per adapter | Emily's adapter folder (`adapter_model.safetensors`, `adapter_config.json`), §5.3 "Hand-off" | each checkpoint |

Never upload anything else from `data/`. Dataset text stays private.

## 1. Notebook settings (every session)

1. Create a notebook, or open the previous one.
2. In the right-hand panel, set **Accelerator: GPU T4 x2** and **Internet: On**. Internet is needed for `pip install` and for the pinned model weights from the Hugging Face hub.
3. Under **Add Input**, add `bc3705-code` and `bc3705-data`. For a student run, also add its adapter dataset. To resume, add the previous version's **output**.
4. Use one code cell. Its first lines are always:

```
!cp -r /kaggle/input/bc3705-code /kaggle/working/repo
%cd /kaggle/working/repo
```

## 2. Day 1 (§12): environment check and quota reading

Add this to the cell:

```
!python eval/kaggle/day1_check.py --session-id k1119-day1 --install --data-root /kaggle/input/bc3705-data \
    --results-root /kaggle/working/results --hold-minutes 30
```

1. **Before you click:** read the GPU quota meter and write the number down. It is the "GPU … hours" counter Kaggle shows for your account; where it sits in the current UI is UNVERIFIED.
2. Click **Save Version**, choose **Save & Run All (Commit)**, then **Save**.
3. **When the version has finished:** read the meter again. The check holds the session open for 30 minutes on purpose (§5.7 "Quota conversion").
4. Download the version's output (the **Output** tab, folder `results/`). Copy `results/sessions/*` into the repo.
5. Copy `results/sessions/k1119-day1.pip-freeze.txt` to `eval/requirements-eval.lock` (§4.1).
6. Record the two meter readings: `python eval/kaggle/run_session.py record-quota --session-id k1119-day1 --before <h> --after <h>`. Then write the conversion (1 or 2 quota hours per session hour) in `docs/decisions.md`.

The check passes if the last lines say `day-1 checks PASSED`. If vLLM 0.33.0 does not install or generate, §4.1 applies: pin the newest release that does (≥ 0.8.5), change `eval/requirements-eval.txt`, and record the pin in the protocol **before** the pre-registration commit.

## 3. Week-1 DEV runs (§5.7, §5.10, §9.3)

The k rule needs the B0 and B0z lengths on 50 DEV problems. §12 also asks for Ref's speed and length on 50 DEV problems. The cell is:

```
!pip install -q -r eval/requirements-eval.txt
!python eval/kaggle/run_session.py run --session-id k1119-dev --dataset dev --k 4 --runs B0 B0z Ref \
    --subset first:50 --eval-commit <sha> --data-root /kaggle/input/bc3705-data --results-root /kaggle/working/results
```

- Ref always gets `k = 1`.
- On the Mac: `python eval/k_rule.py lbar-dev --run B0` and `--run B0z`.
- DEV generation needs the DEV prompt hashes in `manifests/hashes.json`. Write them first with `python eval/prompts.py hashes --dataset dev --write-hashes manifests/hashes.json`, in an env with jinja2 because of Ref.

## 4. The R measurement (§5.7), once

On the Mac, run `python eval/k_rule.py lbar` and take the rounded `L`. The cell is then:

```
!pip install -q -r eval/requirements-eval.txt
!python eval/kaggle/run_session.py measure-r --session-id k1119-r --lbar <L> --eval-commit <sha> \
    --data-root /kaggle/input/bc3705-data --results-root /kaggle/working/results
```

Click **Save & Run All**. Then copy `results/sessions/k1119-r-R.json` into the repo and run `python eval/k_rule.py choose ...` (see its `--help`). Write k and the H(k) table in `docs/decisions.md` before B0's first MATH-500 generation.

## 5. Generation sessions

The cell is:

```
!pip install -q -r eval/requirements-eval.txt
!python eval/kaggle/run_session.py run --session-id k1120a --dataset math500 --k <k> --runs B0 B0z \
    --prereg-commit <pre-registration sha> --eval-commit <sha of bc3705-code> \
    --data-root /kaggle/input/bc3705-data --results-root /kaggle/working/results \
    --resume-from /kaggle/input/<previous version output>/results
```

- **Use a new `--session-id` for every version**: letters, digits, `-` and `_`, at most 64 characters.
- **On MATH-500 the session anchor runs first** (§5.9), on both T4s. Then come the runs, in the order given.
- **For a student**, add `--adapter N1k-s0=/kaggle/input/<adapter dataset>`. Its sha256 must equal `adapter.sha256` in `configs/runs/N1k-s0.yaml`, and its `adapter_config.json` must hold r = 64, lora_alpha = 64, the seven §4.3 modules, no rsLoRA or rank/alpha patterns, and base `Qwen/Qwen3-4B-Base` (vLLM reads these from that file). On MATH-500 also add `--gate-record /kaggle/input/<dataset>/parity-n1k-s0.json`, the §5.3 parity summary of the N1k-s0 adapter (`compare_logprobs.py`).
- **Guard (i)** needs `predictions/<YYYY-MM-DD>-distillation.md` in the `bc3705-code` upload, so make it with `git archive` of a commit at or after the pre-registration commit.
- **Order of students**: the §9.5 order, starting with N1k-s0.
- **Exit code 3 after N1k-s0** means the §5.8 token-id rule fired. Stop, and record the fp32 fallback in `docs/decisions.md`.
- **For DEV runs**, use `--dataset dev` (no anchor, no `--prereg-commit` needed).
- **For the selection pass** (protocol §3.2 step 15, change 25), use `--dataset n3k --k 2 --runs B0-sel` (no anchor, no `--prereg-commit` needed). It needs `train/N3k.jsonl` in `bc3705-data`, covers all 3,000 problems, and nothing else runs on that dataset. Afterwards, on the Mac: `python eval/score.py --dataset n3k --run B0-sel --k 2`, then `python eval/select_hard.py select --write --write-hashes manifests/hashes.json`.
- **Ref and B0m** always get `k = 1`. If Ref fails vLLM's KV-capacity check at startup, retry with `--enforce-eager`, then with `--tensor-parallel-size 2 --n-gpus 1` (§5.3). Both flags go to `run_session.py run`, which passes them on to `generate.py`.

Click **Save & Run All**. A version stops at 12 h. Rows are saved per shard of 50 problems, so the next version, with `--resume-from` the previous output, carries on where it stopped (§5.11).

After each version:
1. Download `results/` from the **Output** tab.
2. Put `results/raw/` into the repo's gitignored `results/raw/`.
3. Commit `results/sessions/`.
4. Record the quota meter readings with `run_session.py record-quota`.
   - The per-process logs are in `results/raw/logs/<session_id>/`. They are gitignored; the session JSON keeps the checklist results and the KV-cache lines.
5. Look only at the score-free numbers that `generate.py` prints and stores (§8): the hit-limit rate, `n_gen_tokens`, and the token-id check.

## 6. Student sessions on MATH-500, on four accounts (deviation rows 14–15)

_Added 2026-11-23._ One kernel for every student and every account: [`student_math500.py`](student_math500.py). It is the `k1123-b0` script with a student added: the same code version (`b88555d`), the same checks, k = 1, shards of 10 problems and the deadline guard. Only `RUN` and `VERSION` at its top change.

**Inputs.** `bc3705-code` and `bc3705-data` are private datasets of `justaboringname`, shared as Viewer with `emilylzy`, `miumiuxia` and `zoe309` since 2026-11-23. The owner of each adapter dataset shares it the same way with the account that runs it.

**Each version** (the account's owner, in their own browser):
1. Create a new notebook and paste the whole file into one code cell. Set `RUN`, and `VERSION = 1`. Change nothing else.
2. In the right-hand panel, set **Accelerator: GPU T4 x2** and **Internet: On**.
3. Under **Add Input**, add `bc3705-code`, `bc3705-data` and the adapter dataset of `RUN`. Add no other adapter.
4. Write down the GPU quota used so far. Click **Save Version**, choose **Save & Run All (Commit)**, then **Save**. Never run the cell interactively (§5.11).

**A student usually takes one version.** The first six took 9.1 to 10.4 h (N1k-s0 9.7 h, C1k-s0 9.1 h, N100-s0 10.2 h, N300-s0 10.4 h, N100-s1 9.7 h, E1-s0 10.1 h), and a version stops at 12 h. If a run is slower, the deadline guard ends version 1 cleanly after about 11.5 h, and the completeness count at the end of the log is below 500. Only then:

5. For version 2, create a **new notebook** with the same cell and `VERSION = 2`. Add the same three inputs, plus the output of the version-1 notebook (Add Input, then your notebook's output). The cell refuses to start if `VERSION` and the attached outputs disagree.
6. The log ends with a completeness count for `RUN`. If it is below 500 of 500, repeat step 5 with `VERSION = 3` and the output of every earlier version.

**After each version:**

7. Write down the GPU quota again and send both readings.
8. Hand the output over: share the notebook with `justaboringname`, or download `results/` from the **Output** tab and send the folder. Yihan puts `results/raw/` and `results/sessions/` into the repo.
9. Do not open the output files. MATH-500 outputs stay unread and unscored until the single pass (§8).

**Order (deviation row 15).** N1k-s0 runs first, on `emilylzy`. No other student starts until its first version has ended without exit code 3 and the L656 recompute is in `docs/decisions.md`. After that, a run starts only when every run before it in the §9.5 order has started. If a log ends with `EXIT 3`, stop and start nothing else.

**Session ids** are made by the cell: `k<MMDD>-<run>-v<VERSION>`, with the UTC date of the version start.

**Checked on the Mac before the first use (2026-11-23):** with the `b88555d` code copy, `generate.py`'s `prepare()` passes for the anchor and for N1k-s0 on both GPUs (prompt hashes, the adapter's sha256, the parity record, the pre-registration check, the adopted tie manifest; `max_model_len` 12,288). Nothing was generated by that check.

## 7. The thinking-budget follow-up (bf_math500.py; exploratory)

_Added 2026-12-02._ The plan is [docs/followup-budget-forcing.md](../../docs/followup-budget-forcing.md), a draft. One kernel serves every source student: [`bf_math500.py`](bf_math500.py). It is `student_math500.py` with the continuation step of `eval/budget_force.py` in place of the student run.

**Before the first use.**
- The file refuses to run while `EVAL_COMMIT` or any `EXPECT` sha256 is still a placeholder. Fill both in from the frozen code commit, and upload that commit as `bc3705-code`.
- `EVAL_COMMIT` changes once, between the DEV pilot and MATH-500. The pilot runs on the frozen code commit, which cannot yet hold its own check records. The MATH-500 versions use the later commit that holds the three passed records, uploaded again as `bc3705-code`. `EXPECT` stays the same if no pinned file changed in between. On Kaggle nothing else catches a stale `EVAL_COMMIT`: there is no git there, and `EXPECT` does not pin the records.
- On MATH-500 the code input must also hold `predictions/<date>-budget-forcing.md`. The cell and `budget_force.py` both refuse without it. Plan §6 gates come first: agreement, a deviation row, the predictions file, and the DEV pilot.
- On MATH-500 the code input must also hold the DEV pilot's three check records, `results/summary/bf/dev/N1k-s0@bf{4096,2048,1024}.check.json`, each with `all_pass` true and M2 run. The cell checks them before pip and the anchor, and `budget_force.py` checks them again in full (INTERFACES reading 70). So the code commit for MATH-500 comes after the pilot's records are committed.

**Inputs** (Add Input):
- `bc3705-code` and `bc3705-data`.
- The adapter dataset of `SOURCE`.
- The output dataset of the source run's own session (`bc3705-out-<source session>`). The cell finds it by the file `raw/<SOURCE>.part-0.jsonl`; for the DEV pilot, by `raw/dev/<SOURCE>.part-0.jsonl`. Attach exactly one such input.
  - _Added 2026-12-03._ For MATH-500 one dataset holds the source rows of all ten students: `justaboringname/bc3705-out-students` (private; shared with `emilylzy`, `miumiuxia` and `zoe309`). Attach it as the one such input; every MATH-500 session of the follow-up so far used it.

**Each version** (the account's owner, in their own browser):
1. Paste the whole file into one code cell. Set `SOURCE` and `VERSION = 1`, and `DATASET = "dev"` for the pilot. Change nothing else.
2. Set **Accelerator: GPU T4 x2** and **Internet: On**, then add the inputs above.
3. Write down the GPU quota used so far. Click **Save Version**, then **Save & Run All (Commit)**.

**What the version does.**
- On MATH-500, `run_session.py` first generates this session's anchor alone (`--runs B0-anchor-<session>`, §5.9). Then `budget_force.py generate` runs on both T4s, every budget the plan gives `SOURCE` in one engine load, largest budget first.
- The DEV pilot (`DATASET = "dev"`) takes the first 50 DEV problems, with no anchor and no pre-registration commit.
  - Its source input is the output of session `k1122-row3` (kernel `justaboringname/bc3705-k1122-row3`, version 1). Its `results-row3/raw/dev/N1k-s0.part-*.jsonl` hold sample 0 of those 50 problems, 25 per part. On the Mac the same files are in `results/raw/row3/`.
  - Do not use the `k1122-row3b` output. Its `raw/dev/N1k-s0.part-*.jsonl` hold samples 0–3, and `budget_force.py` refuses source rows of any sample but 0, but only after pip and the weight download.
  - Attach only the `k1122-row3` output. Both outputs hold `raw/dev/N1k-s0.part-0.jsonl`, so attaching both is refused by the cell ("need exactly one input with the source rows").
- Session ids are `k<MMDD>-bf-<source>-v<VERSION>`, or `k<MMDD>-bfdev-<source>-v<VERSION>` for the pilot.

**Resume.**
- The deadline guard (deviation 8) ends a version cleanly before 12 h. A part's log then says it stopped at the deadline.
- In that case, run `VERSION = 2` with every earlier version's output attached as well. The cell copies the earlier forced rows, side records, anchors and session files into the new output, and generation resumes where it stopped.
- The cell refuses a `VERSION` that does not match the attached outputs.

**After each version.**
1. Write down the GPU quota again.
2. Put the output's `results/raw/bf/` (DEV: `results/raw/dev/bf/`) and its anchor parts into the repo's `results/raw/`, and commit `results/sessions/`.
3. Do not open the output files. On the Mac, run `budget_force.py compose`, then `check`. On DEV, commit the three check records once all pass. On MATH-500, run the bonus pass of `score.py` with this session's anchor only after `check` passes. The commands are in `eval/README.md` step 9.

4. _Added 2026-12-04._ The output of a replicate session (the second copy of N300-s1 or N3k-s0; deviation row 20) goes to the same places under `results-bfrep/`, never under `results/`. The commands are in `eval/README.md` step 9.

Nothing in the cell prints output text, and nothing is scored on Kaggle.

## 8. The §5.9 byte-identity re-run (rerun_math500.py)

_Added 2026-12-10._ One kernel: [`rerun_math500.py`](rerun_math500.py). It is `student_math500.py` with the run `N1k-s0-rerun` in place of a student: N1k-s0's adapter, sample seed 0, the 100 anchor problems, k = 1, shards of 10 and the deadline guard. It runs once. Only `VERSION` at its top changes.

**Code version.** `EVAL_COMMIT` is `dca6d22`, the `bc3705-code` upload in force since 2026-12-03. N1k-s0 was generated with `b88555d`. `generate.py`, `engines.py`, `prompts.py` and `run_session.py` have the same sha256 in both commits, and `common.py` differs by the follow-up's additions. `generate.py` compares the settings of the two runs itself (`C.RERUN_FIELDS`) and refuses the run if any differs.

**Inputs** (Add Input):
- `bc3705-code` and `bc3705-data`.
- N1k-s0's adapter dataset (`emilylzy/bc3705-adapter-n1k-s0`).
- One input that holds N1k-s0's original raw parts, `raw/N1k-s0.part-*.jsonl`: `justaboringname/bc3705-out-students`, or the output of N1k-s0's own session. The cell copies only those part files into `results/raw/`, unchanged, and prints their sha256.

**What the version does.** `run_session.py` generates this session's anchor first (§5.9), then `N1k-s0-rerun`. `generate.py` refuses if N1k-s0's sample-0 rows on the anchor problems are missing, if any of them comes from this session, or if a setting or the engine differs from theirs. The session id is `k<MMDD>-n1k-s0-rerun-v<VERSION>`.

**Cost.** N1k-s0's original outputs on these 100 problems hold 178,224 tokens, 17% of its 500. Its own session took 9.7 h, so the re-run should take about 2 to 3 h with setup and the anchor. One version is enough. If the completeness count at the end of the log is below 100, run `VERSION = 2` with the version-1 output attached as well.

**After the version.**
1. Write down the GPU quota again.
2. Put the output's `results/raw/N1k-s0-rerun.part-*.jsonl` and its anchor parts into the repo's `results/raw/`, and commit `results/sessions/`. The copied `N1k-s0.part-*.jsonl` are already there.
3. On the Mac: `python eval/generate.py byte-identity` gives the share of byte-identical outputs. The bonus pass of `score.py` scores the re-run and this session's anchor, and `analysis/stats.py` then reports the accuracy difference (`eval/README.md` steps 5 and 6).

**Checked on the Mac before the first use (2026-12-10):** with the `dca6d22` code copy (the `bc3705-code` download, equal to the git archive), the cell's plan-only mode resolves the four inputs, and `check_rerun_plan` and `rerun_engine_check` pass on N1k-s0's real rows (adapter sha256 `1e474dba…`, `max_model_len` 12,288, original session `k1124-n1k-s0-v1`, vLLM 0.33.0; 45 and 55 problems per GPU). Nothing was generated by that check.

**Ran on 2026-12-10:** session `k1210-n1k-s0-rerun-v1`, one version, 2.45 h of quota. The numbers are in `docs/decisions.md`.
