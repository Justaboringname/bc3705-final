# Decisions

Outputs of pre-registered rules (protocol §8, "Values fixed after the commit by pre-registered rules"), each with the measurement that triggered it. A rule output is not a deviation; a departure from a rule goes in `docs/deviations.md`. Newest first.

## 2026-12-10 · §5.9 byte-identity re-run: 52 of 100 outputs are byte-identical, D = +1.0 point

Written at 17:16 ET (2026-12-10 22:16Z) by Claude Mythos 5.2 on the Mac. This is a record. No decision depends on the re-run (§5.9), and no verdict changed.

- **Session.** `k1210-n1k-s0-rerun-v1` on `justaboringname` (the entry below). The watcher saw it RUNNING at 19:46Z and COMPLETE at 22:14Z (it polls every 3 minutes). Exit codes in the log: pip 0, generation 0 (8,417 s). The completeness check at the end of the log gives 100 of 100 rows for `B0-anchor-k1210-n1k-s0-rerun-v1` and for `N1k-s0-rerun`. One version was enough.
- **Quota.** `kaggle quota` after the session: 2.45 h used, 27.55 h left (0.00 h used before the push).
- **Into the repo.** With `cp -n`: the two parts of `N1k-s0-rerun` and of the anchor into `results/raw/`, the session log folder into `results/raw/logs/`, and the session record and its pip-freeze into `results/sessions/`. The output's copies of `N1k-s0.part-{0,1}.jsonl` have the sha256 of the repo's files (`19cce6c1…`, `5dabeb0e…`), so the original rows did not change.
- **Environment against N1k-s0's own session `k1124-n1k-s0-v1`** (the two session records). Equal: the Kaggle image (`gcr.io/kaggle-gpu-images/python@sha256:fc720c15…`), the driver (580.178.04), CUDA 13.0, Python 3.13.16, torch 2.14.0+cu130, vLLM 0.33.0, two Tesla T4, fp16, `max_model_len` 12,288, the model and tokenizer revision, and the adapter sha256 (`1e474dba…`). The pip-freeze files differ in 19 packages: anthropic, fastapi-cloud-cli, model-hosting-container-standards, msgspec, nccl-extensions, nccl4py, nvidia-cudnn-frontend, ten opentelemetry packages, prometheus-fastapi-instrumentator and torchcodec. torch, vllm, transformers, tokenizers and numpy are not among them. Not equal, besides the packages: the GCP zone (us-east4-c, then us-central1-a) and the code commit of the generation (`b88555d`, then `dca6d22`; the commits between them add the budget-forcing code and leave `eval/generate.py`, `eval/engines.py` and `eval/kaggle/run_session.py` as they were). The original record also carries the §5.8 fp16 rule (not triggered); the re-run's has none, because the rule applies to run id `N1k-s0` only.
- **Byte identity.** `python eval/generate.py byte-identity` at 22:15Z: n = 100, 52 identical, share 0.52, `comparable` true, no original row missing.
- **How far this number reads.** None of the 100 problems was generated in the shard it had in the original session. A shard is the set of requests sent in one engine call. The original shards hold 10 consecutive problems of one GPU's 250. The re-run's shards hold 10 anchor problems each (5 in the last), out of 45 and 55 per GPU, and none of them has the problem set of an original shard. So the 48 outputs that differ mix differences between two sessions with differences from the requests a problem is generated with. The protocol says that T4 has no batch invariance (§5.8, §5.11). The shard is the finest unit the files record: vLLM schedules the requests inside one call, and neither session logs the batch of a decoding step. The share is not a measure of session-to-session differences alone. One thing points to a session part that is not zero: the B0 anchor has the same shards in every session, and this session's anchor is byte-identical to the anchor of `k1124-n1k-s0-v1` on 86 of 100 outputs (the anchor of `k1203-bf-n1k-s0-v1` is identical to it on 100 of 100). That is the base model without an adapter and with short outputs, so it gives no number for N1k-s0.
- **Bonus pass.** `python eval/score.py --dataset math500 --bonus-pass --run N1k-s0-rerun --run B0-anchor-k1210-n1k-s0-rerun-v1 --local-files-only` at `4e90087`, 22:15:09Z to 22:15:10Z, exit 0. `N1k-s0-rerun`: 100 rows, accuracy 79.0 (strict 79.0), parse_status ok 89, no_box 11, fallback-only correct 0. The anchor: 100 rows, accuracy 79.0, ok 99, no_box 1.
- **Statistics.** `python analysis/stats.py` at `4e90087`, 22:15:14Z, exit 0. Against the committed `stats.md` the new file differs in `run_ids`, `stats_commit`, `score_commits` and two new lines under "Session anchors (§5.9)": the new anchor has D = 0.0, 95% CI [0.0, 0.0] against B0, and "re-run N1k-s0 sample 0: D = 1.0, 95% CI [-2.0, 5.0]". "drift detected" stays False; an anchor generated after the single pass is reported only and is not part of that label, so this session was not tested for drift. Every verdict and every other number is as before. `analysis/budget_forcing.py` was not run again; it does not read the re-run.
- **Counts behind D** (from the two score files, counts only). On the 100 anchor problems N1k-s0 sample 0 has 78 correct and the re-run 79: 77 correct in both, 20 wrong in both, 1 correct only in the original, 2 correct only in the re-run. Finish reasons: 87 stop in both, 7 at the 8,192 cap in both, 4 stop in the original and cap in the re-run, 2 the other way. Generated tokens: 178,224 in the original and 172,079 in the re-run; 60 of the 100 outputs have the same token count.
- **Owed.** Nothing more for §5.9. Still owed: the report.

## 2026-12-10 · §5.9 byte-identity re-run: the session is pushed on `justaboringname` (Yihan)

Written at 14:37 ET (2026-12-10 19:37Z) by Claude Mythos 5.2 on the Mac. This is a record. The re-run was owed (rows 19 and 22), and no decision depends on it (§5.9).

- **Who runs it.** Yihan's account, on his word in chat today. No other account should start it: two sessions that start on one UTC day would share the session id `k1210-n1k-s0-rerun-v1`.
- **Kernel.** `justaboringname/bc3705-k1210-n1k-s0-rerun-v1`, version 1, a batch version on T4 x2, pushed by CLI at 19:36:44Z. Its status at 19:37Z is QUEUED. The script is `eval/kaggle/rerun_math500.py` at `89da0c6`, unchanged (`eval/kaggle/README.md` section 8).
- **Inputs.** `bc3705-code` (the `dca6d22` upload; its download equals the git archive of `dca6d22`, file by file), `bc3705-data`, `emilylzy/bc3705-adapter-n1k-s0`, and `justaboringname/bc3705-out-students` for N1k-s0's original parts (sha256 `19cce6c1…` and `5dabeb0e…`, equal to `results/raw/N1k-s0.part-{0,1}.jsonl`).
- **Quota.** `kaggle quota` at the push: 0.00 h used, 30.00 h left, next refresh 2026-12-12 00:00Z.
- **Checked on the Mac before the push,** with the `dca6d22` code copy: the cell's plan-only mode resolves the four inputs; `check_rerun_plan` and `rerun_engine_check` pass on N1k-s0's real rows (adapter sha256 `1e474dba…`, `max_model_len` 12,288, original session `k1124-n1k-s0-v1`, vLLM 0.33.0; 45 and 55 problems per GPU). The test suite passes (757 passed, 8 skipped).
- **Expected cost.** N1k-s0's original outputs on the 100 anchor problems hold 178,224 tokens, 17% of its 500 (9 of the 100 at the 8,192 cap). Its own session took 9.7 h, so about 2 to 3 h with setup and the anchor. This is an estimate from one session.
- **Not done.** The session has not ended. After it: the quota reading, the output into `results/raw/` and `results/sessions/`, `generate.py byte-identity`, the bonus pass for the re-run and its anchor, and `stats.py` again.

## 2026-12-05 · Ref is cut: deviation row 22 (Yihan)

Written at 22:14 ET (2026-12-06 03:14Z) by Claude Mythos 5.2 on the Mac. This is a departure from a rule, so the row is in `docs/deviations.md` (row 22); this entry is only the record of how it came about. Emily has not confirmed it.

- **Yihan, in chat, in this order:** "呃，也不用跑完整版吧，就是完整版要跑太久了，三十个小时跑得完吗？那你就你帮我查一下 DeepSeek V4 Pro 做这个题目分数是多少？" · "啊，不用跑了，就就先这样吧。对。" · "记成 row 22 并推送".
- **What Claude checked before writing the row.**
  - Ref has no MATH-500 rows in `results/raw/` and no score file. Its 50 DEV outputs (`results/raw/dev/Ref.part-{0,1}.jsonl`, 25 lines each) were counted, not opened.
  - Cost: 0.0659 quota h per sample on DEV (row 7), about 33 h for 500 problems. `kaggle quota` on `justaboringname` at 03:13:35Z: 0.00 h used, 30.00 h left, next refresh 2026-12-12 00:00Z. The other three accounts were not read.
  - Ref is in the protocol (§2, §5.3, §5.4, §5.7, §7.9, §9.3, §9.4, §12) and in both proposals (`docs/proposal-one-pager.md`, `docs/proposal-distillation.md`).
  - No code waits for it: `analysis/stats.py` prints "–" for a missing Ref and Ref@8k, and `results/summary/stats.md` already does.
- **Looked up at Yihan's request, as context for the report. None of it is our measurement.**
  - DeepSeek-V4-Pro (the teacher): its model card and its technical report give no MATH-500 score. For V4-Pro in High mode, the mode the dataset card names, the model card gives HMMT 2026 Feb 94.0, IMOAnswerBench 88.0, Apex 27.4 and Apex Shortlist 85.5 (https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro, read 2026-12-05). Three blog posts give 87.3, 88.3 and 92.8 for MATH-500. They name no source and contradict each other, so they are not used.
  - Qwen3-4B (thinking): Table 17 of the Qwen3 report gives 97.0 on MATH-500 (https://arxiv.org/html/2505.09388, read 2026-12-05), as protocol L890 says.
  - Claude offered to run the teacher on MATH-500 through its API with our grader. Yihan declined ("不用跑了"). We do not evaluate the teacher.
- **Left as it is:** Ref's pins, prompt and manifest hashes, the generation and scoring code, and the protocol file. Nothing under `results/` changed.

## 2026-12-04 · Thinking-budget follow-up: the bonus pass ran; 16 derived runs, 2 replicates and 13 session anchors scored; statistics (Yihan)

Written at 16:44 ET (2026-12-04 21:44Z) by Claude Mythos 5.2 on the Mac. Yihan in chat: "现在打分" (score now). Everything here is exploratory, post hoc and unadjusted (row 20). No P1–P5 verdict changes. No output text was read.

- **State at the pass.** Row 20 is confirmed by both (19:57Z). All 18 check records have `all_pass` true (entries below). The predictions file `predictions/2026-12-03-budget-forcing.md` holds Yihan's prediction only; plan §6 step 2 names one by both, and Emily confirmed row 20 without adding hers.
- **Commands**, score commit `3c6188a`, with `--local-files-only`. Logs: `results/raw/tools/bonus-pass-2026-12-04/` (gitignored).
  - `python eval/score.py --dataset math500 --bonus-pass --run <the 16 derived runs> <the 11 anchors B0-anchor-k120{3,4}-bf-*>`: 21:42:38Z to 21:42:56Z, exit 0.
  - `python eval/score.py --dataset math500 --bonus-pass --results-root results-bfrep --run N300-s1@bf4096 N3k-s0@bf4096 B0-anchor-k1203-bf-n300-s1-v1 B0-anchor-k1203-bf-n3k-s0-v1`: ended 21:43:08Z, exit 0.
  - `python analysis/budget_forcing.py` ("budget forcing: 16 derived runs scored; replicates compared: 2") and `python analysis/stats.py`.
- **Grading environment.** `timeout` is 0 in all 31 reports, no worker was killed, and `gold_parse_failures` is empty in all. The Mac's load was about 3 (another session was computing).
- **Results** (`results/summary/budget_forcing.md` has every column; points, k = 1, n = 500; B0 scores 70.0).

  | Run | Accuracy | Source run | Forced outputs | wrong → correct | correct → wrong | D(run, source) [95% CI] | p (sign-flip) |
  |---|---|---|---|---|---|---|---|
  | N100-s0@bf4096 | 73.8 | 73.0 | 76 | 6 | 2 | 0.8 [−0.2, 2.0] | 0.288 |
  | N100-s1@bf4096 | 75.4 | 73.6 | 75 | 9 | 0 | 1.8 [0.8, 3.0] | 0.0038 |
  | N100-d1@bf4096 | 74.4 | 73.2 | 47 | 7 | 1 | 1.2 [0.2, 2.4] | 0.070 |
  | N300-s0@bf4096 | 76.4 | 75.4 | 81 | 6 | 1 | 1.0 [0.0, 2.2] | 0.133 |
  | N300-s1@bf4096 | 76.2 | 75.2 | 76 | 7 | 2 | 1.0 [−0.2, 2.2] | 0.183 |
  | N1k-s0@bf4096 | 75.0 | 72.8 | 84 | 12 | 1 | 2.2 [0.8, 3.6] | 0.0037 |
  | E1-s0@bf4096 | 76.2 | 74.4 | 73 | 9 | 0 | 1.8 [0.8, 3.0] | 0.0030 |
  | C1k-s0@bf4096 | 47.8 | 46.6 | 63 | 6 | 0 | 1.2 [0.4, 2.2] | 0.031 |
  | N3k-s0@bf4096 | 67.6 | 66.4 | 86 | 7 | 1 | 1.2 [0.2, 2.4] | 0.071 |
  | H1k-s0@bf4096 | 73.4 | 70.8 | 90 | 13 | 0 | 2.6 [1.4, 4.0] | 0.0006 |
  | N100-s0@bf2048 | 74.2 | 73.0 | 94 | 9 | 3 | 1.2 [−0.2, 2.6] | 0.147 |
  | N100-s0@bf1024 | 73.4 | 73.0 | 137 | 9 | 7 | 0.4 [−1.2, 2.0] | 0.801 |
  | N300-s0@bf2048 | 76.2 | 75.4 | 111 | 9 | 5 | 0.8 [−0.6, 2.2] | 0.423 |
  | N300-s0@bf1024 | 75.8 | 75.4 | 151 | 15 | 13 | 0.4 [−1.6, 2.6] | 0.845 |
  | N1k-s0@bf2048 | 74.0 | 72.8 | 115 | 11 | 5 | 1.2 [−0.4, 2.8] | 0.212 |
  | N1k-s0@bf1024 | 74.8 | 72.8 | 166 | 23 | 13 | 2.0 [−0.4, 4.4] | 0.135 |

  - D(run, source) is positive for all 16 runs, between 0.4 and 2.6 points. Its 95% interval lies above 0 for 7 of the 16, and the unadjusted p is below 0.05 for 5 (N100-s1, N1k-s0, E1-s0, C1k-s0 and H1k-s0, all at B = 4,096). Nothing is adjusted for the 16 comparisons.
  - Most forced outputs stay wrong: at B = 4,096, between 37 and 72 of a run's forced outputs are wrong before and after. Between 27% and 65% of the forced continuations reach the 8,192-token cap again.
  - The grid (accuracy at B = 1,024 / 2,048 / 4,096 / none): N100-s0 73.4 / 74.2 / 73.8 / 73.0; N300-s0 75.8 / 76.2 / 76.4 / 75.4; N1k-s0 74.8 / 74.0 / 75.0 / 72.8. A smaller budget forces more outputs and also turns more correct ones wrong.
  - For comparison, the cascade of the same file (the student's score where its output stopped, else B0's) gives D(cascade, student) between 1.6 and 3.8.
- **The prediction.** Yihan's words were that budget forcing is "useful" (the predictions file). The file names no decision rule, and the reading D(R@bfB, R) > 0 is Claude's note there, not confirmed by Yihan. So this entry gives the numbers and no verdict.
- **Checked by a recount.** Counting `correct` in each of the 18 new score files (sample 0) gives the accuracies of the tables, e.g. N1k-s0@bf4096 375 of 500 and H1k-s0@bf4096 367 of 500.
- **Replicates** (same seed, a second session; never averaged).

  | Run | Derived | Replicate | Forced | Forced problems scored differently | Forced problems with equal output fields |
  |---|---|---|---|---|---|
  | N300-s1@bf4096 | 76.2 (381) | 76.2 (381) | 76 | 2 (one each way) | 32 |
  | N3k-s0@bf4096 | 67.6 (338) | 67.8 (339) | 86 | 1 (replicate correct) | 47 |

  This was the first run of the bonus pass and of the analysis's replicate section on real replicate files.
- **Session anchors (§5.9).** The 11 sessions in `results/` each give D = 0.0 against B0's original outputs on the 100 anchor problems (`sessions.post_pass_sessions` in `stats.json`), and no interval excludes 0. The two replicate sessions' anchors score 79.0 each, like B0 on the anchor; they are in `results-bfrep/summary/scoring/math500/` and read by no analysis.
- **`stats.*` regenerated** (`eval/README.md` step 9). Against the committed file only `meta.run_ids`, `meta.score_commits`, `meta.stats_commit` and the new `sessions.post_pass_sessions` differ. Every verdict is equal.
- **Records in this commit:** `results/scores/` (16 derived runs, 11 anchors), `results/summary/scoring/math500/` (27 reports), `results/summary/budget_forcing.{json,md}`, `results/summary/stats.{json,md}`, `results-bfrep/scores/` (2 replicates, 2 anchors) and `results-bfrep/summary/scoring/math500/` (4 reports).
- **Not done:** Ref, the §5.9 re-run, the figures, the report.

## 2026-12-04 · Thinking-budget follow-up: N100-s0 (three budgets) and the N300-s1 replicate are on the Mac; all 16 derived runs and both replicates pass M1–M5 (Yihan)

Written at 16:39 ET (2026-12-04 21:39Z) by Claude Mythos 5.2 on the Mac. Yihan in chat gave the dataset: "emilylzy/bc3705-out-bf-zoe309". Nothing was scored, and no output text was read: only file names, sizes, line counts and the tools' own records.

- **The dataset.** `emilylzy/bc3705-out-bf-zoe309` is private (`isPrivate` true in its metadata) and holds 32 files, uploaded 2026-12-04 21:28Z: the output of session `k1203-bf-n100-s0-v1` under `results/` and of the replicate session `k1203-bf-n300-s1-v1` under `results-bfrep/`. The two `zoe309` notebooks themselves still cannot be read from `justaboringname`, so the kernel logs are not on the Mac; that each cell matched the code input rests on Emily's entry below. Both session records name code commit `dca6d22`.
- **Downloaded** at 21:38Z into `results/raw/kaggle-datasets/bc3705-out-bf-zoe309/` (gitignored). Its two session records and two pip freezes are byte-identical to the files Emily committed in `d6f84e7`.
- **Copied** with `cp -n`: 28 files (forced rows, side records, anchor parts, logs) into `results/raw/` and `results-bfrep/raw/`. No target file existed before.
- **`compose` and `check`** at commit `24639e2`. All four pass M1–M5.

  | Run | Results root | Forced rows (part 0 + part 1) | Session of the forced rows | `finish_reason` of the forced rows | M1–M5 |
  |---|---|---|---|---|---|
  | N100-s0@bf4096 | `results` | 76 (47 + 29) | `k1203-bf-n100-s0-v1` | stop 34, length 42 | pass |
  | N100-s0@bf2048 | `results` | 94 (57 + 37) | `k1203-bf-n100-s0-v1` | stop 51, length 43 | pass |
  | N100-s0@bf1024 | `results` | 137 (83 + 54) | `k1203-bf-n100-s0-v1` | stop 91, length 46 | pass |
  | N300-s1@bf4096, replicate | `results-bfrep` | 76 (49 + 27) | `k1203-bf-n300-s1-v1` | stop 45, length 31 | pass |

  - The forced-row counts equal the planned ones.
  - A score-free difference between the two copies of N300-s1@bf4096: the derived run's forced rows end with stop 42 and length 34, the replicate's with stop 45 and length 31. The copies differ in at least three outputs.
- **Records in this commit:** `results/summary/bf/N100-s0@bf{4096,2048,1024}.{compose,check}.json` and `results-bfrep/summary/bf/N300-s1@bf4096.{compose,check}.json`.
- **State:** all 16 derived runs are composed and checked in `results/`, and both replicates in `results-bfrep/`: 18 check records, all with `all_pass` true. The bonus pass has not run, so no derived run, replicate or follow-up anchor is scored.
- **Left before the bonus pass:** Yihan's word to run it. Plan §6 step 2 also names a predictions file by both; it holds Yihan's prediction only.
- **Owed by the owners:** the quota readings of the `miumiuxia` and `zoe309` sessions.

## 2026-12-04 · Thinking-budget follow-up: H1k-s0 and N300-s0 (three budgets) and the N3k-s0 replicate are on the Mac; M1–M5 pass for all five; 13 of 16 runs checked (Yihan)

Written at 16:34 ET (2026-12-04 21:34Z) by Claude Mythos 5.2 on the Mac. Yihan in chat: "共享了" (shared). Nothing was scored, and no output text was read: only file names, sizes, line counts, the tools' own records and the kernel logs' markers.

- **Access.** With the `justaboringname` token, the three `miumiuxia` notebooks now answer `kaggle kernels status` (COMPLETE). The two `zoe309` notebooks (`notebook9dea555449`, N100-s0; `notebookcdc1038467`, the N300-s1 replicate) still answer "Permission 'kernels.get' was denied".
- **Downloaded** with `kaggle kernels output` at 21:33Z into `results/raw/kaggle-kernels/k1204-bf-h1k-s0-v1/`, `results/raw/kaggle-kernels/k1204-bf-n300-s0-v3/` and `results-bfrep/raw/kaggle-kernels/k1203-bf-n3k-s0-v1/` (all gitignored).
  - The session records and pip freezes in the three outputs are byte-identical to the eight files Emily committed in `d6f84e7`.
  - Each kernel log says "code input matches dca6d22 on 9 files". The N300-s0 log says "resume from" the notebook's own earlier output; the other two say "nothing (first version)".
  - The output of N300-s0's version 3 holds the forced rows and side records of all three budgets and both sessions' anchors (`-v1` and `-v3`), as `eval/kaggle/README.md` §7 says. Version 1's own logs are not in it.
- **Copied** with `cp -n` into `results/raw/` (H1k-s0, N300-s0) and `results-bfrep/raw/` (the N3k-s0 replicate): forced rows, side records, anchor parts and logs. No target file existed before. The `.json.lock` files stay in the download folders. `results-bfrep/scores/` got byte copies of `single_pass.json`, `N300-s1.jsonl` and `N3k-s0.jsonl` (`eval/README.md` step 9).
- **`compose` and `check`** at commit `46865a3`. All five pass M1–M5.

  | Run | Results root | Forced rows (part 0 + part 1) | Sessions of the forced rows | `finish_reason` of the forced rows | M1–M5 |
  |---|---|---|---|---|---|
  | H1k-s0@bf4096 | `results` | 90 (54 + 36) | `k1204-bf-h1k-s0-v1` | stop 50, length 40 | pass |
  | N300-s0@bf4096 | `results` | 81 (49 + 32) | `k1203-bf-n300-s0-v1` | stop 36, length 45 | pass |
  | N300-s0@bf2048 | `results` | 111 (64 + 47) | `k1203-bf-n300-s0-v1` | stop 68, length 43 | pass |
  | N300-s0@bf1024 | `results` | 151 (88 + 63) | `k1203-bf-n300-s0-v1`, `k1204-bf-n300-s0-v3` | stop 104, length 47 | pass |
  | N3k-s0@bf4096, replicate | `results-bfrep` | 86 (52 + 34) | `k1203-bf-n3k-s0-v1` | stop 59, length 27 | pass |

  - The forced-row counts equal the planned ones (plan §7; Emily's entry below).
  - N300-s0@bf1024 has forced rows from two sessions with no `-v2` between them. `compose` and `check` accept it, which settles the untested point of the entry below.
  - The replicate ran with `--results-root results-bfrep --source-root results`: the first run of that path on real files. Its scoring and the analysis's replicate section are still untried on real files.
  - A score-free difference between the two copies of N3k-s0@bf4096: the derived run's forced rows end with stop 60 and length 26 (`results/summary/bf/N3k-s0@bf4096.check.json`), the replicate's with stop 59 and length 27. So the two copies are not identical in at least one output, as §5.9 expects of two sessions with the same seed.
- **Records in this commit:** `results/summary/bf/{H1k-s0@bf4096,N300-s0@bf4096,N300-s0@bf2048,N300-s0@bf1024}.{compose,check}.json`, `results-bfrep/summary/bf/N3k-s0@bf4096.{compose,check}.json`, and `results-bfrep/scores/` (the three byte copies).
- **State:** 13 of the 16 derived runs are composed and checked, and one of the two replicates. Left: N100-s0 at its three budgets and the N300-s1 replicate, both in `zoe309` notebooks that `justaboringname` cannot read yet. The bonus pass has not run.
- **Owed by the owners:** the quota readings before and after each session on `miumiuxia` and `zoe309` (no `quota` record yet).

## 2026-12-04 · Thinking-budget follow-up: the outputs of Emily's five notebooks cannot be read from `justaboringname` yet (Yihan)

Written at 16:17 ET (2026-12-04 21:17Z) by Claude Mythos 5.2 on the Mac, after pulling `d6f84e7`. Nothing was scored, and no output text was read.

- **Checked with the `justaboringname` Kaggle token.**
  - `kaggle kernels status` on `miumiuxia/notebook19e026cd71` and on `zoe309/notebook9dea555449`: "Permission 'kernels.get' was denied". The notebooks are private.
  - No dataset `bc3705-out-<session id>` is visible for any of the six sessions under `emilylzy`, `miumiuxia` or `zoe309`.
- **So `compose`, `check` and the replicate steps cannot run on the Mac yet.** Needed from the owners (`miumiuxia`: three notebooks; `zoe309`: two): each notebook's output shared with `justaboringname`, either as a private dataset `bc3705-out-<session id>` as before (for example the entry of 2026-11-30), or by sharing the notebook itself with `justaboringname` as a viewer. For N300-s0 the output of version 3 is enough: the resume copies the earlier forced rows, side records, anchors and session files into the new output (`eval/kaggle/README.md` §7, "Resume").
- **Not tested by a run:** `compose` on N300-s0@bf1024, whose forced rows come from two sessions (`-v1` and `-v3`, no `-v2`). Read in the code, nothing asks for consecutive versions.
- **Plan §6, step 2** also names a predictions file "written by Emily and Yihan". `predictions/2026-12-03-budget-forcing.md` holds Yihan's prediction only. Whether Emily adds hers before the bonus pass is for her to say.
- **State:** all 16 derived runs are generated; 9 are composed and checked (unchanged). The bonus pass has not run.

## 2026-12-04 · Thinking-budget follow-up on MATH-500: Emily's side generated H1k-s0, N100-s0 and N300-s0 and the two replicates (N300-s1, N3k-s0); all 16 derived runs now exist (Emily)

Written at 16:15 ET (21:15Z) by Claude on Emily's instruction ("你推一下github"). Row 20 is confirmed (deviations.md, 19:57Z). Nothing was scored, compose and check have not run for these sessions, and no output text was read. Read with the `emilylzy` Kaggle API token: kernel status, notebook source, the kernel logs and the session records only.

- **Sessions.** Every cell is `eval/kaggle/bf_math500.py` of `2053c12` with only `SOURCE` (and, for the resume, `VERSION`) changed; compared line by line with the repo file. Inputs: `justaboringname/bc3705-code` (log: "code input matches dca6d22 on 9 files"), `justaboringname/bc3705-data`, `emilylzy/bc3705-adapter-<source>` and `justaboringname/bc3705-out-students`. T4 x2. Exit codes pip 0, anchor 0, budget_force-0 0, budget_force-1 0 in every session.

  | Session | Kernel (account, run by its owner) | Session start | Log span | Forced rows written / planned |
  |---|---|---|---|---|
  | `k1203-bf-n3k-s0-v1` (replicate) | `miumiuxia/notebookc3a704e811` | 2026-12-03 19:42:25Z | 2.85 h | 4096: 86 / 86 (52 + 34) |
  | `k1203-bf-n300-s1-v1` (replicate) | `zoe309/notebookcdc1038467` | 2026-12-03 20:44:21Z | 3.09 h | 4096: 76 / 76 (49 + 27) |
  | `k1203-bf-n100-s0-v1` | `zoe309/notebook9dea555449` | 2026-12-03 20:47:05Z | 10.70 h | 4096: 76 / 76; 2048: 94 / 94; 1024: 137 / 137 |
  | `k1203-bf-n300-s0-v1` | `miumiuxia/notebookb75cf1c214`, version 1 | 2026-12-03 20:48:58Z | 10.72 h | 4096: 81 / 81; 2048: 111 / 111; 1024: 133 / 151 (GPU 0 stopped at the deadline guard, 70 of 88) |
  | `k1204-bf-h1k-s0-v1` | `miumiuxia/notebook19e026cd71` | 2026-12-04 01:15:54Z | 3.54 h | 4096: 90 / 90 (54 + 36) |
  | `k1204-bf-n300-s0-v3` (resume) | `miumiuxia/notebookb75cf1c214`, version 3 | 2026-12-04 19:13:08Z | 1.51 h | 1024 GPU 0: 18 written, 70 skipped; everything else skipped as present. N300-s0 in all: 81 / 111 / 151 |

- **N300-s0 resume, and why there is no `-v2` session.** Kaggle version 2 of `notebookb75cf1c214` (2026-12-04, before 18:08Z) still had `VERSION = 1` with the version-1 output attached; the cell stopped after 15 s with "VERSION is 1 but earlier forced rows of N300-s0 are attached ... raise VERSION", before pip, the anchor or any session record. The next version set `VERSION = 3` (the Kaggle version number) instead of 2. The cell accepts any VERSION > 1 with earlier output attached, so the resume ran as `k1204-bf-n300-s0-v3` ("resume from: .../notebookb75cf1c214/results"). The session id `k1204-bf-n300-s0-v2` was never used.
- **Replicates.** N300-s1 and N3k-s0 were also generated on `justaboringname` (row 20, "two students were generated twice"). Emily's copies are the replicates: their session records are in `results-bfrep/sessions/`, never in `results/` (the N300-s1 copy has the same session id as Yihan's, `k1203-bf-n300-s1-v1`). Their pip freeze is identical to Yihan's.
- **Records in this commit.** `results/sessions/` gets `k1203-bf-n100-s0-v1`, `k1203-bf-n300-s0-v1`, `k1204-bf-n300-s0-v3` and `k1204-bf-h1k-s0-v1` (each `.json` and `.pip-freeze.txt`, as written by Kaggle); `results-bfrep/sessions/` gets the two replicate sessions. The raw outputs stay out of git (CLAUDE.md rule 9) and stay in the five notebook outputs.
- **Owed.** Quota readings before and after each session on `miumiuxia` and `zoe309` (only the owners can read them; no `quota` record yet). `compose`, `check` and the bonus pass for H1k-s0, N100-s0 and N300-s0 at their budgets, and the replicate steps of `eval/README.md` for the two copies (Yihan, on the Mac).

## 2026-12-04 · The blinded grader audit (§5.6 step 6) is cut: deviation row 21 (Yihan)

Written at 04:19 ET (2026-12-04 09:19Z) by Claude Mythos 5.2 on the Mac. This is a departure from a rule, so the row is in `docs/deviations.md` (row 21); this entry is only the record of how it came about. Emily has not confirmed it.

- **Yihan, in chat, in this order:** "我看了一下这个打分其实准的。" · "没有问题没有问题，错误率为零。" · "我说这个一定要有吗？删掉行不行啊？" · "因为我看其他公司都是直接用 benchmark 的，哪有这样子让人工去审核的？" · "记成 row 21 并推送".
- **What Claude checked before writing the row.**
  - No verdict file exists (`results/audit/` is not on the Mac or in the repo), and `grader_audit.py report` has not run.
  - The audit is in the protocol only (§5.6 step 6, §8, §10, §12). `docs/proposal-one-pager.md` and `docs/proposal-distillation.md` do not mention it.
  - No code waits for it: `score.py --bonus-pass` and `analysis/` do not read an audit file.
- **What was not done.** In this session Claude did not open the key or the blind sheet, rated nothing, and recorded no error rate. Yihan's "error rate zero" is written in the row as what he said, not as a result.
- **Left as it is:** the sheet, the key, `eval/grader_audit.py` and its place in `eval/README.md`. The protocol file is unchanged.

## 2026-12-04 · Thinking-budget follow-up: the replicate comparison is written; both copies have seed 0, so a replicate is not an independent sample (Yihan)

Written at 01:23 ET (2026-12-04 06:23Z) by Claude Mythos 5.2 on the Mac. Row 20 is still a proposal: Emily has not confirmed it or its addition of 2026-12-04 01:21Z. Nothing was scored, and no output text was read.

- **Request (Yihan, in chat):** "把对比两份的分析代码写了然后现在还有什么是我可以做的事情吗？比如说开始跑测试什么的。"
- **The code.** `analysis/budget_forcing.py` has a third section, "replicates" (plan §5, row 20; `eval/INTERFACES.md` reading 77).
  - The second copy of N300-s1@bf4096 and of N3k-s0@bf4096 lives in a results root of its own, `results-bfrep/`. It is composed, checked and scored there with the existing tools (`--results-root results-bfrep`, and `--source-root results` for `compose` and `check`). `budget_force.py` and `score.py` are unchanged. The commands are in `eval/README.md` step 9.
  - The replicate root needs byte copies of `results/scores/single_pass.json` and `results/scores/<R>.jsonl`, because `compose` and the bonus pass read them in their results root. The analysis stops if a copy differs from the original.
  - Reported per replicate, next to its derived run: the accuracy of each copy, replicate − derived, the forced rows correct in each copy, and the forced problems whose `correct` differs, with the direction. No interval, no test, no average. The replicate enters no other number.
- **Choices Claude made where plan §5 is silent** (reading 77; say so if one should change):
  - One number more: the forced problems whose two score rows agree on every output field (token counts, finish reason, extracted answer, parse status, scores, markers).
  - Only the two ids of row 20 may have a replicate score file.
  - The analysis stops if every forced row has the same timestamp in both copies (the replicate root would hold the derived run's own rows). Session ids cannot show this: both N300-s1 sessions are `k1203-bf-n300-s1-v1`.
  - A replicate whose derived run is not scored yet is listed as "not compared", with no number.
  - The replicate session's anchor is scored in the replicate root and read by no analysis. Whether it should be reported is open.
- **A correction of Claude's wording.** The entry of 2026-12-04 01:21Z, plan §5 and row 20 call Emily's copy "a second draw" and say the copies "differ only by sampling". That is imprecise. Both copies were requested with seed 0 (`C.sampling_kwargs("student", 0)`), like every sample-0 request of the project. So the replicate is not an independent sample. The copies differ only where the two sessions' arithmetic differed (protocol §5.9: engine non-determinism). The comparison shows how reproducible a derived run is from one session to another, not how far two independent samples lie apart. How many forced outputs are in fact the same in both copies is not known: the replicate outputs are not in this repo.
  - Plan §5 and the entry of 01:21Z now carry a note. Row 20 of `docs/deviations.md` is not changed: Yihan has not been asked yet.
- **What was run.**
  - `python -m pytest -q eval/tests analysis/tests`: 679 passed, 8 skipped (18 of them new: 17 in `analysis/tests/test_budget_forcing.py`, 1 in `eval/tests/test_budget_force.py`). All on toy rows.
  - `python analysis/budget_forcing.py --out-dir <a scratch folder>` once, on the committed single-pass scores. Its cascade and budget-forcing sections equal the committed `results/summary/budget_forcing.json`; only the empty "replicates" section and the commit field are new. The committed summary was not regenerated. No derived run and no replicate has a score file.
- **Not done:** `results-bfrep/` does not exist yet (the replicate outputs have not reached the repo), so the path is tested with toy rows only. Nothing is scored.

## 2026-12-03 · Thinking-budget follow-up on MATH-500: session `k1204-bf-n3k-s0-v1` (N3k-s0@bf4096) generated; M1–M5 pass; rule 3 of the replicate decision does not apply (Yihan)

Written at 22:16 ET (2026-12-04 03:16Z) by Claude Mythos 5.2 on the Mac. Row 20 is still a proposal: Emily has not confirmed it or its addition of 01:21Z. Nothing was scored, and no output text was read.

- **Session:** Kaggle account `justaboringname`, batch, T4 x2, kernel `bc3705-k1204-bf-n3k-s0-v1`. Pushed 2026-12-04 00:35:40Z, session start 00:40:20Z, COMPLETE by 03:15:26Z.
  - The cell is `eval/kaggle/bf_math500.py` at `d2f6157` (the file of `2053c12`) with one line changed (`SOURCE = "N3k-s0"`).
  - Code input: `bc3705-code` at `dca6d22` (log: "code input matches dca6d22 on 9 files"). Adapter: `emilylzy/bc3705-adapter-n3k-s0`. Source rows: `justaboringname/bc3705-out-students`.
  - Exit codes: pip 0, anchor 0, budget_force-0 0, budget_force-1 0. No part stopped at the deadline.
- **Anchor** `B0-anchor-k1204-bf-n3k-s0-v1`: 100 rows (45 + 55), 00:41:04Z to 00:59:51Z (658.5 s and 1,127.0 s per part).
- **Continuations:** 86 forced outputs at B = 4,096, as the plan table says (52 on GPU 0, 34 on GPU 1). Started 01:00:04Z; GPU 1 finished 02:27:50Z (5,265.4 s) and GPU 0 03:14:07Z (8,042.5 s): 154.7 s (GPU 0) and 154.9 s (GPU 1) per forced output.
- **Compose and check** on the Mac at 03:16Z (`--source N3k-s0 --budget 4096 --dataset math500`): all mechanics tests pass. M1: 0 prefix mismatches in 86 forced rows. M2: ran; 0 kept rows differ. M3: finish reasons `stop` 60, `length` 26. M4: largest output 8,192 tokens; 0 over the cap. M5: text equals the decoded ids in 86 of 86.
- **Rule 3 of the entry of 01:21Z (row 20):** the `justaboringname` copy of N3k-s0 finished and passes `check`. So it is the derived run N3k-s0@bf4096, and Emily's copy (`miumiuxia`) stays a replicate. Rule 3 does not apply.
- **Quota:** 25.28 h used before the push, 28.36 h at 03:15:37Z. The difference (3.08 h) includes `k1203-bf-n300-s1-v1` until about 01:03Z. This session's share is 2.64 h (the kernel log ends 9,517 s after its start). The session ended inside the quota (1.64 h left until the reset on 2026-12-05 00:00Z), so the "overtime" statement of the entry of 00:38Z was not needed and was not tested.
- **Nothing is running on `justaboringname` now.** H1k-s0 is not run there this week: its estimate (2.9 to 4.3 h) is above the 1.64 h left, and by her side's report (not seen by Claude) Emily's side is already running it.
- **Not in this entry:** no score, no accuracy, no bonus pass. Generated on `justaboringname` so far: 9 of the 16 runs. The other seven (H1k-s0 at B = 4,096; N300-s0 and N100-s0 at three budgets each) are on Emily's side; their state is known only from her side's report.
- **Owed:** as in the entry of 01:21Z (Emily's outputs, her agreement to rows 19 and 20, the replicate comparison in the analysis code).

## 2026-12-03 · Thinking-budget follow-up: N300-s1 and N3k-s0 were generated twice; the `justaboringname` copy is the derived run, Emily's copy is a replicate (Yihan)

Written at 20:21 ET (2026-12-04 01:21Z) by Claude Mythos 5.2 on the Mac. The full text is the addition of the same time in row 20 of `docs/deviations.md`. Row 20 is still a proposal, and Emily has not agreed to this addition. Nothing was scored, and no output text was read.

- **What happened.** The split of 19:06Z (on GitHub, commit `8842556`) gave N300-s1 and N3k-s0 to Emily's side. The change of 19:25Z (`2f6c2b7`) took them back to `justaboringname`, and nobody told Emily directly. Both sides then ran them.

  | Student | Emily's side (her side's report, shown by Yihan as screenshots at about 20:15 ET) | `justaboringname` |
  |---|---|---|
  | N300-s1 | `zoe309`, started 2026-12-03 20:39Z, complete | started 22:00Z, complete, composed and checked (`30f6a68`) |
  | N3k-s0 | `miumiuxia`, started 2026-12-03 19:35Z, complete (86 forced rows) | started 2026-12-04 00:35Z, RUNNING at 01:20Z |

- **Claude's error.** The entries of 2026-12-03 19:25Z and of 2026-12-04 00:38Z and 01:05Z below say or imply that nothing had started on Emily's side. Claude cannot see her accounts and should have written "not known". Each place now carries a note.
- **Same session id twice.** Both N300-s1 sessions are `k1203-bf-n300-s1-v1`. The files of the `zoe309` session must not be copied into `results/`: they have the same names as the files that are there.
- **Decision (Yihan, in chat).** He asked "你不能拿两份一起吗？"; Claude proposed the rule; his answer was "好,就这么写".
  1. The derived runs N300-s1@bf4096 and N3k-s0@bf4096 are the `justaboringname` copies, one draw each like the other 14.
  2. Emily's copies are replicates. They go into a separate results root (`results-bfrep/`, raw files ignored by git), are composed, checked and later scored there, and are reported next to the derived run (accuracy of each copy, the difference, the forced problems on which the scores differ). They are not averaged into the derived run.
  3. If the `justaboringname` copy of N3k-s0 does not finish or fails `check`, Emily's copy is the derived run and N3k-s0 has no replicate.
- **Why now.** The copies differ only by sampling. The choice is fixed before any derived run is scored, so that it cannot depend on a score. ["Differ only by sampling" is imprecise: both copies have seed 0 and differ only through the two sessions' arithmetic; entry of 2026-12-04 06:23Z.]
- **State of Emily's side by the same report:** N300-s0 and H1k-s0 are running on `miumiuxia`, and N100-s0 on `zoe309`. So all 16 runs are generated or running, and no list has to be sent to her.
- **Owed:** Emily's outputs of the two replicate sessions, shared with `justaboringname` and unopened; her agreement to rows 19 and 20, written by her; the replicate comparison in the analysis code (none yet).

## 2026-12-03 · Thinking-budget follow-up on MATH-500: session `k1203-bf-n300-s1-v1` (N300-s1@bf4096) generated; M1–M5 pass (Yihan)

Written at 20:05 ET (2026-12-04 01:05Z) by Claude Mythos 5.2 on the Mac. Row 20 is still a proposal: Emily has not confirmed it. Nothing was scored, and no output text was read.

- **Session:** Kaggle account `justaboringname`, batch, T4 x2, kernel `bc3705-k1203-bf-n300-s1-v1`. Pushed 2026-12-03 21:53:19Z, session start 22:00:42Z, COMPLETE by 2026-12-04 01:03:31Z.
  - The cell is `eval/kaggle/bf_math500.py` at `f8cb789` (the file of `2053c12`) with one line changed (`SOURCE = "N300-s1"`).
  - Code input: `bc3705-code` at `dca6d22` (log: "code input matches dca6d22 on 9 files"). Adapter: `emilylzy/bc3705-adapter-n300-s1`. Source rows: `justaboringname/bc3705-out-students`.
  - Exit codes: pip 0, anchor 0, budget_force-0 0, budget_force-1 0. No part stopped at the deadline.
- **Anchor** `B0-anchor-k1203-bf-n300-s1-v1`: 100 rows (45 + 55), 22:01:27Z to 22:20:50Z (680.0 s and 1,162.7 s per part).
- **Continuations:** 76 forced outputs at B = 4,096, as the plan table says (49 on GPU 0, 27 on GPU 1). Started 22:21:27Z; GPU 1 finished 00:10:13Z (6,525.2 s) and GPU 0 01:01:17Z (9,590.1 s): 195.7 s (GPU 0) and 241.7 s (GPU 1) per forced output.
- **Compose and check** on the Mac at 01:04Z (`--source N300-s1 --budget 4096 --dataset math500`): all mechanics tests pass. M1: 0 prefix mismatches in 76 forced rows. M2: ran; 0 kept rows differ. M3: finish reasons `stop` 42, `length` 34. M4: largest output 8,192 tokens; 0 over the cap. M5: text equals the decoded ids in 76 of 76.
- **Quota:** 19.96 h used before the push, 26.18 h at 01:04:00Z. The difference (6.22 h) covers two sessions for almost the whole time: this one, with `k1203-bf-e1-s0-v1` until about 00:33Z and `k1204-bf-n3k-s0-v1` from 00:35:40Z on. This session's share is 3.14 h (the kernel log ends 11,289 s after its start).
- **Still running on `justaboringname`:** `k1204-bf-n3k-s0-v1` (N3k-s0), since 00:35:40Z, with 3.82 h of quota left at 01:04Z. Its estimate was 2.8 to 4.2 h in all. At the upper estimate it ends with about 0.1 h of quota left; the estimate is not a bound.
- **Left for Emily's side:** H1k-s0, N300-s0 and N100-s0 (plan §7). Yihan reports that Emily asked for the finished runs on GitHub first (Yihan, in chat: "她让我把跑好的推到 GitHub，然后再看看她那边怎么搞"). The records are on `main` with this commit; the raw outputs stay out of git (CLAUDE.md rule 9). Nothing has started on her side. [Wrong: her side had run N3k-s0 and N300-s1 and had started these three; entry of 2026-12-04 01:21Z.]
- **Not in this entry:** no score, no accuracy, no bonus pass. Generated so far: 8 of the 16 runs.

## 2026-12-03 · Thinking-budget follow-up on MATH-500: session `k1203-bf-e1-s0-v1` (E1-s0@bf4096) generated; M1–M5 pass; N3k-s0 pushed without the 1.5 h margin (Yihan)

Written at 19:38 ET (2026-12-04 00:38Z) by Claude Mythos 5.2 on the Mac. Row 20 is still a proposal: Emily has not confirmed it. Nothing was scored, and no output text was read.

- **Session:** Kaggle account `justaboringname`, batch, T4 x2, kernel `bc3705-k1203-bf-e1-s0-v1`. Pushed 2026-12-03 21:19:39Z, session start 21:25:13Z, COMPLETE by 2026-12-04 00:33:07Z.
  - The cell is `eval/kaggle/bf_math500.py` at `2f6c2b7` (the file of `2053c12`) with one line changed (`SOURCE = "E1-s0"`).
  - Code input: `bc3705-code` at `dca6d22` (log: "code input matches dca6d22 on 9 files"). Adapter: `emilylzy/bc3705-adapter-e1-s0`. Source rows: `justaboringname/bc3705-out-students`.
  - Exit codes: pip 0, anchor 0, budget_force-0 0, budget_force-1 0. No part stopped at the deadline.
- **Anchor** `B0-anchor-k1203-bf-e1-s0-v1`: 100 rows (45 + 55), 21:25:56Z to 21:45:07Z (676.4 s and 1,150.7 s per part).
- **Continuations:** 73 forced outputs at B = 4,096, as the plan table says (42 on GPU 0, 31 on GPU 1). Started 21:45:26Z; GPU 1 finished 23:39:07Z (6,821.4 s) and GPU 0 00:30:36Z (9,910.3 s): 236.0 s and 220.0 s per forced output.
- **Compose and check** on the Mac at 00:34Z (`--source E1-s0 --budget 4096 --dataset math500`): all mechanics tests pass. M1: 0 prefix mismatches in 73 forced rows. M2: ran; 0 kept rows differ. M3: finish reasons `stop` 38, `length` 35. M4: largest output 8,192 tokens; 0 over the cap. M5: text equals the decoded ids in 73 of 73.
- **Quota:** 18.85 h used before the push, 25.25 h at 00:33:30Z. The difference (6.40 h) covers two sessions at every moment: this one, with `k1203-bf-n100-d1-v1` until about 21:53Z and `k1203-bf-n300-s1-v1` after that. This session's share is 3.18 h (the kernel log ends 11,447 s after its start).
- **Next session, and a departure from the push rule of the 19:25Z entry:** `k1204-bf-n3k-s0-v1` (N3k-s0), pushed 2026-12-04 00:35:40Z with 25.28 h used (4.72 h left); RUNNING at 00:36Z. The cell is the file at `d2f6157` with `SOURCE = "N3k-s0"`.
  - The rule is not met. `k1203-bf-n300-s1-v1` (RUNNING since about 21:53Z) may need up to 1.3 h more, and N3k-s0 is estimated at 2.8 to 4.2 h (52 forced outputs on its busier GPU). Together that is up to 5.5 h against 4.72 h, with no margin.
  - Why Claude pushed it anyway: the rule assumed that a session is lost when the quota runs out. A Kaggle staff reply says otherwise: "You're allowed to go 'overtime' with your last session" (Dustin, Kaggle Staff, in the discussion "[Notebooks update] More GPU hours - Introducing a floating GPU quota", https://www.kaggle.com/discussions/product-feedback/173129). The same reply says that the quota is checked when a session starts, and that a session which starts with quota left may go over it once in a quota week.
  - Limits of that source: the reply is about four years old, and this project has not tested it. If Kaggle stops the session at the limit, N3k-s0 has no output from this account and goes to Emily's list. The hours it used would have expired at the reset (2026-12-05 00:00Z).
  - Yihan's instruction for this account is "你先把我能跑的都跑完" (19:25Z entry). The 1.5 h margin was Claude's rule, not his. He was not asked before this push.
- **H1k-s0** is not pushed on `justaboringname` this week: nothing is left after N3k-s0. [Emily's side had already generated N3k-s0 when this was pushed; entry of 2026-12-04 01:21Z.]
- **Not in this entry:** no score, no accuracy, no bonus pass. Generated so far: 7 of the 16 runs.

## 2026-12-03 · Thinking-budget follow-up on MATH-500: session `k1203-bf-n100-d1-v1` (N100-d1@bf4096) generated; M1–M5 pass (Yihan)

Written at 16:54 ET (2026-12-03 21:54Z) by Claude Mythos 5.2 on the Mac. Row 20 is still a proposal: Emily has not confirmed it. Nothing was scored, and no output text was read.

- **Session:** Kaggle account `justaboringname`, batch, T4 x2, kernel `bc3705-k1203-bf-n100-d1-v1`. Pushed 2026-12-03 17:07:21Z, QUEUED until about 19:44Z, session start 19:51:26Z, COMPLETE by 21:53:00Z.
  - The cell is `eval/kaggle/bf_math500.py` at `4db930f` (the file of `2053c12`) with one line changed (`SOURCE = "N100-d1"`).
  - Code input: `bc3705-code` at `dca6d22` (log: "code input matches dca6d22 on 9 files"). Adapter: `emilylzy/bc3705-adapter-n100-d1`. Source rows: `justaboringname/bc3705-out-students`.
  - Exit codes: pip 0, anchor 0, budget_force-0 0, budget_force-1 0. No part stopped at the deadline.
- **Anchor** `B0-anchor-k1203-bf-n100-d1-v1`: 100 rows (45 + 55), 19:52:12Z to 20:11:23Z (657.3 s and 1,150.7 s per part).
- **Continuations:** 47 forced outputs at B = 4,096, as the plan table says (25 on GPU 0, 22 on GPU 1). Started 20:11:42Z; GPU 1 finished 21:33:05Z (4,883.0 s) and GPU 0 21:52:02Z (6,020.0 s): 240.8 s and 222.0 s per forced output.
- **Compose and check** on the Mac at 21:53Z (`--source N100-d1 --budget 4096 --dataset math500`): all mechanics tests pass. M1: 0 prefix mismatches in 47 forced rows. M2: ran; 0 kept rows differ. M3: finish reasons `stop` 26, `length` 21. M4: largest output 8,192 tokens; 0 over the cap. M5: text equals the decoded ids in 47 of 47.
- **Quota:** 13.11 h used before the push, 19.95 h at 21:53:06Z. The difference (6.84 h) covers four sessions; this session's share is 2.13 h (the kernel log ends 7,682 s after its start). The others: the end of `k1203-bf-n1k-s0-v1`, `k1203-bf-c1k-s0-v1` and the start of `k1203-bf-e1-s0-v1` (RUNNING since about 21:20Z).
- **Next session:** `k1203-bf-n300-s1-v1` (N300-s1), pushed 21:53:19Z with 19.96 h of quota used.
- **Not in this entry:** no score, no accuracy, no bonus pass. Generated so far: 6 of the 16 runs.

## 2026-12-03 · Thinking-budget follow-up on MATH-500: session `k1203-bf-c1k-s0-v1` (C1k-s0@bf4096) generated; M1–M5 pass (Yihan)

Written at 16:20 ET (2026-12-03 21:20Z) by Claude Mythos 5.2 on the Mac. Row 20 is still a proposal: Emily has not confirmed it. Nothing was scored, and no output text was read.

- **Session:** Kaggle account `justaboringname`, batch, T4 x2, kernel `bc3705-k1203-bf-c1k-s0-v1`. Pushed 2026-12-03 19:08:56Z, session start 19:13:20Z, COMPLETE by 21:19:23Z.
  - The cell is `eval/kaggle/bf_math500.py` at `25d4e6c` (the file of `2053c12`) with one line changed (`SOURCE = "C1k-s0"`).
  - Code input: `bc3705-code` at `dca6d22` (log: "code input matches dca6d22 on 9 files"). Adapter: `emilylzy/bc3705-adapter-c1k-s0`. Source rows: `justaboringname/bc3705-out-students`.
  - Exit codes: pip 0, anchor 0, budget_force-0 0, budget_force-1 0. No part stopped at the deadline.
- **Anchor** `B0-anchor-k1203-bf-c1k-s0-v1`: 100 rows (45 + 55), 19:14:04Z to 19:33:42Z (664.0 s and 1,177.8 s per part).
- **Continuations:** 63 forced outputs at B = 4,096, as the plan table says (34 on GPU 0, 29 on GPU 1). Started 19:34:04Z; GPU 1 finished 20:59:33Z (5,128.5 s) and GPU 0 21:17:22Z (6,197.5 s): 182.3 s and 176.8 s per forced output.
- **Compose and check** on the Mac at 21:19Z (`--source C1k-s0 --budget 4096 --dataset math500`): all mechanics tests pass. M1: 0 prefix mismatches in 63 forced rows. M2: ran; 0 kept rows differ. M3: finish reasons `stop` 46, `length` 17. M4: largest output 8,192 tokens; 0 over the cap. M5: text equals the decoded ids in 63 of 63.
- **Quota:** 15.12 h used before the push, 18.85 h at 21:19:27Z. The difference (3.73 h) is this session (2.14 h; the kernel log ends 7,716 s after its start) plus `k1203-bf-n100-d1-v1` (QUEUED from 17:07Z to about 19:44Z, still RUNNING).
- **Next session:** `k1203-bf-e1-s0-v1` (E1-s0), pushed 21:19:39Z with 18.85 h of quota used.
- **Not in this entry:** no score, no accuracy, no bonus pass. Generated so far: 5 of the 16 runs.

## 2026-12-03 · Thinking-budget follow-up: `justaboringname` runs as much as its quota allows first; the remainder goes to Emily afterwards (Yihan)

Written at 14:25 ET (2026-12-03 19:25Z) by Claude Mythos 5.2 on the Mac. It changes the split of the 19:06Z entry below.

- **Decision (Yihan, in chat):** "你先把我能跑的都跑完，然后再发给她". The list has not been sent to Emily, and nothing has started on her side. ["Nothing has started on her side" was never checked, and it was wrong from 19:35Z on: entry of 2026-12-04 01:21Z.]
- **Order on `justaboringname`:** N100-d1 (QUEUED since 17:07Z), C1k-s0 (RUNNING, pushed 19:08:56Z), then E1-s0, N300-s1, N3k-s0, H1k-s0. A session is pushed only if its upper estimate (257 s per forced output on its busier GPU, plus 0.45 h) and 1.5 h of margin fit in the quota that is left after the upper estimates of the sessions already pushed.
- **Quota at 19:25Z:** 15.39 h used, 14.61 h left until 2026-12-05 00:00Z.
- **Two at a time:** a third push (E1-s0, 19:25Z) was refused by Kaggle with "Maximum batch GPU session count of 2 reached". Nothing was created by it.

## 2026-12-03 · Thinking-budget follow-up on MATH-500: session `k1203-bf-n1k-s0-v1` (N1k-s0 at B = 4,096 / 2,048 / 1,024) generated in one version; M1–M5 pass; the cost estimate of 68 h was too high (Yihan)

Written at 14:10 ET (2026-12-03 19:10Z) by Claude Mythos 5.2 on the Mac. Row 20 is still a proposal: Emily has not confirmed it. Nothing was scored, and no output text was read.

- **Session:** Kaggle account `justaboringname`, batch, T4 x2, kernel `bc3705-k1203-bf-n1k-s0-v1`. Pushed 2026-12-03 10:08:47Z, RUNNING by 10:09:26Z, COMPLETE by 19:07:49Z (status polls every 3 minutes).
  - The cell is `eval/kaggle/bf_math500.py` at `2053c12`, unchanged (`SOURCE = "N1k-s0"`).
  - Code input: `bc3705-code` at `dca6d22` (log: "code input matches dca6d22 on 9 files"). Adapter: `emilylzy/bc3705-adapter-n1k-s0`. Source rows: `justaboringname/bc3705-out-students`.
  - Exit codes: pip 0, anchor 0, budget_force-0 0, budget_force-1 0. No part stopped at the deadline.
- **Anchor** `B0-anchor-k1203-bf-n1k-s0-v1`: 100 rows (45 + 55), 10:13:51Z to 10:33:05Z (648.5 s and 1,154.5 s per part).
- **Continuations:** 365 forced outputs, as the plan table says: 84 / 115 / 166 at B = 4,096 / 2,048 / 1,024 (GPU 0: 43 / 59 / 87; GPU 1: 41 / 56 / 79). Started 10:33:21Z; GPU 1 finished 18:06:15Z (27,173.6 s) and GPU 0 19:07:22Z (30,841.1 s).
- **Compose and check** on the Mac at 19:08Z (`budget_force.py compose`, then `check`, `--source N1k-s0 --dataset math500`, one budget at a time): all mechanics tests pass for the three runs.

  | Run | M1 prefix mismatches | M2 kept rows differing | M3 finish reasons | M4 largest output, over cap | M5 text equals decoded ids |
  |---|---|---|---|---|---|
  | N1k-s0@bf4096 | 0 of 84 | 0 | `stop` 57, `length` 27 | 8,192; 0 | 84 of 84 |
  | N1k-s0@bf2048 | 0 of 115 | 0 | `stop` 77, `length` 38 | 8,192; 0 | 115 of 115 |
  | N1k-s0@bf1024 | 0 of 166 | 0 | `stop` 138, `length` 28 | 8,192; 0 | 166 of 166 |

- **Quota:** 15.12 h used at 19:08:01Z, against 2.63 h before the pushes. The difference (12.49 h) is this session (8.98 h; the kernel log ends 32,325 s after its start) plus `k1203-bf-n100-s1-v1` (about 3.5 h). `k1203-bf-n100-d1-v1` was QUEUED the whole time.
- **Measured time:** 163.2 s (GPU 0) and 154.4 s (GPU 1) per forced output over the three budgets, against 257 s for N100-s1 at B = 4,096. Fewer of N1k-s0's continuations ran to the cap (27 of 84 at B = 4,096, against 49 of 75 for N100-s1).
- **Correction of the two entries below (Claude's estimates, written at 17:08Z and 19:06Z).**
  - "N1k-s0 needs at least 13.5 h and a `VERSION = 2`" was wrong. It took 8.98 h in one version.
  - "All 16 runs come to at least 68 quota hours" was too high. It applied N100-s1's 257 s to every run and called the result a lower bound. With the two measured rates (about 160 s and 257 s per forced output), the 13 runs still to generate (eight sessions, 644 forced outputs on the busier GPUs) need about 33 to 50 quota hours. With the 12.5 h already spent, the follow-up comes to about 45 to 62 quota hours. That is about what the cut runs needed (49 h) or more, not "more" for certain.
  - N300-s0 (201 forced outputs on its busier GPU) and N100-s0 (187) come to about 9.5 to 14.8 h and 8.9 to 13.8 h. Each may or may not fit in one version.
  - Yihan decided to keep all 16 runs when he had the number 68. The corrected number is lower, so the decision is not reopened here.
- **Next session:** `k1203-bf-c1k-s0-v1` (C1k-s0), pushed 19:08:56Z with 15.12 h of quota used. `k1203-bf-n100-d1-v1` is still QUEUED (pushed 17:07:21Z).
- **Not in this entry:** no score, no accuracy, no bonus pass.

## 2026-12-03 · Thinking-budget follow-up: all 16 runs stay; five source students go to Emily's accounts (Yihan)

Written at 14:06 ET (2026-12-03 19:06Z) by Claude Mythos 5.2 on the Mac. Row 20 is still a proposal: Emily has not confirmed it in `docs/deviations.md`.

- **Trigger:** the measured cost of at least 68 quota hours (entry below; too high, corrected to 45–62 in the entry above), against 14.90 h left on `justaboringname` until 2026-12-05 00:00Z and 30 h in the week after.
- **Decision (Yihan, in chat):** "没关系，她那边额度够的，她说可以跑". No run is dropped. Claude had proposed dropping B = 2,048 and B = 1,024 for N300-s0 and N100-s0.
- **Split:** `justaboringname` keeps N1k-s0, N100-d1, C1k-s0 and E1-s0 (N100-s1 is done). Emily's side runs N300-s0, N100-s0, N300-s1, N3k-s0 and H1k-s0. The table is in `docs/followup-budget-forcing.md` §7.
- **Sharing:** `justaboringname/bc3705-out-students` (private) is shared as Viewer with `emilylzy`, `miumiuxia` and `zoe309` since 19:06Z, read back with `kaggle datasets metadata` (still private). `bc3705-code` and `bc3705-data` were shared with them before.
- **State at 19:06Z:** `k1203-bf-n1k-s0-v1` is RUNNING since 10:09Z. `k1203-bf-n100-d1-v1` is QUEUED since 17:07Z. Quota on `justaboringname`: 15.10 h used.
- **Not in this entry:** Emily's own agreement. What she said is known only through Yihan. Nothing is scored.

## 2026-12-03 · Thinking-budget follow-up on MATH-500: session `k1203-bf-n100-s1-v1` (N100-s1@bf4096) generated; M1–M5 pass; a forced output costs twice the DEV time (Yihan)

Written at 12:08 ET (2026-12-03 17:08Z) by Claude Mythos 5.2 on the Mac. This belongs to the exploratory follow-up of deviation row 20, which is a proposal: Emily has not confirmed it. The MATH-500 generation runs before her confirmation, as row 20's "Changed again" paragraph says (`dca6d22`). Nothing was scored, and no output text was read.

- **Session:** Kaggle account `justaboringname`, batch, T4 x2, kernel `bc3705-k1203-bf-n100-s1-v1`. Pushed 2026-12-03 10:08:49Z. It was QUEUED until about 13:34Z (status polls every 3 minutes: RUNNING first seen at 13:34:10Z) and COMPLETE by 17:04:56Z.
  - The cell is `eval/kaggle/bf_math500.py` at `2053c12` with one line changed (`SOURCE = "N100-s1"`).
  - Code input: `bc3705-code` at `dca6d22` (log: "code input matches dca6d22 on 9 files"). Adapter: `emilylzy/bc3705-adapter-n100-s1`.
  - Source rows: the private dataset `justaboringname/bc3705-out-students`, built on the Mac on 2026-12-03 from `results/raw/<R>.part-{0,1}.jsonl` of the ten students. `eval/kaggle/README.md` §7 names the source session's own output dataset instead; the rows are copies of the same files. On Kaggle `budget_force.py` checks each source row's adapter sha256 and prompt sha256, and M1 and M2 below compare the forced rows with the repo's own single-pass rows.
  - Exit codes: pip 0, anchor 0, budget_force-0 0, budget_force-1 0. No part stopped at the deadline.
- **Anchor** `B0-anchor-k1203-bf-n100-s1-v1`: 100 rows (45 + 55), 13:38:20Z to 13:57:40Z (695.4 s and 1,159.9 s per part).
- **Continuations:** 75 forced outputs at B = 4,096, as the plan table says (43 on GPU 0, 32 on GPU 1). Started 13:57:50Z; GPU 1 finished 16:15:50Z (8,280.1 s) and GPU 0 17:01:38Z (11,028.7 s).
- **Compose and check** on the Mac at 17:06Z (`budget_force.py compose`, then `check`, `--source N100-s1 --budget 4096 --dataset math500`, at `2053c12`): all mechanics tests pass.
  - M1: 0 prefix mismatches in 75 forced rows.
  - M2: ran; 0 kept rows differ from the single-pass rows.
  - M3: finish reasons `stop` 26, `length` 49.
  - M4: largest output 8,192 tokens; 0 over the cap.
  - M5: continuation text equals the decoded ids in 75 of 75.
- **Quota:** 2.63 h used at 10:08Z before the pushes, 13.08 h at 17:05:14Z. The difference (10.45 h) covers two overlapping sessions: `k1203-bf-n1k-s0-v1` (RUNNING since 10:09Z, still running) and this one. This session's share is about 3.5 h (the kernel log ends 12,617 s after its start).
- **Measured time on MATH-500:** 256.5 s (GPU 0) and 258.8 s (GPU 1) per forced output, against 128.9 s on the DEV pilot. The likely reason is in M3: 49 of 75 continuations ran to the 8,192-token cap (on DEV at this budget, 4 of 19), so most of them generate the full 4,093 tokens.
- **Consequence for cost (an estimate, not a measurement).** A session costs about 0.45 h before the continuations, plus 257 s per forced output on its busier GPU.
  - The six remaining students with B = 4,096 only come to about 21 quota hours (N100-d1 2.2, C1k-s0 2.9, E1-s0 3.5, N300-s1 4.0, N3k-s0 4.2, H1k-s0 4.3).
  - N1k-s0 with its three budgets has 189 forced outputs on GPU 0: at least 13.5 h, more than the 11.5 h deadline guard. Its first version will stop at the deadline, and a `VERSION = 2` is needed. [Wrong: it finished in one version, 8.98 h. See the N1k-s0 entry above.]
  - All 16 runs come to at least 68 quota hours (876 forced outputs on the busier GPUs), and more if the smaller budgets' longer continuations (up to 6,141 and 7,165 tokens) also run to the cap. The DEV-based estimate was 34. [Too high: 45–62. See the N1k-s0 entry above.]
  - Row 20's sentence that the follow-up costs "about two thirds" of the cut runs' 49 h no longer holds: it costs more than the cut runs. Row 20 is not changed by this entry.
- **Next session:** `k1203-bf-n100-d1-v1` (N100-d1), pushed 17:07:21Z with 13.11 h of quota used.
- **Not in this entry:** no score, no accuracy, no bonus pass. The other 15 derived runs are not generated yet.

## 2026-12-03 · DEV mechanics pilot of the thinking-budget follow-up: session `k1203-bfdev-n1k-s0-v1`; M1–M5 pass at B = 4,096 / 2,048 / 1,024 (Yihan)

Written at 04:58 ET (2026-12-03 09:58Z) by Claude Mythos 5.2 on the Mac. This belongs to the exploratory follow-up of deviation row 20, which is a proposal: Emily has not confirmed it. It is step 3 of `docs/followup-budget-forcing.md` §6, run before her confirmation as row 20's "Changed" paragraph says (`0edab38`). Nothing ran on MATH-500, nothing was scored, and no output text was read.

- **Session:** Kaggle account `justaboringname`, batch, T4 x2, kernel `bc3705-k1203-bfdev-n1k-s0-v1`. Pushed 2026-12-03 07:24:46Z; generation started 07:29:50Z; GPU 1 finished 08:29:31Z and GPU 0 09:55:16Z.
  - The cell is `eval/kaggle/bf_math500.py` at `903eed9` with one line changed (`DATASET = "dev"`).
  - Code input: `bc3705-code` at `0edab38` (log: "code input matches 0edab38 on 9 files").
  - Source rows: N1k-s0 on the 50 DEV problems, session `k1122-row3`. Adapter: `emilylzy/bc3705-adapter-n1k-s0`.
- **Exit codes:** pip 0, predownload 0, `budget_force` 0 on both GPUs. All nine checklist entries are ok on both GPUs, and none was skipped. DEV has no session anchor.
- **Forced outputs:** 19 / 25 / 37 at B = 4,096 / 2,048 / 1,024. These are the counts taken from the source token ids before the session. The continuations end with `finish_reason` stop 15 / 21 / 31 and length 4 / 4 / 6.
- **Compose and check** (Mac, prep env, at `903eed9`): `python eval/budget_force.py compose --source N1k-s0 --budget B --dataset dev --limit 50 --source-root results/raw/row3`, then `check` with the same arguments, for the three budgets. All exit 0. The three records `results/summary/bf/dev/N1k-s0@bf{4096,2048,1024}.check.json` have `all_pass` true:
  - M1: 0 prefix mismatches in 19 / 25 / 37 forced rows;
  - M2 (ran): 0 kept rows differ from the source, 0 are missing, and no kept output has a forced row;
  - M3: every problem the rule forces has a forced row; 0 bad finish reasons; no stop string inside a prefix;
  - M4: 0 outputs over the cap (largest: 8,192 tokens); every forced row's text contains `</think>`;
  - M5: the continuation text equals the decoded continuation ids in 19 / 25 / 37 of 19 / 25 / 37 rows.
- **Quota:** 0.12 h used before the push, 2.63 h after the session: 2.51 quota hours (`record-quota`, in the session record).
- **Time (measured).** GPU 0 had 47 of the 81 forced outputs and generated for 7,798 s; GPU 1 had 34 and generated for 2,644 s. That is 128.9 GPU-seconds per forced output (127.7 / 118.3 / 136.7 at B = 4,096 / 2,048 / 1,024). The session lasts as long as its slower GPU. vLLM reports a KV cache of 25,840 tokens on a T4 here, about 2.1 sequences of 12,288 tokens.
- **What this means for the cost estimate of plan §6 (an estimate, not a decision).** At the DEV rate, the 1,525 forced outputs of the 16 derived runs take about 54 GPU-hours: about 27 quota hours of generation if both T4s carry the same load, and about 34 with the 0.7 h that each of the ten sessions spends before its continuations. The plan said 19–22. B = 4,096 alone (751 forced outputs) comes to about 20. One account has 30 quota hours a week. DEV problems are from the training distribution, so the rate on MATH-500 may differ.
- **Gate state.** The three check records are committed with this entry, so the pilot gate of `generate` is met (`check_dev_pilot` accepts them). MATH-500 generation stays closed: Emily has not confirmed row 20, and there is no predictions file. Before MATH-500, `EVAL_COMMIT` in `bf_math500.py` is set to a commit that holds these records and `bc3705-code` is uploaded again.

**Not in this entry.** Any score. Any reading of output text. Any change to the rule or the budgets.

## 2026-12-02 · The single scoring pass (§8): B0, B0z and the ten students scored; statistics; the grader-audit sheet drawn (Yihan)

Written at 22:14 ET (2026-12-03 03:14Z) by Claude Mythos 5.2 on the Mac. This is the one blind MATH-500 pass of §8. It ran once, and `results/scores/single_pass.json` now exists, so `score.py` refuses a second one.

- **Command:** `python eval/score.py --dataset math500 --single-pass --k 1 --runs B0 B0z N100-s0 N100-s1 N100-d1 N300-s0 N300-s1 N1k-s0 E1-s0 C1k-s0 N3k-s0 H1k-s0 --workers 6 --local-files-only`, in the prep env (`math-verify==0.9.0`), with a clean tree at `f1fd066` (the `score_commit`). Started 2026-12-03 03:13:02Z, done 03:13:15Z.
- **Allowed by:** §8. Every core and control run is generated and none is cut (2026-11-30 entry). Row 18's hold ended when N3k-s0 was generated. Deviation row 19 (the §9.4 step-1 cut) was committed at 03:12:21Z and pushed at 03:12:22Z (`cc7f713`), before the pass (L1030).
- **Declaration** (`single_pass.json`): the 12 runs above, `cut` [], k 1, subset all, the 11 session anchors (found automatically), `rerun` [], `dropped_anchors` [], `h_rule` H1k-s0, pre-registration commit `2a81e0e` (git: checked), eval commit `b88555d`, 11 sessions.
- **Checked before the pass** (read-only, by four Claude Opus subagents and on the Mac; no output text was read and nothing was scored):
  - 7,100 raw rows = 12 × 500 + 11 × 100, each run complete, no duplicate, one pre-registration commit and one eval commit on every row;
  - `eval/score.py`, `eval/common.py`, `eval/extract.py`, `eval/markers.py`, `analysis/stats.py`, `prep/common.py` and the manifests have no diff since `a3f213e`, where B0m was scored;
  - the unit tests give 613 passed, 8 skipped;
  - the 48 raw part files have the same sha256 before and after the pass.
- **Grading environment:** `timeout` 0 in every run and anchor, no worker was killed, and `gold_parse_failures` is [] in all 23 reports. The Mac was idle (load about 1).

**Accuracy** (k = 1, 500 problems; `parse_status` is ok / no_box / unbalanced / parse_fail / timeout).

| Run | Accuracy | Strict | Correct of 500 | parse_status | Fallback-only correct | Hit the cap |
|---|---|---|---|---|---|---|
| B0 | 70.00 | 70.00 | 350 | 489 / 11 / 0 / 0 / 0 | 0 | 10 |
| B0z | 62.20 | 0.00 | 311 | 473 / 26 / 0 / 1 / 0 | 311 | 15 |
| N100-s0 | 73.00 | 71.40 | 365 | 427 / 72 / 0 / 1 / 0 | 8 | 66 |
| N100-s1 | 73.60 | 73.00 | 368 | 424 / 75 / 0 / 1 / 0 | 3 | 67 |
| N100-d1 | 73.20 | 73.00 | 366 | 438 / 62 / 0 / 0 / 0 | 1 | 40 |
| N300-s0 | 75.40 | 75.40 | 377 | 427 / 73 / 0 / 0 / 0 | 0 | 73 |
| N300-s1 | 75.20 | 75.20 | 376 | 437 / 61 / 0 / 2 / 0 | 0 | 62 |
| N1k-s0 | 72.80 | 72.80 | 364 | 434 / 65 / 1 / 0 / 0 | 0 | 62 |
| E1-s0 | 74.40 | 74.40 | 372 | 438 / 62 / 0 / 0 / 0 | 0 | 63 |
| C1k-s0 | 46.60 | 46.60 | 233 | 439 / 60 / 0 / 1 / 0 | 0 | 45 |
| N3k-s0 | 66.40 | 66.40 | 332 | 400 / 98 / 0 / 2 / 0 | 0 | 52 |
| H1k-s0 | 70.80 | 70.80 | 354 | 416 / 83 / 0 / 1 / 0 | 0 | 71 |

- B0z's strict accuracy is 0.00: only 1 of its 500 outputs contains `</think>`, and that one is wrong (deviation row 3 said its strict accuracy stays degenerate).
- B0m, scored at gate 1b, is 47.20.
- **Anchors (§5.9):** all 11 session anchors score 79.00 (79 of 100, strict 79.00), so D against B0's own outputs on the 100 anchor problems ("B0-original", §5.9) is 0.0 for every session, and `stats.py` reports "drift detected: False". This includes `k1125-n300-s0-v1`, whose anchor differs from the others in the token ids of 14 outputs (2026-11-25 entry). No contrast gets the "session-confounded" label.

**Statistics.** `python analysis/stats.py` at `f1fd066`, numpy 2.4.6, right after the pass. Output: `results/summary/stats.json` and `stats.md`. The verdicts are rule outputs of §7.8.

| Prediction | Verdict | D (points) | 95% interval | Sign-flip p | Holm p̃ | Labels |
|---|---|---|---|---|---|---|
| P2: D(N1k-s0, B0) > 0 | inconclusive | +2.8 | [−1.2, 6.8] | 0.2015 | 0.6895 | prompt-relative wording, single exemplar set |
| P1: D(N100-s0, B0) < 0 | inconclusive | +3.0 | [−1.0, 7.0] | 0.1724 | 0.6895 | prompt-relative wording, single exemplar set |
| P4: D(N1k-s0, E1-s0) > 0 | inconclusive | −1.6 | [−5.2, 2.0] | 0.4299 | 0.8597 | – |
| P5: N1k ≈ C1k | not read (P2 not supported: "no gain to split") | D(N1k-s0, C1k-s0) = +26.2 | [21.6, 31.0] | p_TOST 1.0000 | 1.0000 | single exemplar set |
| P3: style first | not read (P2 not supported) | – | – | – | – | single exemplar set |

- Wording (§7.8): P2 "not detected; detectable difference ≈ 5.7 points at n = 500", P1 ≈ 5.8 points, P4 ≈ 5.1 points.
- P1's replicates have the same sign as s0: D(N100-s1, B0) = +3.6 [−0.2, 7.4] and D(N100-d1, B0) = +3.2 [−0.8, 7.2]. All three are positive, the opposite of the predicted dip, and none is significant.
- P5 is not read. Its numbers are still in `stats.md`: ū = 25.3 [20.9, 29.7], l̄ = 27.1 [21.8, 32.6]. C1k-s0 scores 46.60, below B0.
- P3 is not read. `stats.md` also prints "accuracy saturates at the first grid point" (a′(100) = 1.07 with B0 as the anchor, 1.02 with B0z) and, per anchor, "inconclusive (tie on the grid)".
- Strict extraction: no verdict changes (P1, P2 and P4 inconclusive; P5 and P3 not read). Strict Holm p̃: P1 1.0000, P2 0.8059, P4 1.0000.
- Seed-inflated check (§7.6): σ̂²_seed = 0 from two pairs, no verdict changes. D(N100-s1, N100-s0) = +0.6 [−3.0, 4.4]; D(N300-s1, N300-s0) = −0.2 [−3.4, 2.8].
- B0z as the anchor: D(N100-s0, B0z) = +10.8 [6.6, 15.0] and D(N1k-s0, B0z) = +10.6 [6.2, 14.8], both with sign-flip p = 1.0e-04. They differ in significance from the B0 contrasts, which is why P1 and P2 carry "prompt-relative wording" (§7.10).
- Exploratory, no support for any prediction (§7.9):
  - D(N300-s0, B0) = +5.4 [1.4, 9.4], unadjusted p 0.0100;
  - D(N3k-s0, N1k-s0) = −6.4 [−10.6, −2.2], p 0.0044; D(N3k-s0, B0) = −3.6 [−8.2, 1.0];
  - D(H1k-s0, N1k-s0) = −2.0 [−6.0, 2.0]; D(H1k-s0, B0) = +0.8 [−3.4, 4.8];
  - D(E1-s0, N300-s0) = −1.0 [−4.4, 2.4];
  - B0 70.0 and B0m 47.2 next to the Qwen report's 54.1 (not directly comparable, §7.9).
- Capped outputs are almost never correct: in every run the accuracy of outputs with `finish_reason` length is 0.0, except N100-s0 at 1.5 (`stats.md`, "Accuracy against output length").

**Grader audit (§5.6 step 6).** `python eval/grader_audit.py draw` ran after the pass: 100 outputs, 50 scored correct and 50 scored wrong, from the 12 runs, seed `3705:grader-audit`. The blind sheet is `results/raw/audit/grader_audit_sheet.md` and the key `results/raw/grader_audit_key.json` (both gitignored). The key has not been opened. The draw is seeded (Python 3.11.15 here): the same command on the same raw and score files picks the same items in the same order. The sheet's header holds local paths, so the file is not byte-identical on another machine.

**Still owed.**
- The audit itself: Emily and Yihan each check all 100 by hand into `results/audit/verdicts_{emily,yihan}.jsonl`, settle disagreements, then `grader_audit.py report`.
- Emily's confirmation of deviation row 19.
- Ref and Ref@8k (row 7), and the §5.9 byte-identity re-run. `stats.py` is run again once their score files exist.
- The quota records of the four sessions of 11/28–11/30 (2026-11-30 entry), and the open question of rows for the start-order observations.

Records: `results/scores/<run>.jsonl` for the 12 runs and 11 anchors, `results/scores/single_pass.json` (sha256 `c2d77ba4…`), `results/summary/scoring/math500/*.json`, `results/summary/stats.json` (sha256 `6786ac5f…`) and `stats.md`. The pass log is `results/raw/tools/preflight-2026-12-02/single-pass.log` (gitignored), next to the audit records.

## 2026-12-02 · §6.3 teacher reference values (Yihan)

Written at 22:12 ET (2026-12-03 03:12Z) by Claude Mythos 5.2 on the Mac, before the single scoring pass. It uses training and DEV targets only; no MATH-500 output was read and nothing was scored.

- **Command:** `python eval/markers.py teacher --local-files-only`, in the prep env (transformers 5.23.0, the pinned base tokenizer `Qwen/Qwen3-4B-Base@906bfd4b…`), with a clean tree at `bc6cb85` (the file's `eval_commit`).
- **Inputs:** `data/train/N1k.jsonl` (1,000 rows, sha256 `a0f09a6f…`) and `data/dev/DEV.jsonl` (200 rows, sha256 `3b6e37a0…`).
- **Why now:** `analysis/stats.py` refuses to run without this file, and the values depend on no score.

| Set | n | Length (tokens) | Reflection rate (per 1,000 tokens) | 4-gram repetition | Boxed | Think closed |
|---|---|---|---|---|---|---|
| N1k targets | 1,000 | 2,214.54 | 1.2864 | 0.2951 | 1.0000 | 1.0000 |
| DEV teacher solutions | 200 | 2,223.52 | 1.1788 | 0.2924 | 1.0000 | 1.0000 |

- Descriptive, never in P3: reasoning length 1,728.84 (N1k) and 1,709.51 (DEV); Li et al. keyword-bank reflection rate 4.2659 and 4.1066.
- The DEV values stay in the file, but the DEV crossing points they were meant for are cut (deviation row 19).
- Record: `results/summary/teacher_markers.json` (sha256 `666087f7…`).

## 2026-11-30 · MATH-500 sessions `k1128-n300-s1-v1`, `k1129-h1k-s0-v1`, `k1129-n100-d1-v1` and `k1130-n3k-s0-v1`: N300-s1, H1k-s0, N100-d1 and N3k-s0 generated; all ten students are complete (Yihan)

Written at 16:20 ET (2026-11-30 21:20Z) by Claude Opus 5.5 on the Mac, from the versions' outputs. Emily shared each output as a private dataset under `emilylzy` (`bc3705-out-<session id>`, uploaded 2026-11-29 17:34Z, 2026-11-30 04:21Z, 03:31Z and 15:32Z). Nothing was scored, and no output text was read. No rule gives an output in this entry; it records the sessions and what is still owed.

**Sessions.** Each is one version of `eval/kaggle/student_math500.py` on T4 ×2, with `VERSION = 1`. One version was enough every time.

| Session | Run | Session record (UTC) | Version log ends after | pip | `run_session.py run` |
|---|---|---|---|---|---|
| `k1128-n300-s1-v1` | N300-s1 | 11-28 03:11:38 → 11-28 12:53:22 | 35,176 s (9.77 h) | 246 s, exit 0 | 34,906 s, exit 0 |
| `k1129-h1k-s0-v1` | H1k-s0 | 11-29 17:45:17 → 11-30 04:18:06 | 38,428 s (10.67 h) | 434 s, exit 0 | 37,971 s, exit 0 |
| `k1129-n100-d1-v1` | N100-d1 | 11-29 17:44:54 → 11-30 02:21:09 | 31,409 s (8.72 h) | 411 s, exit 0 | 30,977 s, exit 0 |
| `k1130-n3k-s0-v1` | N3k-s0 | 11-30 04:58:45 → 11-30 14:46:02 | 35,551 s (9.88 h) | 285 s, exit 0 | 35,238 s, exit 0 |

- **Inputs:** `bc3705-code` (each kernel log says "code input matches b88555d on 7 files"), `bc3705-data`, and the run's adapter dataset under `emilylzy` (`bc3705-adapter-n300-s1`, `-h1k-s0`, `-n100-d1`, `-n3k-s0`). The gate record is `results/summary/logprobs/parity-n1k-s0.json` from the code input (`parity_pass` true in every student record).
- **Layout:** as in the 2026-11-25 entry: the anchor first (§5.9), then the student at k = 1 on all 500 problems, in shards of 10 with the deadline guard (row 8). Reference per-output times: 242.0 s for the student, 22.2 s for the anchor. No shard was held back.
- **Batch only (§5.11):** every session-start record has `KAGGLE_KERNEL_RUN_TYPE` "Batch", including the `zoe309` notebook version.
- **Engine:** `vllm==0.33.0`, two Tesla T4, fp16, `max_model_len` 12,288, driver 580.178.04, the same image digest (`…4f327b71cacf`).
  - The pip freeze of `k1128-n300-s1-v1` (sha256 `4200e1e0…`) differs from the 11-25 and 11-26 freezes (`239ecf44…`) in one line: `fastapi-cloud-cli` 0.28.1, not 0.28.0.
  - The three later freezes equal each other (`1c0bab00…`) and differ from `239ecf44…` in two lines: `fastapi-cloud-cli` 0.28.1 and `msgspec` 0.23.0, not 0.22.0. Every other line, vLLM and torch included, is unchanged.
- **Account:** the output does not say which account ran a session. By deviation rows 16–18: N300-s1, H1k-s0 and N100-d1 on `emilylzy` (kernel logs `bc3705-n300-s1-v1`, `bc3705-h1k-s0-v1`, `bc3705-n100-d1-v1`), N3k-s0 on `zoe309` (kernel log `notebookaabcb9a737`).
  - That is the notebook whose 11-28 version for N100-d1 stopped on a paste error (row 17). The kernel source of this version is not in the output. Its four generate `argv` lists equal those of the CLI session `k1128-n300-s1-v1`, part for part, except in the run id, the session id, the adapter path and the deadline epoch.
  - As in the earlier notebook versions (`k1126-n100-s1-v1`, `k1126-e1-s0-v1`), most lines of `run_session.py`'s output appear twice in the notebook log. The session record holds one run of each step.
- **Session id `k1130-n3k-s0-v1`:** the version pushed on `justaboringname` (`bc3705-k1130-n3k-s0-v1`) would have taken the same id. It was cancelled at 2026-11-30 04:29Z without starting (the note on rows 16–18 at the top of `docs/deviations.md`), so no rows exist under it, and every row and record with this id comes from the `zoe309` version, which started about 25 min later.
- **Quota:** no meter reading is in the outputs, and none of the four session records has a `quota` record yet (`record-quota`). Emily plans to add the `emilylzy` ones once this entry is committed. The deviation rows already give some readings:
  - N300-s1: 0.00 h used at its push (row 16) and 9.77 h used after it (row 17), so 9.77 h, equal to its version log end. For each of the six earlier student sessions too, the recorded hours used equal the version log end.
  - H1k-s0 and N100-d1 ran at the same time on `emilylzy`, with 20.23 h left before both pushes (row 17). One reading after both gives only their sum (their version logs add up to 19.39 h), not one before/after pair per session as before.
  - N3k-s0: 29h59m available on `zoe309` before (row 18); the reading after is owed.
  - The five readings the 2026-11-26 entry listed as owed were added on 2026-11-28 (commit `60393ab`).
- **Records:** `results/sessions/<session id>.json` and its pip freeze, byte-identical to the files in the datasets. The raw files are in `results/raw/` (the run and `B0-anchor-<session id>`, two part files each), the logs in `results/raw/logs/<session id>/` and the downloads in `results/raw/kaggle-kernels/<session id>/output/` (all gitignored). The folder `k1130-n3k-s0-v1/` also holds the files of the cancelled `justaboringname` push.

**What was generated.** The score-free numbers that `generate.py` stores (§8). "Cap" = `finish_reason` length. Span = first part start to last part end.

| Run | Rows / planned | Cap | Mean length | Median length (part 0 / part 1) | Span | Quota h per sample |
|---|---|---|---|---|---|---|
| `B0-anchor-k1128-n300-s1-v1` | 100 / 100 | 1 (1.0%) | 425.2 | 297 / 256 | 1,150 s | – |
| N300-s1 | 500 / 500 | 62 (12.4%) | 1,893.8 | 771 / 615.5 | 33,672 s | 0.018707 |
| `B0-anchor-k1129-h1k-s0-v1` | 100 / 100 | 1 (1.0%) | 425.2 | 297 / 256 | 1,163 s | – |
| H1k-s0 | 500 / 500 | 71 (14.2%) | 2,105.3 | 788.5 / 700.5 | 36,682 s | 0.020379 |
| `B0-anchor-k1129-n100-d1-v1` | 100 / 100 | 1 (1.0%) | 425.2 | 297 / 256 | 1,206 s | – |
| N100-d1 | 500 / 500 | 40 (8.0%) | 1,710.6 | 886.5 / 816.5 | 29,685 s | 0.016492 |
| `B0-anchor-k1130-n3k-s0-v1` | 100 / 100 | 1 (1.0%) | 425.2 | 297 / 256 | 1,126 s | – |
| N3k-s0 | 500 / 500 | 52 (10.4%) | 2,085.9 | 805 / 706.5 | 34,041 s | 0.018912 |

For comparison (earlier entries): N1k-s0 cap 62 (12.4%), mean 2,074.8, 0.018529 quota h per sample; N300-s0 73 (14.6%), 1,987.4; N100-s0 66 (13.2%), 1,932.8.

**Checks** (the same ones as in the 2026-11-25 and 2026-11-26 entries, on all four sessions)
- **§5.12 checklist:** items 1–6 and 8 are ok in all sixteen generate records, and item 7 (the adapter's sha256) in the eight student records. No checklist was skipped.
- **Row 3:** every record has status `adopted` and `hashes_json` "matches", and all 2,400 rows carry the `logit_bias_sha256` of `manifests/think_tie.json` (`df50cfc1…`).
- **Rows, checked on the Mac:** each run has one row per planned (problem, sample 0) pair. The student ids are the 500 ids of `B0`, and the anchor ids are the 100 of `B0-anchor-k1123-b0`. Every row has `eval_commit` `b88555d`, `prereg_commit` `2a81e0e`, its own session id, fp16 on a Tesla T4, and the §5.3 sampling values. Each student's rows carry the adapter sha256 of its run config (N300-s1 `9ea1c4f0…`, H1k-s0 `64f86dba…`, N100-d1 `54136363…`, N3k-s0 `856e9be7…`). No output is empty.
- **Deadline guard:** `stopped_by_deadline` is false in every record, and nothing was skipped or cut.
- **Token id 0 (§5.8):** no output has a run of 50 or more (`zero_run_outputs` 0, longest run at most 1, in every part). `fp16_rule` is null, as for every student after the first.
- Each download's `SHA256SUMS` names a `results.tar.gz` that is not in the dataset, as before. The kernel log's hash matches in all four.

**The anchors, compared by token ids only** (no text read, nothing scored). §5.9's own comparison is made at scoring time and is not made here.

| Session | Zone in the session record | Anchor outputs with the same token ids as `B0-anchor-k1123-b0` |
|---|---|---|
| `k1128-n300-s1-v1` | us-east4-a | 100 of 100 |
| `k1129-h1k-s0-v1` | us-central1-c | 100 of 100 |
| `k1129-n100-d1-v1` | us-central1-c | 100 of 100 |
| `k1130-n3k-s0-v1` | europe-west4-a | 100 of 100 |

- `k1125-n300-s0-v1` (86 of 100, 2026-11-25 entry) stays the only session whose anchor differs, and us-east1-c stays unique to it.
- `k1130-n3k-s0-v1` is the first session with a recorded zone outside the US, and its anchor is identical.
- The anchors of the earlier sessions are in the 2026-11-26 table.

**Start order (deviation row 15, "Order"; rows 16–18).** Version start = the session record's start minus the log clock at the `run_session.py` line, as before. §9.5 orders the four H1k-s0 (run 7), N3k-s0 (run 8), N300-s1 (run 9), N100-d1 (run 10).
- N300-s1: about 03:07:12Z on 2026-11-28, 8 min 18 s after its push at 02:58:54Z (row 16's details).
- H1k-s0: about 17:37:45Z on 2026-11-29. N100-d1: about 17:37:47Z, 2 s later (pushed 17:37:38Z and 17:37:40Z, row 17). The session-start records, written after pip, have them the other way round (17:45:17Z and 17:44:54Z).
- N3k-s0: about 04:53:40Z on 2026-11-30. (`deadline_epoch` − 11.5 h gives 04:53:52Z, 12 s later; the earlier notebook versions show offsets of 9–15 s, the CLI ones under 1 s.)
- So in the §9.5 order, both later runs started before two earlier ones:
  - N300-s1 (run 9) started about 38.5 h before the H1k-s0 version that produced rows (run 7), and about 2 days before N3k-s0 (run 8). Row 16 records it as starting before N3k-s0 was confirmed started, and counts H1k-s0 as started on `miumiuxia`; row 17 then records that the `miumiuxia` version stopped before any code ran.
  - N100-d1 (run 10) started about 11 h before N3k-s0 (run 8). Rows 17 and 18 give the times, but no row treats this as a departure from the order rule.
- Recorded as measured. As row 16 says, H(1) = 95.99 h ≤ 144 h, so the order rule protects no cut decision. Whether these need a row in `docs/deviations.md` is for Emily and Yihan to decide.

**Cost, reported only.** At k = 1 the four students' generation spans are 9.35 h (N300-s1), 10.19 h (H1k-s0), 8.25 h (N100-d1) and 9.46 h (N3k-s0). With pip and the anchor, the versions ended 1.7, 0.8, 2.8 and 1.6 h before the deadline guard would have stopped them (about 11.5 h). H1k-s0 came closest of any student so far.

**What this allows (§8; deviation row 18).**
- All ten students are generated, each in one version, with no shard held back. With B0, B0z and B0m (`k1123-b0`), every core and control run is generated; none is cut (rows 9–13 were reversed by rows 14 and 15). The single pass covers B0, B0z and the ten students (`SINGLE_PASS_RUNS` in `eval/common.py`).
- Row 18 held the single scoring pass until N3k-s0 was generated. That condition is now met, so under §8 the single pass may run.
- Ref is not generated. Ref may be scored apart from the single pass (§8, L929–930; row 7), so Ref does not hold it.

**Not in this entry.** Any score. The quota readings of the four sessions. The §5.9 comparison at scoring time. Whether and when Ref is generated.

## 2026-11-30 · §4.5 consequence: NF4 vs 16-bit target-token loss of N1k-s0 on 20 DEV examples (Emily)

Written at 11:45 ET (16:45Z), on the lab RTX 3060 (WSL2), after every student had been generated and before any student was scored. DEV only; MATH-500 was not touched.

- **What.** §4.5 ("If QLoRA is chosen") asks for the mean target-token loss on 20 DEV examples under the training stack (NF4 base) and under the eval stack (16-bit base), with the gap listed as a limitation.
- **Run and targets.** N1k-s0's final adapter (`checkpoints/N1k-s0/epoch-3`, sha256 `1e474dba…`, as in its config) on the first 20 DEV examples, prompt + target as in `eval/logprob_ref.py` (`dev_rows`, `encode_rows`, `target_logprobs_torch`): 48,665 target tokens, the same set as the §5.3 parity record (checked by count). 0 non-finite values.
- **Training stack.** `training/nf4_loss_check.py`: the exact §4.2 loader of `train_lora.load_base` with `load_in_4bit=True` (NF4, double quant, bf16 compute, lm_head not quantized; loaded commit `906bfd4b…`), the adapter applied with `peft.PeftModel.from_pretrained`, fp32 log-softmax. Unsloth 2026.11.2, transformers 5.17.0, peft 0.21.3.
- **Eval stack.** Taken from `results/summary/logprobs/parity-n1k-s0.json`: vLLM 0.33.0 fp16 on a T4 (a) and transformers 5.23.0 + peft fp32 on the Mac (b).

| Stack | Base | Mean target-token NLL |
|---|---|---|
| Training | NF4, bf16 compute (3060) | 0.68576 |
| Eval, served | 16-bit, fp16 (T4, vLLM) | 0.68741 |
| Eval, reference | 16-bit, fp32 (Mac) | 0.68743 |

- **Gap.** NF4 − fp32 = −0.00166 nats per token (−0.24%); NF4 − fp16 = −0.00165. The adapter fits slightly better on the base it was trained on, and the 16-bit eval stack gives a 0.24% higher loss.
- **For the report (limitation).** The adapters were trained on an NF4-quantized base and are evaluated on the 16-bit base; on N1k-s0 and 20 DEV targets the mean target-token loss differs by 0.0017 nats (0.24%). One run and 20 examples only; the other nine adapters were not measured.
- **Records.** `results/summary/logprobs/nf4-vs-16bit-n1k-s0.json`; per-token rows in `results/raw/logprobs/train-N1k-s0-nf4.jsonl` (gitignored).

## 2026-11-26 · MATH-500 sessions `k1126-n100-s1-v1` and `k1126-e1-s0-v1`: N100-s1 and E1-s0 generated; the six students planned before the refresh are complete (Yihan)

Written at 18:30 ET (2026-11-26 23:30Z) by Claude Mythos 5.2 on the Mac, from the versions' outputs. Emily shared each output as a private dataset under `emilylzy` (`bc3705-out-<session id>`, uploaded 2026-11-26 16:13Z and 16:17Z). Nothing was scored, and no output text was read. No rule gives an output in this entry; it records the sessions and what is still owed.

**Sessions.** Each is one version of `eval/kaggle/student_math500.py` on T4 ×2, with `VERSION = 1`. One version was enough both times.

| Session | Run | Session record (UTC) | Version log ends after | pip | `run_session.py run` |
|---|---|---|---|---|---|
| `k1126-n100-s1-v1` | N100-s1 | 11-26 04:10:28 → 11-26 13:50:16 | 35,095 s (9.75 h) | 275 s, exit 0 | 34,789 s, exit 0 |
| `k1126-e1-s0-v1` | E1-s0 | 11-26 04:06:53 → 11-26 14:04:41 | 36,283 s (10.08 h) | 370 s, exit 0 | 35,869 s, exit 0 |

- **Inputs:** `bc3705-code` (each kernel log says "code input matches b88555d on 7 files"), `bc3705-data`, and the run's adapter dataset under `emilylzy` (`bc3705-adapter-n100-s1`, `-e1-s0`). The gate record is `results/summary/logprobs/parity-n1k-s0.json` from the code input.
- **Layout:** as in the 2026-11-25 entry: the anchor first (§5.9), then the student at k = 1 on all 500 problems, in shards of 10 with the deadline guard (row 8). Reference per-output times: 242.0 s for the student, 22.2 s for the anchor. No shard was held back.
- **Engine:** `vllm==0.33.0`, two Tesla T4, fp16, `max_model_len` 12,288, driver 580.178.04, the same image digest (`…4f327b71cacf`). Both pip freezes equal the two 11-25 freezes (sha256 `239ecf44…`).
- **Account:** the output does not say which account ran a session. A status table from Emily's side, which Yihan passed on today, gives: N1k-s0 and C1k-s0 on `emilylzy`, N300-s0 and N100-s1 on `miumiuxia`, N100-s0 and E1-s0 on `zoe309`. This is row 15's split, and it answers the question left open in the 2026-11-25 entry. The kernel logs are `notebook9fa30c71df` (N100-s1) and `notebook8bcb66d419` (E1-s0).
- **Quota:** no meter reading is in the outputs. Five sessions are owed (`record-quota`): the three of the 2026-11-25 entry and these two.
- **Records:** `results/sessions/<session id>.json` and its pip freeze, byte-identical to the files in the datasets. The raw files are in `results/raw/` (the run and `B0-anchor-<session id>`, two part files each), the logs in `results/raw/logs/<session id>/` and the downloads in `results/raw/kaggle-kernels/<session id>/` (all gitignored).

**What was generated.** The score-free numbers that `generate.py` stores (§8). "Cap" = `finish_reason` length. Span = first part start to last part end.

| Run | Rows / planned | Cap | Mean length | Median length (part 0 / part 1) | Span | Quota h per sample |
|---|---|---|---|---|---|---|
| `B0-anchor-k1126-n100-s1-v1` | 100 / 100 | 1 (1.0%) | 425.2 | 297 / 256 | 1,179 s | – |
| N100-s1 | 500 / 500 | 67 (13.4%) | 1,908.5 | 709 / 650.5 | 33,507 s | 0.018615 |
| `B0-anchor-k1126-e1-s0-v1` | 100 / 100 | 1 (1.0%) | 425.2 | 297 / 256 | 1,154 s | – |
| E1-s0 | 500 / 500 | 63 (12.6%) | 1,920.0 | 758 / 659 | 34,630 s | 0.019239 |

**Checks** (the same ones as in the 2026-11-25 entry, on both sessions; the check script was first run on `k1125-n100-s0-v1` and gave that entry's numbers again)
- **§5.12 checklist:** items 1–6 and 8 are ok in all eight generate records, and item 7 (the adapter's sha256) in the four student records. No checklist was skipped.
- **Row 3:** every record has status `adopted` and `hashes_json` "matches", and all 1,200 rows carry the `logit_bias_sha256` of `manifests/think_tie.json` (`df50cfc1…`).
- **Rows, checked on the Mac:** each run has one row per planned (problem, sample 0) pair. The student ids are the 500 ids of `B0`, and the anchor ids are the 100 of `B0-anchor-k1123-b0`. Every row has `eval_commit` `b88555d`, `prereg_commit` `2a81e0e`, its own session id, fp16 on a Tesla T4, and the §5.3 sampling values. Each student's rows carry the adapter sha256 of its run config (N100-s1 `b11b20f7…`, E1-s0 `4715ccc7…`). No output is empty.
- **Deadline guard:** `stopped_by_deadline` is false in every record, and nothing was skipped or cut.
- **Token id 0 (§5.8):** no output has a run of 50 or more (`zero_run_outputs` 0, longest run 1, in every part). `fp16_rule` is null, as for every student after the first.
- Each download's `SHA256SUMS` names a `results.tar.gz` that is not in the dataset, as before. The kernel log's hash matches in both.

**The anchors, compared by token ids only** (no text read, nothing scored). §5.9's own comparison is made at scoring time and is not made here.

| Session | Zone in the session record | Anchor outputs with the same token ids as `B0-anchor-k1123-b0` |
|---|---|---|
| `k1123-b0` | us-central1-a | (the reference) |
| `k1124-n1k-s0-v1` | us-east4-c | 100 of 100 |
| `k1124-c1k-s0-v1` | us-central1-f | 100 of 100 |
| `k1125-n100-s0-v1` | us-west1-b | 100 of 100 |
| `k1125-n300-s0-v1` | us-east1-c | **86 of 100** |
| `k1126-n100-s1-v1` | us-west1-a | 100 of 100 |
| `k1126-e1-s0-v1` | us-central1-a | 100 of 100 |

- `k1125-n300-s0-v1` stays the only session whose anchor differs.
- By the account table above, `miumiuxia` ran both `k1125-n300-s0-v1` (86 of 100) and `k1126-n100-s1-v1` (100 of 100). So the account is not what differs.
- `k1125-n300-s0-v1` is the only session in us-east1-c. The sessions with identical anchors already span five zones, so the zone explains nothing by itself; it is listed because it is the one recorded field found so far that is unique to that session. Still unexplained.

**Start order (deviation row 15, "Order").** Version start = the session record's start minus the log clock at the `run_session.py` line.
- E1-s0: about 04:00:08Z on 2026-11-26. N100-s1: about 04:05:28Z, **320 s later**. §9.5 puts N100-s1 before E1-s0, and row 15 says a run starts only when every run before it has started.
- Both started after runs 1–4 had ended (the last at 03:05:55Z).
- This is the second pair started in the reverse order (N100-s0 and N300-s0 on 11-25, by 35 s). Recorded as measured. Whether these need a row in `docs/deviations.md` is for Emily and Yihan to decide.

**Cost, reported only.** At k = 1 the two students' generation spans are 9.31 h and 9.62 h. With pip and the anchor, the versions ended 1.8 and 1.4 h before the deadline guard would have stopped them (about 11.5 h).

**What this allows (deviation row 15).** Runs 1–6 of the §9.5 order are complete, which is every run the split places before the refresh. The other four wait for the refresh at 2026-11-28 00:00Z (11/27 19:00 ET): H1k-s0 on `miumiuxia`, N3k-s0 on `justaboringname`, N300-s1 on `emilylzy` and N100-d1 on `zoe309`. The order rule applies to them too: H1k-s0 starts first, then N3k-s0, N300-s1 and N100-d1.
- `justaboringname`: `kaggle quota` read 2026-11-26 23:27Z gives 23.41 h used, 6.59 h remaining, refresh 2026-11-28T00:00Z.
- `emilylzy/bc3705-adapter-n3k-s0` is visible from `justaboringname` (two files listed, 2026-11-26 23:27Z). It was not downloaded; its sha256 is checked by the kernel (checklist item 7).

**Not in this entry.** Any score. The quota readings of the five sessions. The §5.9 comparison at scoring time.

## 2026-11-25 · MATH-500 sessions `k1124-c1k-s0-v1`, `k1125-n100-s0-v1` and `k1125-n300-s0-v1`: C1k-s0, N100-s0 and N300-s0 generated; one session's anchor differs from the earlier ones (Yihan)

Written at 23:20 ET (2026-11-26 04:20Z) by Claude Mythos 5.2 on the Mac, from the versions' outputs. Emily shared each output as a private dataset under `emilylzy` (`bc3705-out-<session id>`, uploaded 2026-11-25 05:01Z, 2026-11-26 03:44Z and 2026-11-26 04:03Z). Nothing was scored, and no output text was read. No rule gives an output in this entry; it records the sessions and what is still owed.

**Sessions.** Each is one version of `eval/kaggle/student_math500.py` on T4 ×2, with `VERSION = 1`. One version was enough every time.

| Session | Run | Session record (UTC) | Version log ends after | pip | `run_session.py run` |
|---|---|---|---|---|---|
| `k1124-c1k-s0-v1` | C1k-s0 | 11-24 19:08:20 → 11-25 04:10:08 | 32,854 s (9.13 h) | 321 s, exit 0 | 32,510 s, exit 0 |
| `k1125-n100-s0-v1` | N100-s0 | 11-25 16:48:59 → 11-26 02:57:45 | 36,850 s (10.24 h) | 289 s, exit 0 | 36,527 s, exit 0 |
| `k1125-n300-s0-v1` | N300-s0 | 11-25 16:49:39 → 11-26 03:05:55 | 37,306 s (10.36 h) | 293 s, exit 0 | 36,978 s, exit 0 |

- **Inputs:** `bc3705-code` (each kernel log says "code input matches b88555d on 7 files"), `bc3705-data`, and the run's adapter dataset under `emilylzy` (`bc3705-adapter-c1k-s0`, `-n100-s0`, `-n300-s0`). The gate record is `results/summary/logprobs/parity-n1k-s0.json` from the code input.
- **Layout:** the anchor first (§5.9), then the student at k = 1 on all 500 problems, in shards of 10 with the deadline guard (row 8). Reference per-output times: 242.0 s for the student, 22.2 s for the anchor. No shard was held back.
- **Engine:** `vllm==0.33.0`, two Tesla T4, fp16, `max_model_len` 12,288, driver 580.178.04. The image digest is the one `k1123-b0` and `k1124-n1k-s0-v1` ran on (`…4f327b71cacf`). The pip freeze of `k1124-c1k-s0-v1` equals `k1124-n1k-s0-v1`'s. The two 11-25 freezes equal each other and differ from it in one line: `anthropic` 2.14.0, not 2.13.0.
- **Account:** the output does not say which account ran a session. Row 15's split gives C1k-s0 to `emilylzy`, N300-s0 to `miumiuxia` and N100-s0 to `zoe309`. The two 11-25 kernel logs carry auto-generated notebook names (`notebook8bc11cca7a`, `notebook44ef467848`), and the two versions ran at the same time. Emily to confirm.
- **Quota:** no meter reading is in the outputs. All three are owed (`record-quota`).
- **Records:** `results/sessions/<session id>.json` and its pip freeze, byte-identical to the files in the datasets. The raw files are in `results/raw/` (the run and `B0-anchor-<session id>`, two part files each), the logs in `results/raw/logs/<session id>/` and the downloads in `results/raw/kaggle-kernels/<session id>/` (all gitignored).

**What was generated.** The score-free numbers that `generate.py` stores (§8). "Cap" = `finish_reason` length. Span = first part start to last part end.

| Run | Rows / planned | Cap | Mean length | Median length (part 0 / part 1) | Span | Quota h per sample |
|---|---|---|---|---|---|---|
| `B0-anchor-k1124-c1k-s0-v1` | 100 / 100 | 1 (1.0%) | 425.2 | 297 / 256 | 1,163 s | – |
| C1k-s0 | 500 / 500 | 45 (9.0%) | 1,765.1 | 831 / 700.5 | 31,244 s | 0.017358 |
| `B0-anchor-k1125-n100-s0-v1` | 100 / 100 | 1 (1.0%) | 425.2 | 297 / 256 | 1,151 s | – |
| N100-s0 | 500 / 500 | 66 (13.2%) | 1,932.8 | 814 / 718 | 35,297 s | 0.019609 |
| `B0-anchor-k1125-n300-s0-v1` | 100 / 100 | 1 (1.0%) | 423.5 | 297 / 240 | 1,179 s | – |
| N300-s0 | 500 / 500 | 73 (14.6%) | 1,987.4 | 764 / 605 | 35,705 s | 0.019836 |

For comparison, N1k-s0 (2026-11-24 entry): cap 62 (12.4%), mean 2,074.8, 0.018529 quota h per sample.

**Checks** (the same ones as for `k1124-n1k-s0-v1`, on all three sessions)
- **§5.12 checklist:** items 1–6 and 8 are ok in all twelve generate records, and item 7 (the adapter's sha256) in the six student records. No checklist was skipped.
- **Row 3:** every record has status `adopted` and `hashes_json` "matches", and all 1,800 rows carry the `logit_bias_sha256` of `manifests/think_tie.json` (`df50cfc1…`).
- **Rows, checked on the Mac:** each run has one row per planned (problem, sample 0) pair. The student ids are the 500 ids of `B0`, and the anchor ids are the 100 of `B0-anchor-k1123-b0`. Every row has `eval_commit` `b88555d`, `prereg_commit` `2a81e0e`, its own session id, fp16 on a Tesla T4, and the §5.3 sampling values. Each student's rows carry the adapter sha256 of its run config (C1k-s0 `b642b292…`, N100-s0 `44753611…`, N300-s0 `50322ac0…`). No output is empty.
- **Deadline guard:** `stopped_by_deadline` is false in every record, and nothing was skipped or cut.
- **Token id 0 (§5.8):** no output has a run of 50 or more (`zero_run_outputs` 0, longest run 1, in every part). The rule itself applies to the first student only and gave its output on 2026-11-24, so `fp16_rule` is null in these records.
- Each download's `SHA256SUMS` names a `results.tar.gz` that is not in the dataset, as before. The kernel log's hash matches in all three.

**The anchors, compared by token ids only** (no text read, nothing scored). §5.9's own comparison, D(B0-session, B0-original) with its interval, is made at scoring time and is not made here.

| Session | Anchor outputs with the same token ids as `B0-anchor-k1123-b0` |
|---|---|
| `k1124-n1k-s0-v1` | 100 of 100 |
| `k1124-c1k-s0-v1` | 100 of 100 |
| `k1125-n100-s0-v1` | 100 of 100 |
| `k1125-n300-s0-v1` | **86 of 100** |

- In `k1125-n300-s0-v1`, 14 anchor outputs differ: 6 of the 45 on part 0 and 8 of the 55 on part 1. Each one shares a prefix of 18 to 381 tokens with the `k1123-b0` output and then departs. The prompt hashes, the part assignment and the finish reasons are the same.
- Nothing in the records explains it. The image digest, driver, vLLM version, pip freeze and sampling values equal those of `k1125-n100-s0-v1`, which started within a minute and whose anchor is identical.
- No rule acts on this before scoring. §5.9 reports D on the anchor for every session, and if an interval excludes 0, every contrast with arms from different sessions is labelled "session-confounded" (§7.10). N300-s0 is the only student generated in this session.

**Start order (deviation row 15, "Order").** Version start = the session record's start minus the log clock at the `run_session.py` line. The time of the Save Version click is not in the output.
- C1k-s0: about 19:02:39Z on 2026-11-24, after the commit that holds the L656 recompute (`ca37ab3`, 18:35:58Z).
- N100-s0: about 16:43:44Z on 2026-11-25. N300-s0: about 16:44:19Z, **35 s later**. §9.5 puts N300-s0 before N100-s0, and row 15 says a run starts only when every run before it has started.
- Recorded as measured. Whether this needs a row in `docs/deviations.md` is for Emily and Yihan to decide.

**Cost, reported only.** L656 was applied once, after N1k-s0, and is not applied again. At k = 1 the three students' generation spans are 8.68 h, 9.80 h and 9.92 h (N1k-s0: 9.26 h). With pip and the anchor, the two 11-25 versions ended 1.1–1.3 h before the deadline guard would have stopped them (about 11.5 h).

**What this allows (deviation row 15).** Runs 1–4 of the §9.5 order have started and are complete. N100-s1 and then E1-s0 may start. H1k-s0, N3k-s0, N300-s1 and N100-d1 wait for the refresh, as the split says.

**Not in this entry.** Any score. The quota readings of the three sessions. Which account ran each 11-25 session. The §5.9 comparison at scoring time.

## 2026-11-24 · MATH-500 session `k1124-n1k-s0-v1`: N1k-s0 generated; the §5.8 token-id rule did not fire; L656 recompute: k stays 1, no cut (Yihan)

Written at 13:40 ET (2026-11-24 18:40Z) by Claude Mythos 5.2 on the Mac, from the version's output. The session ran on Emily's Kaggle account `emilylzy`; she shared its output as the private dataset `emilylzy/bc3705-out-k1124-n1k-s0-v1` (uploaded 2026-11-24 15:34Z). This is the first student on MATH-500. Nothing was scored, and no output text was read.

**Session `k1124-n1k-s0-v1`.** The kernel is `eval/kaggle/student_math500.py` (commit `db3a63c`) with `RUN = "N1k-s0"` and `VERSION = 1`, on T4 ×2.
- **Inputs:** `bc3705-code` (the `git archive` of `b88555d`; the kernel's sha256 check of seven files passed), `bc3705-data`, and `emilylzy/bc3705-adapter-n1k-s0`. The gate record is `results/summary/logprobs/parity-n1k-s0.json` from the code input.
- **Time:** the session record runs from 05:42:46Z to 15:19:32Z. The version's log ends 34,852 s after its start (9.68 h), so one version was enough.
- **Steps, both exit 0:** pip (224 s) and `run_session.py run` (34,608 s).
- **Layout:** the anchor first (§5.9), then N1k-s0 at k = 1 on all 500 problems, in shards of 10 with the deadline guard (row 8). Reference per-output times: 242.0 s for the student, 22.2 s for the anchor. No shard was held back.
- **Engine:** `vllm==0.33.0`, two Tesla T4, fp16, `max_model_len` 12,288. The pip freeze differs from `k1123-b0`'s in one line: `anthropic` 2.13.0 here, 2.12.0 there.
- **Quota:** the meter readings of `emilylzy` before and after are not in the output. They are still owed (`record-quota`).
- **Records:** `results/sessions/k1124-n1k-s0-v1.json` and its pip freeze. The raw files are in `results/raw/` (`N1k-s0`, `B0-anchor-k1124-n1k-s0-v1`, two part files each), the logs in `results/raw/logs/k1124-n1k-s0-v1/` and the download in `results/raw/kaggle-kernels/k1124-n1k-s0-v1/` (all gitignored).

**What was generated.** The score-free numbers that `generate.py` stores (§8). "Cap" = `finish_reason` length. Span = first part start to last part end.

| Run | Rows / planned | Cap | Mean length | Median length (part 0 / part 1) | Span | Quota h per sample |
|---|---|---|---|---|---|---|
| `B0-anchor-k1124-n1k-s0-v1` | 100 / 100 | 1 (1.0%) | 425.2 | 297 / 256 | 1,145 s | – |
| N1k-s0 | 500 / 500 | 62 (12.4%) | 2,074.8 | 821.5 / 714 | 33,352 s | 0.018529 |

**Checks**
- **§5.12 checklist:** items 1–6 and 8 are ok in all four generate records, and item 7 (the adapter's sha256) in both student records.
- **Row 3:** every record has status `adopted` and `hashes_json` "matches", and all 600 rows carry the manifest's `logit_bias_sha256` (`df50cfc1…`).
- **Rows, checked on the Mac:** each run has one row per planned (problem, sample 0) pair, every `unique_id` is a MATH-500 id, and every row has `eval_commit` `b88555d`, `prereg_commit` `2a81e0e` and this session id. All 500 student rows carry N1k-s0's adapter sha256 (`1e474dba…`). No output is empty.
- **Deadline guard:** `stopped_by_deadline` is false in every record.
- The download's `SHA256SUMS` names a `results.tar.gz` that is not in the dataset, so that hash could not be checked. The kernel log's hash matches.

**Output (§5.8, the reading the 2026-11-20 entry left open): the token-id rule did not fire, so T4 fp16 is kept.** No output has a run of 50 or more token id 0 (`zero_run_outputs` 0, longest run 1, in both parts). The step ended with exit 0, not 3.

**Output (row 6, the L656 recompute): k stays 1 and nothing is cut.**
- c(N1k-s0 on MATH-500) = 33,352 s ÷ 3,600 ÷ 500 = **0.018529 quota h per sample**. The pilot gave 0.025172 on DEV. A student therefore costs 9.26 h at k = 1, not 12.59 h.
- B0 and B0z keep their pilot c (0.003090 and 0.003592), as row 6 says.
- Limit: 0.6 × 240 = 144 h (deviation row 15).

| k | 8 | 4 | 2 | 1 |
|---|---|---|---|---|
| H(k) over B0, B0z and the ten students, quota h | 767.88 | 383.94 | 191.97 | 95.99 |

- The largest k that fits is 1, and k is never raised (L656). H(1) = 95.99 h ≤ 144 h, so no §9.4 step applies.
- Computed at 18:34Z with `k_rule.recompute_measured` (it has no command line; called from Python with the three session files). Output: `results/summary/row3/k1124-n1k-s0-v1.l656-recompute.json`.

**What this allows (deviation row 15, "Order").** N1k-s0's first MATH-500 version has ended without exit code 3, and the recompute is done. From the commit that holds this entry, a student may start once every run before it in the §9.5 order has started: C1k-s0 next, then N300-s0, N100-s0, N100-s1 and E1-s0.
- At 9.26 h plus about 0.4 h for pip and the anchor, a student fits in one version. A second version is needed only if the completeness count is below 500.

**Not in this entry.** Any score. The quota readings. The §5.9 comparison of this session's anchor with `k1123-b0`'s.

## 2026-11-23 · Gate 2: N1k-s0's check passes on (a) and (b); the entry that deviation row 1 calls for (Yihan)

Written at 23:40 ET (2026-11-24 04:40Z) by Claude Mythos 5.2 from the committed records, plus one ad-hoc DEV scoring on the Mac for the reported numbers. N1k-s0 was trained on 2026-11-20 (03:59–06:31Z). This entry has been owed since deviation row 1. No trained checkpoint has been generated on MATH-500 (L1020).

**Criteria (§9.3; mechanics only)**
- **(a) The mean loss over the final epoch is below the mean over the first 50 steps: 0.551 < 0.7165.**
  - 0.551 is the epoch-3 mean in the message of Emily's run-record commit `6eeea14` (epoch means 0.680 / 0.593 / 0.551).
  - 0.7165 is the mean over steps 1–50 of the lab-PC log `checkpoints/N1k-s0/step_log.jsonl`, read by Emily on 2026-11-22 at 03:41Z (deviation row 1).
  - The step log is on the lab PC and not in the repo. Neither number was recomputed for this entry.
- **(b) The tests on the actual N1k-s0 batches pass.** From `results/runs/N1k-s0.json` (trained at `2a81e0e` on a clean tree; `ok` true; 375 of 375 steps):
  - §4.6 label/EOS unit test: `label_test` = pass. `train_lora.py` runs it on the trainer's own first batch before any step.
  - §3.2 step 3 tokenizer assertions: `check_tokenizer` runs at the start of every training process and stops it on a mismatch. The run completed.
  - No truncation: `data.max_len` is 4,096 over 1,000 examples. `encode_example` and the collator raise on a longer sequence; they never truncate.
- The other nine run records also have `label_test` = pass, `ok` true, and a `max_len` of at most 4,096. Gate 2 is defined on N1k-s0 alone.

**Output: gate 2 is passed.** Trained checkpoints may be generated on MATH-500 (L1020), in the §9.5 order with N1k-s0 first.
- With gate 1b (entries of 2026-11-20, 2026-11-22 and 2026-11-23; Ref after the students, deviation row 7), nothing on record stands in the way of N1k-s0's first MATH-500 version.
- Deviation row 15's order rule applies to every later student.

**Reported, never a trigger (L1013–1015).** DEV first 50, k = 4 for every run.

| Run | Setup | Outputs | With `</think>` | With `</think>` and a parsable `\boxed{}` | Accuracy | Strict |
|---|---|---|---|---|---|---|
| N1k-s0 | setup 1 (`k1121-dev`) | 200 | 0 | 0 | 26.5 | 0 |
| B0 | setup 1 (`k1120-dev`) | 200 | 0 | 0 | 22.5 | 22.5 |
| N1k-s0 | row 3 (`k1122-row3`, `k1122-row3b`) | 200 | 157 (78.5%) | 153 (76.5%) | 28.5 | 28.5 |
| B0 | row 3 (`k1122-row3`) | 200 | 0 | 0 | 24.5 | 24.5 |
| B0z | row 3 (`k1122-row3`) | 200 | 0 | 0 | 23.5 | 0.0 |

- **N1k-s0 against B0 on DEV under row 3 (the comparison row 3 names for L1015): 28.5 against 24.5, point estimates on 50 problems.** By sample 0–3: N1k-s0 30 / 30 / 26 / 28, B0 20 / 20 / 32 / 26.
- `parse_status` under row 3: N1k-s0 ok 155, no_box 42, parse_fail 2, unbalanced 1; B0 ok 196, no_box 4; B0z ok 189, no_box 11. No timeout.
- B0 has no reasoning block, so its `</think>` columns are 0 by design; its parsable `\boxed{}` count is 196.
- **How the row-3 numbers were computed.** `eval/score.py`'s command line needs all 200 DEV problems, and P1 covers the first 50. So an ad-hoc script (`results/raw/tools/score_p1_dev50.py`, gitignored) called `score.py`'s own `score_chunk` and `run_report` on the P1 rows, with `math-verify==0.9.0` in the prep env and the DEV gold of §3.2 step 6. No DEV score file was written. The numbers are in `results/summary/row3/k1122-row3b.dev50-accuracy.json`.
- The setup-1 numbers are the ad-hoc ones of 2026-11-21 that deviation row 3 lists. They were not recomputed.

**Not in this entry.** The L656 recompute. It follows N1k-s0's first MATH-500 version, against 144 h (deviation row 15).

## 2026-11-23 · Gate 1b: B0m scored, 47.20 against Qwen's 54.10 (a sanity note, not a trigger) (Yihan)

Written at 10:43 ET (2026-11-23 15:43Z). Run by Claude Mythos 5.2 on the Mac. Only B0m was scored. B0 and B0z stay unscored until the single pass (§8); `results/scores/` holds `B0m.jsonl` and no `single_pass.json`.

- **Command:** `python eval/score.py --dataset math500 --run B0m --workers 6 --local-files-only`, at 2026-11-23 15:39:03Z, in the prep env (`math-verify==0.9.0`), with a clean tree at `a3f213e` (the `score_commit`).
- **Allowed by:** §8 and gate 1b ("At gate 1b, B0m is scored"). `score.py`'s early mode accepts only B0m, Ref and Ref@8k, and it re-checked the pre-registration commit with git before it scored.
- **Input:** the 500 B0m rows of session `k1123-b0` (entry below), k = 1. B0m uses Math-Verify's default extraction on the whole output (§5.6).

| Quantity | Value |
|---|---|
| Accuracy, primary | 47.20 (236 of 500) |
| Accuracy, strict | 47.20 |
| `parse_status` | ok 499, parse_fail 1, no_box 0, unbalanced 0, timeout 0 |
| Outputs with a `\boxed{}` | 450 |
| Fallback-only correct | 0 |
| Gold parse failures | none |
| Level 1 / 2 / 3 / 4 / 5 | 33 of 43, 64 of 90, 56 of 105, 57 of 128, 26 of 134 |

**Output (gate 1b sanity note): 47.20 is 6.90 points below Qwen's 54.10, inside the ±10 points.** By §9.3 this is a note, not a gate or a trigger, and B0m is in no contrast.
- Why it is lower was not examined. Our B0m is sampled with the §5.3 sampler under deviation row 3, on a T4 in fp16, with a cap of 8,192 tokens; the settings behind Qwen's number were not looked up for this entry.
- Records: `results/scores/B0m.jsonl` (sha256 `6caea0c6…`) and `results/summary/scoring/math500/B0m.json`.

## 2026-11-23 · MATH-500 session `k1123-b0`: B0, B0z and B0m generated; gate 1b (g) for the base-model groups (Yihan)

Written at 09:49 ET (2026-11-23 14:49Z). Run by Claude Mythos 5.2 on Yihan's Kaggle account. This is the project's first MATH-500 generation. Nothing was scored, and no output text was read.

**Session `k1123-b0`.** Kaggle kernel `justaboringname/bc3705-k1123-b0`, version 1, T4 ×2.
- **Inputs:** `bc3705-code` (a new dataset version, the `git archive` of `b88555d`) and `bc3705-data`. Before anything else ran, the kernel compared the sha256 of seven files of the code input with that commit (`eval/generate.py`, `common.py`, `engines.py`, `prompts.py`, `kaggle/run_session.py`, `manifests/hashes.json`, `manifests/think_tie.json`): all equal.
- **On record when it was pushed:** k = 1 and rows 9–13 (entry of 2026-11-22, "Row 3 adopted"); row 3 adopted, with the manifest's sha256 `7827d364…` equal to its hashes.json entry; gate 1b (d), (e) and (f) (entries of 2026-11-20 and 2026-11-22).
- **Pre-registration (guard (i)):** `--prereg-commit 2a81e0e`. The code input holds `predictions/2026-11-19-distillation.md`. A Kaggle copy has no git, so the session records "not checked"; the same check ran on the Mac before the push (`check_prereg`: the commit contains the predictions file), and `score.py` repeats it.
- **Checked on the Mac before the push,** with `generate.py`'s `prepare()` for every run and both GPUs: the prompt hashes equal hashes.json, `max_model_len` is 12,288, and the adoption gate passes. Nothing was generated or written by that check.
- **Time:** pushed at 04:54:56Z. The session record runs from 05:00:56Z to 09:50:13Z, and the status first read COMPLETE at 09:50:28Z.
- **Steps, both exit 0:** pip (327 s) and `run_session.py run` (17,359 s).
- **Layout:** the anchor first (§5.9), then B0, B0z, B0m, each at k = 1 on all 500 problems. Shards of 10 problems with the deadline guard (row 8); no shard was held back. Reference per-output times: 22.2 s for B0, B0m and the anchor, 25.9 s for B0z (the slower part of each run in `k1122-row3`).
- **Engine:** `vllm==0.33.0`, V2 runner, Tesla T4, fp16; KV cache 32,224 tokens. The pip freeze equals `k1122-row3b`'s.
- **Quota:** 18.49 h used before, 23.41 h after: 4.92 h. 6.59 h are left on the account until the 2026-11-28 refresh.
- **Records:** `results/sessions/k1123-b0.json` and its pip freeze. The raw files are in `results/raw/` (`B0`, `B0z`, `B0m`, `B0-anchor-k1123-b0`, two part files each), the logs in `results/raw/logs/k1123-b0/` and the script in `results/raw/kaggle-kernels/k1123-b0/` (all gitignored).

**What was generated.** The score-free numbers that `generate.py` stores (§8), pooled over the two parts. "Cap" = `finish_reason` length. Span = first part start to last part end.

| Run | Rows / planned | Cap | Mean length | Median length (part 0 / part 1) | Span | Quota h per sample |
|---|---|---|---|---|---|---|
| `B0-anchor-k1123-b0` | 100 / 100 | 1 (1.0%) | 425.2 | 297 / 256 | 1,178 s | – |
| B0 | 500 / 500 | 10 (2.0%) | 532.4 | 308 / 273.5 | 5,004 s | 0.00278 |
| B0z | 500 / 500 | 15 (3.0%) | 702.0 | 392.5 / 339 | 5,161 s | 0.00287 |
| B0m | 500 / 500 | 23 (4.6%) | 558.9 | 145.5 / 146 | 5,862 s | 0.00326 |

- Row 6's c values stay the DEV ones (B0 0.003090, B0z 0.003592). The MATH-500 values above are reported, not used.

**Checks**
- **§5.12 checklist:** items 1–6 and 8 are ok in all eight generate records. Item 7 applies to students only.
- **Row 3:** every record has status `adopted` and `hashes_json` "matches", and all 1,600 rows carry the manifest's `logit_bias_sha256` (`df50cfc1…`).
- **Rows, checked on the Mac:** each run has one row per planned (problem, sample 0) pair, every `unique_id` is a MATH-500 id, and every row has `eval_commit` `b88555d`, `prereg_commit` `2a81e0e` and this session id. No output is empty.
- **§5.8 token ids:** no output has a run of token id 0 (`zero_run_outputs` 0, longest run 1). The rule itself is read on N1k-s0's first generation.
- **Deadline guard:** `stopped_by_deadline` is false in every record.

**Output (gate 1b (g)): B0, B0z and B0m are generated on MATH-500.**
- Ref is not generated yet. Deviation row 7 puts it after every core and control run, and its tie-class entry is committed first.
- With (d), (e) and (f), gate 1b's criteria are met except for Ref, as row 7 allows.
- Gate 1b also says that B0m is scored. That has not been done.

**Consequences on record**
- Deviation row 5's trigger window is closed: it applied only before the first MATH-500 generation of any group under row 3.
- Deviation row 14 was confirmed by both of us with its TA question still open; no student has been generated.

**Not in this entry.** Any score. B0 and B0z stay unscored until the single pass (§8); B0m and Ref may be scored earlier.

## 2026-11-22 · §5.3 parity test with the random r = 64 adapter: pass (measured 2026-11-21); gate 1b (d) (Yihan)

Written at 22:47 ET (2026-11-23 03:47Z) by Claude Mythos 5.2 from the committed records. The measurement is from 2026-11-21; its summary was committed that day (`f57f635`) without an entry here. The entry of 2026-11-20 lists it as still owed.

- **Adapter.** Built on the Mac with `eval/make_random_adapter.py`, seed 3705: r = 64, lora_alpha = 64, the seven §4.3 modules on all 36 layers, 132,120,576 parameters in fp32. A has PEFT's default init, and B ~ N(0, 0.02), as §5.3 asks. sha256 `80d5f93f…` (`checkpoints/random-r64/`, gitignored, with its recipe file; the Kaggle upload copy has the same sha256).
- **(a) Served.** `eval/logprob_vllm.py` on a Kaggle T4, `vllm==0.33.0`, fp16, tag `vllm-random-r64-fp16`, inside Kaggle version `bc3705-k1121` on 2026-11-21 (448 s on GPU 0, per the quota note of `k1121-dev`).
- **(b) Reference.** `eval/logprob_ref.py` with the loader of deviation row 2 (`1be63b2`, committed 2026-11-20 22:55 ET) on the Mac (MPS): `transformers==5.23.0` + `peft==0.21.3`, fp32. The adapter was built at 23:00 ET and the reference file written at 23:02 ET.
- **Compared:** the first 20 DEV targets, 48,665 target tokens, with `eval/compare_logprobs.py`. Non-finite values: 0 on each side.

| Quantity | Value |
|---|---|
| Base fp16-vs-fp32 mean \|Δ\| (`dtype-base.json`, 50 targets) | 0.001942 |
| Tolerance = 2 × that | 0.003884 |
| Mean \|Δ\|, served vs reference | 0.002050 |
| Max \|Δ\| (one token) | 0.0340 |
| fp32 mean log-prob, bare base → with the adapter | −0.88487 → −0.91397 (shift 0.02910) |
| Served (fp16) shift, reported only | 0.02908 |

**Output: pass.** The mean |Δ| is within the tolerance, and the adapter moves the fp32 mean log-prob by more than the tolerance.
- Summary: `results/summary/logprobs/parity-random-r64.json` (2026-11-21 15:37:12Z). Recomputed for this entry from the raw log-prob files: every field is the same apart from the timestamp and the commit.
- §5.3 calls vLLM LoRA on SM75 UNVERIFIED. vLLM 0.33.0 served an r = 64 LoRA on a T4 and matched the fp32 PEFT reference within the tolerance, for this adapter and for N1k-s0 (entry of 2026-11-20).
- The teacher-forced path builds its own `SamplingParams` without the row-3 bias, so adopting row 3 leaves this record as it is.

**Gate 1b (d):** met. The dtype check is done and the device is fixed at T4 fp16 (entry of 2026-11-20), and the LoRA serving path and the random-adapter parity test are done (this entry).
- The plan put this test in week 1 (gate 1b: 11/17). It ran on 2026-11-21, a day after the N1k-s0 repeat was recorded, and before any MATH-500 generation.

## 2026-11-22 · §5.7 R = 271.66 tokens/s (`k1121-r`, measured 2026-11-21); the L̄ / R rule is not applied (row 6) (Yihan)

Written at 22:47 ET (2026-11-23 03:47Z) by Claude Mythos 5.2 from the committed record `results/sessions/k1121-r-R.json` (committed 2026-11-21, `f57f635`, without an entry here).

**Session `k1121-r`.** Inside Kaggle version `bc3705-k1121` (T4 ×2, the version that also holds `k1121-dev`), code `c61c2cb`, `vllm==0.33.0`, fp16.
- **Workload (§5.7, `eval/measure_r.py`):** the base model without an adapter, the 200 DEV prompts in the training template, k = 4, `min_tokens = max_tokens = 2,215` with `ignore_eos`, one process per T4 (400 requests each).
- **L̄:** the mean target length of the 1,000 N1k training targets is 2,214.541 tokens (`k_rule.py lbar`, recomputed for this entry), rounded up to 2,215 for the run.
- **Result:** each process generated 886,000 tokens (400 × 2,215). Both started at 04:14:45Z; they ended at 06:03:28Z and 06:01:13Z. Wall clock from process start, so load and compile are included: 6,522.9 s for the longer part. Per part: 135.83 and 138.69 tokens/s. KV cache: 32,224 tokens, a maximum concurrency of 2.62× at 12,288 tokens per request.
- **Quota:** the version used 11.45 h in all (quota record of `k1121-dev`); `measure-r` took 6,540 s of it.

**Output: R = 1,772,000 / 6,522.875 = 271.66 tokens per second.**

**What the as-written rule gives, for the record.** With R, q = 1, the 72 h budget (entry of 2026-11-20), and L̄ = 649.0 for B0 and 991.5 for B0z (setup-1 DEV first 50, 200 outputs each; `k_rule.py lbar-dev`):

| k | 8 | 4 | 2 | 1 |
|---|---|---|---|---|
| H(k), quota h, students at L̄ = 2,214.541 | 97.29 | 48.64 | 24.32 | 12.16 |
| H(k), quota h, students at L̄ = 2,215 (as deviation row 6 quotes it) | 97.31 | 48.65 | 24.33 | 12.16 |

The largest k with H(k) ≤ 72 h would be k = 4.

**Not applied.** Deviation row 6 replaces L̄ / R by the measured quota hours per sample. Its output is k = 1 with five cuts (entry "Row 3 adopted" below). R stays as a record.
- The L̄ / R rule predicts 2,215 / (3,600 × 271.66) = 0.00226 quota h per student sample. P1 measured 0.0252 under row 3, and setup 1 measured 0.0306 (`k1121-dev`).

## 2026-11-22 · Row 3 adopted: extension `k1122-row3b` passes; k = 1 with five §9.4 cuts (Yihan)

Written at 22:40 ET (2026-11-23 03:40Z). Run by Claude Mythos 5.2 on Yihan's Kaggle account, at code commit `2ca1c03`. This entry completes the pilot entry below: it records the mandatory P1 extension, the adoption of deviation row 3, and the output of the k rule (row 6, §5.7).

**Session `k1122-row3b`.** Kaggle kernel `justaboringname/bc3705-k1122-row3b`, version 1, T4 ×2, DEV only. It generates N1k-s0 samples 1–3 (seeds 1–3) on DEV first 50.
- **Inputs:** `bc3705-code` (the `git archive` of `2ca1c03`, as in the pilot; every row has `eval_commit` `2ca1c039…`), `bc3705-data`, `emilylzy/bc3705-adapter-n1k-s0` (sha256 `1e474dba…`), and the pilot version's output, attached as a kernel source and passed with `--resume-from`. No setup-1 output was passed.
- **Time:** pushed at 20:32:27Z. The version was QUEUED until about 21:54Z and was not pushed again. Its session record runs from 21:59:54Z to 01:21:25Z, and the status read COMPLETE at 01:22:21Z.
- **Steps, all exit 0:** pip (248 s), M1 (56 s), P1 for N1k-s0 at k = 4 (12,094 s), check-p1.
- **Layout:** shards of 10 problems with the deadline guard on (row 8). Sample 0 was already there, so a full shard wrote 30 outputs. Part 0 took 12,074.6 s and part 1 8,765.1 s, for 75 outputs each; their longest shards took 4,671.8 s and 3,704.3 s. No shard was held back by the guard.
- **Quota:** 15.04 h used before, 18.49 h after: 3.45 h.
- **Environment:** the engine settings, the adapter and the tie-class block of the generate records equal the pilot's (`vllm==0.33.0`, V2 runner, Tesla T4, fp16). The two pip freezes differ in one line: `sse-starlette` 3.7.0 in the pilot, 3.7.1 here.
- **Records:** `results/sessions/k1122-row3b.json` and its pip freeze; `results/summary/row3/k1122-row3b.check-p1.json` and `k1122-row3b.k-measured.json`. The raw files are in `results/raw/row3b/` and the script in `results/raw/kaggle-kernels/k1122-row3b/` (both gitignored).
- **The check ran twice:** inside the version, and on the Mac from the downloaded files. The two outputs are the same JSON.

**M1 · rule build: pass**, rebuilt again on Kaggle in this version: |C| = 2,228, ids sha256 `b3c4dc4d8d118b18…`, the map {151668: 7.708859601047175}, EOS not in C, shard sha256 `4c807e25…`.

**M2 and M4, re-checked over all P1 rows: pass.** 600 rows: N1k-s0 200, B0z 200, B0 200.
- Coverage: DEV 1–50, N1k-s0 at samples {0–3} (200 distinct problem–sample pairs), B0z and B0 at {0–3}.
- M2: every row carries the manifest's `logit_bias_sha256` (`df50cfc1…`); 0 mismatches.
- M4 (a): 0 outputs whose 151668 count differs from the `</think>` count of the decoded text.
- M4 (b): 0 outputs with another id of C.
- M4 (c): 157 N1k-s0 outputs contain 151668.
- The 50 sample-0 rows of N1k-s0 are the pilot version's rows, byte for byte, and so are the four B0 and B0z part files.

M3 belongs to P0, which is not part of the extension; its result is in the pilot entry.

**Attempts.** P0 ran once (attempt 0). P1 ran once, and its mandatory extension once. No test failed in either version, nothing was re-run, and no code changed between them.

**Output (row 4): M1–M4 all pass, so row 3 is adopted.**
- `python eval/think_tie.py status adopted --note … --write-hashes manifests/hashes.json`, at 2026-11-23 03:30:26Z.
- `manifests/think_tie.json` now has sha256 `7827d364…` (it was `060411d2…`), and hashes.json holds the new value and the status. Only `status` and the new `status_history` changed; the checkpoint entry (ids, bias, `logit_bias_sha256`) is the one the pilot ran.
- From the commit that holds this entry, `generate.py` accepts MATH-500 for the base-model groups. Ref has no entry in the manifest yet, so it cannot be sampled until its entry is committed.
- Code in the commit that holds this entry: no script under `eval/`, `analysis/` or `training/` changes. Two tests that built a `proposed` manifest by copying the committed one now set that status themselves, and a new test checks that the committed manifest is `adopted` and equals its hashes.json entry (613 passed, 8 skipped). `eval/INTERFACES.md` §16 and `eval/README.md` got the new status.
- Row 5 (a) was not triggered (pilot entry).

**Output (row 6, §5.7): k = 1 on all 500 problems, with N100-d1, N300-s1, N3k-s0, H1k-s0 and E1-s0 cut.**
- Command: `python eval/k_rule.py choose-measured --budget-hours 120 --session results/sessions/k1122-row3.json --session results/sessions/k1122-row3b.json`, computed at 01:23:42Z and again, with the same output, at 03:31Z.
- Budget: 0.6 × 120 = 72 h (entry of 2026-11-20). q = 1.
- c, in quota hours per sample on DEV under row 3:

| Run | Invocations (session; span; outputs) | c |
|---|---|---|
| B0 | `k1122-row3`; 2,225 s; 200 | 0.003090 |
| B0z | `k1122-row3`; 2,586 s; 200 | 0.003592 |
| N1k-s0, used for every student | `k1122-row3`; 6,049 s; 50, and `k1122-row3b`; 12,075 s; 150 | 0.025172 |

- H(k) over B0, B0z and the ten students:

| k | 8 | 4 | 2 | 1 |
|---|---|---|---|---|
| H(k), quota h | 1,033.62 | 516.81 | 258.40 | 129.20 |

- No k fits 72 h, so k = 1 and §9.4 steps 2–5 are applied in order:

| §9.4 step | Run cut | H(1) after the cut |
|---|---|---|
| 2 | N100-d1 | 116.62 h |
| 3 | N300-s1 | 104.03 h |
| 4 | N3k-s0 | 91.44 h |
| 4 | H1k-s0 | 78.86 h |
| 5 | E1-s0 | 66.27 h |

- H(1) = 66.27 h ≤ 72 h after step 5, so step 7 (MATH-250) is not applied.
- Each cut is a row in `docs/deviations.md` (rows 9–13), with what the protocol says follows from it.
- Generated on MATH-500 at k = 1: B0, B0z, N100-s0, N100-s1, N300-s0, N1k-s0 and C1k-s0. At these costs a student takes 12.59 quota h, B0 1.55 h and B0z 1.80 h. B0m and Ref come from the 40% reserve.
- This is gate 1b's criterion (f).
- The L656 recompute after N1k-s0's first MATH-500 generation still applies. k cannot go below 1; if H(1) over the seven checkpoints then exceeds 72 h, §9.4 step 7 applies.

**Facts behind row 3's gradient argument**, so the report can cite them. Re-checked on 2026-11-22 for this entry unless marked.
- **The adapters are LoRA on linear layers only.**
  - Every trained run's record (`results/runs/<run>.json`, all ten) has `trainable_params` = 132,120,576 = 36 × 64 × 57,344 (`training/train_common.py` L62; `train_lora.py` L499–500 stops otherwise). A trained embedding row or a saved module would add parameters.
  - N1k-s0's `adapter_config.json` (sha256 `f9374341…`, as in its run config) has `modules_to_save` and `trainable_token_indices` null.
  - The other nine adapter configs are not on the Mac and were not re-read. At generation time `generate.py` (`adapter_config_errors`) refuses an adapter with `modules_to_save`.
- **lm_head is not quantized.** Every run record's `quantization_config.llm_int8_skip_modules` contains `lm_head`.
- **No label smoothing and no extra loss term.**
  - The `SFTConfig` call (`train_lora.py` L536–562) sets neither `label_smoothing_factor` nor `loss_type`, so the library defaults apply. Row 3's draft recorded them as 0 and "nll" for TRL 1.15.0; they were not re-read for this entry (TRL is not installed on the Mac).
  - The week-1 loss check (`results/week1/losscheck-qlora_adamw-2026-11-17-run3-spread.json`) found the logged step-1 loss within 0.014% of the token-mean cross-entropy from the model's own forward pass.
- **Unsloth leaves row 151668 alone.** The run records give `unsloth` 2026.11.2. In unsloth-zoo@`935947c5` (the commit row 3's draft names; file re-read from GitHub), `fix_untrained_tokens` marks a row only if every element of its embedding row is within 1e-16 of zero (`tokenizer_utils.py` L532–533), and combines that with the lm_head test by AND (L558). Row 151668 has norm 0.357.

**Reported, never a trigger (row 4; L1013).** P1's N1k-s0 after the extension, DEV first 50. "Closed" = the output ids contain 151668; "cap" = `finish_reason` length.

| N1k-s0 | Session | Outputs | Closed | Cap | Mean length | Median length | Quota h per sample (c) |
|---|---|---|---|---|---|---|---|
| setup 1, samples 0–3 | `k1121-dev` | 200 | 0 | 101 (50.5%) | 5,346.6 | 8,192 | 0.0306 |
| row 3, sample 0 | `k1122-row3` | 50 | 38 | 14 | 3,900.7 | 2,458.5 | 0.0336 |
| row 3, sample 1 | `k1122-row3b` | 50 | 40 | 10 | 3,272.8 | 2,158 | |
| row 3, sample 2 | `k1122-row3b` | 50 | 39 | 12 | 3,877.4 | 2,408.5 | |
| row 3, sample 3 | `k1122-row3b` | 50 | 40 | 10 | 3,748.2 | 2,838 | |
| row 3, samples 1–3 | `k1122-row3b` | 150 | 119 (79.3%) | 32 (21.3%) | 3,632.8 | | 0.0224 |
| row 3, samples 0–3 | both | 200 | 157 (78.5%) | 46 (23%) | 3,699.8 | 2,349.5 | 0.0252 |

- B0z and B0 were not generated again; their numbers are in the pilot entry.
- The two row-3 sessions differ in layout: 10 outputs per full shard at k = 1, 30 in the extension. Their c values are therefore not a like-for-like pair, and MATH-500 at k = 1 uses the 10-output layout. Row 6 pools every P1 invocation, and the L656 recompute measures the MATH-500 layout itself.

**Not in this entry.**
- P1's DEV accuracy. Row 4 allows it now that M1–M4 are resolved; it has not been computed.
- The Ref entry: C_Ref is committed, built on the Mac and compared with the pilot's Kaggle copy, before Ref's first generation.
- Still owed in this file before B0's first MATH-500 generation: R (`k1121-r`), the random-r64 parity record of gate 1b (d), and the setup-1 gate-2 entry of deviation row 1.
- The Kaggle dataset `bc3705-code` still holds `2ca1c03`, whose manifest is `proposed`. It has to be uploaded again at this commit before any MATH-500 session.

## 2026-11-22 · Deviation 4 pilot `k1122-row3`: M1–M4 pass; row 5 (a) not triggered; the N1k-s0 extension is required (Yihan)

Written at 16:40 ET (2026-11-22 21:40Z). Run by Claude Mythos 5.2 on Yihan's Kaggle account; the code (commit `2ca1c03`) was written with Claude Opus 5.5. This entry records the pilot's first version. It does not adopt row 3: `manifests/think_tie.json` stays `proposed` (see "Not in this entry").

**Session `k1122-row3`.** Kaggle kernel `justaboringname/bc3705-k1122-row3`, version 1, T4 ×2, DEV only.
- **Inputs:** `bc3705-code` (a new dataset version, the `git archive` of `2ca1c03`), `bc3705-data`, and `emilylzy/bc3705-adapter-n1k-s0` (sha256 `1e474dba…`, as in `configs/runs/N1k-s0.yaml`).
- **Time:** pushed at 03:59:30Z. The version's log ends 12,903 s after its start, so it completed at about 07:35Z.
- **Steps, all exit 0:** pip, predownload, M1, C_Ref, P0, P1 (N1k-s0 at k = 1, then B0z and B0 at k = 4), check-p0, check-p1.
- **Layout:** row 8 is in force, so P1 ran in shards of 10 problems with the deadline guard on.
- **Quota:** 11.45 h used before, 15.04 h after: 3.59 h.
- **Records:** `results/sessions/k1122-row3.json`, and `results/summary/row3/` (`p0-a0.meta.json`, `p0-a0.check-p0.json`, `k1122-row3.check-p1.json`, `k1122-row3.think_tie.with-ref.json`). The raw files are in `results/raw/row3/` and the script in `results/raw/kaggle-kernels/k1122-row3/` (both gitignored).
- **The checks ran twice:** inside the version, and on the Mac from the downloaded files (`close_probe.py check-p0` and `check-p1`; `eval/` and `manifests/` are unchanged since `2ca1c03`). Both gave the verdicts and counts below.

**M1 · rule build: pass.** Rebuilt on Kaggle from the hub copy of the weights: |C| = 2,228, ids sha256 `b3c4dc4d8d118b18…`, the map {151668: 7.708859601047175}, 151643 not in C, shard sha256 `4c807e25…`. All equal the manifest.

**M2 · bias present: pass.**
- P0: 5,000 with-bias draws, each with `logit_bias_sha256` `df50cfc1…` (the manifest's); 5,000 no-bias draws, each with null.
- P1: 450 rows (N1k-s0 50, B0z 200, B0 200), each with the manifest's value.

**M3 · P0 with the bias: pass** (attempt 0, tag `p0-a0`; `vllm==0.33.0`, V2 runner, Triton kernel, Tesla T4).
- Completeness: the full 50 × 2 × 100 grid with the declared seeds; `raw_logprobs.npy` sha256 `0a0bb526…`.
- Delta check: max |own − full| = 0.0220 nats over 10,000 draws, against δ = 0.05.
- (i) Other ids of C drawn: 0.
- (ii) Pooled: 151668 drawn 4,744 times of 5,000. The interval's expected counts are 4,737.0 (lo) and 4,755.6 (hi); P(X ≤ 4,744) at lo = 0.887 and P(X ≥ 4,744) at hi = 0.984, both far from the 0.0005 tails.
- (iii) Per prefix, at α = 0.01/50: no prefix outside.
- Negative control (no-bias arm, modal token): 2,267 of 5,000, with expected counts 2,082.4 (lo) and 2,549.2 (hi); no prefix outside.
- Reported cross-check: the numpy copy of the kernel differs from the kernel by at most 3.4e-8 in the expected close probability.

**M4 · P1: pass** on this version's rows.
- Coverage: DEV 1–50, N1k-s0 at samples {0}, B0z and B0 at {0–3}.
- (a) 0 outputs whose 151668 count differs from the `</think>` count of the decoded text.
- (b) 0 outputs with another id of C.
- (c) 38 N1k-s0 outputs contain 151668.

**Attempts.** P0 ran once (attempt 0) and P1 once. No test failed, nothing was re-run, and no code changed.

**Output (row 5 (a)): not triggered.** M1–M4 all passed in the first pilot version, which is inside the 24 h that start when it completes.

**Output (row 4, P1 extension): required.** 14 of the 50 N1k-s0 k = 1 outputs hit the 8,192 cap. That is 28%, below 40%, so N1k-s0 is extended to k = 4 (seeds 1–3).
- Session `k1122-row3b` (kernel `justaboringname/bc3705-k1122-row3b`) was pushed at 20:32:27Z with 15.04 quota h used. Its status when this entry was written: QUEUED.
- It resumes from this version's rows, so only samples 1–3 are generated (150 outputs), in the same layout and at the same code commit.
- `check-p1` is re-run over all rows when it finishes.

**Not in this entry.**
- Adoption. The status change of `manifests/think_tie.json`, and k by row 6, come after the extension: c uses every P1 invocation of N1k-s0.
- The Ref entry. C_Ref was built on Kaggle from Ref's weights (`Qwen/Qwen3-4B@1cfa9a72…`): |C_Ref| = 1, so Ref gets no bias; ids sha256 `b7aa536c…`. It is committed, built on the Mac and compared with this copy, before Ref's first generation.
- P1's DEV accuracy. It has not been computed.

**Reported, never a trigger (row 4; L1013).**
- P0, with the bias: 151668 drawn in 94.88% of the draws. The replica predicts 94.95%; under T·ln|C| it would predict 64.21%. The median predicted close probability is 1.000. By prefix: 46 prefixes at 100/100, one at 92, one at 52, and two at 0 (the replica predicts 0 for both).
- P0, without the bias: 0 of 5,000 draws were an id of C.
- P1 next to setup 1 (DEV first 50). "Closed" = the output ids contain 151668; "cap" = `finish_reason` length.

| Run | Setup | Outputs | Closed | Cap | Mean length | Median length | Quota h per sample (c) |
|---|---|---|---|---|---|---|---|
| N1k-s0 | setup 1 (`k1121-dev`, k = 4, shards of 50) | 200 | 0 | 101 (50.5%) | 5,346.6 | 8,192 | 0.0306 |
| N1k-s0 | row 3 (`k1122-row3`, k = 1, shards of 10) | 50 | 38 (76%) | 14 (28%) | 3,900.7 | 2,458.5 | 0.0336 |
| B0z | setup 1 (`k1120-dev`) | 200 | 0 | 8 | 991.5 | 596.5 | 0.0025 |
| B0z | row 3 (`k1122-row3`) | 200 | 0 | 9 | 1,026.0 | 611 | 0.0036 |
| B0 | setup 1 (`k1120-dev`) | 200 | 0 | 5 | 649.0 | 388.5 | 0.0022 |
| B0 | row 3 (`k1122-row3`) | 200 | 0 | 4 | 618.6 | 406.5 | 0.0031 |

- The two layouts differ (k and shard size), so the c values above are not a like-for-like comparison of the setups. In the row-3 session each N1k-s0 shard took about 1,400–1,760 s, whether it held 10 problems or 5.

## 2026-11-20 · §5.7 budget for the k rule: 120 Kaggle quota hours, two accounts (Yihan)

Written at 23:07 ET (2026-11-21 04:07Z), before R is known and before H(k) is computed. The R session `k1121-r` started inside Kaggle version `bc3705-k1121` at 04:01Z and had not returned.
- **Accounts (§9.2: each of us evaluates under our own account):** `justaboringname` (Yihan) and `emilylzy` (Emily).
- **Quota hours available in weeks 2–3 (to the 11/29 gate 3):**
  - 30 h per account per week. Yihan's meter shows 30.00 h total; for Emily we use Kaggle's stated weekly quota.
  - The window contains two weekly refreshes, 2026-11-21 00:00Z and 2026-11-28 00:00Z, as `kaggle quota` reports them.
  - 2 accounts × 30 h × 2 = **120 quota hours**.
  - The 11/28 hours can only be used between 11/27 19:00 ET and the 11/29 gate.
- **For H(k):** 0.6 × 120 = 72 quota hours, with q = 1 quota hour per session hour (the day-1 reading above). The other 40% (48 h) is the reserve of §5.7.
- **Known risk:** a k that turns out too large for the time left is handled by the §9.4 cut order. That order cuts runs before it lowers k.

## 2026-11-20 · §5.8 dtype check: T4 fp16 kept (rule (a) did not fire); §5.3 parity repeat with N1k-s0: pass (Yihan)

Run by Claude Opus 5.5. Both sides use the first 50 DEV targets: 106,541 target tokens, 50 per file.
- **(a) vLLM fp16.** Kaggle session `k1120-dev`, Tesla T4, `vllm==0.33.0`, `prompt_logprobs=0`. Files `results/raw/logprobs/vllm-base-fp16.jsonl` and `vllm-N1k-s0-fp16.jsonl` (gitignored). The N1k-s0 adapter sha256 is `1e474dba…`, as in `configs/runs/N1k-s0.yaml`.
- **(b) transformers fp32 on the Mac (MPS).** `transformers==5.23.0` (+ `peft==0.21.3` for N1k-s0), with `eval/logprob_ref.py` at `1be63b2`. Files `ref-base-fp32.jsonl` and `ref-N1k-s0-fp32.jsonl` (gitignored).
  - The earlier version of `logprob_ref.py` ran out of memory on this Mac, which has 36 GB and no swap. On 2026-11-20 it caused a kernel panic at 18:15 during the fp32 load.
  - `1be63b2` loads the bf16 checkpoint and casts it to fp32 in place, which is exact. It computes the log-softmax in chunks, which gives the same values: max |diff| 3e-6 against the one-shot version on a 712-token DEV example. See that commit for the measurements.
- **Summaries** (`results/summary/logprobs/`, made by `compare_logprobs.py` at `1be63b2`):

| Comparison | Non-finite (a / b) | mean \|Δ\| | max \|Δ\| |
|---|---|---|---|
| base, 50 targets (`dtype-base.json`) | 0 / 0 | 0.00194 | 0.0668 |
| N1k-s0, 50 targets (`dtype-n1k-s0.json`) | 0 / 0 | 0.00187 | 0.226 (one token) |

**Output (§5.8): rule (a) did not fire, so T4 fp16 is kept.**
- (a) has no non-finite value, neither on the base nor on the N1k-s0 repeat.
- The rule's other trigger is a run of ≥ 50 consecutive token id 0. It is read on N1k-s0's first generation, so the device stays fp16 pending that check.

**Parity (§5.3, N1k-s0 repeat).** `parity-n1k-s0.json` uses the first 20 DEV targets, 48,665 tokens.
- Tolerance: 2 × the base mean |Δ| = 0.00388.
- Mean |Δ| of the N1k-s0 pair: 0.00200, within the tolerance.
- The adapter moves the fp32 mean log-prob from −0.8849 to −0.6874, a shift of 0.197, which is beyond the tolerance. The served shift (vLLM fp16) is also 0.197.

**Output: pass.** `eval/generate.py`'s `check_gate_record` accepts this file. It is the `--gate-record` for every student generation on MATH-500.

**Still owed for gate 1b (d):** the parity test with the random r = 64 adapter (§5.3, week 1).

## 2026-11-20 · §12 day-1 check passed; §4.1 vLLM pin stays 0.33.0; §5.7 quota conversion = 1 (Yihan)

Run by Claude Opus 5.5 on Yihan's Kaggle account.

**Session `k1120-day1`.** Kaggle T4 ×2, 2× Tesla T4 15 GB, driver 580.178.04, CUDA 13.0, Python 3.13.16. Inputs: the private datasets `bc3705-code` (`git archive` of `c61c2cb`) and `bc3705-data` (7 files, each sha256-checked against `manifests/hashes.json` before upload and at load). The version was pushed with `kaggle kernels push --accelerator NvidiaTeslaT4` (Kaggle CLI 2.2.5), a committed run, which is what "Save & Run All" makes (§5.11). The script, `results/raw/kaggle-kernels/k1120-day1/day1.py` (gitignored), only copies the code input and calls `eval/kaggle/day1_check.py --install --hold-minutes 30` as in `eval/kaggle/README.md` §2.
- `pip install -r eval/requirements-eval.txt`: return code 0, 247 s. Imports: vllm 0.33.0, torch 2.14.0+cu130, transformers 5.20.2, jinja2 3.1.6, pytest 8.4.2, math_verify ok.
- Each T4 in its own process: the tokenizer assertions pass (EOS 151643), and the output cap returns exactly 4,096 tokens (`finish_reason` length, no override log line). The 10-prompt generation on the first 10 DEV problems (B0z prompt, seed 0) gives 10/10 `stop`, 6,405 tokens on each GPU, at 113 and 104 tokens/s. The seed check passes: the same seed gives the same ids within a batch and across calls, and another seed differs. The KV cache is 32,224 tokens, a maximum concurrency of 2.62× at 12,288 tokens per request. The Ref tokenizer's EOS is 151645, and its chat template renders.
- Output: `day-1 checks PASSED`. Record `results/sessions/k1120-day1.json`. `pip freeze` is in `results/sessions/k1120-day1.pip-freeze.txt` and is committed as `eval/requirements-eval.lock` (§4.1).

**Output (§4.1): vLLM 0.33.0 installs and generates on Kaggle T4, so the fallback pin is not needed.**

**Quota conversion (§5.7).** The quota meter was read with the CLI's `kaggle quota` (GPU "used" hours), not by hand in the web UI. The same number is under Settings → Quotas as "Kaggle GPU". Before was 0.00 h at 19:05:37Z, after 0.51 h at 19:36:56Z. The version was RUNNING from 19:05:45Z and COMPLETE at the 19:36:56Z poll, about 0.52 h of wall clock including start-up. **Output: 1 quota hour per session hour on T4 ×2.** The GPU quota total is 30 h. The next refresh reported by `kaggle quota` on 2026-11-20 is 2026-11-21T00:00Z.

## 2026-11-19 · §3.2 step 15 (change 25) H1k selection: `H1k-s0` (Emily)

**Rule.** The base model answers each of the 3,000 N3k problems twice with the B0 prompt (run `B0-sel`: sample 0 with exemplar set E0 and seed 0, sample 1 with E1 and seed 1). A problem is failed if both samples score 0. H1k-s0 trains on the first 1,000 failed problems by rank. If fewer than 1,000 fail but at least 300 do, it is H300-s0. Below 300 there is no run.

**Selection pass.** Session `lab3060-b0sel-r4` on the lab RTX 3060, WSL2, driver 610.88.
- Engine: vLLM 0.33.0, fp16, one process (`--n-gpus 1`), eval commit `88ef361`. All 6,000 rows carry that commit, one engine, one dtype and one GPU (INTERFACES reading 40).
- Lab mode (INTERFACES reading 47): `--gpu-memory-utilization 0.88`, `--enforce-eager` and `VLLM_USE_FLASHINFER_SAMPLER=0`. The session record keeps all three. The sampling parameters, seeds, token cap and stop rules are those of §5.3–5.5. The §5.12 checklist passed.
- Generation ran 14:47–22:22 on 2026-11-19. The 6,000 outputs average 690 tokens (median 445, max 8,192).
- Three earlier attempts stopped before any output was written: pytest was missing for the §5.12 extraction tests; the vLLM default memory share did not fit; then the KV cache did not fit. Their session records (`lab3060-b0sel`, `lab3060-b0sel-r3`) stay on the lab PC and are not committed.

**Scoring.** `eval/score.py --dataset n3k --run B0-sel --k 2`, on the lab PC in the prep env.
- Sample accuracy is 27.27% (strict 27.27%).
- parse_status counts: ok 5,789, no_box 158, unbalanced 1, timeout 52. Anything other than ok scores 0.
- Report: `results/summary/scoring/n3k/B0-sel.json`.

**Output: `H1k-s0`.**
- W = 1,863 problems failed on both samples. 638 failed on one, and 499 were solved on both.
- The first 1,000 failed problems by rank run up to rank 1,577.
- 628 of them are also in N1k.
- Mean `n_tokens`: H1k 2,520 vs N1k 2,303.
- `data/train/H1k.jsonl` has sha256 `4a58ae300b44f9d1…`. `select_hard.py build` rebuilt the same file from the committed list.
- Config: `configs/runs/H1k-s0.yaml` (375 steps, warmup 11, seed 0).
- Written once with `select --write` on 2026-11-19 (select commit `df6fded`). Records: `manifests/hard_select.jsonl` and `manifests/hard_stats.json`, with ids and scores only.

**For the report (protocol §7.9, §10).** H1k differs from N1k in more than difficulty. Its solutions are about 9% longer, and 372 of its 1,000 problems differ from N1k's. Report the length and source mix of both sets next to D(H1k-s0, N1k-s0), and word the result as "problems the base model failed vs random problems".

## 2026-11-17 · §4.5 precision: `qlora_adamw` (Emily)

**Rule.** Try bf16 LoRA + AdamW, then bf16 LoRA + 8-bit AdamW, then QLoRA + AdamW. Each option runs 30 optimiser steps on the 240 longest reserve-pool examples, longest first. An option passes if there is no OOM and the minimum of `torch.cuda.mem_get_info()[0]` after every micro-step is ≥ 0.75 GiB. The first option that passes is used for every trained run.

**Setup.** Lab RTX 3060 12 GB (WSL2, driver 610.88). Unsloth 2026.11.2, torch 2.14.1+cu130, commit `06bcc9f`. Data: `data/reserve/longest240.jsonl` (sha256 `7ce24e22affba76a…`, matches `manifests/hashes.json`): 240 rows, 3,994–4,095 tokens, median 4,044, 970,336 tokens in total. Before the test, 573 MiB of the GPU was in use by Windows (desktop compositor, WSLg Xwayland).

| Option | OOM | max allocated (GiB) | max reserved (GiB) | min free (GiB) | 30 steps (s) | Result |
|---|---|---|---|---|---|---|
| `bf16_adamw` | no | 10.316 | 11.150 | 0.000 | 1,408.5 | fail |
| `bf16_adamw8bit` | no | 9.573 | 10.352 | 0.410 | 1,278.0 | fail |
| `qlora_adamw` | no | 5.316 | 6.221 | 4.700 | 1,303.8 | **pass** |

**Output: `qlora_adamw`.** The base is plain bitsandbytes NF4, quantised on the fly from the pinned official weights (§4.2): `bnb_4bit_quant_type=nf4`, `bnb_4bit_use_double_quant=True`, compute dtype bf16. LoRA adapters are fp32 with 132,120,576 trainable parameters. The LoRA-A hash for seed 0 is the same as under bf16 (`2d11faec…`). `precision: qlora_adamw` is set in `configs/runs/_template.yaml` and `configs/runs/smoke-s0.yaml`.

**Observations.**
- bf16 did not OOM even though free memory reached 0.00 GiB. Under WSL the Windows driver can spill allocations into system RAM rather than fail, so "no OOM" alone does not show that memory is sufficient. The 0.75 GiB margin is the guard against this. bf16 took about 10% longer than 8-bit for the same 30 steps, which is consistent with some spilling, but this was not measured directly.
- 8-bit was 0.34 GiB short. The lab PC's hardware cannot be changed, so the display cannot move off the 3060. We did not retest with WSLg off, and the rule output stands as measured.

**Consequences (§4.5, "If QLoRA is chosen").**
- [ ] Evaluate the adapters on the pinned 16-bit base (§5).
- [x] On 20 DEV examples, report the mean target-token loss under the training stack (NF4 base) and under the eval stack (16-bit base). List the gap as a limitation. Done 2026-11-30 (entry of that date).

Records: `results/week1/memory-{bf16_adamw,bf16_adamw8bit,qlora_adamw}-2026-11-17.json`.

## 2026-11-17 · §4.3 loss-normalisation check: pass (Emily)

The check is run under `qlora_adamw`. It passes if the logged step-1 loss is within 1% of the token-weighted mean CE over the step's target tokens, recomputed with the adapter disabled, and if the two references (token-weighted mean and mean of per-sequence means) are more than 2% apart, so that the check can tell them apart.

| Run | Step-1 examples | logged vs token mean | logged vs mean of sequence means | references apart | Result |
|---|---|---|---|---|---|
| 1 | the seeded first step of `smoke300` | 0.03% | 0.11% | 0.14% | inconclusive |
| 2 | 4 shortest + 4 longest of `smoke300` | 0.025% | 1.15% | 1.14% | inconclusive |
| 3 | 4 highest-loss of the shortest third + 4 lowest-loss of the longest third of `smoke300` | 0.013% | 23.5% | ≈ 31% | **pass** |

Runs 1 and 2 were not failures. Their eight examples had similar per-sequence losses, so the two references nearly coincided. For run 3 the examples were chosen to make the test sensitive. A throwaway script (not committed) scored every `smoke300` example by per-sequence target loss under the NF4 base with no adapter, which is the step-1 model. The pass criteria were not changed. In all three runs the logged loss matched the token-weighted mean, as §4.3 requires.

Records: `results/week1/losscheck-qlora_adamw-2026-11-17-run{1-smoke300,2-len8,3-spread}.json`. The label test (§4.6) passed under every precision and in every mode (`results/week1/labelcheck-qlora_adamw-2026-11-17.json`).
