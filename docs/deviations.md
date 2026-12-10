# Deviations

Every change after the pre-registration commit `2a81e0e` gets a row here (protocol §8, L934). A deviation never deletes a result: if the setup changes, the results of the earlier setup are still reported.

> **Status: confirmed by everyone named in `Who`. Rows 1–8 are in force from commit `aec75c5`, rows 9–13 from the commit that adds them.**
> - Proposed by Yihan, drafted with Claude (CLAUDE.md rule 11). Pushed as a proposal on 2026-11-21 at 22:30 ET (2026-11-22 03:30Z, commit `9454b70`).
> - Emily confirmed rows 1 and 3–8 on 2026-11-21 at 22:41 ET (2026-11-22 03:41Z, commit `c743f25`).
> - Yihan confirmed rows 2–8 on 2026-11-21 at 22:48 ET (2026-11-22 03:48Z, commit `aec75c5`).
> - Changed in `aec75c5`:
>   - trigger (b) of row 5 is deleted, because Yihan decided not to send a question to the instructor before the pilot. The proposal that Emily confirmed said (b) is deleted in that case;
>   - rows 7–8 got their date, and row 7 got Yihan's quota reading.
> - Confirming row 3 did not adopt it. `manifests/think_tie.json` stayed `proposed` until the row-4 pilot passed M1–M4, and until then the code (commit `2ca1c03`) refused MATH-500 generation.
> - No field is open.
> - **Added on 2026-11-22 at 22:40 ET (2026-11-23 03:40Z) by Yihan, written with Claude:**
>   - **Row 3 is adopted.** The pilot passed M1–M4, and `manifests/think_tie.json` has been `adopted` since 2026-11-23 03:30:26Z (decisions.md, 2026-11-22, "Row 3 adopted").
>   - **Rows 9–13** are the five §9.4 cuts that row 6 gives at the measured costs. They are outputs of a rule we both confirmed, not new choices. Row 6 and L1030 require each cut to be its own row, logged before the first MATH-500 session. Emily has not confirmed them separately.
>   - Rows 1–8 and their details are unchanged, apart from this banner.
> - **Row 14 is a proposal, not in force.** Proposed by Emily on 2026-11-22 at 23:55 ET (2026-11-23 04:55Z), drafted with Claude (CLAUDE.md rule 11). It takes effect only when Yihan confirms it here, and only if that happens before the first MATH-500 generation of any student. Until then rows 9–13 stand as written.
> - **Yihan confirmed row 14 on 2026-11-23 at 00:25 ET (05:25Z)**, written with Claude, in the commit that adds this line.
>   - The account split is in the row's details.
>   - No student has been generated on MATH-500. The only MATH-500 session so far is `k1123-b0` (B0, B0z and B0m on `justaboringname`, pushed 2026-11-23 04:54:56Z).
>   - One item of the row is still open: whether the course allows quota from outside the team (Emily asks the TA). Row 14 takes effect when that is settled. Until then rows 9–13 stand as written.
> - **Row 15 is a proposal, not in force.** Proposed by Emily on 2026-11-23 at 23:02 ET (2026-11-24 04:02Z), drafted with Claude (CLAUDE.md rule 11). It takes effect only when Yihan confirms it here, the TA question of row 14 is settled for both extra accounts, and before the first MATH-500 generation of N300-s1 or N100-d1.
> - **Yihan confirmed row 15 on 2026-11-23 at 23:13 ET (2026-11-24 04:13Z)**, written with Claude, in the commit that adds this line.
>   - The account split is replaced by a four-account split in row 15's details. The split proposed with the row put N300-s1 and N100-d1 before the refresh, which row 14's order rule does not allow.
>   - One wording fix in row 15's consequences: H(1) is over B0, B0z and the ten students.
>   - No student has been generated on MATH-500.
>   - Still open: the TA question, for both extra accounts. Rows 14 and 15 take effect when it is settled. Until then rows 9–13 stand as written.
> - **2026-11-23, recorded by Emily (written with Claude): the TA condition is dropped.** Emily and Yihan agreed not to wait for the TA and to proceed. **Rows 14 and 15 are in force from the commit that adds this line, and rows 9–13 are withdrawn by them.** The report still states that two people outside the team supplied Kaggle quota and ran sessions and did nothing else (rows 14 and 15, "Consequences"). No student has been generated on MATH-500.
> - **Row 16 is a record proposed by Emily, written with Claude, on 2026-11-27 at 22:00 ET (2026-11-28 03:00Z).** Yihan confirms or rejects it here.
> - **Row 17 is a record proposed by Emily, written with Claude, on 2026-11-29 at 12:40 ET (17:40Z).** Yihan confirms or rejects it here.
> - **Row 18 is proposed by Emily, written with Claude, on 2026-11-29 at 23:30 ET (2026-11-30 04:30Z).** Yihan confirms or rejects it here.
> - **Yihan confirmed rows 16, 17 and 18 on 2026-11-29 at 23:56 ET (2026-11-30 04:56Z)**, written with Claude, in the commit that adds this line. Rows 16–18 are in force from that commit.
>   - Row 18's reason, made precise: on `justaboringname` only batch GPU sessions failed to start. CPU sessions and an interactive GPU session did start. Reported at https://www.kaggle.com/discussions/product-feedback/762965.
>   - N3k-s0 on `justaboringname`: two batch versions were pushed and neither started, so no rows exist. `justaboringname/bc3705-k1128-n3k-s0-v1` (pushed 2026-11-28 03:45:00Z) showed QUEUED in the API but was missing from Active Events. It was cancelled on 2026-11-29 at about 22:30Z. `justaboringname/bc3705-k1130-n3k-s0-v1` (pushed 2026-11-30 00:01:28Z) was cancelled at 04:29Z, so that N3k-s0 is not generated twice.
>   - An interactive GPU session of the k1128 notebook was opened on 2026-11-29 only to test whether the account could get a GPU at all. It started at about 23:53Z and was stopped at 00:01Z without running any cell (§5.11). It used 0.12 h of quota.
>   - If N3k-s0 is queued on more than one account, only the first version to start runs, and the others are cancelled. Two versions started on the same UTC day would both take the session id `k1130-n3k-s0-v1`.
> - **Row 19 is logged by Yihan, written with Claude, on 2026-12-02 at 22:12 ET (2026-12-03 03:12Z)**, in commit `cc7f713`, before the single scoring pass (§8). At this commit `results/scores/` holds `B0m.jsonl` only and no `single_pass.json`: no output of a trained checkpoint has been scored. The row is Yihan's decision and stands from this commit. Emily confirms or rejects it here. The scoring pass is not held for her answer, so it will come when scores are already known; the row's details say so.
>   - Commit `f1fd066` (03:12:56Z, also before the pass) corrected this banner's time and the quota-read time (03:06Z), which `cc7f713` had written as 22:25 ET and 03:08Z.
>   - The single scoring pass ran at 2026-12-03 03:13:02Z (decisions.md, 2026-12-02). After it, one sentence of the row's details was reworded (the S1k training time: §9.1's own guess is 4–7 h; 2.4 h is the recompute). Nothing else in the row changed.
> - **Row 20 is a proposal by Yihan, written with Claude, on 2026-12-03 at 00:28 ET (2026-12-03 05:28Z).** It is not in force. It takes effect only when Emily confirms it here, and only if that happens before any forced output is generated on MATH-500. The plan is `docs/followup-budget-forcing.md` (a draft, commit `1e03d0e`).
>   - **Changed by Yihan on 2026-12-03 at 02:23 ET (2026-12-03 07:23Z), before any forced output existed.** As first written (commit `104a486`), the condition was "before any forced output is generated, on DEV or on MATH-500". It now covers MATH-500 only: Yihan runs the DEV mechanics pilot (plan §6, step 3) before Emily's confirmation. The reason and the limits are in the row's details. Emily has not agreed to this change either.
>   - **Changed again by Yihan on 2026-12-03 at 05:06 ET (2026-12-03 10:06Z), before any forced output existed on MATH-500.** The condition "only if that happens before any forced output is generated on MATH-500" no longer holds. Yihan starts the MATH-500 generation of the derived runs without Emily's confirmation and assumes that she will agree. The row is still a proposal and still takes effect only when she confirms it here. Nothing is scored under this change. Emily has not agreed to this change either. The reason and the limits are in the row's details.
>   - **Added by Yihan on 2026-12-03 at 14:06 ET (2026-12-03 19:06Z): cost and accounts.** Measured on MATH-500, the 16 derived runs need at least 68 quota hours, not 34, which is more than the cut runs' 49 h. (Corrected at 14:10 ET, 19:10Z: 68 was Claude's estimate and too high. With the second session measured it is about 45 to 62 h, about what the cut runs needed or more.) Yihan keeps all 16 runs. The runs that do not fit on `justaboringname` go to Emily's side: Yihan reports that she said her accounts have enough quota and that the runs can go there. That report is not her confirmation of this row, which she still writes here herself. Details: the row's details.
>   - **Added by Yihan on 2026-12-03 at 20:21 ET (2026-12-04 01:21Z): two students were generated twice.** N300-s1 and N3k-s0 at B = 4,096 were generated on `justaboringname` and, by her side's report, also on Emily's side. The `justaboringname` copy is the derived run. Emily's copy is kept apart as a replicate and reported next to it; it enters no number of plan §5. This was fixed before any derived run was scored. The sentence "No session has started on Emily's side" in the details was wrong from 19:35Z on. Emily has not agreed to this addition either. Details: the row's details.
> - **Row 21 is logged by Yihan, written with Claude, on 2026-12-04 at 04:19 ET (2026-12-04 09:19Z).** It cuts the blinded grader audit (§5.6 step 6). It was decided after the single scoring pass, with the scores known. The row is Yihan's decision and stands from the commit that adds this line. Emily confirms or rejects it here.
> - **Emily confirmed rows 20 and 21 on 2026-12-04 at 14:57 ET (19:57Z)**, in the commit that adds this line. Her words, in chat with Claude: "确认row20和row21" (confirm rows 20 and 21); Claude typed this entry. Row 20 is in force from this commit, and row 21 is now confirmed by both.
>   - Row 20: the confirmation comes after its derived runs were generated on MATH-500, not before as the row first required. It covers the row with every change and addition above, including the replicate copies of N300-s1 and N3k-s0. The follow-up stays exploratory and post hoc, and no verdict of P1–P5 changes. No derived run had been scored at this commit.
>   - Row 21: confirmed as written. The grader-audit key stays unopened.
> - **Row 22 is logged by Yihan, written with Claude, on 2026-12-05 at 22:14 ET (2026-12-06 03:14Z).** It cuts Ref and Ref@8k: the official Qwen3-4B is not generated on MATH-500. It was decided after the single scoring pass and the bonus pass, with every score known. Ref is in no contrast, so no verdict changes. The row is Yihan's decision and stands from the commit that adds this line. Emily confirms or rejects it here.

The table gives each row in short form. The full text follows under "Row details", and where the two differ, the details govern. "L" numbers refer to lines of `docs/protocol-distillation.md`; the file is unchanged since `2a81e0e`.

| # | Date | Section | What changed | Why | Decided on (DEV / bug / compute) | Runs affected | Re-run? | Who |
|---|---|---|---|---|---|---|---|---|
| 1 | 2026-11-20 | §9.5 (L1051, L1056) | Record: the nine runs after N1k-s0 were trained in the §9.5 order before any gate-2 entry existed in decisions.md. | The lab 3060 is shared with other queued jobs, so all ten runs were trained back to back in one night; §9.5 was misread as allowing this. No trained checkpoint has been generated on MATH-500 (L1020 holds). | — (record) | C1k-s0, N300-s0, N100-s0, N100-s1, E1-s0, H1k-s0, N3k-s0, N300-s1, N100-d1 | No | Emily |
| 2 | 2026-11-20 | §5.3 parity, §5.8, §5.12 (L703) | `eval/logprob_ref.py` (fp32 reference) now loads bf16, casts to fp32 in place and computes the log-softmax in chunks (commit `1be63b2`). | The fp32 load ran out of memory and caused a kernel panic on the 36 GB Mac. | bug | The §5.8 dtype and §5.3 parity records | No (exact cast; chunked vs one-shot max \|Δ\| 3e-6) | Yihan |
| 3 | 2026-11-21 | §5.3 (L573–574); §5.12 (L703; items 4, 8); §9.3 (L1013); §11 schema; §3.6 | Base-model groups are sampled with `logit_bias = {151668: ln\|C\|}`. C is the set of ids whose tied embedding row matches row 151668 (\|C\| = 2,228 for the base, so the bias is +7.70886). The bias is one entry and masks nothing. Ref gets the same rule from its own weights. | Row 151668 is an untrained placeholder that 2,227 other rows share, so p(`</think>`) ≤ about 4.5e-4 and top-k/top-p truncation removes the whole class. Training through the tie is (up to rounding) the training of a model in which C is one outcome. The bias decodes that model. | DEV | B0, B0z, B0m, every trained run, session anchors, byte-identity re-run; Ref computed | No retraining; DEV pilot only (row 4) | Yihan, Emily |
| 4 | 2026-11-21 | §5.12, §9.3 | One DEV pilot session before row 3 is used on MATH-500. Mechanics tests M1–M4 decide whether row 3 is adopted. Closure, length and accuracy are reported only. The student part has a compute guard. | Fixes the pass criterion before any output under the rule exists. | DEV (mechanics) | N1k-s0, B0, B0z (DEV only) | No | Yihan, Emily |
| 5 | 2026-11-21 | §3.1, §4.2, §4.11, §5.3, §9.3 (conditional) | **Only if triggered**: row 151668 is replaced once by a fixed seeded vector and kept frozen; every trained run is retrained; row 3 is withdrawn. Trigger: (a) M1–M4 not passed within 24 h of the first pilot version completing. If setup 2 fails test T or cannot train the never-cut runs by 11/25, setup 1 stays confirmatory without row 3. | Fixes the fallback, its triggers and its exits before any result exists. | DEV | If triggered: all trained runs, B0, B0z, B0m, anchors | If triggered: all trained runs retrained; setup 1 goes to an appendix | Yihan, Emily |
| 6 | 2026-11-21 | §5.7 (L648–656) | H(k) uses measured Kaggle quota hours per sample on DEV under row 3 (B0 and B0z their own; students N1k-s0's), instead of L̄ / R. The budget stays 72 h. If no k fits, k = 1 and the §9.4 cuts are applied in order, with H recomputed after each step. | R was measured without the bias, on forced-length base outputs. Setup-1 students cost about 13× what L̄ / R predicts. L656 already uses measured cost. | compute (measured on DEV) | k (every checkpoint); cuts, if any | No | Yihan, Emily |
| 7 | 2026-11-21 | §9.3 gate 1b (g) (L1004, L1007) | Students may be generated on MATH-500 before Ref. Ref is generated after every core and control run, and before bonus runs. | At its DEV rate Ref costs about 33 quota h. Run first, it would leave less than one student's worth of quota before 11/27 19:00 ET. Ref is in no contrast (L929–930). | compute | Ref (order only) | No | Yihan, Emily |
| 8 | 2026-11-21 | §5.11 (L698), §5.12 (L703) | Shards of 10 problems × k instead of 50, plus a per-run deadline guard (a shard starts only if it is projected to end ≤ 11.5 h into the version). | A version stops at 12 h and the shard in flight is lost. One 50 × 4 student shard takes 10.7–12.2 h at the setup-1 rate. | compute | All MATH-500 generation (batch composition only) | No | Yihan, Emily |
| 9 | 2026-11-22 | §9.4 step 2 (L1034); row 6 | **N100-d1 is cut.** It is not generated on MATH-500. P1 is labelled "single data draw" (L840). | Row 6: no k fits. H(1) = 129.20 h over B0, B0z and the ten students, against 72 h. | compute (c from `k1122-row3` and `k1122-row3b`; computed 2026-11-23 01:23:42Z) | N100-d1; P1's label | No | Yihan |
| 10 | 2026-11-22 | §9.4 step 3 (L1035); row 6 | **N300-s1 is cut.** D(N300-s1, N300-s0) is not reported. σ̂²_seed has 1 df (L843). P3's seed condition uses N100-s1 alone, and P3 is labelled "single seed at N300" (L873). | After row 9, H(1) = 116.62 h > 72 h. | compute (as row 9) | N300-s1; σ̂²_seed; P3's label | No | Yihan |
| 11 | 2026-11-22 | §9.4 step 4 (L1036–1037); row 6 | **N3k-s0 is cut.** The amount curve ends at N1k, and the report says so (change 23). | After row 10, H(1) = 104.03 h > 72 h. | compute (as row 9) | N3k-s0 | No | Yihan |
| 12 | 2026-11-22 | §9.4 step 4 (L1036, L1038–1039); row 6 | **H1k-s0 is cut.** Its list exists and the run is trained, but it cannot be generated within the budget. There is no failed-problem comparison, and the report says so (change 25). | After row 11, H(1) = 91.44 h > 72 h. | compute (as row 9) | H1k-s0 | No | Yihan |
| 13 | 2026-11-22 | §9.4 step 5 (L1041); row 6 | **E1-s0 is cut.** P4 enters Holm with p = 1 and is reported as not tested (L805). | After row 12, H(1) = 78.86 h > 72 h. After this cut H(1) = 66.27 h ≤ 72 h, so step 7 (MATH-250) is not reached. | compute (as row 9) | E1-s0; P4 | No | Yihan |
| 14 | 2026-11-22 | §9.2 (Kaggle accounts); §5.7 budget (decisions.md 2026-11-20); rows 6, 11–13 | **Confirmed by both; in force from 2026-11-23 (TA condition dropped).** A third Kaggle account, `miumiuxia`, run by its owner, adds 30 quota h per week. The budget becomes 3 × 30 × 2 = 180 h, so H(k) ≤ 0.6 × 180 = 108 h. Reversing rows 13, 12 and 11 in that order restores E1-s0, H1k-s0 and N3k-s0 (H(1) = 104.03 h). Rows 9 and 10 stay. k stays 1. Gate 3 stays 11/29. | Quota, not time or training, is the binding limit: every trained run exists. The extra account restores the two runs added after the course feedback (changes 23 and 25) and P4 without moving any date. | compute (the c values of row 6; no MATH-500 output exists) | E1-s0, H1k-s0, N3k-s0; P4; the change-23 and change-25 statements | No | Emily, Yihan |
| 15 | 2026-11-23 | §9.2 (Kaggle accounts); §5.7 budget; rows 6, 9, 10, 14 | **Confirmed by both; in force from 2026-11-23 (TA condition dropped).** A fourth Kaggle account, `zoe309`, run by its owner, adds 30 quota h per week. The budget becomes 4 × 30 × 2 = 240 h, so H(k) ≤ 0.6 × 240 = 144 h. Reversing rows 10 and 9 restores N300-s1 and N100-d1, so all ten trained runs are generated (H(1) = 129.20 h). k stays 1. Gate 3 stays 11/29. | As row 14: quota is the binding limit. The two restored runs are the replicates of P1 and P3, so the "single data draw" and "single seed at N300" labels are no longer needed. | compute (the c values of row 6; no student output exists) | N300-s1, N100-d1; P1's and P3's labels; σ̂²_seed | No | Emily, Yihan |
| 16 | 2026-11-27 | row 14 "Order" (as kept by row 15) | **Record, confirmed by both (Yihan on 2026-11-30).** N300-s1 (run 9 of §9.5) started on `emilylzy` at 2026-11-28 02:58:54Z after H1k-s0 (run 7) had started on `miumiuxia` (owner's report), but before N3k-s0 (run 8) was confirmed started. | Emily chose to start it right after the quota refresh. H(1) = 95.99 h against 144 h (L656 recompute, decisions.md 2026-11-24), so no further §9.4 cut is possible and the order rule protects no cut decision. | compute | N300-s1 (order only) | No | Emily, Yihan |
| 17 | 2026-11-29 | row 15 account split | **Record, confirmed by both (Yihan on 2026-11-30).** H1k-s0 and N100-d1 move from `miumiuxia` and `zoe309` to `emilylzy`. Both were pushed by CLI at 2026-11-29 17:37:38Z and 17:37:40Z (kernels `emilylzy/bc3705-h1k-s0-v1`, `emilylzy/bc3705-n100-d1-v1`), with the unchanged `student_math500.py` of `db3a63c` and only `RUN` set. | The owners' first versions (`miumiuxia/notebook9cc18cfaf0`, `zoe309/notebookaabcb9a737`, 2026-11-28 ~03:00Z) stopped at once with a Python syntax error from a bad paste (extra text in the cell), wrote no rows and were not re-run; on gate-3 day, running both on one account by CLI was the fastest safe option. `emilylzy` had 20.23 h left (9.77 h used by N300-s1). | compute | H1k-s0, N100-d1 (account only) | No | Emily, Yihan |
| 18 | 2026-11-29 | row 15 account split; §9.3 gate 3 (L1022–1024); §9.4 step 4 | **Confirmed by both (Yihan on 2026-11-30).** N3k-s0 moves from `justaboringname` to `zoe309` (notebook `zoe309/notebookaabcb9a737`, run by its owner; queued 2026-11-30 ~04:25Z, quota 29h59m available before). The single scoring pass (§8) waits until N3k-s0 is generated, instead of cutting it at gate 3. | Yihan's account could not start sessions. Gate 3's criteria (the never-cut runs, N300-s1 and E1-s0 generated) are met; only the descriptive N3k-s0 is late. Its expected end is about 15:00Z on 11/30. No student output has been scored. | compute | N3k-s0 (account and timing); the date of the single scoring pass | No | Emily, Yihan |
| 19 | 2026-12-02 | §9.4 step 1 (L1030, L1033); §6.3 (L755); §7.9 (L882, L888, L892) | **Logged by Yihan before the single scoring pass; confirmed by Emily on 2026-12-10.** Every step-1 run is cut: N1k-ep1, N1k-ep2, S1k-s0, Q17-N300, Q17-N1k, the GSM8K runs and the §6.3 DEV marker-sensitivity runs. None has been generated. Ref and the §5.9 re-run are not in the cut order and stay owed. | L1030 wants a cut logged before any trained checkpoint is scored, and rows 9–13 left step 1 undecided. The runs that could still be made cost about 49 quota h in eight or more versions, after Ref (≈ 33 h) and the re-run (≈ 1.9 h), before the 12/9 draft. Q17 and GSM8K are also not implemented. No cut run is in a contrast. | compute and calendar (rates of row 6 and decisions.md 2026-11-24; quota read 2026-12-03 03:06Z) | N1k-ep1, N1k-ep2, S1k-s0, Q17-N300, Q17-N1k, GSM8K-*, the DEV sensitivity runs; the report's §7.9 and §10 statements about them | No | Yihan, Emily |
| 20 | 2026-12-03 | §5.3–5.6, §5.9, §7.9, §8 (bonus pass); new: `docs/followup-budget-forcing.md` | **Confirmed by both (Emily on 2026-12-04, after the derived runs were generated); in force from that commit.** MATH-500 generation started on 2026-12-03 before her confirmation (details, "Changed again"). An exploratory follow-up, planned after the single scoring pass: a maximum thinking budget (after s1). For a student R and a budget B, an output longer than B tokens with no `</think>` in its first B tokens keeps those B tokens, gets `\n</think>\n\n` appended, and the same model writes the rest; every other output is kept. 16 derived runs `<R>@bf<B>`: B = 4,096 for the ten students, B = 2,048 and 1,024 for N100-s0, N300-s0 and N1k-s0. They are scored in the bonus pass and reported as exploratory. No verdict of P1–P5 changes. | 40–73 of each student's 500 outputs reach the 8,192-token cap (38–71 of them without ever closing the thinking block), and those are almost all wrong. The follow-up asks how much of the missing gain is lost there. | MATH-500 scores (post hoc). B = 4,096 is the length cap of the training examples; the rule and the budgets were fixed before any forced output existed. | None of the scored runs. New: the 16 derived runs and the anchors of their sessions | No | Yihan, Emily |
| 21 | 2026-12-04 | §5.6 step 6 (L633–636); §8 (L932); §10 (L1086); §12 (L1202) | **Decided by Yihan after the single scoring pass; confirmed by Emily on 2026-12-04.** The blinded grader audit is cut. Nobody hand-checks the 100 drawn outputs, `grader_audit.py report` is not run, and the report gives no grader error rate. The sheet and the key drawn on 2026-12-02 stay on disk, and the key stays unopened. The grader and every score are unchanged. | Yihan's reason: benchmark results are normally reported straight from the automatic grader, without a human audit of the grader. He also says he looked at the grading and found no error; that look is not the audit and gives no error rate. | None of the three: a choice made with the MATH-500 scores known (post hoc). It changes no score. | None rescored. The report's statements about the grader (§5.6, §10) | No | Yihan, Emily |
| 22 | 2026-12-05 | §2 (L180); §5.3 (L587–588); §5.4 (L606–607); §5.7 (L657); §7.9 (L890); §9.3 gate 1b (g) (L1004); §9.4 (L1047); §12 (L1179); rows 7 and 19 | **Decided by Yihan after the single scoring pass and the bonus pass; confirmed by Emily on 2026-12-10.** Ref is cut. The official Qwen3-4B (thinking mode) is not generated on MATH-500, so there is no Ref@32k and no Ref@8k. Rows 7 and 19 had left Ref owed. For orientation the report has only the Qwen3 report's 97.0 (L890), which is not our measurement. | Yihan's reason: the full run takes too long. At its DEV rate Ref costs about 33 quota h (row 7). That is more than the 30 h one account gets per week, in at least three versions of up to 12 h, before the 12/9 draft. Ref is in no contrast (L657, L930). | compute and calendar (the rate of row 7; quota read 2026-12-06 03:13Z), decided with the MATH-500 scores known (post hoc). It changes no score. | Ref, Ref@8k (never generated); the report's §7.9 statement about them | No | Yihan, Emily |

## Row details

### Row 1 · §9.5 order: training before the gate-2 record (a record, not a choice)

**What happened**
- N1k-s0 trained on 2026-11-20 from 03:59 to 06:31Z.
- The other nine runs followed in the §9.5 order, from C1k-s0 (start 06:32Z) to N100-d1 (end 22:39Z). No gate-2 entry was in `docs/decisions.md`, and L1056 lets only C1k-s0 overlap N1k-s0's DEV check.
- What was on record at 06:31Z:
  - in the run record: `label_test` = pass and `max_len` 4,096;
  - in the message of commit `6eeea14` (06:31:43Z): the epoch-mean losses 0.680 / 0.593 / 0.551.
- Gate-2 criterion (a) needs the mean over the first 50 steps. From the lab-PC log `checkpoints/N1k-s0/step_log.jsonl` (steps 1–50): **0.7165** (read 2026-11-22 03:41Z).
- N1k-s0's DEV generation ran 2026-11-21 06:03–12:10Z.
- No trained checkpoint has been generated on MATH-500, so L1020 holds.

**Why:** The lab 3060 is shared with other jobs of Emily's that were queued behind this project, so all ten runs were trained back to back in one night to free the GPU and get results sooner. We misread §9.5 as allowing this; L1051 and L1056 let only C1k-s0 overlap N1k-s0's DEV check.

**Consequence:** the gate-2 entry for these adapters goes into decisions.md now.
- It includes (a) with the first-50-step mean from the lab-PC log, and (b).
- Under L1013–1015 it reports the setup-1 DEV numbers, and the row-3 numbers once the row-4 pilot has run.

### Row 2 · fp32 reference loader (`1be63b2`)

**What changed:** `eval/logprob_ref.py` and `eval/tests/test_aux.py`, committed 2026-11-20 22:55 ET.
- The script checks that the checkpoint stores only bf16, loads it in bf16 and casts each parameter to fp32 in place.
- It computes lm_head and the log-softmax in chunks of 512 positions.

**Why:** the one-shot fp32 load ran out of memory on the 36 GB Mac, which has no swap, and caused a kernel panic on 2026-11-20 at 18:15 ET (decisions.md, 2026-11-20).

**Effect on results:** none.
- The cast is exact: the weights are bit-identical to an fp32 cast of the safetensors.
- Chunked and one-shot log-probs differ by at most 3e-6 on a 712-token DEV example.
- The §5.8 dtype and §5.3 parity records were made with this version.

**Decided on:** bug (the reference could not run). The Mac environment is not pinned by §4.1 (INTERFACES reading 15). The record shows `transformers==5.23.0` and `peft==0.21.3`.

### Row 3 · `</think>` tie-merge bias

**What changed**

*The rule*
- Every group generated on Qwen3-4B-Base @ `906bfd4b…` gets `logit_bias = {151668: ln|C|}` in `SamplingParams`. That covers B0, B0z, B0m, every trained run, the §5.9 session anchors and the byte-identity re-run.
- This is one entry. No other id is biased or masked.
- If |C| = 1, the key is left out entirely.

*How C is built*
- C(checkpoint) is the set of token ids whose `model.embed_tokens.weight` row is within L2 distance 1e-3 of row 151668. Rows are read from the pinned bf16 safetensors and compared in fp32.
- C is computed once per checkpoint from the weights, never from outputs.
- **Base @ 906bfd4b:** |C| = 2,228. The sorted id list has `sha256(json.dumps(sorted(ids)))` = `b3c4dc4d8d118b18…`, using default separators.
  - 1,936 ids below 151643. Decoded, they are mostly Thai (1,578), then CJK (195), Arabic (75), invalid UTF-8 byte tokens (26), Hebrew (25) and a few others, including full-width "１０" (77150) and "２０" (80091).
  - All 25 added tokens except EOS: 151644–151668, including `<think>` 151667 and `<|im_end|>` 151645.
  - The 267 padding rows 151669–151935. These ids have no token; the tokenizer has 151,669 entries.
  - |C| is 2,228 at thresholds 3e-4, 1e-3 and 3e-3, and 2,236 at 1e-2. 582 of the rows (151668 included) are bit-identical; the rest lie within 5e-5.
  - EOS 151643 is not in C. It has its own trained row, at L2 1.37 from 151668.
  - Bias: ln 2228 = 7.708859601047175.
- **Students** use the base's C. Their adapters are LoRA on the seven linear layers only, with `modules_to_save` and `trainable_token_indices` both null. `training/train_lora.py` L458–461 enforces 132,120,576 trainable parameters.
- **Ref** (Qwen3-4B @ `1cfa9a72…`) gets C from its own embedding, by the same code. Ref closes its think block in 50/50 DEV outputs, so we expect C_Ref = {151668} and no bias. C_Ref is computed and recorded in decisions.md before Ref's first MATH-500 generation. If it has more than one id, Ref gets its own bias from the same rule, and that is recorded.
- `manifests/think_tie.json` holds, per checkpoint: the sorted ids, the ids sha256, the sha256 of row 151668's bytes, |C| at the four thresholds, the bias map, and `logit_bias_sha256`. Its sha256 goes into `manifests/hashes.json` (§3.6).
- **Status.** The manifest also carries a `status`. Signing rows 3–6 now is the only signature these rows need.
  - The status becomes `adopted` if and only if M1–M4 pass (row 4). It becomes `withdrawn` only through row 5.
  - Each change is logged with a note and a time. The status never goes back to `proposed`, and `withdrawn` is final.
  - While the status is `proposed`, the bias runs on DEV only (the pilot), and `generate.py` refuses MATH-500.
  - MATH-500 also requires the manifest's sha256 to equal its hashes.json entry. Both files are committed together, so the rule that runs is the committed one, and a Ref entry built on Kaggle has to be committed before Ref runs.
  - `withdrawn` gives no bias to any group, and item 8 then expects none.
- `logit_bias_sha256` = `sha256(json.dumps({str(id): b}, sort_keys=True, separators=(",", ":")))`, with b written as Python's float repr. It is null when there is no bias.

*Harness changes, applied to every group at once (§5.12, L703)*
- `eval/engines.py`: `SAMPLING_KEYS` gains `logit_bias`, and `check_sampling` refuses more than 1,024 entries or non-int keys. `HfDebugEngine` (DEV debugging only) applies the bias through transformers' `sequence_bias`, a logits processor that runs before the temperature, top-k and top-p warpers.
- `eval/common.py`: `sampling_kwargs` reads the bias from the manifest.
- **Output rows:** a new nullable field, `logit_bias_sha256`.
  - Its value is the hash of the `logit_bias` of the request object the engine actually submitted. `generate.py` refuses a row whose value differs from the manifest's.
  - It enters `settings()`, `RESUME_FIELDS`, `RERUN_FIELDS` and `check_rerun_plan`.
  - Rows with and without the bias never mix:
    - resume requires one value over every part file of a run;
    - `score.py` requires one value per run and, on MATH-500 for every group but Ref, the manifest's value;
    - `stats.py` requires one value over every base-model run.
  - Rows written before this change have no such field, and it is read as null. This is allowed for non-MATH-500 rows only; no MATH-500 row predates the field. It keeps the setup-1 DEV rows and the B0-sel rows scorable, and re-scoring them reproduces their score files byte for byte.
  - B0-sel's rows must have a null value (`select_hard.py`), so the H1k list stays as it was made.
- **§5.12 checklist:**
  - Item 4 now compares against §5.3 as amended by this row.
  - New item 8: the `logit_bias_sha256` computed from each request's `SamplingParams.logit_bias` equals the value the manifest gives at its status (none when `withdrawn`). vLLM's `SamplingParams.__repr__` leaves out `logit_bias`, so the logged repr cannot show it.
- **Session records** also keep vLLM's "Using V2 Model Runner" line, so the runner is on record. Every session so far ran V2. V2 caps `logit_bias` at 1,024 entries per request (`vllm/v1/worker/gpu/sample/logit_bias.py` L21, L78–85), which is why the bias has one entry.
- `speculative_config` stays None. vLLM raises when `logit_bias` is combined with speculative decoding.

*Unchanged*
- Temperature 0.6, top_p 0.95, top_k 20, min_p 0, seeds, stop rules, `max_tokens`, prompts, extraction, scoring, the base weights and all adapters.
- The teacher-forced paths (§5.8 dtype check, §5.3 parity) build their own `SamplingParams` without the bias, so they and their records are unaffected.
- The H1k list stays as made by setup-1 B0-sel (L268). The report names commit `df6fded`.

**Why**

*The defect*
- Row 151668 is an untrained placeholder: its norm is 0.357, against a median of 1.16 for ordinary rows.
- Embeddings and lm_head are tied (`tie_word_embeddings: true`) and frozen (§4.3, L427).
- For every hidden state h, each id in C therefore gets a logit within |h|·5e-5 of 151668's. That caps p(151668) at about 1/|C| ≈ 4.5e-4 at every position, whatever the adapter learns.

*Measured on DEV* (teacher-forced, first 50 targets; fp16 vLLM and fp32 transformers agree)
- N1k-s0's p(151668) at the gold position has a median of 3.17e-4.
- |C| × p has a median of 0.707, and 4 of the 50 positions are below 0.5. The base's |C| × p has a median of 9.8e-5 (max 0.0096).
- No setup-1 DEV generation contains any id of C: B0 0/200, B0z 0/200, N1k-s0 0/200, over 1,397,430 generated ids. Top-k/top-p truncation removes the class in practice.
- 101 of N1k-s0's 200 outputs hit the 8,192-token cap.
- Ref, whose 151668 row is trained, closed its think block in 50/50 outputs.

*Why the rule decodes what was trained*
- The ids in C share both their input row and their output row, so the network cannot tell them apart on either side. For the model they are one outcome.
- Up to rounding, the training cross-entropy at the `</think>` target is −log p(C) + ln|C|. Its gradient with respect to h is that of one merged token with probability p(C). The rounding comes from the rows being equal to within 5e-5, and the bf16 logits of the copies being equal or one bf16 step apart.
- This holds because:
  - no training target contains any other id of C. Scanning N100, N100-d1, N300, N1k, N3k, C1k and S1k through `encode_example` found exactly one 151668 per target and no other C id; H1k is a byte-for-byte subset of N3k;
  - training uses no label smoothing or z-loss;
  - lm_head is not quantized (`llm_int8_skip_modules` contains `lm_head`);
  - Unsloth 2026.11.2's `fix_untrained_tokens` changes only all-zero rows, so training saw the same rows as serving.
- **What the bias does.** It gives 151668 the class's weight. vLLM applies `logit_bias` to the fp32 logits before temperature, and top-k/top-p come after temperature. On the V2 runner that actually runs, see `vllm/v1/worker/gpu/sample/sampler.py`: L70–75 put the processors in order with `logit_bias` first, and L226–276 then apply temperature, min_p and top-k/top-p.
- **Why one entry is enough.** After temperature, each other id in C has at most |C|^(−1/T) = 2.6e-6 of 151668's weight.
  - They can sit in the top 20 only below every non-C token there. At most 19 of them would carry at most 5e-5 of 151668's weight, so top_p = 0.95 removes them.
  - The bound covers both directions. Under a true merge, those top-20 slots would go to non-C tokens below the tie logit instead, and those tokens also weigh less than |C|^(−1/T) of 151668's weight, so top_p removes them too.
  - Where top-p does this: the V2 runner calls `vllm/v1/sample/ops/topk_topp_sampler.py` `apply_top_k_top_p` (via `vllm/v1/worker/gpu/sample/states.py` L7, L123–136), which uses its Triton kernel when Triton is present (L501, L515).
  - **The 19-token bound needs exactly-k ties.** The Triton kernel keeps exactly k tokens and breaks ties at the k-th value by position (`topk_topp_triton.py`, duplicate handling). The PyTorch reference (L524–562) keeps every token tied with the k-th value. Under it, all 2,227 other class ids can survive top-k when the class sits at the 20th place and push a competitor over the top-p cut. In a constructed case the close probability is then 0.95 instead of 1.0.
  - The pilot records that the Triton path ran, and `check-p0` requires it.
  - With the Triton kernel, the sampled distribution equals the merged model's, apart from a shift of at most 5e-5 in the top-p cumulative mass.

*Modelling choice: b = ln|C|, not T·ln|C| (declared before any output under the rule exists)*
- With b = ln|C|, temperature acts on the model's distribution over outcomes it can distinguish, and decoding does not depend on |C|.
- The alternative b = T·ln|C| = 4.625 tempers the 2,228 copies one by one, then collapses them. The close token's tempered weight then shrinks by |C|^(1−1/T) ≈ 1/171, so decoding would depend on how many untrained and padding rows the release happens to contain, and 267 of those rows have no token at all.
- T·ln|C| is the smaller change to the setup-1 sampler, but neither option leaves that sampler unchanged.
- T·ln|C| is also what the pre-registered sampler does to the trained model, summed over the class.
- **What we knew when we chose.** We computed the predicted close rate at N1k-s0's median gold position under both options before choosing:
  - b = ln|C|: at least about 0.81. That is the value if the remaining 0.29 sits on one token; it is 0.87–1.0 if that mass is spread over 2–10 tokens.
  - b = T·ln|C|: 0–11%. top_p removes the close token entirely when the rest sits on at most 2 tokens.

  So the choice between two weight-derived candidates was made knowing that ln|C| lets the student close and T·ln|C| mostly does not. The argument above is why we think ln|C| is right, but the choice favours closure, and we say so.
- T·ln|C| is rejected. P0 reports its predicted pooled rate from the same raw logits, as a reported number only.
- Apart from this choice there is no free parameter. The 1e-3 threshold is not sensitive: |C| is 2,228 from 3e-4 to 3e-3.

**Decided on: DEV.** The defect was found while reading DEV output health, outside the two channels of §5.12 (L703); no checklist item or test failed. This row departs from:
- **§5.3 (L574)**, the table row "Same for every run | Yes. Nothing is tuned per model." The rule is the same for every group, but its value comes from each checkpoint's weights. For Ref it is expected to be empty.
- **§5.12 (L703).** No pre-registered checklist item or DEV test failed. The new test `test_think_tie` is dated 2026-11-21 and is a regression guard, not a pre-registered test. It asserts that no served checkpoint with |C| > 1 runs without the bias.
- **§9.3 gate 2 (L1013).** The share of DEV outputs with `</think>` is "reported, never a trigger". Our investigation started from the 0/200 closure.
- **§9.3 gate 2 (L1016–1019).** Those lines let a fixed setup become confirmatory only after a defect shown by a failing test. Row 3 makes the biased decoder the confirmatory setup without one, and the registered decoder is not run on MATH-500 (its cost: row 6).
- **§6.3 (L755) and gate 2's reported comparison (L1015)** take "B0 on DEV" from the week-1 run, which is unbiased. Under row 3:
  - the gate-2 comparison uses P1's N1k-s0 and B0 on DEV 1–50, at the same k. If N1k-s0 stops at k = 1, only B0's sample 0 is used;
  - the §6.3 DEV sensitivity runs, if they run (they are cut first, §9.4 step 1), regenerate B0 on DEV under the bias.
- It also amends §5.12 item 4 (L707), adds item 8, adds `logit_bias_sha256` to the §11 row schema, and adds a manifest (§3.6).

**What was seen before this decision, and what it implies**

DEV accuracy on the first 50 DEV problems, from an ad-hoc script (not an official score file):

| Group | Accuracy | Strict |
|---|---|---|
| B0 | 0.225 | = primary |
| B0z | 0.235 | 0 |
| N1k-s0 | 0.265 | 0 |
| Ref | 0.460 | = primary (50/50 closed) |

- These numbers were seen before the decision. The rule's form comes from the weights; its constant was chosen between two weight-derived candidates with their predicted closure known (above). Adoption depends only on M1–M4. We cannot show that seeing the numbers had no influence on the decision to look for a fix.
- Consequences known at decision time:
  1. Under setup 1, strict accuracy is 0 for every student and equals primary for B0 and B0m. So the strict variant (§7.10, L904) would label every student-vs-B0 decision "extraction-sensitive" by construction. Row 3 removes that artefact for the student-vs-B0 decisions. B0z stays degenerate: the base's |C| × p is about 1e-4, so B0z will still rarely close, and its strict accuracy stays near 0.
  2. Row 3 is expected to shorten student outputs and lower their hit-limit rate much more than B0's or B0z's, and this moves the P3 markers and the fallback-only counts.
- **Chronology (UTC, 2026-11-21):**
  - N1k-s0 DEV generation: 06:03–12:10.
  - Ad-hoc DEV scoring and the tie measurement: both in the local note `results/raw/kaggle-kernels/k1121/FINDINGS.md`, last modified 15:41.
  - Tie-merge first proposed in a design review: about 21:20.
  - This row drafted: 21:56 (first version); last edited 2026-11-22 00:38.
- **Why not keep setup 1 unchanged** (the L703 default): strict scoring, B0z's extraction region and the §6.2 think-closure marker would be degenerate for every base-model group, and at setup-1 costs only about 5 runs at k = 1 on MATH-250 fit (row 6).
- **Why this before row 5:** it changes decoding only and leaves the pre-registered training untouched.
- No MATH-500 output exists for any model (L71, L929 and L1080 are untouched).

**Runs affected**
- B0, B0z and B0m.
- Every trained run: N100-s0, N100-s1, N100-d1, N300-s0, N300-s1, N1k-s0, C1k-s0, E1-s0, H1k-s0, N3k-s0, and any bonus run.
- The session anchors and the byte-identity re-run.
- Ref by the same rule; expected to be a no-op.
- Not affected: B0-sel and the H1k list, R, the §5.8 and §5.3 records, and training.

**Re-run?** No retraining. On DEV, the pilot of row 4. The setup-1 DEV outputs, generated without the bias, are kept and reported (L934).

**Also recorded, never a trigger.** For every trained run, before its first MATH-500 generation:
- T_C(run) = the median teacher-forced |C| × p(151668) at the gold close position over DEV targets 1–50. Emily computes it on the lab 3060 with `eval/logprob_vllm.py` (fp16 vLLM, `--gpu-memory-utilization 0.88 --enforce-eager`, INTERFACES reading 47) and then `eval/close_probe.py tc`. It uses no Kaggle quota. Setup-1 N1k-s0 gives 0.707 by this definition.
- It is reported next to every contrast, because how well an arm learned to close may depend on its training budget (N100: 39 steps).

### Row 4 · Pilot session and mechanics tests for row 3

**What changed.** Row 3 is used on MATH-500 only after one DEV session on Yihan's account passes. The session uses the existing setup-1 N1k-s0 adapter, with no training, at code commit `2ca1c03`.
- P1 writes under a separate results root (`/kaggle/working/results-row3/`, and `results/raw/row3/` on the Mac). No setup-1 output is passed with `--resume-from`.
- P1 runs at the shard size MATH-500 will use: 10 if row 8 is signed with rows 3–6, else 50. That way c (row 6) is measured in that layout.

**0 · Checks**
- M1, including a rebuild of the class from the Kaggle copy of the weights (`think_tie.py check --m1 --rebuild`).
- The §5.12 checklist, including the new item 8, runs inside every generate.py call of P1.

**P0 · Close-point probe** (its own script, like `logprob_vllm.py`)
- Model: the base with the N1k-s0 adapter.
- Prefixes: the first 50 DEV targets. Each prefix is the training prompt ids plus `target_ids` up to, but not including, the index of 151668.
- Draws: `max_tokens = 1`, 100 draws per prefix, with and without the bias (5,000 draws per arm). Everything else follows the §5.3 sampler.
- Seeds: draw j of prefix i in attempt a uses seed 10,000·(a+1) + 5,000·[no-bias arm] + 100·i + j. No seed is used twice in an attempt; in vLLM's V2 runner a request's noise is keyed by its seed and position. The full log-prob request of prefix i uses 1,000,000 + 10,000·a + i.
- The full log-prob request of a prefix runs alone, because V2 sizes a batch's log-prob output by its widest request. Its 200 draws then go in one `generate` call that hits the cached prefix. Batch layouts still differ, and the delta check below bounds that difference. Every P0 request has `detokenize = False`.
- The engine is started with `max_logprobs = −1`, which is logged with the session settings. The full log-prob request returns the raw log-probs of the whole vocabulary; under the default `logprobs_mode = raw_logprobs` they come before the bias, temperature and top-k/top-p. Every draw also asks for `logprobs = 0`, which returns the drawn token's own raw log-prob from its own pass.
- The adapter must be N1k-s0's, by the sha256 in its run config. Attempt numbers are unique: a re-run uses the next number.

**P1 · Free generation under the bias, DEV first 50**
- N1k-s0 at k = 1 (seed 0) first.
- It is extended to k = 4 (seeds 1–3) if and only if fewer than 40% of its k = 1 outputs hit the cap. The extension is a second version with its own session id, and it is not optional. This guard bounds the pilot's quota and decides nothing about the setup. c (row 6) uses every P1 invocation of N1k-s0.
- B0z and B0 at k = 4, with the same seeds as setup 1.

**Mechanics tests (decide adoption; written before the session)**
- **M1 · rule build.** For the base: |C| = 2,228; the ids sha256 starts `b3c4dc4d8d118b18`; the map has one entry, {151668: 7.708859601047175}; and 151643 is not in C.
- **M2 · bias present.** Every with-bias P0 draw and every P1 row carries the manifest's `logit_bias_sha256`, computed from the request object the engine submitted. Every no-bias P0 draw carries null.
- **M3 · P0, with the bias.** The expected probabilities come from a replica that applies the pinned engine's own `apply_top_k_top_p` to (raw log-probs + b) / 0.6 in fp32 on the same GPU, followed by a softmax.
  - **Tolerance, declared now: δ = 0.05 nats** of per-token noise on the raw log-probs, from fp16 differences between batch layouts. Each expected p gets an interval [lo, hi] that holds for any such noise (`prob_interval`):
    - for every token that could enter the top 20, whether the kernel keeps it is decided at its two extreme perturbations (it and every lower token +δ/T, the rest −δ/T, and the reverse), which bounds the kept set from below (K_min) and above (K_max);
    - hi = w_t e^{δ/T} / (w_t e^{δ/T} + Σ_{K_min} w e^{−δ/T}), or 0 if the target is never kept;
    - lo = w_t e^{−δ/T} / (w_t e^{−δ/T} + Σ_{K_max} w e^{δ/T}), or 0 if the target can be dropped.

    This covers the top-p cliff, where p jumps from 1.0 to 0.95, and a target sitting at the top-p cut. Before the pilot it was checked against 3,600 noisy replicas computed with the numpy copy of the Triton kernel's exactly-k semantics, not with the kernel itself, and none fell outside its interval. At worst (the class spread over 2,228 distinct values at the 20th rank) one prefix's interval takes about 7 s on the Mac.
  - **Delta check:** every draw's own raw log-prob is within δ of the full request's value for that token. If not, the interval is not valid, and M3 fails as a mechanics failure.
  - (i) Other ids of C are drawn no more often than the replica's own mass on them allows: one-sided at 0.001, in practice 0 draws.
  - (ii) Pooled: the count of 151668 is not in the lower 0.05% tail at the lo probabilities, nor in the upper 0.05% tail at the hi probabilities (Poisson-binomial).
  - (iii) The same test per prefix, two-sided binomial at α = 0.01/50.
  - **Negative control:** the same tests, applied in the no-bias arm to each prefix's modal token. A failed control fails M3: the replica, not necessarily the bias, is then suspect.
  - **Completeness:** exactly 50 prefixes × 2 arms × 100 draws, each with its declared seed, from the N1k-s0 adapter, this checkout's tie class and bias, the V2 runner with the Triton kernel, and `raw_logprobs.npy` as written.
  - **What M3 can show.** It tells b = ln|C| apart from no bias, from a bias on another id, and from T·ln|C| (which is also what a bias added after temperature looks like). It does not pin b down to better than about ±0.1 nats.
- **M4 · P1.** P1 must cover DEV 1–50: N1k-s0 at samples {0} or {0–3}; B0z and B0 at {0–3}.
  - (a) Every output whose ids contain 151668 has the same number of `</think>` in its decoded text.
  - (b) No other id of C appears.
  - (c) At least one N1k-s0 output contains 151668. P0 predicts a close probability of at least about 0.8 at the gold position, so zero closures would mean the bias is not active after the first decoding step.

**Pass** means M1–M4 all pass.

**If a test fails** (this path is mandatory: a mechanics failure is never left to run out the clock)
- If a defect is found, it is fixed in a committed code change with a written diagnosis, logged in decisions.md. Only the failed part is re-run:
  - P0 with a fresh seed block (the next attempt number);
  - P1 with the same seeds, in a fresh session.
- If no defect is found, the failed part is re-run once in the same way.
- Every attempt and its result is reported in decisions.md.
- P1's DEV accuracy is not computed until M1–M4 are resolved.
- Row 5 (a) applies only if M1–M4 have still not all passed 24 h after the first pilot version completes.

**Reported, never a trigger (L1013)**
- P0: the count of C ids drawn without the bias. With the bias, the pooled close rate (predicted ≥ about 0.8 at the median position), and the predicted rate under T·ln|C|.
- P1, as `check-p1` and the session records give them:
  - closure share, cap share, and mean and median length per run;
  - for B0 and B0z, how many outputs contain 151668;
  - quota hours per sample (row 6) next to setup 1's;
  - DEV accuracy, primary and strict, once M1–M4 are resolved. The other §6.2 markers come when P1 is scored.
- B0m is not piloted.

**Compute use**
- P1's measured quota hours per sample feed the k rule (row 6) and, if needed, the §9.4 cuts (L1030).
- Whatever the lengths, cap share or closure turn out to be, they never trigger a second fix.

**Runs affected:** N1k-s0, B0 and B0z, on DEV only. **Re-run?** No.

### Row 5 · Fallback, conditional: patch row 151668 and retrain ("setup 2")

**Trigger.** One only, and only before the first MATH-500 generation of any group under row 3:
- **(a)** M1–M4 have not all passed within 24 h after the first pilot version completes.

**Not triggers:** P1's lengths, cap share, closure share and accuracy, and any property of Ref.

**No instructor trigger.**
- The proposal had a second trigger (b): a written instructor ruling that L574 does not allow a weight-derived sampling rule, in reply to a question sent before the pilot session starts.
- Yihan decided on 2026-11-21 not to send a question before the pilot, so (b) was deleted when the rows were confirmed.
- By confirming rows 3–6, we both state that we read L574 as allowing row 3.
- If the instructor objects later, the objection is recorded and reported. It does not trigger row 5. After the first MATH-500 generation, row 3 stays confirmatory and setup 2 may be run only as an appendix.

**If triggered**

*The patch*
- Row 151668 of the tied `embed_tokens` (the same Parameter as lm_head) is overwritten once with a fixed vector e* and kept frozen.
- It is applied:
  - in training, after the §4.2 loader call and before `get_peft_model`;
  - for vLLM, through a patched local model directory: one rewritten shard, with the index, `config.json`, `generation_config.json` and the tokenizer files byte-identical;
  - in the fp32 reference, after the bf16 load and before the cast.
- B0, B0z, B0m, the anchors and every student use it. Ref is unchanged.
- Row 151667 and every other weight stay byte-identical. §4.3 is unchanged: 132,120,576 trainable parameters.

*Computing e\**
- In float64 over rows 0..151642: μ = mean, Σ = population covariance, L = `cholesky(Σ)`.
- `g = torch.Generator().manual_seed(20261121)`, `z = torch.randn(2, 2560, generator=g, dtype=torch.float64)`, e* = μ + z[1] @ Lᵀ, rounded to bf16 once. The probe of 2026-11-21 drew one vector for each think token: z[0] for 151667 and z[1] for 151668. Only 151668 is patched, so z[0] is not used. The draw was not chosen among several.
- **Acceptance:** norm in [0.8, 1.5]; max cosine to any other row ≤ 0.5; and margin u·e* − max_{j≠151668} u·e_j ≥ 0.5, with u = e*/|e*|.
- **Expected:** norm 1.111, max cosine 0.131, margin 0.970.
- If a check fails, use seed + 1 and record it. The bf16 bytes and their sha256 are committed, and no consumer recomputes them.

*Order and gates*
- N1k-s0 retrains first. Three things must pass before C1k-s0 starts (L1056 applies):
  - gate 2 (a)(b);
  - the sentinel;
  - test T.
- The others follow in the §9.5 order, and the five never-cut runs must finish by 11/25 (L1058).
- Each run's config gets new adapter sha256s and the patch sha256.
- **Sentinel**, run in every session on every stack. Row 80091 is bit-identical to the original 151668 row, so it serves as the control. For a DEV prefix p:
  - logp(151668 | p) ≠ logp(80091 | p), and it matches e*;
  - logp(151667 | p) = logp(80091 | p);
  - logp(X | p + [151668]) ≠ logp(X | p + [80091]).
- **Test T:** the median teacher-forced p(151668) at the gold position, over DEV targets 1–50, is ≥ 0.1 on the fp16 vLLM stack for setup-2 N1k-s0. T is recorded for every setup-2 run. An arm with T < 0.1 is still generated and scored, and is reported with its T.

*Re-done on the patched base*
- The §5.8 dtype record.
- The §5.3 parity (random r = 64 and N1k-s0).
- A DEV first-50 session of B0, B0z and N1k-s0, run like P1 without the bias, which gives row 6's c values.

*Keeping the setups apart*
- The H1k list is kept (L268, by analogy).
- Setup 1 goes to an appendix (L934; L1019 by analogy), and row 3 is withdrawn (`think_tie.py status withdrawn`, which gives every group no bias).
- Setup-1 and setup-2 runs never meet in one contrast.
- If row 5 fires, a dated predictions note names the patched student.

*Exit:* if T < 0.1 for setup-2 N1k-s0, or if the setup-2 never-cut runs are not all trained by 11/25:
- setup 2 is abandoned, and its adapters, records and DEV outputs go to an appendix;
- setup 1 stays confirmatory without row 3;
- strict = 0 and the tie are reported as limitations;
- row 6 then uses the setup-1 c values (k1120-dev, k1121-dev).

### Row 6 · k rule: measured cost per sample

**What changed**
- H(k) = Σ over core and control checkpoints of 500 × k × c (§5.7, L650–652).
- c(run) is the measured Kaggle quota hours per sample on DEV under row 3, with q = 1 and model load included as in L652.
  - c(run) = Σ over the run's invocations of (last part end − first part start) ÷ 3,600, divided by the number of outputs written.
  - An invocation is the parts of a run in one session that start within 5 minutes of each other, on DEV, with status ok. Only records that ran with the manifest's bias count, so setup-1 sessions cannot set k (except for row 5's exit). A failed or killed invocation wrote nothing and is left out. Two session files with the same id are refused.
  - B0 and B0z use their own c from P1.
  - Every student uses N1k-s0's c from P1, at k = 1 alone if the P1 guard stopped there.
- The budget stays 72 h (0.6 × 120; decisions.md, 2026-11-20). If Emily's meter shows less than 30 h, the budget stays as fixed there, and the shortfall is handled by §9.4.
- "Same k everywhere" stands.
- **If no k ∈ {8, 4, 2, 1} gives H(k) ≤ 72 h:**
  - k = 1;
  - §9.4 steps 2–5 are applied in order, recomputing H(1) over the remaining core and control checkpoints after each step, until H(1) ≤ 72 h;
  - if H(1) still exceeds 72 h after step 5, step 7 (MATH-250) applies;
  - each cut is its own row, with the c values, their session ids and a timestamp, logged before the first MATH-500 session (L1030).
- **Afterwards:**
  - the L656 recompute after N1k-s0's first MATH-500 generation still applies, and can only lower k. It also catches any effect of row 8's smaller shards;
  - R (271.66 tok/s, `k1121-r`) stays as a record;
  - under row 5, c comes from row 5's DEV session.

**Why**
- R was measured on forced-length base outputs without the bias.
- The as-written rule would give k = 4. With L̄ = 2,215 (the mean N1k target length, which R was measured with), it predicts 1.13 h per student per unit of k, so H(4) = 48.7 h and H(8) = 97.3 h.
- Measured setup-1 costs on DEV:
  - N1k-s0: 0.0306 h per sample (`k1121-dev`, 2026-11-21 06:03:46–12:10:47Z);
  - B0: 0.0022 (`k1120-dev`, 2026-11-20, a span of 1,582 s for 200 outputs);
  - B0z: 0.0025 (`k1120-dev`, a span of 1,831 s for 200 outputs).

  That is 15.3 h per student per unit of k, about 13× the prediction. At those costs H(1) ≈ 155 h.
- For all ten students plus B0 and B0z to fit, the student c must be at most about 0.0139 h per sample for k = 1, 0.0067 for k = 2 and 0.0031 for k = 4.
- "Before any student exists" (L651) no longer holds literally, because N1k-s0 exists on DEV. Measured cost per sample is the quantity L656 already uses.

### Row 7 · Ref is generated after the students

**What changed**
- Gate 1b (g) (L1004) and L1007 are relaxed for Ref only. Students may be generated on MATH-500 once B0, B0z and B0m are generated and gate 2 has passed, before Ref is generated.
- Ref is generated after every core and control run, and before any bonus run. If quota runs out, Ref runs after the 2026-12-05 00:00Z refresh and before the 12/9 draft.
- The session anchors stay. k is still needed before B0's first MATH-500 generation (L648, L924).

**Why** (compute numbers read on 2026-11-22 at 03:41Z and 03:45Z, before the pilot)
- Ref measured 0.0659 quota h per sample on DEV (`k1121-dev`: 50 outputs; the longer part took 11,865 s). At k = 1 on MATH-500 that is about 33 h.
- Quota left before 11/27 19:00 ET:
  - Yihan: 18.55 h (`kaggle quota`, read 2026-11-22 03:45Z: used 11.45 h, remaining 18.55 h, next refresh 2026-11-28 00:00Z);
  - Emily: 30.00 h (`kaggle quota` on account `emilylzy`, read 2026-11-22 03:41Z: used 0.00 h, remaining 30.00 h, next refresh 2026-11-28 00:00Z).
- At 2026-11-21 21:52Z, with 48.55 h left in total:
  - Ref first leaves about 15.5 h. After B0, B0z, B0m and the anchors, that is less than one student at the setup-1 rate (15.3 h).
  - Students first fit about three at k = 1.
- Ref is in no contrast and may be scored at any time (L930). The single scoring pass needs only the core and control runs (L929).

### Row 8 · Shard size and deadline guard

**What changed**
- `run_session.py` passes `--shard-size 10` to `generate.py` for every group, so a shard is 10 problems × k samples per GPU.
- **Deadline guard.**
  - The notebook's first cell writes the version start time, and `run_session.py` passes it to `generate.py`.
  - A run starts a new shard only if (time since version start) + 1.25 × max(longest shard of this run so far in this version, its reference per-output time × the outputs in the shard) ≤ 11.5 h.
  - Reference per-output times (wall seconds per output per GPU, from the P1 records): students use N1k-s0's; B0 and B0z their own; B0m and the anchors use B0's; Ref uses `k1121-dev`'s (300–475 s).
- Rows, seeds and resume are unchanged.
- L699 already notes that batch composition is not invariant on T4; a smaller shard adds one more such difference.
- This is a harness change made for compute, not for a checklist or DEV-test defect (L703). It applies to both accounts.

**Why (compute)**
- A version stops at 12 h (`eval/kaggle/README.md`), and rows are saved per finished shard, so the shard in flight is lost.
- At setup-1 rates:
  - N1k-s0 takes 192–220 s per output per GPU (`k1121-dev`: 19,210 s and 22,000 s for 100 outputs each). A 50 × 4 shard needs 10.7–12.2 h, so after install, the anchor and engine load it cannot reliably finish inside a 12 h version.
  - Ref takes 300–475 s per output. A 50-problem shard needs 4.1–6.6 h, and up to that much is lost in each version.
- Whether `/kaggle/working` survives a version stopped at 12 h is UNVERIFIED.

### Rows 9–13 · The five §9.4 cuts given by row 6

**What changed.** Five trained runs are cut: N100-d1, N300-s1, N3k-s0, H1k-s0 and E1-s0. They are not generated on MATH-500 and enter no contrast. k = 1 for every checkpoint, on all 500 problems. The k output itself is in decisions.md (2026-11-22, "Row 3 adopted").

**The numbers** (`python eval/k_rule.py choose-measured --budget-hours 120 --session results/sessions/k1122-row3.json --session results/sessions/k1122-row3b.json`, computed on 2026-11-23 at 01:23:42Z and recomputed with the same output at 03:31Z; output in `results/summary/row3/k1122-row3b.k-measured.json`)
- c, in Kaggle quota hours per sample on DEV first 50 under row 3, with q = 1:

| Run | Invocations (session; span; outputs) | c |
|---|---|---|
| B0 | `k1122-row3`; 2,225 s; 200 | 0.003090 |
| B0z | `k1122-row3`; 2,586 s; 200 | 0.003592 |
| N1k-s0, used for every student | `k1122-row3`; 6,049 s; 50 (k = 1), and `k1122-row3b`; 12,075 s; 150 (samples 1–3) | 0.025172 |

- Budget: 0.6 × 120 = 72 h (decisions.md, 2026-11-20).
- H(k) over B0, B0z and the ten students: H(8) = 1,033.62 h, H(4) = 516.81 h, H(2) = 258.40 h, H(1) = 129.20 h. No k fits, so k = 1 and §9.4 steps 2–5 apply in order.
- At k = 1 a student costs 500 × 0.025172 = 12.59 h, B0 1.55 h and B0z 1.80 h.

| Row | §9.4 step | Run cut | H(1) before | H(1) after |
|---|---|---|---|---|
| 9 | 2 | N100-d1 | 129.20 h | 116.62 h |
| 10 | 3 | N300-s1 | 116.62 h | 104.03 h |
| 11 | 4 | N3k-s0 | 104.03 h | 91.44 h |
| 12 | 4 | H1k-s0 | 91.44 h | 78.86 h |
| 13 | 5 | E1-s0 | 78.86 h | 66.27 h |

- The rule stops at the first step with H(1) ≤ 72 h, which is step 5. Step 7 (MATH-250) is not applied.
- With four cuts the students' c would have had to be at most 0.02289; with none, at most 0.01373.

**What is left on MATH-500:** B0, B0z, N100-s0, N100-s1, N300-s0, N1k-s0 and C1k-s0 at k = 1 (H(1) = 66.27 h), plus B0m and Ref from the 40% reserve. These are the never-cut runs of L1028 and B0z.

**Consequences, as the protocol states them**
- Row 9: P1 is labelled "single data draw" (L840, L1034).
- Row 10: D(N300-s1, N300-s0) is not reported (L838). σ̂²_seed has 1 df (L843). P3's seed condition uses N100-s1 alone, and P3 is labelled "single seed at N300" (L873).
- Row 11: the amount curve ends at N1k, and the report says so (L1037, change 23).
- Row 12: there is no failed-problem comparison, and the report says so (L1038, change 25). H1k's list exists (`data/train/H1k.jsonl` in hashes.json) and the run was trained (row 1), so this is a cut under L1039, not the "no list" case of L1040.
- Row 13: P4 enters Holm with p = 1 and is reported as not tested (L805, L1041).
- Gate 3 (L1023) names N300 "both seeds" and E1. With rows 10 and 13 it cannot pass as written; L1024 already says that a failed gate 3 leads to these cuts and then to the single scoring pass.

**Why:** compute only (L1030). No output of any run was scored to decide this, and no MATH-500 output exists. The cut runs' adapters, training records and T_C values (commit `77e13c2`) are kept.

**Afterwards**
- The L656 recompute after N1k-s0's first MATH-500 generation still applies (row 6). k cannot go below 1, so if H(1) over the seven remaining checkpoints then exceeds 72 h, step 7 (MATH-250) applies.
- Row 6 applies steps 2–5. Step 1 (the bonus runs and the §6.3 DEV sensitivity runs) is not part of H: those runs are paid from the 40% reserve. These rows do not decide them. §9.4 does put them before step 2 in the cut order.

**Runs affected:** the five cut runs, and through them P1's label, σ̂²_seed, P3's label and P4. **Re-run?** No.

### Row 14 · A third Kaggle account; three cut runs restored (confirmed by both; the TA question is open)

**Status.** Proposed by Emily, not in force. Yihan confirms or rejects it in this file. It can take effect only before the first MATH-500 generation of any student, so that no student output exists when the run list changes.
- Yihan confirmed it on 2026-11-23 at 00:25 ET (05:25Z). No student had been generated on MATH-500 at that time.
- In force from the banner entry of 2026-11-23 (TA condition dropped by both).

**What changes**
- §9.2 says each of us evaluates under our own Kaggle account. A third account, `miumiuxia`, is added. Its owner runs every session on it himself, in his own browser and with his own credentials. Neither of us logs into it, and its API token is never shared. This keeps the account within Kaggle's one-person-one-account terms.
- Its sessions are identical to ours: the same kernel, the same `bc3705-code` version (the commit in force), `bc3705-data`, the adapters shared to it as Viewer, T4 ×2, `vllm==0.33.0`. Every session record already carries the code commit, the engine and the GPU; the account name is added to its entry in decisions.md, and its quota use is logged like ours (§9.2).
- Its outputs are handed to Yihan before gate 3 and scored in the single pass (§8), like every other output.

**The numbers** (c and costs from row 6, unchanged)
- Quota: 30.00 h available of 30 h on `miumiuxia` on 2026-11-22 (read by its owner), plus the 2026-11-28 refresh. With the two existing accounts: 3 × 30 h × 2 = 180 h. The 2026-11-28 hours of all three accounts can only be used between 11/27 19:00 ET and gate 3, as in the 2026-11-20 entry.
- Budget for H: 0.6 × 180 = 108 h. The 40% reserve becomes 72 h.
- Restored in the reverse of the §9.4 order:

| Row reversed | Run restored | H(1) after |
|---|---|---|
| (rows 9–13 in force) | – | 66.27 h |
| 13 | E1-s0 | 78.86 h |
| 12 | H1k-s0 | 91.44 h |
| 11 | N3k-s0 | 104.03 h |
| 10 | N300-s1 would need | 116.62 h > 108 h, so it stays cut |

**Consequences**
- Rows 11, 12 and 13 are withdrawn; rows 9 and 10 stand. P4 is tested again (L805). The amount curve reaches N3k (descriptive, change 23), and the failed-problem comparison D(H1k-s0, N1k-s0) is reported (descriptive, change 25), with the caveats in decisions.md 2026-11-19.
- Generated on MATH-500 at k = 1: B0, B0z, N100-s0, N100-s1, N300-s0, N1k-s0, C1k-s0, E1-s0, H1k-s0 and N3k-s0, plus B0m and Ref from the reserve. The §9.5 order is unchanged: N1k-s0 first.
- The L656 recompute after N1k-s0's first MATH-500 generation still applies, now against 108 h. If H(1) over the ten checkpoints then exceeds 108 h, §9.4 is applied again from step 4 (N3k-s0 first), before any lower step.
- The course report states that a third person supplied Kaggle quota and ran sessions, and did nothing else (design, code, analysis, writing).

**Why:** compute only (L1030). No MATH-500 output exists and no score was looked at.

**Account split** (added by Yihan on 2026-11-23, with the confirmation; replaced by row 15's four-account split when row 15 takes effect)

| Account | Until the refresh of 2026-11-28 00:00Z | From the refresh to gate 3 (11/29) |
|---|---|---|
| `justaboringname` (Yihan) | `k1123-b0`: B0, B0z and B0m, pushed 2026-11-23 04:54:56Z with 11.51 h left on the account | N100-s1, then N3k-s0 |
| `emilylzy` (Emily) | N1k-s0, then C1k-s0 | E1-s0 |
| `miumiuxia` (its owner) | N300-s0, then N100-s0 | H1k-s0 |

- At the row-6 cost a student takes 12.59 quota h, so two students fit in one account's 30 h. Every MATH-500 session also generates its anchor (§5.9).
- **Order.** N1k-s0 is the first student (§9.5). No other student starts before N1k-s0's first MATH-500 version has ended without exit code 3 (the §5.8 token-id rule), and before the L656 recompute against 108 h. After that, a run starts only when every run before it in the §9.5 order has started.
- If the recompute cuts runs again (N3k-s0 first), their slots are dropped and the others keep their accounts.
- Ref and the §5.9 byte-identity re-run are not assigned here. They use the reserve after the core and control runs (row 7).
- `bc3705-code` and `bc3705-data` are private datasets of `justaboringname`. They are shared as Viewer with the account that runs a session, like the adapters.

**Open before it takes effect**
- ~~Yihan's confirmation, and the account split (which checkpoints run on which account).~~ Done on 2026-11-23 at 00:25 ET.
- ~~Whether the course allows quota from outside the team (Emily asks the TA).~~ (dropped on 2026-11-23 by Emily and Yihan without asking the TA; see the banner)

**Runs affected:** E1-s0, H1k-s0, N3k-s0; P4. **Re-run?** No.

### Row 15 · A fourth Kaggle account; the last two cut runs restored (confirmed by both; the TA question is open)

**Status.** Proposed by Emily, not in force. It needs Yihan's confirmation here and the TA's answer on outside quota (the question of row 14, asked for both extra accounts). It builds on row 14 and changes nothing in it except the budget, the two rows it reverses and the account split.
- Yihan confirmed it on 2026-11-23 at 23:13 ET (2026-11-24 04:13Z). No student had been generated on MATH-500 at that time.
- In force from the banner entry of 2026-11-23 (TA condition dropped by both).

**What changes**
- A fourth account, `zoe309`, is added under the same terms as `miumiuxia` in row 14: its owner runs every session on it, in their own browser and with their own credentials; neither of us logs into it, and its API token is never shared. Sessions are identical to ours (same kernel, `bc3705-code` version, `bc3705-data`, adapters shared as Viewer, T4 ×2, `vllm==0.33.0`), and its quota use is logged.
- Its outputs are handed to Yihan before gate 3 and scored in the single pass (§8).

**The numbers** (c and costs from row 6, unchanged)
- Quota: the owner's GPU accelerator dialog read "30 hours remaining" of 30 on 2026-11-23. With the other three accounts: 4 × 30 h × 2 = 240 h. As in row 14, the 2026-11-28 hours can only be used between 11/27 19:00 ET and gate 3.
- Budget for H: 0.6 × 240 = 144 h. The 40% reserve becomes 96 h.

| Row reversed | Run restored | H(1) after |
|---|---|---|
| (rows 9–13 and 14 in force) | – | 104.03 h |
| 10 | N300-s1 | 116.62 h |
| 9 | N100-d1 | 129.20 h ≤ 144 h |

- Recomputed for the confirmation on 2026-11-24 at 04:08Z: `python eval/k_rule.py choose-measured --budget-hours 240` with the sessions `k1122-row3` and `k1122-row3b` gives a limit of 144.0 h, H(1) = 129.20 h over B0, B0z and the ten students, k = 1 and no cut.

**Account split** (set by Yihan on 2026-11-23 with the confirmation; it replaces row 14's split and the one proposed with this row)

| Account | Until the refresh of 2026-11-28 00:00Z | From the refresh to gate 3 (11/29) |
|---|---|---|
| `justaboringname` (Yihan) | `k1123-b0` (B0, B0z and B0m; done). 6.59 h are left, less than one student | N3k-s0 |
| `emilylzy` (Emily) | N1k-s0, then C1k-s0 | N300-s1 |
| `miumiuxia` (its owner) | N300-s0, then N100-s1 | H1k-s0 |
| `zoe309` (its owner) | N100-s0, then E1-s0 | N100-d1 |

- **Why the proposed split is changed.** It gave `zoe309` N300-s1 and N100-d1 before the refresh and left the other accounts as in row 14. Those are runs 9 and 10 of the §9.5 order, and row 14's order rule lets a run start only when every run before it has started. Runs 5–8 (N100-s1, E1-s0, H1k-s0, N3k-s0) were all placed after the refresh, N3k-s0 as the second run on `justaboringname`. So `zoe309` could not have started before N3k-s0 did, about one student after 11/27 19:00 ET, and its 30 pre-refresh hours would have gone unused.
- **This split follows the §9.5 order.** Runs 1–6 (the five never-cut runs and E1-s0) take the six pre-refresh slots. Runs 7–10 (H1k-s0, N3k-s0, N300-s1, N100-d1) run after the refresh, one per account, so all four can start when the refresh arrives, in that order.
- Before the refresh, N300-s0 and N100-s0 start on the two outside accounts once C1k-s0 has started. N100-s1 and E1-s0 follow on them, in that order.
- Changed against row 14: N100-s1 moves from `justaboringname` (after the refresh) to `miumiuxia` (before it), N100-s0 from `miumiuxia` to `zoe309`, and E1-s0 from `emilylzy` (after the refresh) to `zoe309` (before it). N1k-s0, C1k-s0, N300-s0, H1k-s0 and N3k-s0 keep their accounts.
- **Order.** Row 14's rule is unchanged. N1k-s0 is the first student (§9.5). No other student starts before N1k-s0's first MATH-500 version has ended without exit code 3 and before the L656 recompute, now against 144 h. After that, a run starts only when every run before it in the §9.5 order has started.
- **Quota.** Two students take 25.17 quota h of an account's 30 h before the refresh; every MATH-500 session also generates its anchor (§5.9). After the refresh each account carries one student (12.59 h). That leaves about 17.4 h per account for Ref (about 33 h, row 7) and the §5.9 byte-identity re-run, which are not assigned here.
- **If a pre-refresh run is not finished by the refresh**, it takes a post-refresh slot on an account that still has 12.59 h free, ahead of Ref. Each account has room for one such run. Runs are cut only by §9.4, each as its own row.
- If the recompute cuts runs again (N100-d1 first), their slots are dropped and the others keep their accounts.
- If row 14 takes effect and row 15 does not, row 14's split stands.
- `bc3705-code`, `bc3705-data` and the adapters are shared as Viewer with the account that runs a session, as in row 14.

**Consequences**
- Rows 9 and 10 are withdrawn. P1 is no longer labelled "single data draw" and P3 no longer "single seed at N300". D(N300-s1, N300-s0) is reported and σ̂²_seed has its planned degrees of freedom.
- The L656 recompute now runs against 144 h. If H(1) over B0, B0z and the ten students then exceeds 144 h, §9.4 is applied again from step 2 (N100-d1 first), before any lower step.
- The course report states that two people outside the team supplied Kaggle quota and ran sessions, and did nothing else.

**Why:** compute only (L1030). No student output exists and no student score was looked at. Only B0m has been scored (gate 1b), and it is in no contrast.

**Open before it takes effect**
- ~~Yihan's confirmation, and his view of the split.~~ Done on 2026-11-23 at 23:13 ET.
- ~~The TA's answer on outside quota, for both `miumiuxia` and `zoe309`.~~ (dropped on 2026-11-23 by Emily and Yihan without asking the TA; see the banner)
- Not part of this row, but every student slot above waits for it: the gate-2 entry that row 1 calls for is not in decisions.md yet, and no trained checkpoint is generated on MATH-500 before gate 2 is passed (L1020).

**Runs affected:** N300-s1, N100-d1; P1's and P3's labels; σ̂²_seed. **Re-run?** No.

### Row 16 · N300-s1 started before N3k-s0 was confirmed started (record, confirmed by both)

**What happened.** Row 14's order rule (kept by row 15) lets a run start only when every run before it in the §9.5 order has started. N300-s1 is run 9; H1k-s0 (run 7) had started on `miumiuxia` by the owner's report, but N3k-s0 (run 8, `justaboringname`) was not confirmed started when Emily's kernel `emilylzy/bc3705-n300-s1-v1` was pushed at 2026-11-28 02:58:54Z (quota 0.00 h used of 30 after the 11/28 refresh).

**Why it does not matter for any decision.** The rule exists so that a late §9.4 cut removes the last runs first. After the L656 recompute, H(1) = 95.99 h over B0, B0z and the ten students, against the 144 h limit of row 15, so no cut can be triggered; all ten students are generated whatever the start order. No MATH-500 output has been scored.

**Runs affected:** N300-s1 (start order only). **Re-run?** No.

### Row 17 · H1k-s0 and N100-d1 run on `emilylzy` instead of the outside accounts (record, confirmed by both)

**What happened.** Under row 15's split, H1k-s0 (`miumiuxia`) and N100-d1 (`zoe309`) were to run after the 11/28 refresh. Each owner pushed a first version at about 2026-11-28 03:00Z; both ended within minutes with a Python error raised before any code ran (`SyntaxError` at line 136 on `zoe309`, `IndentationError` at line 265 on `miumiuxia`: the cell held more than the 132-line script). No rows were written, and the versions were not re-run. On 2026-11-29 (gate 3), Emily had both runs pushed on her own account by CLI.

**What is unchanged.** The kernel is `eval/kaggle/student_math500.py` at `db3a63c` with only `RUN` set, the same inputs (`bc3705-code`, `bc3705-data`, the run's adapter), T4 ×2, k = 1, shards of 10 with the deadline guard. Only the account differs, and every session record names its kernel.

**Quota.** `emilylzy`: 9.77 h used of 30 before both pushes (after N300-s1). Two students at about 9.3–10.4 h each fit in the 20.23 h left, but with little margin; if the quota runs out, the unfinished run resumes with `VERSION = 2` on another account.

**Runs affected:** H1k-s0, N100-d1 (account only). **Re-run?** No.

### Row 18 · N3k-s0 on `zoe309`, and the scoring pass waits for it (confirmed by both)

**What happened.** Under row 15, N3k-s0 was to run on `justaboringname` after the 11/28 refresh. Yihan's account could not start Kaggle sessions, so by gate 3 (11/29) N3k-s0 had not been generated. The other nine students were all generated by 2026-11-30 04:20Z (H1k-s0 last).

**What changes.**
- N3k-s0 runs on `zoe309`, by its owner, with `eval/kaggle/student_math500.py` at `db3a63c` and only `RUN` set; inputs `bc3705-code`, `bc3705-data` and `emilylzy/bc3705-adapter-n3k-s0` (shared as Viewer with `zoe309` and `miumiuxia` on 2026-11-30). Quota before: 29h59m available of 30 h.
- §9.4 step 4 would cut N3k-s0 because it misses gate 3. Instead, the single scoring pass is held until N3k-s0 is generated (about half a day). If it fails or cannot finish, it is cut under §9.4 step 4 after all, and the report says the amount curve ends at N1k (change 23).

**Why this is safe.** No student output has been scored (only B0m, at gate 1b). N3k-s0 is descriptive: no prediction, not in the Holm family, not on the P3 grid. Gate 3's criteria for the confirmatory runs are met.

**Runs affected:** N3k-s0; the date of the single scoring pass. **Re-run?** No.

### Row 19 · §9.4 step 1: the bonus runs and the §6.3 DEV sensitivity runs are cut (logged by Yihan before the single scoring pass; confirmed by Emily on 2026-12-10)

**What the rule says.** L1030: a cut is "logged in `docs/deviations.md` with those numbers and a timestamp before any trained checkpoint is scored". Step 1 of the cut order (L1033) is "the bonus runs: the 1.7B runs, S1k, N1k-ep1 and -ep2, GSM8K, and the DEV marker-sensitivity runs (§6.3)". Rows 9–13 applied steps 2–5 and said of step 1: "These rows do not decide them." Rows 14 and 15 withdrew rows 9–13 and did not mention step 1. So step 1 was still open, and the single scoring pass is the next step.

**State at this commit.** No step-1 run has been generated, on MATH-500 or on DEV, and none is scored.
- N1k-ep1, N1k-ep2: the two checkpoints exist (`epoch_sha256` in `configs/runs/N1k-s0.yaml`). They were never generated.
- S1k-s0: its config exists, but it was never trained (no `results/runs/S1k-s0.json`).
- Q17-N300, Q17-N1k: Qwen3-1.7B-Base was never pinned (§3.1 L209; §12 L1198), no run was trained, and the eval code does not support the runs (INTERFACES reading 19).
- GSM8K-*: not supported by the eval code (INTERFACES reading 19: it needs a third dataset).
- DEV sensitivity runs (§6.3 L755, "every core checkpoint is therefore also generated on DEV at k = 1"): none was generated. The DEV outputs that exist come from the week-1 checks (`results/raw/dev/`) and the row-4 pilot (`results/raw/row3/`, `results/raw/row3b/`).

**What they would cost.**
- Measured rates. On MATH-500 at k = 1 a student costs 0.018529 quota h per sample, so 9.26 h per run (N1k-s0, decisions.md 2026-11-24); the last four student versions took 8.72–10.67 h each (decisions.md 2026-11-30). On DEV under row 3 a student costs 0.025172 quota h per sample and B0 0.003090 (row 6).
- N1k-ep1 and N1k-ep2: 2 × 9.26 h ≈ 18.5 h, one version each.
- S1k-s0: training first on the lab 3060, which uses no Kaggle quota (§9.1 gives ≈ 6.5M tokens and guesses 4–7 h; at the measured 762 tokens/s it is about 2.4 h), then ≈ 9.3 h of generation.
- DEV sensitivity runs: 200 × 0.025172 ≈ 5.0 h for each trained core checkpoint (N100-s0, N300-s0, N1k-s0, C1k-s0), plus B0 again under the bias (row 3; ≈ 0.6 h): ≈ 20.8 h.
- Together about 49 quota h, in eight or more further versions of up to 12 h. This leaves out Q17 and GSM8K, which would first need a pin, two training runs and eval code.
- Owed first from the same reserve, and not in the cut order: Ref (≈ 33 quota h, row 7) and the §5.9 re-run (≈ 1.9 h and its anchor).
- Quota on 2026-12-03 at 03:06Z; the next refresh is 2026-12-05 00:00Z.
  - `justaboringname`: 29.88 h left (`kaggle quota`). Its batch GPU versions did not start on 11/28–11/30 (row 18); this has not been tested again.
  - `emilylzy`: about 0.8 h left. `zoe309`: about 20.1 h left. Both are inferred from the version logs and rows 17–18; there is no meter reading.
  - `miumiuxia`: about 30 h, no reading.
- Calendar: the draft is due 12/9 (row 7) and the report 12/14. Before the refresh the three accounts that can start batch versions hold about 51 h, and Ref and the re-run take about 35 h of that. After the refresh the quota would be there, but the step-1 runs would be eight or more versions, started and recorded by hand after Ref, in the four days before the draft.

**Decision.** All of step 1 is cut. It is decided on the numbers and the calendar above, and before any output of a trained checkpoint was scored: only B0m has been scored (gate 1b). The score-free health numbers that §8 allows (lengths, hit-limit rates, quota hours) had been looked at for all ten students; they are in decisions.md.

**Consequences for the report.**
- No training-dynamics points (§7.9 L882). §10's mitigation for "too few steps at small N" ("The N1k-ep1/ep2 points give dynamics", L1076) is not available.
- No structure control. If C1k ≈ B0, it is read as "content or coherence matters" (L1082), and S1k cannot separate the two.
- One student size and one benchmark: no 1.7B runs (L1084 stays a limitation) and no GSM8K.
- No DEV crossing points (§6.3 L755; §7.9 L892). The P3 markers are rescaled against teacher levels from the N1k training targets only. The report states §6.3's caveat: the students' markers come from MATH-500, a different distribution, so a student that copies the teacher exactly can still land at m′ ≠ 1. Row 3's item on regenerating B0 on DEV for these runs (L201 of this file) no longer applies.
- P1–P5, the Holm family and the P3 grid are unchanged: no cut run is in a contrast (§7.9; the registry lists them as bonus, and §6.3 reports the DEV crossings "next to" the MATH-500 ones).
- Not cut and still owed: Ref and Ref@8k (row 7) and the §5.9 byte-identity re-run. The bonus pass (§8) still scores a re-run and session anchors generated after the single pass.

**Why now.** Row 18's hold ended when N3k-s0 was generated (decisions.md 2026-11-30), so the single scoring pass comes next. Logged after it, this cut could not meet L1030.

**Emily.** Not confirmed yet. The scoring pass is not held for her answer, so she will confirm or reject with scores already known. If she wants one of these runs kept, that is a new row.

**Runs affected:** N1k-ep1, N1k-ep2, S1k-s0, Q17-N300, Q17-N1k, GSM8K-*, the §6.3 DEV sensitivity runs. **Re-run?** No.

**Confirmed by Emily on 2026-12-10 at 19:16Z** (banner above), as written. She confirmed it in a Claude Code session ("确定deviation"); Claude typed this line.

### Row 20 · An exploratory follow-up: a maximum thinking budget for the students (proposed by Yihan; confirmed by Emily on 2026-12-04)

**What is proposed.** The plan in `docs/followup-budget-forcing.md` (draft, commit `1e03d0e`), in short:
- **The rule.** For a student run R, a budget B and a problem, take R's single-pass output (sample 0). If it is longer than B tokens and token 151668 (`</think>`) is not among its first B tokens, it is forced: the request is the original prompt, the first B output tokens and the close sequence `[198, 151668, 271]`, and the same model and adapter generate the rest with R's §5.3 settings, seed 0 and the deviation-3 bias. `max_tokens` is 8,192 − B − 3, so the whole output stays within R's cap. Every other output is kept unchanged.
- **The budgets.** B = 4,096 for all ten students. B = 2,048 and B = 1,024 for N100-s0, N300-s0 and N1k-s0. That is 16 derived runs, named `<R>@bf<B>`. B0, B0z and B0m are not changed.
- **Scoring and statistics.** The derived runs and the anchors of their sessions are scored in the existing bonus pass (§8). `analysis/budget_forcing.py` reports them; `analysis/stats.py` and the committed `results/summary/stats.*` are not used for them.
- **Not included.** s1's "Wait" extension, and any new training.

**Why.** After the pass, the score rows show that 40–73 of each student's 500 outputs reach the cap (38–71 of them without `</think>`). Their accuracy is 0 except one output of N100-s0, while B0 scores 8–19 correct on those same problems (`results/summary/budget_forcing.md`, columns "fell back" and "B0 correct on them"; decisions.md, 2026-12-02, column "Hit the cap").

**What this row admits.**
- **It is post hoc.** The idea, the rule and the budgets were chosen after MATH-500 scores were seen, and because of them. B = 4,096 has a reason that does not depend on the scores (the 4,096-token cap of the training examples), but the decision to look for a remedy does not.
- **It cannot support P1–P5.** Every verdict of the single pass stands as recorded. The derived runs are in no Holm family. Their contrasts are reported unadjusted and labelled "exploratory, post hoc".
- **The cascade was computed first.** `results/summary/budget_forcing.md` (commit `9f4dd3e`, 2026-12-03 05:20Z) holds a second reference that needs no generation: the student's score where its output stopped by itself, else B0's. It was computed, seen and pushed before this row.
- **Row 19 cut the pre-registered bonus runs for compute and calendar, and this row adds other runs.** The follow-up is estimated at 19–22 quota hours, less than half of what the cut runs needed (about 49 h), and it has no training. It still spends quota that could have paid for N1k-ep1 and N1k-ep2. The report says so.
- **Departures from §5** that the plan's §3 lists: the cut is mid-thought; the continuation is a new request with seed 0; kept outputs are copies graded again under a new run id (the analysis stops if a copy scores differently); the strict variant and the think-closure rate lose their meaning for derived runs; their style markers are not used for P3.

**Gates (all in the code; `eval/budget_force.py` refuses MATH-500 generation otherwise).**
1. This row confirmed by Emily.
2. A dated predictions file `predictions/<date>-budget-forcing.md`, written by Emily and Yihan and committed before any MATH-500 forced output.
3. The DEV mechanics pilot of the plan's §6 passed: N1k-s0 on the 50 DEV problems of session `k1122-row3`, three budgets, tests M1–M5, the three check records committed. The pilot scores nothing and tunes nothing.
4. The existing guards: real engine only, the pre-registration commit `2a81e0e` on every row, the adopted deviation-3 manifest, the adapter's sha256, the §5.3 parity record, and each session's anchor first (§5.9).

**Changed by Yihan on 2026-12-03 at 02:23 ET (2026-12-03 07:23Z), before any forced output existed: the DEV pilot runs before Emily's confirmation.**
- As proposed (commit `104a486`), this row could take effect only if Emily confirmed it before any forced output was generated, on DEV or on MATH-500. The condition now covers MATH-500 only.
- Why: to learn early whether the mechanics work and whether the account `justaboringname` can run the sessions. Its batch GPU sessions did not start on 11/28–11/30 (row 18). A GPU probe on it started within seconds on 2026-12-03 at 07:18Z.
- What does not change: the rule and the budgets are those of commit `104a486`. The pilot scores nothing and tunes nothing (gate 3). Gates 1, 2 and 4 still close MATH-500, in the code as well.
- Emily has not agreed to this change either. If she does not confirm the row, the pilot's outputs are used for nothing.

**Changed again by Yihan on 2026-12-03 at 05:06 ET (2026-12-03 10:06Z), before any forced output existed on MATH-500: MATH-500 generation starts before Emily's confirmation.**
- What changes: as of commit `0edab38`, the row could take effect only if Emily confirmed it before any forced output was generated on MATH-500, and gate 1 kept MATH-500 closed until then. Yihan now starts the generation of the 16 derived runs on the account `justaboringname` and assumes that Emily will agree. His instruction to Claude was "你先默认他同意" (assume for now that she agrees). The row is still a proposal, and it still takes effect only when Emily confirms it here.
- Why: the unused GPU quota of `justaboringname` (27.37 h) expires on 2026-12-05 at 00:00Z, and Yihan says there is not enough time otherwise. The DEV pilot passed on 2026-12-03. It also showed that the runs cost more than estimated: about 34 quota hours at the pilot's rate (decisions.md, 2026-12-03).
- Gate 2 as it is met: `predictions/2026-12-03-budget-forcing.md` holds Yihan's prediction only. It is one sentence in his words, typed by Claude, and it names no contrast and no decision rule. Emily did not write it and has not seen it. It is committed with this change, before any forced output on MATH-500.
- What does not change: the rule, the budgets and the 16 runs are those of commit `104a486`. Gate 3 is met (the pilot's three check records, commit `3eea76a`). Gate 4 stands, and each session generates its anchor first. This change covers generation only. Nothing is scored under it.
- What this adds to "What this row admits": at about 34 quota hours the follow-up is about two thirds of what the cut bonus runs needed (about 49 h), not "less than half".
- Emily has not agreed to this change either. If she does not confirm the row, the outputs of the derived runs are used for nothing.

**Added by Yihan on 2026-12-03 at 14:06 ET (2026-12-03 19:06Z): the measured cost, and which accounts run the sessions.**
- What was measured: the first MATH-500 session (`k1203-bf-n100-s1-v1`) took 257 s per forced output, twice the DEV pilot's time. At that rate the 16 runs need at least 68 quota hours (decisions.md, 2026-12-03, the MATH-500 entry).
  - Corrected on 2026-12-03 at 14:10 ET (19:10Z): the estimate was too high. The second session (`k1203-bf-n1k-s0-v1`) took about 160 s per forced output and finished N1k-s0's three budgets in one version. With both rates the follow-up comes to about 45 to 62 quota hours (decisions.md, 2026-12-03, the N1k-s0 entry). So "costs more than the cut runs" below should read "costs about as much as the cut runs, or more".
- What this corrects: the sentence above, "about two thirds of what the cut bonus runs needed", is wrong. The follow-up costs more than the cut runs (about 49 h). Row 19 cut the bonus runs for compute and calendar. This row now spends more quota than that cut saved.
- What Yihan decided: all 16 runs stay. Claude had proposed dropping B = 2,048 and B = 1,024 for N300-s0 and N100-s0; Yihan's answer was "没关系，她那边额度够的，她说可以跑" (never mind, her side has enough quota, and she says it can run).
- Accounts: `justaboringname` runs N1k-s0, N100-s1 (done), N100-d1, C1k-s0 and E1-s0. Emily's side runs N300-s0, N100-s0, N300-s1, N3k-s0 and H1k-s0, on `emilylzy`, `miumiuxia` or `zoe309`, each session by its account's owner. The source rows for every session are the private dataset `justaboringname/bc3705-out-students`, shared as Viewer with those three accounts on 2026-12-03 at 19:06Z.
  - Changed by Yihan on 2026-12-03 at 14:25 ET (19:25Z): "你先把我能跑的都跑完，然后再发给她" (first run everything my account can run, then send it to her). `justaboringname` goes on after E1-s0 with N300-s1, N3k-s0 and H1k-s0, as far as its quota reaches before 2026-12-05 00:00Z. Emily's side gets what is left then. No session has started on Emily's side, and Yihan has not sent her the list. [Wrong from 19:35Z on, and never checked: Claude cannot see her accounts. See the addition of 2026-12-03 at 20:21 ET (2026-12-04 01:21Z) below.]
- What does not change: the rule, the budgets, the 16 runs, the gates and the code commit (`dca6d22` as the `bc3705-code` input). Nothing is scored.
- Emily's statement above is Yihan's report of what she said, typed by Claude. It is not her confirmation of this row or of row 19. She has not written anything here.

**Added by Yihan on 2026-12-03 at 20:21 ET (2026-12-04 01:21Z): N300-s1 and N3k-s0 were generated twice; which copy is the derived run, and what happens to the other.**
- What happened:
  - The 19:06Z addition above put N300-s1 and N3k-s0 on Emily's side. It was on GitHub from 19:06Z (commit `8842556`). The 19:25Z change moved both to `justaboringname`; it was committed (`2f6c2b7`), but nobody told Emily directly.
  - Emily's side started N3k-s0 on `miumiuxia` at 19:35Z and N300-s1 on `zoe309` at 20:39Z (2026-12-03), and both are complete. This is her side's report: Yihan showed Claude two screenshots of it on 2026-12-03 at about 20:15 ET. Nothing of those sessions is in the repo, and Claude has not seen them.
  - `justaboringname` ran N300-s1 from 22:00Z (complete, composed and checked; commit `30f6a68`) and started N3k-s0 on 2026-12-04 at 00:35Z (RUNNING at 01:20Z).
- What was wrong in this row: "No session has started on Emily's side" (the 19:25Z change above). Claude wrote it without a way to check it. By her side's report it was false from 19:35Z on. Three entries of `docs/decisions.md` and plan §7 say or imply the same and were wrong in the same way; each now carries a note.
- Session ids: both N300-s1 sessions have the id `k1203-bf-n300-s1-v1`, so one id now names two sessions on two accounts. Plan §7 said that one source student runs on one account only so that this cannot happen. The two N3k-s0 sessions started on different UTC days, so their ids should differ (`k1204-bf-n3k-s0-v1` on `justaboringname`); the id on Emily's side is not confirmed here.
- What Yihan decided. He asked "你不能拿两份一起吗？" (can't you use both copies?). Claude proposed the rule below, and his answer was "好,就这么写" (fine, write it like that).
  1. The derived runs N300-s1@bf4096 and N3k-s0@bf4096 are the `justaboringname` copies. Like the other 14 derived runs, each is one draw, and these copies enter every number of plan §5.
  2. Emily's copies are replicates: a second draw of the same forced continuations (same source rows, same prefixes, same rule, temperature 0.6). They are kept in a separate results root (`results-bfrep/`), composed and checked there, and scored with the same grader settings when the derived runs are scored. They are reported next to the derived run: the accuracy of each copy, the difference, and the number of forced problems on which the two copies' scores differ. They are not averaged into the derived run, and no number of plan §5 uses them.
  3. If the `justaboringname` copy of N3k-s0 does not finish or fails `check`, Emily's copy is the derived run, and N3k-s0 has no replicate.
- Why this copy and not the other: since 19:25Z the plan gave both students to `justaboringname`, and its N300-s1 copy was already in the repo. One rule covers both students.
- Why it is fixed now: the two copies differ only by sampling, so choosing between them after scoring would be a choice made on MATH-500 (CLAUDE.md hard rule 1). At this time no derived run is scored, and Claude has read no output text of any copy. Whether anyone on Emily's side opened her two outputs is not known here.
- What this adds to "What this row admits": two of the 16 derived runs have a replicate and 14 do not, by accident and not by design. The replicate shows how far one more draw moves the accuracy for these two students only. It was added after the plan and is exploratory like the rest. Emily's side spent quota on two runs that the plan no longer asked of it.
- Not done yet: Emily's two outputs are not in the repo. `compose` and `check` take `--results-root` and `--source-root`, but this has not been tried on a replicate. The comparison of the two copies has no code yet, and how the scoring tool is pointed at the second root is not worked out.
- What does not change: the rule, the budgets, the 16 runs, the gates and the code commit. Nothing is scored.
- Emily has not agreed to this addition either. The note from her side proposed to set the `zoe309` copy of N300-s1 aside and left the choice for N3k-s0 to Yihan.

**State at the proposing commit (`104a486`).** The code and its tests are on `main` (`1e03d0e`; 734 passed, 8 skipped; `score.py`, `stats.py` and `generate.py` unchanged). No forced output exists on DEV or on MATH-500. There is no follow-up predictions file. The Kaggle file `eval/kaggle/bf_math500.py` still holds placeholders and refuses to run.

**Still to decide (the plan's §8).** Whether Ref (row 7, about 33 quota h) runs before this, after it, or is dropped by its own row; the hypotheses of the predictions file; which account runs the sessions.

**Runs affected:** none of the scored runs. New: the 16 derived runs and the anchors of their sessions. **Re-run?** No.

**Confirmed by Emily on 2026-12-04 at 19:57Z** (banner above). The row is in force from that commit. The confirmation came after the MATH-500 generation, so the row's original condition (confirmation before any forced output on MATH-500) was not met; the report says so.

### Row 21 · §5.6 step 6: the blinded grader audit is cut (decided by Yihan after the single scoring pass; confirmed by Emily on 2026-12-04)

**What the rule says.**
- L633–636 (§5.6 step 6): after the single scoring pass, hand-check 100 graded outputs, 50 scored correct and 50 scored wrong, stratified across runs. Both of us check all 100 independently, blind to run and model, and settle disagreements before the key is opened. "Report the grader's error rate. A grader bug found here is fixed for every run at once and logged as a deviation."
- L932 (§8): the audit runs after the single pass, and the bonus runs are scored afterwards.
- L1086 (§10): the audit is one of the three mitigations listed for grader errors.
- L1202 (§12): its checklist item.

**State at this commit.**
- The draw ran on 2026-12-02, after the single pass (decisions.md, 2026-12-02): the blind sheet `results/raw/audit/grader_audit_sheet.md` and the key `results/raw/grader_audit_key.json`, both gitignored.
- No verdict file exists: `results/audit/` is not in the repo and not on Yihan's Mac. `grader_audit.py report` has not run. Claude has not opened the key.
- Yihan says he looked at the grading and that it is accurate (in chat on 2026-12-04: "错误率为零", an error rate of zero). Which file he looked at and how many outputs is not recorded, and no verdict was written down. The blind sheet does not show the grader's verdict, so an error rate cannot come from the sheet alone. Whether Emily has checked any output is not known here.

**Decision.** The audit is cut. The reason, as Yihan gave it: benchmark results are normally reported straight from the automatic grader, and a human audit of the grader is not usual practice.

**What this row admits.**
- It was decided after the single scoring pass, with every score known, so it is post hoc. It changes no score, no verdict and no label: the grader and the score files are unchanged.
- The protocol's only check of the grader on real MATH-500 outputs is gone. A grader error there (a Math-Verify edge case, [T]; a box the matcher takes wrongly) would not be found by this route. Whether such errors would favour one run over another is not known.
- One person's look, not blind and not recorded, is not the audit. It is reported as an informal look or not at all.

**What is left for grader errors (§10, L1086).**
- The unit tests of extraction and scoring (`eval/tests/test_extract.py`, `eval/tests/test_score.py`).
- Per run, in `results/summary/scoring/math500/` and `results/summary/stats.md`: the `parse_status` breakdown, the fallback-only correct count and the `box_fallback` count. In the single pass `timeout` was 0 in every run and anchor, no worker was killed, and `gold_parse_failures` was empty in all 23 reports (decisions.md, 2026-12-02).
- The strict variant, which re-checks every decision (§7.10).

**Consequences for the report.**
- No grader error rate is reported. The report says that the 100 outputs were drawn and the hand audit was not done, and why. It does not say that the error rate is zero.
- §10's row on grader errors keeps two of its three mitigations.
- §8's order: the bonus pass no longer waits for the audit. The derived runs of row 20 are scored there with the same grader, and that step still waits for Emily's confirmation of row 20.
- P1–P5, the Holm family and every label are unchanged.

**It can be undone.** The sheet and the key exist, and the draw is seeded. If Emily wants the audit kept, it can still be done as written, as long as the key stays unopened until both verdict files exist.

**Emily.** Not confirmed yet. She confirms or rejects here herself.

**Runs affected:** none rescored. **Re-run?** No.

**Confirmed by Emily on 2026-12-04 at 19:57Z** (banner above), as written.

### Row 22 · Ref is cut: the official Qwen3-4B is not generated on MATH-500 (decided by Yihan after the scoring passes; confirmed by Emily on 2026-12-10)

**What the rule says.**
- L180 (§2): Ref is "Qwen3-4B (official post-trained), thinking mode", at k = 1, with the role "What a full post-training pipeline reaches".
- L606–607 (§5.4): Ref gets 32,768 new tokens. It is also scored with each output cut at 8,192 tokens (Ref@8k), to match the students' cap.
- L657 (§5.7): "It is a descriptive anchor, not part of any contrast."
- L890 (§7.9): the report gives Ref@32k and Ref@8k, and for orientation the Qwen3 report's 97.0 for Qwen3-4B (thinking) on MATH-500.
- L1004 (gate 1b (g)) and L1179 (§12): Ref is generated on MATH-500 with the baselines. Row 7 moved it after the students: "If quota runs out, Ref runs after the 2026-12-05 00:00Z refresh and before the 12/9 draft."
- L1047 (§9.4): "B0z and Ref are kept unless step 7 is reached." Step 7 was not reached, so the cut order does not give this cut. Row 19 said that Ref is "not in the cut order" and stays owed.
- The course proposal names it too: "the official Qwen3-4B as a reference" (`docs/proposal-one-pager.md`).

**State at this commit.**
- Ref has not been generated on MATH-500. `results/raw/` holds no Ref rows for MATH-500, and `results/scores/` holds no `Ref` or `Ref@8k` file. `results/summary/stats.md` prints both as "–".
- What exists of Ref: 50 DEV outputs from `k1121-dev` (the speed and length measurement, row 7), its prompt hashes in `manifests/hashes.json`, and its tie set for row 3 (`results/summary/row3/k1122-row3.think_tie.with-ref.json`). None of these is a MATH-500 output.

**What it would cost.**
- Rate: 0.0659 quota h per sample on DEV (row 7), so about 33 h for 500 problems at k = 1.
- One account gets 30 h per week, and a version stops at 12 h (row 8). So Ref needs at least three versions, on two accounts or across a refresh.
- Quota: `justaboringname` has 30.00 h left (`kaggle quota`, read 2026-12-06 03:13:35Z; next refresh 2026-12-12 00:00Z). The other three accounts were not read.
- Calendar: the draft is due 12/9 and the report 12/14.

**Decision.** Ref is cut. Ref@8k goes with it, because it is scored from the Ref rows (L607). Yihan in chat on 2026-12-05: "完整版要跑太久了" (the full version takes too long) and "不用跑了" (no need to run it).

**What this row admits.**
- It was decided after the single scoring pass and the bonus pass, with every score known, so it is post hoc. It changes no score, no verdict and no label: Ref is in no contrast (L657, L930).
- `justaboringname` alone holds 30 of the about 33 h, and the other accounts were not read. So quota is probably not what stops it. The cut is a choice about time before the report. The budget does not force it, and the cut order (L1047) does not give it.
- The report loses its only own measurement of a fully post-trained model of the same size, generated by our pipeline and scored by our grader. Without Ref@8k there is also no number for what the 8,192-token cap costs such a model.

**Consequences for the report.**
- No Ref@32k and no Ref@8k. The report says that Ref was planned (protocol and course proposal) and not run, and why.
- The only number for the post-trained Qwen3-4B is the Qwen3 report's 97.0 on MATH-500 (its Table 17; L890; read again on 2026-12-05). It comes from that report's own prompt, 32,768-token setup and grader. It is not our measurement, and a comparison with our students mixes two setups. The report says so.
- The proposal's reading "N1k still well below Ref → a ceiling from capacity, LoRA, data amount or the length cap" (`docs/proposal-distillation.md`) has no Ref of ours behind it.
- P1–P5, the Holm family, the P3 grid and every label are unchanged.
- Still owed: the §5.9 byte-identity re-run and the report.

**It can be undone.** No Ref output on MATH-500 exists, so nothing was seen. The pins, the prompt and the code are unchanged. If Emily wants Ref kept, it can still be generated as pre-registered; that would be a new row.

**Emily.** Not confirmed yet. She confirms or rejects here herself.

**Runs affected:** Ref, Ref@8k (never generated). **Re-run?** No.

**Confirmed by Emily on 2026-12-10 at 19:16Z** (banner above), as written. She confirmed it in a Claude Code session ("确定deviation"); Claude typed this line.
