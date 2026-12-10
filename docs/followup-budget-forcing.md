# Follow-up: a thinking budget for the students (exploratory)

_Last updated: 2026-12-04_

> **Status: DRAFT. Proposed by Yihan on 2026-12-02, drafted with Claude (CLAUDE.md rule 11); deviation row 20 proposes it (2026-12-03). Emily has not agreed. On 2026-12-03 Yihan decided to run the DEV mechanics pilot of §6 before her confirmation (row 20, "Changed"). The pilot ran on 2026-12-03 and passed (decisions.md, 2026-12-03). On the same day Yihan decided to start the MATH-500 generation without her confirmation as well (row 20, "Changed again"). It starts after the commit that holds this sentence. Nothing is scored.**
> No MATH-500 generation under this plan may start before (1) Emily agrees, (2) a deviation row for it is in force, (3) a dated predictions file for it is committed (`predictions/<date>-budget-forcing.md`), and (4) the DEV mechanics pilot of §6 has passed.
> **2026-12-04: Emily confirmed row 20 (deviations.md banner, 19:57Z), so (1) and (2) hold from that commit, after the MATH-500 generation had started.**
> State on 2026-12-03: (1) is set aside by Yihan and (2) is still a proposal (row 20, "Changed again"); (3) is `predictions/2026-12-03-budget-forcing.md`, which holds Yihan's prediction only; (4) has passed.

This plan was written **after** the single scoring pass (decisions.md, 2026-12-02). It cannot change any verdict of P1–P5. Everything it produces is exploratory and is reported next to the pre-registered results, never in their place.

## 1. Why

Seen after the pass, on the score rows only:
- 40–73 of each student's 500 MATH-500 outputs run to the 8,192-token cap; 38–71 of them never close the thinking block (no `</think>`). The capped outputs' accuracy is 0, except one output of N100-s0.
- On the same problems B0 scores 8–19 correct per student.
- On the problems where a student's output stops by itself, the clean students are ahead of B0 by a net 4.0–9.2 points of 500 (N3k-s0: −0.8; the corrupted C1k-s0: −21.6). This comparison conditions on the student's own behaviour, so it favours the student. It is a lead, not a result.

Question of the follow-up: **how much of the missing gain is lost to outputs that never leave the thinking block?**

## 2. Method: a maximum thinking budget (after s1)

s1 (Muennighoff et al., EMNLP 2025, §3.1) enforces a maximum number of thinking tokens at decoding time by appending the end-of-thinking delimiter, so the model moves on to its answer. We use the maximum budget only.
- We do not append "Final Answer:". s1's released evaluation code appends it; the paper (v3) calls it optional. Our training template has no such string: the answer follows `\n</think>\n\n` directly.
- We do not use s1's "Wait" extension (suppress the delimiter so the model thinks longer). Our students think too long, not too little, and s1 reports no MATH500 gain from it (92.6 without, 92.8 / 93.0 / 92.2 with 1× / 2× / 4×).
- "Test-time scaling" here means the curve of accuracy against the budget B.

**The rule.** For a student run R, a budget B and a problem i, take R's existing single-pass output (sample 0), with output token ids `t[0..n)`.
1. **Forced** if `n > B` and token 151668 (`</think>`) is not among `t[0..B)`. Otherwise the output is **kept** unchanged.
   - This is what forcing at B during generation would do: an output that closes thinking later than B is cut too, even if it finished by itself.
   - An output that ends before B without closing (the model emitted EOS) is kept. It is not a budget event.
2. For a forced output, the new prompt is: the original prompt ids + `t[0..B)` + the close sequence `[198, 151668, 271]` (the template string `\n</think>\n\n` tokenized alone, protocol L222).
3. The same model and adapter generate the rest with R's settings (§5.3: temperature 0.6, top-p 0.95, top-k 20, seed 0, the stop string and stop token of the student group, the deviation-3 logit bias). `max_tokens` of the request is `8,192 − B − 3`, so the whole output still fits R's 8,192 cap.
4. The forced output is `t[0..B)` + close + continuation. Its `finish_reason` and `stop_reason` are the continuation's.

**Budgets (fixed before any forced output exists).**
- **B = 4,096 for all ten students.** 4,096 tokens is the length cap of the training examples (prompt and target together), so thinking beyond it is outside anything the student saw. This is the primary budget.
- **B = 2,048 and B = 1,024 for N100-s0, N300-s0 and N1k-s0** (the P3 grid), for the curve. With the unforced run as the end point, the curve has four points per student.
- B0, B0z and B0m are not changed. B0 writes no thinking block; 10 of its outputs hit the cap, so the most it could gain from any rescue is 2.0 points. The report states this asymmetry.

**Run ids.** `<R>@bf<B>`, e.g. `N1k-s0@bf4096`. 10 + 6 = 16 derived runs.

**Number of forced outputs** under the rule (counted from the raw token ids without reading any text):

| Student | B = 1,024 | B = 2,048 | B = 4,096 |
|---|---|---|---|
| N100-s0 | 137 | 94 | 76 |
| N100-s1 | – | – | 75 |
| N100-d1 | – | – | 47 |
| N300-s0 | 151 | 111 | 81 |
| N300-s1 | – | – | 76 |
| N1k-s0 | 166 | 115 | 84 |
| E1-s0 | – | – | 73 |
| C1k-s0 | – | – | 63 |
| N3k-s0 | – | – | 86 |
| H1k-s0 | – | – | 90 |

The three N100 runs also have 1–9 outputs per budget that end without `</think>` before reaching B. The rule keeps them.

## 3. What differs from the single-pass runs (limits to state in the report)

- **Post hoc.** The idea, the rule and the budgets were chosen after seeing MATH-500 scores. B = 4,096 has a reason that does not depend on the scores, but the decision to look for a fix does.
- **The cut is mid-thought.** In the training targets the token before `</think>` always ends a line (".\n" in about 76% of N1k). After a cut at token B it is whatever token B − 1 was, followed by a bare newline.
- **A fresh random stream.** The continuation is a new request with seed 0, not the continuation of the original sampling stream. s1 (App. B) and vLLM issue 11783 note that continuing a generation can differ from generating in one go.
- **Kept outputs are copies.** A derived run's kept rows are R's rows with the run id replaced. They are graded again under the new id and must get the same score; the analysis checks this and stops if they differ.
- **Strict extraction means something else.** Every forced output contains `</think>`, so "strict" no longer says the model closed thinking by itself. Think-closure rate is not reported for derived runs.
- **Style markers.** Forced outputs whose continuation stops now count among the "stopped" outputs. Length and reflection rate of a derived run are not comparable with R's and are not used for P3.
- **Mixed sessions.** A derived run's kept rows carry R's session, its forced rows a new one. Each new session generates its B0 anchor first (§5.9); the anchor is scored in the bonus pass.

## 4. Files and records

- Kaggle writes only the forced rows: `results/raw/bf/<R>@bf<B>.forced.part-<gpu>.jsonl`, in the §11 raw schema (no new field), plus a side record `results/raw/bf/<R>@bf<B>.side.part-<gpu>.jsonl` with, per forced problem: B, the position of the first `</think>` in the source (or null), the source session, the sha256 of the continuation prompt ids, the continuation's token count and finish reason.
- On the Mac, `python eval/budget_force.py compose` merges R's raw rows and the forced rows into `results/raw/<R>@bf<B>.part-<gpu>.jsonl` (500 rows) after checking the derivation: kept rows equal R's on every field but `run_id`; forced rows start with R's first B tokens followed by the close sequence; exactly the rule's problems are forced.
- Scoring: `python eval/score.py --dataset math500 --bonus-pass --run <R>@bf<B> ...` (the existing bonus pass; `score.py` is not changed). The session anchors are named in the same call.
- Statistics: `python analysis/budget_forcing.py` writes `results/summary/budget_forcing.json` and `.md`. `analysis/stats.py` and `results/summary/stats.*` are not touched.
- Replicates (added on 2026-12-04 at 06:23Z; §5, row 20): the second copy of N300-s1@bf4096 and of N3k-s0@bf4096 has a results root of its own, `results-bfrep/`, with the same layout as `results/` (`raw/` is gitignored). It is composed, checked and scored there with the same commands plus `--results-root results-bfrep` (and `--source-root results` for `compose` and `check`). It needs byte copies of `results/scores/single_pass.json` and `results/scores/<R>.jsonl`. `analysis/budget_forcing.py` reads it and adds the "Replicates" table to the same summary. The commands are in `eval/README.md` step 9, the choices in `eval/INTERFACES.md` reading 77.

## 5. What is reported (all exploratory, unadjusted)

For each derived run:
- accuracy, with the count of forced outputs and how their scores moved (wrong → correct, correct → wrong, unchanged);
- D(R@bfB, R) and D(R@bfB, B0) with the bootstrap interval and sign-flip p of §7.2–7.3 (same pinned matrices);
- the share of forced outputs whose continuation stops by itself, has a `\boxed{}`, or hits the cap again.

Per student of the grid: accuracy at B = 1,024 / 2,048 / 4,096 / none.

**Replicates (added by Yihan on 2026-12-03 at 20:21 ET (2026-12-04 01:21Z); row 20).** N300-s1 and N3k-s0 at B = 4,096 were generated twice by accident, once on `justaboringname` and once on Emily's side. The `justaboringname` copy is the derived run in everything above. Emily's copy is a second draw of the same forced continuations. It is reported next to the derived run and nowhere else: the accuracy of each copy, the difference, and the number of forced problems on which the two copies' scores differ. The copies are not averaged. If the `justaboringname` copy of N3k-s0 does not finish or fails `check`, Emily's copy is the derived run and N3k-s0 has no replicate.

**Note on the paragraph above (Claude Mythos 5.2, 2026-12-04 at 06:23Z; the rule is unchanged).** "A second draw" is the wrong word. Both copies were requested with seed 0, like every sample-0 request of the project. So the replicate is not an independent sample: the two copies differ only where the two sessions' arithmetic differed (protocol §5.9: engine non-determinism). The comparison therefore shows how reproducible a derived run is from one session to another. It does not show how far two independent samples would lie apart. For this reason the analysis reports one number more than the paragraph names: the forced problems whose two score rows agree on every output field (token counts, finish reason, extracted answer, markers). Yihan has not yet said whether row 20 gets the same note.

**The cascade (no new generation).** A second, simpler reference computed from the single-pass scores alone: use the student's score when its output has `finish_reason` stop, else B0's score on the same problem. It is reported as D(cascade, R) and D(cascade, B0), and once more with B0z as the fallback. It is a combination of two models, so it says how much the unfinished outputs cost, not that the student is better.

No verdict of P1–P5 changes. If the predictions file names hypotheses for this follow-up, they are decided by the rules written there and labelled "exploratory, post hoc".

## 6. Order of work and gates

1. **Code and tests** with the fake engine only (no model, no MATH-500 generation).
2. **Agreement:** Emily reads this file; the deviation row is proposed and confirmed by both; the predictions file is written by Emily and Yihan and committed.
3. **DEV mechanics pilot** (one short Kaggle session, N1k-s0 on the 50 DEV problems of the row-4 pilot, all three budgets). It passes only if:
   - M1: every forced row's first B ids equal the source's and the next three are the close sequence;
   - M2: no kept row differs from the source;
   - M3: vLLM accepts the prefixed prompts (no out-of-vocabulary error, no stop-string hit inside the prefix) and every forced row has `finish_reason` stop or length;
   - M4: no output exceeds 8,192 tokens, and `"</think>"` is in the text of every forced row;
   - M5: the scored region (text after the last `</think>`) is vLLM's own continuation text.
   The pilot tests mechanics only: its outputs are not scored and nothing is tuned on it. If a mechanics test fails, only the defect it shows is fixed. The code refuses MATH-500 generation until the pilot's three check records, all passed, are committed.
4. **MATH-500 generation** of the 16 derived runs, one student per Kaggle version (all its budgets in one engine load).
5. **Compose, bonus-pass scoring, statistics**, and a decisions entry.

**Order changed on 2026-12-03 (row 20, "Changed").** Step 3 runs before step 2 is complete: Yihan starts the DEV pilot before Emily's confirmation. Steps 4 and 5 still wait for all of step 2.

**Order changed again on 2026-12-03 (row 20, "Changed again").** Step 4 starts before Emily has agreed: Yihan assumes her agreement. The predictions file holds his prediction only. Step 5 is not part of this change.

**Cost estimate (not a measurement).** About 1.3 quota hours per student at B = 4,096 (pip, anchor, engine start and the §5.12 cap check are about 0.7 h of that), and about 2 h more for each grid student's two smaller budgets: roughly 19–22 quota hours in all. It is paid from the reserve, after Ref if quota is short.

**Measured on the DEV pilot (2026-12-03).** The session took 2.51 quota hours for 81 forced outputs: 128.9 GPU-seconds per forced output. At that rate the 1,525 forced outputs of the 16 runs need about 27 quota hours of generation on two evenly loaded T4s, about 34 with the 0.7 h per session before the continuations. The estimate above is too low. B = 4,096 alone (751 forced outputs) comes to about 20. Details: decisions.md, 2026-12-03.

**Measured on MATH-500 (2026-12-03, session `k1203-bf-n100-s1-v1`).** A forced output took 257 s, twice the DEV time: 49 of the 75 continuations ran to the 8,192-token cap. At that rate the 16 runs need at least 68 quota hours, not 34, and N1k-s0's three budgets do not fit in one 12 h session. This is more than the cut runs' 49 h. **Corrected the same day:** that estimate was too high. N1k-s0 finished its three budgets in one version (`k1203-bf-n1k-s0-v1`, 8.98 h, about 160 s per forced output). With both measured rates the follow-up comes to about 45 to 62 quota hours, about what the cut runs needed or more. Details: decisions.md, 2026-12-03 (the MATH-500 entry).

## 7. What exists now (2026-12-03)

- The code of steps 1 and 5 with its tests (fake engine only): `eval/budget_force.py` (`plan`, `generate`, `compose`, `check`), the bf helpers in `eval/common.py`, the Kaggle file `eval/kaggle/bf_math500.py` (its commit and file hashes were filled in on 2026-12-03 for the DEV pilot: code commit `0edab38`), and `analysis/budget_forcing.py`. The choices the code makes where this plan is silent are readings 62–76 of `eval/INTERFACES.md` §17. The full test suite gives 734 passed, 8 skipped. `score.py`, `stats.py` and `generate.py` are unchanged, and `results/summary/stats.json` is reproduced byte for byte apart from its commit field.
- The DEV pilot passed on 2026-12-03 (session `k1203-bfdev-n1k-s0-v1`); its three check records are in `results/summary/bf/dev/`.
- The predictions file is `predictions/2026-12-03-budget-forcing.md` (Yihan's prediction only). With it and the pilot's records, `generate` accepts MATH-500.
- The cascade is computed: `results/summary/budget_forcing.md`. With B0 as the fallback, the cascade of N300-s0 scores 79.2 and that of N1k-s0 75.2, against B0's 70.0.
- Forced outputs exist on DEV only (the pilot: 19 / 25 / 37 at B = 4,096 / 2,048 / 1,024). MATH-500 generation starts after this commit, on the account `justaboringname`.
- MATH-500 state on 2026-12-04 at 01:21Z: N100-s1, C1k-s0, N100-d1, E1-s0 and N300-s1 at B = 4,096 and N1k-s0 at its three budgets are generated on `justaboringname` and pass `check` (8 of the 16 runs). Their session records are in `results/sessions/k1203-bf-*.json` and their compose and check records in `results/summary/bf/`; the raw outputs are not in git (`results/raw/` is ignored). N3k-s0 is running on `justaboringname`. By the report of Emily's side (not in the repo, not seen by Claude): N300-s0 and H1k-s0 are running on `miumiuxia` and N100-s0 on `zoe309`, and a second copy of N300-s1 (`zoe309`) and of N3k-s0 (`miumiuxia`) is complete there. Those two are replicates (§5, row 20). Update on 2026-12-04 at 03:16Z: N3k-s0@bf4096 is generated on `justaboringname` (session `k1204-bf-n3k-s0-v1`) and passes `check`, so 9 of the 16 runs are generated there, nothing is running there, and the last sentence of the replicates paragraph in §5 (N3k-s0 failing) does not apply. Update on 2026-12-04 at 06:23Z: the replicate comparison is in `analysis/budget_forcing.py` (toy rows only so far; reading 77). The replicate outputs have not reached the repo, `results-bfrep/` does not exist yet, and nothing is scored. Update on 2026-12-04 at 21:34Z: Emily confirmed row 20 (19:57Z) and all 16 derived runs are generated. H1k-s0@bf4096, N300-s0 at its three budgets and the N3k-s0 replicate (in `results-bfrep/`) are on the Mac and pass `check`, so 13 of the 16 runs and one replicate are checked. N100-s0 (three budgets) and the N300-s1 replicate are in `zoe309` notebooks that `justaboringname` cannot read yet. Nothing is scored. Update on 2026-12-04 at 21:39Z: those two arrived as the private dataset `emilylzy/bc3705-out-bf-zoe309` and pass `check`. All 16 derived runs (`results/`) and both replicates (`results-bfrep/`) are composed and checked. Nothing is scored. Update on 2026-12-04 at 21:44Z: the bonus pass ran on Yihan's word. The 16 derived runs, the 2 replicates and the 13 session anchors are scored, and the numbers are in `results/summary/budget_forcing.md` (decisions.md, 2026-12-04). Step 5 of §6 is done.
- Who runs what (decided by Yihan on 2026-12-03; row 20, "cost and accounts"):

  | Account | Source students | Estimated quota (160 to 257 s per forced output on the busier GPU, plus 0.45 h per session) |
  |---|---|---|
  | `justaboringname` | N1k-s0 (done), N100-s1 (done), N100-d1, C1k-s0, E1-s0 | 9.0 and 3.5 (done); 1.6–2.2, 2.0–2.9, 2.4–3.5 |
  | Emily's side (`emilylzy`, `miumiuxia`, `zoe309`) | N300-s0, N100-s0, N300-s1, N3k-s0, H1k-s0 | 9.5–14.8, 8.9–13.8, 2.7–4.0, 2.8–4.2, 2.9–4.3 |

  - Every session uses the cell `eval/kaggle/bf_math500.py` from `main` with only `SOURCE` changed, and these inputs: `bc3705-code` (its newest version, commit `dca6d22`), `bc3705-data`, the adapter of `SOURCE`, and `justaboringname/bc3705-out-students` as the one input with the source rows.
  - A student with three budgets may not fit in one session (N1k-s0 did, in 8.98 h). If its `VERSION = 1` stops at the 11.5 h deadline guard, a part's log says so, and `VERSION = 2` with the first version's output attached finishes it (`eval/kaggle/README.md` §7, "Resume").
  - One source student runs on one account only, so that no session id is used twice.
    - Broken on 2026-12-03 for N300-s1: both sides ran it, and both sessions are `k1203-bf-n300-s1-v1` (row 20, addition of 2026-12-03 at 20:21 ET (2026-12-04 01:21Z)). The files of the `zoe309` session go to `results-bfrep/`, never to `results/`.
  - Changed by Yihan on 2026-12-03 at 19:25Z: `justaboringname` first runs as many students as its quota allows before the reset (after E1-s0: N300-s1, N3k-s0, H1k-s0), at most two sessions at a time (Kaggle refuses a third: "Maximum batch GPU session count of 2 reached"). Emily's side gets the remainder afterwards; the table's second row is the upper limit of that remainder. Nothing has started on Emily's side. ["Nothing has started" was never checked and was wrong from 19:35Z on: her side started N3k-s0 at 19:35Z and N300-s1 at 20:39Z from the split of 19:06Z.]
  - What is left for Emily's side, on 2026-12-04 at 01:05Z (20:05 ET on 12-03). N3k-s0 joins this list only if its session on `justaboringname` fails. Update at 01:21Z: by her side's report all three are already running (N300-s0 and H1k-s0 on `miumiuxia`, N100-s0 on `zoe309`), so nothing in this list is left to start.

    | `SOURCE` | Budgets | Forced outputs (busier GPU / all) | Estimated quota |
    |---|---|---|---|
    | `H1k-s0` | 4,096 | 54 / 90 | 2.9–4.3 h |
    | `N300-s0` | 4,096, 2,048, 1,024 | 201 / 343 | 9.5–14.8 h |
    | `N100-s0` | 4,096, 2,048, 1,024 | 187 / 307 | 8.9–13.8 h |

    - How to run one: `eval/kaggle/README.md` §7 ("Inputs", "Each version", "Resume"). The cell sets the budgets from `SOURCE`; only the `SOURCE` line changes.
    - The four inputs: `justaboringname/bc3705-code`, `justaboringname/bc3705-data`, `emilylzy/bc3705-adapter-<source in lower case>` and `justaboringname/bc3705-out-students`. The three `justaboringname` datasets are private and shared with `emilylzy`, `miumiuxia` and `zoe309` as readers (checked at 01:05Z).
    - Limits per account: two batch GPU sessions at a time, 30 quota hours a week (reset 2026-12-05 00:00Z). On `justaboringname` a second session sometimes waited 2 to 3.4 h in the queue.
    - Afterwards (README §7, "After each version"): the output has to reach the repo. Either share the notebook's output with `justaboringname` as a private dataset, or copy it into `results/raw/` yourself, run `compose` and `check`, and commit `results/sessions/` and `results/summary/bf/`. Do not open the output files. Nothing is scored yet.

## 8. Open points for Emily and Yihan

- Whether Ref (≈ 33 quota h, row 7) still runs before this, after it, or is dropped by a deviation row. Settled on 2026-12-05: Ref is cut by deviation row 22 (Yihan; confirmed by Emily on 2026-12-10).
- The hypotheses and expected signs for the predictions file (suggested: D(N1k-s0@bf4096, N1k-s0) > 0 and D(N1k-s0@bf4096, B0) > 0, with the three grid students as replicates).
- Which Kaggle account runs it. Settled by Yihan on 2026-12-03 (§7, "Who runs what"); Emily has not written her agreement. Before that: on 2026-12-03 Yihan started it on `justaboringname` (27.37 h left until 2026-12-05 00:00Z, about 34 needed). Earlier note: (`justaboringname` has 29.88 h until 2026-12-05 00:00Z; its batch GPU sessions failed to start on 11/28–11/30, and a GPU probe on 2026-12-03 at 07:18Z started within seconds).
