# Budget forcing and the cascade (exploratory, post hoc)

**Nothing here changes a P1–P5 verdict.** The follow-up (docs/followup-budget-forcing.md) was planned after the single scoring pass. Every number below is exploratory, post hoc and unadjusted. Points are percentage points; every run is read at sample 0 (k = 1), n = 500.

- **run_ids**: `['B0', 'B0z', 'C1k-s0', 'E1-s0', 'H1k-s0', 'N100-d1', 'N100-s0', 'N100-s1', 'N1k-s0', 'N300-s0', 'N300-s1', 'N3k-s0', 'C1k-s0@bf4096', 'E1-s0@bf4096', 'H1k-s0@bf4096', 'N100-d1@bf4096', 'N100-s0@bf1024', 'N100-s0@bf2048', 'N100-s0@bf4096', 'N100-s1@bf4096', 'N1k-s0@bf1024', 'N1k-s0@bf2048', 'N1k-s0@bf4096', 'N300-s0@bf1024', 'N300-s0@bf2048', 'N300-s0@bf4096', 'N300-s1@bf4096', 'N3k-s0@bf4096']`
- **prereg_commit**: `2a81e0e0e9992118a2907569b3cbb4d3c2be5885`
- **single_pass_score_commit**: `f1fd066f6831ead45dd178c46fcd99b5b5d70860`
- **analysis_commit**: `3c6188a976cbe2d755006bcc38c1d6437a83f1a1`
- **numpy**: `2.4.6`
- **matrix_sha256**: `{'bootstrap': 'b93f9fd51a1fca7ba06aac63c5185a876ac0f717d2a0220733f603eac63db117', 'signflip': 'e619f0c19d4e737e781e84a1b31fdfc180949885e598ddf3c2f70d308bb7a662'}`

## The cascade (no new generation)

*exploratory, post hoc; a combination of two models.* Per problem: the student's score when its output stopped by itself (finish_reason stop), else the fallback model's score on the same problem. It says how much the unfinished outputs cost, not that the student is better.

### Fallback B0

| Student | Acc student | Acc B0 | Acc cascade | fell back | B0 correct on them | student correct on them | D(cascade, student) [95% CI] | p sign-flip | SE | D(cascade, B0) [95% CI] | p sign-flip | SE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N100-s0 | 73.0 | 70.0 | 75.6 | 66 | 14 | 1 | 2.6 [1.2, 4.2] | 0.0014 | 0.8 | 5.6 [1.8, 9.4] | 0.0041 | 1.9 |
| N100-s1 | 73.6 | 70.0 | 76.8 | 67 | 16 | 0 | 3.2 [1.8, 4.8] | 1.0e-04 | 0.8 | 6.8 [3.2, 10.2] | 0.0003 | 1.8 |
| N100-d1 | 73.2 | 70.0 | 74.8 | 40 | 8 | 0 | 1.6 [0.6, 2.8] | 0.0084 | 0.6 | 4.8 [1.0, 8.6] | 0.0182 | 1.9 |
| N300-s0 | 75.4 | 70.0 | 79.2 | 73 | 19 | 0 | 3.8 [2.2, 5.6] | 1.0e-04 | 0.9 | 9.2 [5.8, 12.6] | 1.0e-04 | 1.7 |
| N300-s1 | 75.2 | 70.0 | 77.8 | 62 | 13 | 0 | 2.6 [1.4, 4.0] | 0.0004 | 0.7 | 7.8 [4.4, 11.2] | 1.0e-04 | 1.8 |
| N1k-s0 | 72.8 | 70.0 | 75.2 | 62 | 12 | 0 | 2.4 [1.2, 3.8] | 0.0004 | 0.7 | 5.2 [1.6, 9.0] | 0.0088 | 1.9 |
| E1-s0 | 74.4 | 70.0 | 77.2 | 63 | 14 | 0 | 2.8 [1.4, 4.2] | 0.0003 | 0.7 | 7.2 [4.0, 10.4] | 1.0e-04 | 1.6 |
| C1k-s0 | 46.6 | 70.0 | 48.4 | 45 | 9 | 0 | 1.8 [0.8, 3.0] | 0.0031 | 0.6 | -21.6 [-26.4, -17.0] | 1.0e-04 | 2.4 |
| N3k-s0 | 66.4 | 70.0 | 69.2 | 52 | 14 | 0 | 2.8 [1.4, 4.4] | 0.0002 | 0.7 | -0.8 [-5.0, 3.4] | 0.7810 | 2.2 |
| H1k-s0 | 70.8 | 70.0 | 74.0 | 71 | 16 | 0 | 3.2 [1.8, 4.8] | 0.0002 | 0.8 | 4.0 [0.2, 7.6] | 0.0517 | 1.9 |

### Fallback B0z

| Student | Acc student | Acc B0z | Acc cascade | fell back | B0z correct on them | student correct on them | D(cascade, student) [95% CI] | p sign-flip | SE | D(cascade, B0z) [95% CI] | p sign-flip | SE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N100-s0 | 73.0 | 62.2 | 74.4 | 66 | 8 | 1 | 1.4 [0.4, 2.6] | 0.0140 | 0.5 | 12.2 [8.2, 16.2] | 1.0e-04 | 2.1 |
| N100-s1 | 73.6 | 62.2 | 76.2 | 67 | 13 | 0 | 2.6 [1.4, 4.0] | 0.0005 | 0.7 | 14.0 [10.2, 17.8] | 1.0e-04 | 2.0 |
| N100-d1 | 73.2 | 62.2 | 74.8 | 40 | 8 | 0 | 1.6 [0.6, 2.8] | 0.0078 | 0.6 | 12.6 [8.4, 16.8] | 1.0e-04 | 2.2 |
| N300-s0 | 75.4 | 62.2 | 78.8 | 73 | 17 | 0 | 3.4 [2.0, 5.0] | 1.0e-04 | 0.8 | 16.6 [12.8, 20.4] | 1.0e-04 | 2.0 |
| N300-s1 | 75.2 | 62.2 | 78.0 | 62 | 14 | 0 | 2.8 [1.4, 4.4] | 0.0002 | 0.7 | 15.8 [11.8, 19.6] | 1.0e-04 | 2.0 |
| N1k-s0 | 72.8 | 62.2 | 74.4 | 62 | 8 | 0 | 1.6 [0.6, 2.8] | 0.0084 | 0.6 | 12.2 [8.0, 16.2] | 1.0e-04 | 2.1 |
| E1-s0 | 74.4 | 62.2 | 76.8 | 63 | 12 | 0 | 2.4 [1.2, 3.8] | 0.0004 | 0.7 | 14.6 [10.4, 18.6] | 1.0e-04 | 2.1 |
| C1k-s0 | 46.6 | 62.2 | 48.0 | 45 | 7 | 0 | 1.4 [0.4, 2.6] | 0.0165 | 0.5 | -14.2 [-19.0, -9.4] | 1.0e-04 | 2.5 |
| N3k-s0 | 66.4 | 62.2 | 68.6 | 52 | 11 | 0 | 2.2 [1.0, 3.6] | 0.0008 | 0.7 | 6.4 [1.6, 11.0] | 0.0093 | 2.4 |
| H1k-s0 | 70.8 | 62.2 | 73.0 | 71 | 11 | 0 | 2.2 [1.0, 3.6] | 0.0011 | 0.7 | 10.8 [6.8, 14.8] | 1.0e-04 | 2.1 |

## Budget forcing

*exploratory, post hoc.* Forced rows are the rows whose session is none of the source's sessions; every kept row was checked to score as the source's row did.

| Run | Acc | Acc source | forced | wrong→wrong | wrong→correct | correct→wrong | correct→correct | stop | length | boxed | D(run, source) [95% CI] | p | D(run, B0) [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N100-s0@bf4096 | 73.8 | 73.0 | 76 | 65 | 6 | 2 | 3 | 44.7 | 55.3 | 47.4 | 0.8 [-0.2, 2.0] | 0.2878 | 3.8 [-0.2, 7.6] | 0.0705 |
| N100-s1@bf4096 | 75.4 | 73.6 | 75 | 66 | 9 | 0 | 0 | 34.7 | 65.3 | 38.7 | 1.8 [0.8, 3.0] | 0.0038 | 5.4 [1.6, 9.2] | 0.0074 |
| N100-d1@bf4096 | 74.4 | 73.2 | 47 | 37 | 7 | 1 | 2 | 55.3 | 44.7 | 55.3 | 1.2 [0.2, 2.4] | 0.0701 | 4.4 [0.4, 8.4] | 0.0419 |
| N300-s0@bf4096 | 76.4 | 75.4 | 81 | 72 | 6 | 1 | 2 | 44.4 | 55.6 | 43.2 | 1.0 [0.0, 2.2] | 0.1329 | 6.4 [2.6, 10.2] | 0.0013 |
| N300-s1@bf4096 | 76.2 | 75.2 | 76 | 64 | 7 | 2 | 3 | 55.3 | 44.7 | 57.9 | 1.0 [-0.2, 2.2] | 0.1829 | 6.2 [2.6, 9.8] | 0.0023 |
| N1k-s0@bf4096 | 75.0 | 72.8 | 84 | 64 | 12 | 1 | 7 | 67.9 | 32.1 | 67.9 | 2.2 [0.8, 3.6] | 0.0037 | 5.0 [1.0, 9.0] | 0.0201 |
| E1-s0@bf4096 | 76.2 | 74.4 | 73 | 63 | 9 | 0 | 1 | 52.1 | 47.9 | 53.4 | 1.8 [0.8, 3.0] | 0.0030 | 6.2 [2.8, 9.6] | 0.0008 |
| C1k-s0@bf4096 | 47.8 | 46.6 | 63 | 56 | 6 | 0 | 1 | 73.0 | 27.0 | 74.6 | 1.2 [0.4, 2.2] | 0.0310 | -22.2 [-27.2, -17.4] | 1.0e-04 |
| N3k-s0@bf4096 | 67.6 | 66.4 | 86 | 69 | 7 | 1 | 9 | 69.8 | 30.2 | 69.8 | 1.2 [0.2, 2.4] | 0.0708 | -2.4 [-7.0, 2.2] | 0.3434 |
| H1k-s0@bf4096 | 73.4 | 70.8 | 90 | 68 | 13 | 0 | 9 | 55.6 | 44.4 | 55.6 | 2.6 [1.4, 4.0] | 0.0006 | 3.4 [-0.8, 7.4] | 0.1345 |
| N100-s0@bf2048 | 74.2 | 73.0 | 94 | 72 | 9 | 3 | 10 | 54.3 | 45.7 | 56.4 | 1.2 [-0.2, 2.6] | 0.1474 | 4.2 [0.2, 8.2] | 0.0469 |
| N100-s0@bf1024 | 73.4 | 73.0 | 137 | 92 | 9 | 7 | 29 | 66.4 | 33.6 | 68.6 | 0.4 [-1.2, 2.0] | 0.8013 | 3.4 [-0.6, 7.6] | 0.1248 |
| N300-s0@bf2048 | 76.2 | 75.4 | 111 | 83 | 9 | 5 | 14 | 61.3 | 38.7 | 62.2 | 0.8 [-0.6, 2.2] | 0.4229 | 6.2 [2.2, 10.2] | 0.0033 |
| N300-s0@bf1024 | 75.8 | 75.4 | 151 | 88 | 15 | 13 | 35 | 68.9 | 31.1 | 68.9 | 0.4 [-1.6, 2.6] | 0.8451 | 5.8 [1.8, 9.6] | 0.0044 |
| N1k-s0@bf2048 | 74.0 | 72.8 | 115 | 82 | 11 | 5 | 17 | 67.0 | 33.0 | 66.1 | 1.2 [-0.4, 2.8] | 0.2125 | 4.0 [0.0, 8.0] | 0.0602 |
| N1k-s0@bf1024 | 74.8 | 72.8 | 166 | 86 | 23 | 13 | 44 | 83.1 | 16.9 | 83.7 | 2.0 [-0.4, 4.4] | 0.1348 | 4.8 [0.8, 8.8] | 0.0236 |

Not scored yet: none.

### Accuracy against the budget (grid students)

| Student | B = 1,024 | B = 2,048 | B = 4,096 | none |
|---|---|---|---|---|
| N100-s0 | 73.4 | 74.2 | 73.8 | 73.0 |
| N300-s0 | 75.8 | 76.2 | 76.4 | 75.4 |
| N1k-s0 | 74.8 | 74.0 | 75.0 | 72.8 |

### Replicates (two runs were generated twice)

*exploratory, post hoc; a second copy with the same seed, not an independent draw; never averaged.* N300-s1@bf4096, N3k-s0@bf4096 were generated twice by accident (deviation row 20). The copy under the results root is the derived run in every table above. The second copy (replicate root `results-bfrep/`) is shown here and nowhere else. Both copies were requested with seed 0, so they differ only where the two sessions' arithmetic differed; "same output fields" counts the forced problems whose two score rows agree on every output field (token counts, finish reason, extracted answer, markers).

| Run | Acc derived | Acc replicate | replicate − derived | forced | forced correct (derived) | forced correct (replicate) | scores differ | derived correct, replicate wrong | derived wrong, replicate correct | same output fields |
|---|---|---|---|---|---|---|---|---|---|---|
| N300-s1@bf4096 | 76.2 | 76.2 | 0.0 | 76 | 10 | 10 | 2 | 1 | 1 | 32 |
| N3k-s0@bf4096 | 67.6 | 67.8 | 0.2 | 86 | 16 | 17 | 1 | 0 | 1 | 47 |

- N300-s1@bf4096: forced rows of the derived run from 2026-12-03T23:03:15Z to 2026-12-04T01:01:17Z (session k1203-bf-n300-s1-v1); of the replicate from 2026-12-03T21:44:50Z to 2026-12-03T23:44:47Z (session k1203-bf-n300-s1-v1).
- N3k-s0@bf4096: forced rows of the derived run from 2026-12-04T01:30:40Z to 2026-12-04T03:14:07Z (session k1204-bf-n3k-s0-v1); of the replicate from 2026-12-03T20:33:13Z to 2026-12-03T22:26:13Z (session k1203-bf-n3k-s0-v1).
