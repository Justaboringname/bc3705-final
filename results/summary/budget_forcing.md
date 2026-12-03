# Budget forcing and the cascade (exploratory, post hoc)

**Nothing here changes a P1–P5 verdict.** The follow-up (docs/followup-budget-forcing.md) was planned after the single scoring pass. Every number below is exploratory, post hoc and unadjusted. Points are percentage points; every run is read at sample 0 (k = 1), n = 500.

- **run_ids**: `['B0', 'B0z', 'C1k-s0', 'E1-s0', 'H1k-s0', 'N100-d1', 'N100-s0', 'N100-s1', 'N1k-s0', 'N300-s0', 'N300-s1', 'N3k-s0']`
- **prereg_commit**: `2a81e0e0e9992118a2907569b3cbb4d3c2be5885`
- **single_pass_score_commit**: `f1fd066f6831ead45dd178c46fcd99b5b5d70860`
- **analysis_commit**: `1e03d0ea67aeea8b6353b5741b4c69df01bb0d9a`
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

No derived run <R>@bf<B> has a score file yet (results/scores/<R>@bf<B>.jsonl): this section is filled in after the bonus pass.
