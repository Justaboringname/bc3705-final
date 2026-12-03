# Prediction for the thinking-budget follow-up (exploratory, post hoc)

_Date: 2026-12-03. Yihan's prediction only. Yihan said it in chat on 2026-12-03 at about 05:00 ET (10:00Z) and told Claude to record it and start the runs. Claude Mythos 5.2 typed this file. Emily has not seen it and has made no prediction. Committed and pushed before any forced output was generated on MATH-500._

This file is never edited after it is committed (`predictions/README.md`). It belongs to deviation row 20 and to `docs/followup-budget-forcing.md`. It changes no verdict of P1–P5.

## What was known before the runs

The prediction is post hoc. It was made after all of this was seen:

- the single scoring pass of 2026-12-02: the MATH-500 accuracy of B0, B0z and the ten students (`docs/decisions.md`);
- the counts behind the follow-up: 40–73 of each student's 500 outputs reach the 8,192-token cap, 38–71 of them without `</think>`, and they are almost all wrong (plan §1);
- the cascade, which needs no generation (`results/summary/budget_forcing.md`): with B0 as the fallback, N300-s0 scores 79.2 and N1k-s0 75.2, against B0's 70.0;
- the DEV mechanics pilot of 2026-12-03 (`docs/decisions.md`): of the 19 / 25 / 37 forced outputs of N1k-s0 at B = 4,096 / 2,048 / 1,024, the continuation stops by itself in 15 / 21 / 31 and reaches the cap in 4 / 4 / 6. The pilot's outputs were not scored and their text was not read.

No forced output exists on MATH-500 at this commit.

## The prediction

Yihan's words, as he said them (Chinese): "因为最重要的还是，嗯，predict 就是这个 budget forcing 有用。"

In English: the prediction is that budget forcing is useful.

He named no contrast, no threshold and no decision rule. None is added here, so this file gives no verdict by rule. The derived runs are reported as plan §5 says: each D(R@bfB, R) and D(R@bfB, B0) with its interval and p-value, unadjusted and labelled "exploratory, post hoc".

Note by Claude, not part of the prediction: read plainly, "useful" expects a derived run to score higher than its source run, D(R@bfB, R) > 0. Yihan has not confirmed this reading. A more exact prediction, in Yihan's or Emily's own words, goes in a new dated file before the derived runs are scored.
