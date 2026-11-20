# Pre-registered predictions

Predictions go here **before** the runs they predict, so the report can show they weren't fitted to the results.

- One file per prediction set, named `YYYY-MM-DD-<topic>.md`.
- Each file states what was measured before the runs (here: data-pipeline counts, week-1 smoke-test numbers and B0/DEV pilot numbers, if any), the predictions, and the results that would support or refute each one.
- Never edit a committed prediction. If one changes, add a new dated file that says what changed and why, and log the change in `docs/deviations.md`.
- Commit and push before the runs or evaluations the file covers start. The commit timestamp is the record.

Current file: [`2026-11-19-distillation.md`](2026-11-19-distillation.md). It holds P1–P5 for the distillation project and the decision rules of [protocol §7.8](../docs/protocol-distillation.md#78-decision-rules).

The earlier KV-sharing direction ([docs/plan.md](../docs/plan.md)) planned a file on A0 probing. That direction was dropped after gate 1 failed, so no such file exists.
