# Training loss, first and last 50 optimizer steps (report Table A3)

Source: `checkpoints/<run_id>/step_log.jsonl` on the lab RTX 3060 (WSL2), written by `training/train_lora.py`. Read on 2026-12-14 (Emily). The checkpoints are not in git, so the per-step logs stay on the 3060.

Each value is the plain mean of the logged `loss` over the first 50 and the last 50 steps, in step order. The N100 runs have only 39 steps, so both columns are the mean over all 39 steps. Values are rounded half-up to three decimals.

| Run | Steps | First 50 steps | Last 50 steps |
|---|---:|---:|---:|
| N100-s0 | 39 | 0.687 | 0.687 |
| N100-s1 | 39 | 0.688 | 0.688 |
| N100-d1 | 39 | 0.698 | 0.698 |
| N300-s0 | 114 | 0.692 | 0.589 |
| N300-s1 | 114 | 0.694 | 0.582 |
| N1k-s0 | 375 | 0.716 | 0.547 |
| N3k-s0 | 1,125 | 0.732 | 0.522 |
| E1-s0 | 125 | 0.706 | 0.651 |
| C1k-s0 | 375 | 0.990 | 0.778 |
| H1k-s0 | 375 | 0.722 | 0.542 |

Unrounded values (mean over min(50, steps) steps):

| Run | First 50 steps | Last 50 steps |
|---|---|---|
| N100-s0 | 0.6867535771 | 0.6867535771 |
| N100-s1 | 0.6881727637 | 0.6881727637 |
| N100-d1 | 0.6975835073 | 0.6975835073 |
| N300-s0 | 0.6916130364 | 0.5894097942 |
| N300-s1 | 0.6942074537 | 0.5820011967 |
| N1k-s0 | 0.7164856088 | 0.5472783577 |
| N3k-s0 | 0.7322530091 | 0.5224671805 |
| E1-s0 | 0.7062242287 | 0.6509579217 |
| C1k-s0 | 0.9896491039 | 0.7776305139 |
| H1k-s0 | 0.7220202661 | 0.5415491092 |

To reproduce, from the repo root on the 3060:

```bash
python3 -c "import json;[print(r,(lambda d:(len(d),sum(d[s] for s in sorted(d)[:50])/min(50,len(d)),sum(d[s] for s in sorted(d)[-50:])/min(50,len(d))))({j['step']:j['loss'] for j in map(json.loads,open(f'checkpoints/{r}/step_log.jsonl')) if j.get('loss') is not None})) for r in ['N100-s0','N100-s1','N100-d1','N300-s0','N300-s1','N1k-s0','N3k-s0','E1-s0','C1k-s0','H1k-s0']]"
```

Two corrections against earlier drafts of the table:

- An earlier version of this command divided by 50 even for the 39-step N100 runs. That gave 0.536–0.544 instead of 0.687–0.698. The command above divides by min(50, steps).
- N3k-s0's last-50 mean is 0.52247, which rounds to 0.522. An earlier draft of the report had 0.523. N1k-s0's first-50 mean is 0.71649, which rounds to 0.716 (earlier draft: 0.717).
