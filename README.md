# Does KV-cache compression make long-context models hallucinate more?

BC3705 NLP mini final project.

Long-context models save memory by compressing the KV cache, the stored "memory" a model keeps after reading the context and then looks up again for every new token. We test whether these savings make a model more likely to make up answers, and at what context length the problems start.

- **Real model:** DeepSeek-V4.1-Flash-1017. Its weights are 510 GB, too big for us to run, so we measure it through the official API.
- **Controlled compression:** we sweep compression settings on Llama-3.1-8B (kvpress) and on small models we train ourselves (nanoGPT).

> **Status (2026-11-05):** this is a plan. No experiments have run, and every cost, runtime and sample size below is an estimate. The team is now two people, so Track B has no owner and the scope still has to be re-decided. The full plan and its open questions are in [docs/plan.md](docs/plan.md).

## Tracks

| Track | Folder | Owner | What it does |
|---|---|---|---|
| Shared | [`shared/`](shared/) | Cooper | Scoring rules and evaluation harness used by every track |
| A | [`track-a/`](track-a/) | Cooper | Evaluate 1017 through the DeepSeek API, plus a Claude Opus 5.5 reference line |
| B | [`track-b/`](track-b/) | _unassigned_ | Compression budget × length sweep on Llama-3.1-8B with kvpress; scaled-down HalluKV replication |
| C | [`track-c/`](track-c/) | Emily | nanoGPT ablation of shared KV (CED) × FP4 QAT; interpretability |
| Optional | — | Cooper | Real-weight replay on/off A/B in SGLang, only if we get Empire AI compute |

The one claim no experiment here can support: **"CED or compression raised 1017's hallucination rate."** There is no uncompressed version of the same weights, and the API has no compression switch. See [docs/plan.md](docs/plan.md#what-we-can-and-cannot-claim).

## Layout

```
docs/plan.md      full plan: question, benchmarks, shared rules, tracks, schedule, gates, budget, open questions
shared/           scoring spec and shared evaluation code
track-a/          API evaluation of 1017 and the Opus 5.5 reference line
track-b/          Llama + kvpress sweep and HalluKV replication
track-c/          nanoGPT CED × FP4 ablation and interpretability
results/          small summary tables and figures (raw outputs stay out of git)
```

## Setup

1. Clone the repo and copy the environment template:
   ```bash
   cp .env.example .env
   ```
2. Put your own API keys in `.env`. It is gitignored. Never commit keys.
3. Each track folder has its own README with setup notes as code lands.

## How we work

- Work on a branch per change (`track-a/...`, `track-c/...`, `shared/...`) and open a pull request into `main`. The cross-check pairs in [docs/plan.md](docs/plan.md#team) review each other's PRs.
- Keep large files out of git: datasets, model weights, checkpoints and raw model outputs. GitHub rejects files over 100 MB. Store them locally or on shared storage and commit a script that regenerates or downloads them.
- Once the shared rules freeze (planned 11/14), change them only through a PR that both of us approve.
- Claude Code users: [`CLAUDE.md`](CLAUDE.md) holds the project rules every session should follow, and `.claude/settings.json` holds shared settings. Put personal overrides in `.claude/settings.local.json`, which is gitignored.
