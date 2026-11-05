# CLAUDE.md — bc3705-final

_Last updated: 2026-11-05_

Project rules for anyone working in this repo with Claude Code. Read [README.md](README.md) for the overview and [docs/plan.md](docs/plan.md) for the full design.

## What the project is

BC3705 NLP final project. We test whether KV-cache compression makes long-context models hallucinate more, and at what length problems start. The real-model target is DeepSeek-V4.1-Flash-1017 ("1017"), evaluated only through the official API. Controlled compression runs on Llama-3.1-8B + kvpress (Track B) and on nanoGPT models we train (Track C).

Team as of 2026-11-05: Cooper (shared harness, Track A, optional replay A/B) and Emily (Track C). Track B has no owner.

## Hard rules

1. **Claim boundary.** Never write or imply that "CED or compression raised 1017's hallucination rate." On 1017 we can only describe whole-system behavior and, if we get compute, the effect of the SGLang replay flag. Results from Llama or the small models do not transfer to 1017 in size or direction.
2. **Track C wording.** Small-model results are exploratory. Call them false-presence errors, misattribution and copy errors, never "hallucination rate".
3. **Secrets.** API keys come only from environment variables loaded from `.env`. Never commit `.env`, keys or tokens. Never print a key in logs or notebooks.
4. **DeepSeek spend.** Stop starting new experiments once total DeepSeek API spend reaches $40. Let running ones finish, then cut the longest lengths first. Run DeepSeek jobs only off-peak: avoid 20:00–23:00 and 01:00–05:00 US Eastern.
5. **Opus 5.5 reference line.** Use a Console organization API key with the Batch API. Never batch-script against a Claude subscription. It is a closed-model reference, not an uncompressed control, and it is compared only with 1017's `high` thinking setting.
6. **Model alias drift.** Every API call logs the date and the `model` field the API returns, because `deepseek-flash` may later point to a newer model.
7. **Scoring.** Use the official benchmark scoring as the headline number. Add the no-answer twin and the five-category script scoring from [`shared/README.md`](shared/README.md). No LLM-as-judge for the main results; humans only audit samples.
8. **Frozen rules.** After the freeze (planned 11/14), the shared rules change only through a PR both teammates approve.
9. **Large files.** No datasets, weights, checkpoints or raw outputs in git. `.gitignore` already covers the usual paths; keep new ones out too.
10. **AI-use policy.** The course's AI-use and disclosure policy is still being confirmed with the instructor (see the open questions in `docs/plan.md`). Follow it once it is known.

## Conventions

- Python. Pin versions (kvpress, transformers, SGLang) in each track's requirements file.
- Each experiment writes a config file and a log next to its outputs, so any number in the paper can be traced to a run.
- Randomize call order so cache state is not tied to an experimental condition.
- Branch per change, PR into `main`.
