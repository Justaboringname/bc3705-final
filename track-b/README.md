# Track B — compression sweep on Llama-3.1-8B (kvpress) + HalluKV replication

Owner: _unassigned_. Whether this track stays in scope is an open question now that the team is two people.

- Factorial sweep: out-of-window budget `64 / 256 / 1024 / uncompressed` × length `2K / 8K / 32K` × distance `64 / 320`, SnapKV with `window_size` 8.
- A kvpress press subclass that randomly forces evidence to be kept or evicted, plus evidence-replaced twin documents.
- Scaled-down HalluKV replication on MultiNews (direction only).
- Needs a GPU with ≥24 GB VRAM.

Full settings: [docs/plan.md](../docs/plan.md#track-b--real-compression-sweep-on-llama-main-experiment-acl-replication--owner-needed).
