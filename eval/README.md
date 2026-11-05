# Evaluation line

Suggested owner: Yihan.

- Synthetic task generators (RULER style, adjustable difficulty): single-needle retrieval, two-hop variable tracking in both orders, and a verbatim random-string copy task (bonus).
  - Order ①: `B=5 … A=B … A=?`
  - Order ②: `A=B … B=5 … A=?`
- Lengths 1K / 2K / 4K required, 8K bonus. Item counts set in week 1 from inference speed.
- A0 ceiling check (gate 1): the original must get near-perfect two-hop, or there is nothing to lose.
- Evaluate every group; perplexity and an LM-harness subset (e.g. HellaSwag, ARC-Easy, PIQA) for the replication part.

Week 1 gets the whole pipeline working on A0 without waiting for training.

Deliverables: results tables and the main figure (two-hop accuracy × length × group).

## Code

_Not written yet._
