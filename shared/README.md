# Shared scoring rules and harness

Owner: Cooper. Used by every track. **Planned freeze: 11/14.** After that, changes need a PR both teammates approve.

## Scoring

1. **Official score first.** Report each benchmark's official metric unchanged (e.g. MRCR's SequenceMatcher similarity).
2. **No-answer twin.** Every context is asked twice: the official question, and a question about something that is not there.
   - MRCR: ask for a k larger than the number of matching items.
   - RULERv2: ask for a key that was never inserted.
3. **Five categories.** Classify every output:

   | Category | Meaning |
   |---|---|
   | `correct` | Matches the gold answer (or correctly says it is absent, on a no-answer item) |
   | `abstain` | Says the answer is not in the context, when it is |
   | `misattribution` | Returns content that is in the context but is the wrong item |
   | `fabrication` | Returns content that is not in the context |
   | `invalid` | Unparseable or off-format; goes to human review |

   Definitions follow SimpleQA and AbstentionBench. Always report (hit, false alarm) as a pair.
4. **Script scoring only for main results.** MRCR: compare the output with every item in the conversation. RULERv2: compare with the registered value. No LLM grading, no whole-text matching.
5. **Mechanism probe.** Small sample from the RULERv2 generator: lengthen only by prepending text, holding evidence-to-end distance at `64 / 320 / 4K / 64K`.
6. **Instructions after the document.** The answer format goes at the end. Score only the final answer; keep the reasoning trace.
7. **Stratified human audit.** At least 100 per category, every fabrication sample, auditors blind to condition.

## Code

_Not written yet._ Planned: item generators for the no-answer twins, the five-category classifier, and a run logger that records config, date and the returned model field.
