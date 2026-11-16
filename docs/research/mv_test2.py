from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig
from latex2sympy2_extended import NormalizationConfig
gold = parse("$10$")
long_gap = " Hmm, let me double-check this result by recomputing the sum from scratch carefully once more. "
preds = {
 "two boxed, short comma gap, last correct": "\\boxed{7} wait, recheck: \\boxed{10}",
 "two boxed, long gap (>70 chars), last correct": "\\boxed{7}" + long_gap + "So the answer is \\boxed{10}",
 "two boxed, long gap, last wrong": "\\boxed{10}" + long_gap + "So the answer is \\boxed{7}",
 "unclosed boxed (truncated gen)": "so the answer is \\boxed{10",
 "no answer at all": "I am not sure.",
}
cfg_last = [LatexExtractionConfig(boxed_match_priority=0, normalization_config=NormalizationConfig(basic_latex=True, units=True, malformed_operators=True, nits=True, boxed="last", equations=False)), ExprExtractionConfig()]
for k, p in preds.items():
    a = parse(p); b = parse(p, extraction_config=cfg_last)
    print(f"{k:48s} default={a} -> {verify(gold, a)} | boxed=last,prio0={b} -> {verify(gold, b)}")
