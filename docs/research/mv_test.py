from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig
cases = [
    # (gold_str, pred_str, note)
    ("$\\frac{1}{2}$", "The answer is $\\boxed{0.5}$.", "fraction vs decimal in boxed"),
    ("$\\left( 3, \\frac{\\pi}{2} \\right)$", "So we get \\boxed{(3, \\frac{\\pi}{2})}", "MATH-500 row0 tuple"),
    ("$10$", "First $x=3$ then ... Final: \\boxed{10}", "boxed after other latex"),
    ("$10$", "\\boxed{7} wait, recheck: \\boxed{10}", "two boxed, last correct"),
    ("$10$", "\\boxed{10} wait, recheck: \\boxed{7}", "two boxed, last wrong"),
    ("$10$", "Final Answer: The final answer is $10$. I hope it is correct.", "minerva format"),
    ("$10$", "the answer is 10", "plain number no latex"),
    ("$[2,5)$", "\\boxed{[2,5)}", "interval"),
    ("$x \\in [2,5)$", "\\boxed{[2,5)}", "gold relation"),
    ("$\\text{(C)}$", "\\boxed{C}", "MC letter"),
]
for g, p, note in cases:
    gp = parse(g); pp = parse(p)
    pp0 = parse(p, extraction_config=[LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()])
    print(f"{note:32s} gold={gp} pred={pp} verify={verify(gp, pp)} | boxed-prio0 pred={pp0} verify={verify(gp, pp0)}")
