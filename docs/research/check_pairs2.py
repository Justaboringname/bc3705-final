import sys, pandas as pd
from transformers import AutoTokenizer
R = pd.read_parquet(sys.argv[1]); tk = AutoTokenizer.from_pretrained(sys.argv[2])
R['chars_full_b'] = len("Problem:\n") + R.problem.str.len() + len("\n\nSolution:\n<think>\n") + R.rc_chars + len("\n</think>\n\n") + R.ct_chars
for u in ['ultra_dsv4_cot_aops_rs0_000011774','ultra_dsv4_cot_aops_rs0_000018979','ultra_dsv4_cot_aops_rs0_000008202']:
    p = R[R.uuid==u].problem.iloc[0]
    g = R[R.problem==p]
    print(u, "COT rows:", len(g), "chars_full_b:", sorted(g.chars_full_b.tolist()), "approx tokens @2.64 chars/tok (AoPS median):", [round(c/2.641) for c in sorted(g.chars_full_b)], "in sample:", g.in_sample.sum())
