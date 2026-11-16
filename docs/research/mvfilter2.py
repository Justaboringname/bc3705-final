"""Step-6 answer filter on the <=4096 (final template) rows of the 5,000-row sample.
argv: sample.parquet tokdir"""
import sys, collections, random
import pyarrow.parquet as pq

from math_verify import parse, verify
S = pq.read_table(sys.argv[1], columns=['uuid','source','problem','expected_answer','reasoning_content','content']).to_pandas()

INSTR = "\nPlease reason step by step, and put your final answer within \\boxed{}."
NT = dict(l.rstrip("\n").split("\t") for l in open(sys.argv[2]))
def last_boxed(s):
    i = s.rfind("\\boxed{")
    while i != -1:
        j, d = i + 7, 1
        while j < len(s) and d:
            d += {"{": 1, "}": -1}.get(s[j], 0); j += 1
        if d == 0: return s[i:j]
        i = s.rfind("\\boxed{", 0, i)
    return None
def nbox(s): return s.count("\\boxed{")
rows = []
for r in S.itertuples():
    n = int(NT[r.uuid])
    if n > 4096: continue
    b = last_boxed(r.content); ea = r.expected_answer
    d = ea.strip().startswith(("\\(", "\\[", "$"))
    ok_raw = bool(verify(parse(ea), parse(b))) if b else False
    ok_wrap = ok_raw if d else (bool(verify(parse("$" + ea + "$"), parse(b))) if b else False)
    rows.append((r.uuid, r.source, r.problem, n, nbox(r.content) == 1, d, ok_raw, ok_wrap, ea, b))
import pandas as pd
E = pd.DataFrame(rows, columns=['uuid','source','problem','n','one_box','delim','ok_raw','ok_wrap','ea','b'])
print("eligible rows:", len(E))
print("exactly one \\boxed{ in content:", int(E.one_box.sum()))
for col in ('ok_raw', 'ok_wrap'):
    F = E[E.one_box & E[col]]
    print(f"{col}: pass {len(F)}/{len(E)} = {len(F)/len(E):.3f}; AoPS share of passers {(F.source=='AoPS').mean():.3f}; mean n {F.n.mean():.0f} (all eligible {E.n.mean():.0f})")
    print("   by source pass rate:", E.groupby('source')[col].mean().round(3).to_dict())
random.seed(1)
fails = E[~E.ok_wrap]
for i in random.sample(range(len(fails)), 12):
    f = fails.iloc[i]; print("FAIL", f.source, "| EA:", f.ea[:120].replace("\n"," "), "| BOX:", f.b[:120].replace("\n"," "))
