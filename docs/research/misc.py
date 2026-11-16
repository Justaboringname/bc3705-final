import sys, json, collections, pandas as pd, pyarrow.parquet as pq
R = pd.read_parquet(sys.argv[1]); MATH = sys.argv[2]; GSM = sys.argv[3]
m = [json.loads(l) for l in open(MATH)]
print("MATH-500 fields:", list(m[0].keys()))
print("  level counts:", dict(sorted(collections.Counter(x['level'] for x in m).items())))
print("  subject counts:", dict(collections.Counter(x['subject'] for x in m)))
g = pq.read_table(GSM).to_pandas(); print("GSM8K test fields:", list(g.columns), "rows", len(g), "| answer has '####':", g.answer.str.contains('####').mean())
R['chars_full_b'] = len("Problem:\n") + R.problem.str.len() + len("\n\nSolution:\n<think>\n") + R.rc_chars + len("\n</think>\n\n") + R.ct_chars
R['le'] = R.chars_full_b <= 11422
G = R.groupby('problem').agg(n=('le','size'), k=('le','sum'), source=('source','first'))
el = G[G.k>0]
print("calibrated <=4096: problems with >=1 eligible row:", len(el), "| all rows eligible:", int((el.k==el.n).sum()), f"({(el.k==el.n).mean():.3f})", "| eligible rows per eligible problem: mean", round(el.k.mean(),3))
print("  by source:", {s: (len(x), round((x.k==x.n).mean(),3)) for s, x in el.groupby('source')})
print("  total unique COT problems:", len(G), "by source:", G.source.value_counts().to_dict())
