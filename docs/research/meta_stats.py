import sys, re, collections, pyarrow.parquet as pq
T = pq.read_table(sys.argv[1]).to_pandas()
cot = T[T.subset=='cot']
print("COT rows", len(cot))
for src, g in cot.groupby('source'):
    nu = g.problem.nunique()
    print(f"  {src}: rows={len(g)} unique_problem={nu} rows/problem={len(g)/nu:.3f}")
nu_all = cot.problem.nunique()
print(f"  ALL COT unique problems={nu_all} rows/problem={len(cot)/nu_all:.3f}")
vc = cot.problem.value_counts()
print("  COT problem multiplicity distribution:", vc.value_counts().sort_index().to_dict())
# uuid pattern
pat = re.compile(r'^ultra_dsv4_(cot|tir)_(aops|stackexchange)_rs(\d+)_(\d+)$')
m = cot.uuid.str.extract(pat)
print("  uuid pattern match rate:", m[0].notna().mean())
print("  rs values (COT):", m[2].value_counts().sort_index().to_dict())
print("  uuid unique:", T.uuid.nunique(), "of", len(T))
# problem shared between COT and TIR
tir = T[T.subset=='tir']
sp = set(cot.problem); st = set(tir.problem)
print("TIR unique problems", len(st), "| problems in both COT and TIR:", len(sp & st))
print("used_in values:", collections.Counter(tuple(x) for x in T.used_in).most_common(10))
print("url null share by source (COT):", cot.groupby('source').url.apply(lambda s: s.isna().mean()).to_dict())
# does multiplicity correlate with rs index? same problem rows, rs ids
dup = vc[vc>1].index[:3]
for p in dup:
    print("  dup example uuids:", cot[cot.problem==p].uuid.tolist()[:8], "| expected answers same:", cot[cot.problem==p].expected_answer.nunique()==1)
