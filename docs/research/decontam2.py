import sys, json, string, collections, pandas as pd, pyarrow.parquet as pq
META, MATH, GSM = sys.argv[1:4]
N = 13
meta = pq.read_table(META, columns=['problem','subset','source','uuid']).to_pandas()
cot = meta[meta.subset=='cot'].groupby('problem').agg(source=('source','first'), uuid=('uuid','first')).reset_index()
math = [json.loads(l) for l in open(MATH)]
gsm = pq.read_table(GSM).to_pandas()
SPC = str.maketrans({c: ' ' for c in string.punctuation})
DEL = str.maketrans('', '', string.punctuation)
def norm(s, t): return s.lower().translate(t).split()
def grams(toks): return {tuple(toks[i:i+N]) for i in range(len(toks)-N+1)}
# space-mode top examples for MATH-500
idx = collections.defaultdict(set); bg = {}
for m in math:
    g = grams(norm(m['problem'], SPC)); bg[m['unique_id']] = g
    for x in g: idx[x].add(m['unique_id'])
best = {}
for j, p in enumerate(cot.problem):
    sh = collections.Counter()
    for x in grams(norm(p, SPC)):
        for b in idx.get(x, ()): sh[b] += 1
    for b, k in sh.items():
        if b not in best or k > best[b][1]: best[b] = (j, k)
print("space-mode MATH-500 matches (bench id, shared/total 13-grams):")
for b, (j, k) in sorted(best.items(), key=lambda kv: -kv[1][1]/len(bg[kv[0]])):
    print(f"  {b}: {k}/{len(bg[b])} ({k/len(bg[b]):.2f}) vs {cot.uuid[j]} [{cot.source[j]}]")
for b, (j, k) in sorted(best.items(), key=lambda kv: -kv[1][1]/len(bg[kv[0]]))[:3]:
    bp = next(m['problem'] for m in math if m['unique_id'] == b)
    print(f"\n  EXAMPLE {b} ({k}/{len(bg[b])})\n    bench: {bp[:280]!r}\n    COT  : {cot.problem[j][:280]!r}")
# blind-spot check: exact normalized equality + containment for ALL benchmark items (both normalizations)
for tname, t in [('delete', DEL), ('space', SPC)]:
    cn = [' '.join(norm(p, t)) for p in cot.problem]
    cset = set(cn)
    for bname, items in [('MATH-500', [m['problem'] for m in math]), ('GSM8K-test', list(gsm.question))]:
        bn = [' '.join(norm(p, t)) for p in items]
        exact = sum(1 for x in bn if x in cset)
        short = [x for x in bn if len(x.split()) < N]
        contain = sum(1 for x in short if len(x) > 0 and any(x in c for c in cn))
        print(f"[{tname}] {bname}: exact normalized-string matches={exact}; short (<{N} tokens) items={len(short)}, of which contained as substring in some COT problem={contain}")
