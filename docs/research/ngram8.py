"""8-gram (and 13-gram) overlap, punctuation->space normalisation, all unique COT problems vs MATH-500 / GSM8K test."""
import sys, json, string, collections, pyarrow.parquet as pq
META, STRUCT, MATH, GSM = sys.argv[1:5]
meta = pq.read_table(META, columns=['problem','subset','source','uuid']).to_pandas()
cot = meta[meta.subset=='cot']
probs = cot.groupby('problem').agg(source=('source','first'), n_rows=('uuid','size')).reset_index()
R = pq.read_table(STRUCT, columns=['problem','rc_chars','ct_chars']).to_pandas()
R['chars'] = len("Problem:\n") + R.problem.str.len() + len("\n\nSolution:\n<think>\n") + R.rc_chars + len("\n</think>\n\n") + R.ct_chars
elig = R.groupby('problem').chars.min() <= 11422
math = [json.loads(l) for l in open(MATH)]
gsm = pq.read_table(GSM).to_pandas()
SPC = str.maketrans({c: ' ' for c in string.punctuation})
def norm(s): return s.lower().translate(SPC).split()
for N in (13, 8):
    for bname, items in [('MATH-500', [(m['unique_id'], m['problem']) for m in math]),
                         ('GSM8K-test', [(f"g{i}", q) for i, q in enumerate(gsm.question)])]:
        idx = collections.defaultdict(set); short = 0
        for bid, p in items:
            t = norm(p)
            if len(t) < N: short += 1
            for i in range(len(t)-N+1): idx[tuple(t[i:i+N])].add(bid)
        hit_b, hit_p = set(), []
        for j, p in enumerate(probs.problem):
            t = norm(p); b = set()
            for i in range(len(t)-N+1):
                b |= idx.get(tuple(t[i:i+N]), set())
            if b: hit_b |= b; hit_p.append(j)
        rows = int(probs.n_rows.iloc[hit_p].sum()) if hit_p else 0
        src = collections.Counter(probs.source.iloc[hit_p]) if hit_p else {}
        ne = sum(1 for j in hit_p if elig.get(probs.problem.iloc[j], False))
        print(f"N={N} {bname}: bench items too short={short}; bench items with >=1 hit={len(hit_b)}; "
              f"COT problems hit={len(hit_p)} ({rows} rows; by source {dict(src)}); of which char-eligible (<=4096 est.)={ne}", flush=True)
