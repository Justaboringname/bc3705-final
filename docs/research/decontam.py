import sys, json, string, collections, pandas as pd, pyarrow.parquet as pq
META, STRUCT, MATH, GSM = sys.argv[1:5]
N = 13
meta = pq.read_table(META, columns=['problem','subset','source','uuid']).to_pandas()
R = pd.read_parquet(STRUCT, columns=['uuid','problem','rc_chars','ct_chars'])
R['chars_full_b'] = len("Problem:\n") + R.problem.str.len() + len("\n\nSolution:\n<think>\n") + R.rc_chars + len("\n</think>\n\n") + R.ct_chars
calib_le4096 = R.groupby('problem').chars_full_b.min() <= 11422   # calibrated cutoff from length_report
cot = meta[meta.subset=='cot']; tir = meta[meta.subset=='tir']
cot_probs = cot.groupby('problem').agg(source=('source','first'), n_rows=('uuid','size'), uuid=('uuid','first')).reset_index()
tir_only = sorted(set(tir.problem) - set(cot.problem))
math = [json.loads(l) for l in open(MATH)]
gsm = pq.read_table(GSM).to_pandas()
bench = {'MATH-500': [(m['unique_id'], m['problem']) for m in math],
         'GSM8K-test': [(f"gsm8k-test-{i}", q) for i, q in enumerate(gsm.question)]}
DEL = str.maketrans('', '', string.punctuation)
SPC = str.maketrans({c: ' ' for c in string.punctuation})
def norm(s, mode): return s.lower().translate(DEL if mode=='delete' else SPC).split()
def grams(toks): return {tuple(toks[i:i+N]) for i in range(len(toks)-N+1)}
for mode in ['delete', 'space']:
    print(f"\n===== normalization: lowercase, punctuation {'deleted' if mode=='delete' else 'replaced by space'}, whitespace split, n={N}")
    for bname, items in bench.items():
        idx = collections.defaultdict(set); bg = {}; short = 0
        for bid, p in items:
            toks = norm(p, mode); g = grams(toks); bg[bid] = g
            if len(toks) < N: short += 1
            for x in g: idx[x].add(bid)
        hits = collections.defaultdict(list)   # bid -> list of (cot problem idx, n shared)
        for j, p in enumerate(cot_probs.problem):
            g = grams(norm(p, mode))
            shared = collections.Counter()
            for x in g:
                if x in idx:
                    for bid in idx[x]: shared[bid] += 1
            for bid, k in shared.items(): hits[bid].append((j, k))
        nb = len(items)
        matched = sorted(hits)
        frac = {bid: max(k for _, k in hits[bid]) / max(1, len(bg[bid])) for bid in matched}
        n_cot_probs = len({j for bid in matched for j, _ in hits[bid]})
        n_cot_rows = sum(cot_probs.n_rows[j] for j in {j for bid in matched for j, _ in hits[bid]})
        hi = [b for b in matched if frac[b] >= 0.5]
        print(f"[{bname}] benchmark problems={nb}; with <{N} normalized tokens (can never match)={short}; "
              f"benchmark problems with >=1 shared {N}-gram vs COT problems={len(matched)}; "
              f"of which max-overlap >=50% of the benchmark item's {N}-grams={len(hi)}; COT unique problems involved={n_cot_probs} ({n_cot_rows} COT rows)")
        srcs = collections.Counter(cot_probs.source[j] for bid in matched for j, _ in hits[bid])
        print(f"   matching COT problems by source: {dict(srcs)}")
        inpool = sum(1 for bid in matched for j, _ in hits[bid] if calib_le4096.get(cot_probs.problem[j], False))
        print(f"   matching (bench,COT-problem) pairs whose COT problem has a solution under the calibrated <=4096-token cutoff: {inpool}")
        if mode == 'delete':
            for bid in sorted(matched, key=lambda b: -frac[b])[:3]:
                j, k = max(hits[bid], key=lambda x: x[1])
                bp = dict(items)[bid]
                print(f"   EXAMPLE {bid}: shared {k}/{len(bg[bid])} {N}-grams; COT uuid={cot_probs.uuid[j]} source={cot_probs.source[j]}")
                print(f"      bench: {bp[:300]!r}")
                print(f"      COT  : {cot_probs.problem[j][:300]!r}")
    # TIR-only problems quick check
    if mode == 'delete':
        for bname, items in bench.items():
            idx = set()
            for bid, p in items: idx |= grams(norm(p, mode))
            m = sum(1 for p in tir_only if grams(norm(p, mode)) & idx)
            print(f"   (aside) TIR-only problems ({len(tir_only)}) sharing >=1 {N}-gram with {bname}: {m}")
