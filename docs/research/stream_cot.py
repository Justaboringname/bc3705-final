# Stream the `messages` column of every COT row group (shards 0-7) at the pinned revision.
# Full-population structural stats for all COT rows + extraction of a seeded uniform sample.
import sys, time, collections, json
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
REV = "84d42ad0cb960f07f951b9baa9ed2b46a5a18c66"
META, LOCAL0, OUTDIR = sys.argv[1], sys.argv[2], sys.argv[3]
SEED, NSAMP = 3705, 5000
meta = pq.read_table(META).to_pandas()
cot = meta[meta.subset == 'cot'].reset_index(drop=True)
rng = np.random.default_rng(SEED)
samp_idx = np.sort(rng.choice(len(cot), size=NSAMP, replace=False))
cot['in_sample'] = False
cot.loc[samp_idx, 'in_sample'] = True
key = {(int(s), int(r)): i for i, (s, r) in enumerate(zip(cot.shard, cot.row_in_shard))}

def boxed_spans(s):
    """Return list of contents of \\boxed{...} with brace matching."""
    out, i = [], 0
    while True:
        j = s.find('\\boxed', i)
        if j < 0: return out
        k = j + len('\\boxed')
        while k < len(s) and s[k] == ' ': k += 1
        if k >= len(s) or s[k] != '{':
            out.append(None); i = k; continue
        depth, m = 0, k
        while m < len(s):
            c = s[m]
            if c == '\\': m += 2; continue
            if c == '{': depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0: break
            m += 1
        out.append(s[k+1:m] if depth == 0 else None)
        i = m + 1

fs = HfFileSystem(token=False)
recs = [None] * len(cot)
sample_rows = []
t_start = time.time()
for shard in range(8):
    if shard == 0:
        f = open(LOCAL0, 'rb')
    else:
        f = fs.open(f"datasets/nvidia/Nemotron-SFT-Math-v4@{REV}/data/train-{shard:05d}-of-00012.parquet", 'rb', block_size=16*2**20)
    pf = pq.ParquetFile(f)
    off = 0
    for rg in range(pf.metadata.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        rows = [key.get((shard, off + r)) for r in range(n)]
        if not any(x is not None for x in rows):
            off += n; continue
        t = pf.read_row_group(rg, columns=['uuid', 'messages'])
        uu = t['uuid'].to_pylist(); msgs = t['messages'].to_pylist()
        for r in range(n):
            ci = rows[r]
            if ci is None: continue
            assert uu[r] == cot.uuid[ci], (shard, off + r)
            m = msgs[r]
            roles = tuple(x['role'] for x in m)
            asst = [x for x in m if x['role'] == 'assistant']
            a = asst[-1] if asst else {}
            rc = a.get('reasoning_content'); ct = a.get('content') or ''
            user = next((x['content'] for x in m if x['role'] == 'user'), '')
            bx = boxed_spans(ct)
            rec = dict(roles='|'.join(roles), n_tool_calls=sum(len(x['tool_calls'] or []) for x in m),
                       rc_null=rc is None, rc_empty=(rc is not None and rc.strip() == ''),
                       rc_chars=len(rc or ''), ct_chars=len(ct), user_chars=len(user or ''),
                       think_in_ct=('<think>' in ct or '</think>' in ct),
                       think_in_rc=(rc is not None and ('<think>' in rc or '</think>' in rc)),
                       n_boxed_ct=len(bx), n_boxed_distinct_ct=len(set(bx)), boxed_unparsed_ct=sum(b is None for b in bx),
                       n_boxed_rc=(rc or '').count('\\boxed'),
                       user_suffix_ok=(user or '').endswith("Please reason step by step, and put your final answer within \\boxed{}."),
                       user_eq_problem_plus_suffix=((user or '') == cot.problem[ci] + "\nPlease reason step by step, and put your final answer within \\boxed{}."),
                       last_boxed_ct=(bx[-1] if bx else None))
            recs[ci] = rec
            if cot.in_sample[ci]:
                sample_rows.append(dict(cot_index=int(ci), uuid=uu[r], shard=shard, row_in_shard=off + r,
                                        source=cot.source[ci], problem=cot.problem[ci], expected_answer=cot.expected_answer[ci],
                                        reasoning_content=rc, content=ct, url=cot.url[ci]))
        off += n
        print(f"shard {shard} rg {rg} done ({time.time()-t_start:.0f}s)", flush=True)
    f.close()
missing = sum(r is None for r in recs)
print("missing recs:", missing)
R = pd.DataFrame(recs) if False else None
import pandas as pd
R = pd.concat([cot[['uuid','shard','row_in_shard','source','problem','expected_answer','in_sample']], pd.DataFrame(recs)], axis=1)
R.to_parquet(f"{OUTDIR}/cot_struct_all.parquet")
pd.DataFrame(sample_rows).to_parquet(f"{OUTDIR}/cot_sample5000.parquet")
print("sample rows:", len(sample_rows), "seed", SEED, "elapsed", time.time()-t_start)
