import sys, json, pandas as pd, pyarrow.parquet as pq
META, MATH = sys.argv[1:3]
meta = pq.read_table(META, columns=['uuid','problem','expected_answer','subset']).to_pandas()
math = {json.loads(l)['unique_id']: json.loads(l) for l in open(MATH)}
pairs = [('test/precalculus/1201.json','ultra_dsv4_cot_aops_rs0_000011774'),
         ('test/intermediate_algebra/362.json','ultra_dsv4_cot_aops_rs0_000018979'),
         ('test/intermediate_algebra/1300.json','ultra_dsv4_cot_aops_rs0_000008202')]
for b, u in pairs:
    r = meta[meta.uuid==u].iloc[0]
    same = meta[(meta.problem==r.problem)]
    print(b, "| MATH-500 answer:", repr(math[b]['answer']), "| COT expected_answer:", repr(r.expected_answer), "| rows with this problem (COT+TIR):", same.subset.value_counts().to_dict())
