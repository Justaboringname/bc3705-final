import sys, pandas as pd
R = pd.read_parquet(sys.argv[1]); S = pd.read_parquet(sys.argv[2])
m = S.merge(R[['uuid','n_boxed_ct','boxed_unparsed_ct']], on='uuid')
mm = m[m.n_boxed_ct>=2]
print("sample rows with >=2 boxed:", len(mm))
import re
for _, r in mm.head(3).iterrows():
    idx = [x.start() for x in re.finditer(r'\\boxed', r.content)]
    print("---", r.uuid, "| expected:", r.expected_answer[:120])
    for i in idx[:4]: print("   ...", repr(r.content[max(0,i-80):i+100]))
