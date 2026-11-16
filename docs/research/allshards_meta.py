# Range-read small columns from all 12 shards at the pinned revision (no full download).
import sys, collections, json, time
import pyarrow.parquet as pq, pyarrow as pa
from huggingface_hub import HfFileSystem
REV = "84d42ad0cb960f07f951b9baa9ed2b46a5a18c66"
OUT = sys.argv[1]
fs = HfFileSystem(token=False)
cols = ['uuid','problem','expected_answer','subset','source','license','url','used_in']
tables = []
for i in range(12):
    p = f"datasets/nvidia/Nemotron-SFT-Math-v4@{REV}/data/train-{i:05d}-of-00012.parquet"
    t0 = time.time()
    with fs.open(p, 'rb', block_size=8*2**20) as f:
        pf = pq.ParquetFile(f)
        t = pf.read(columns=cols)
    t = t.append_column('shard', pa.array([i]*t.num_rows, pa.int16()))
    t = t.append_column('row_in_shard', pa.array(list(range(t.num_rows)), pa.int32()))
    ct = collections.Counter(zip(t['subset'].to_pylist(), t['source'].to_pylist(), t['license'].to_pylist()))
    print(i, t.num_rows, dict(ct), f"{time.time()-t0:.1f}s", flush=True)
    tables.append(t)
T = pa.concat_tables(tables)
pq.write_table(T, OUT)
print("total rows", T.num_rows)
