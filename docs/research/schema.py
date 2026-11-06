import sys, pyarrow.parquet as pq, pyarrow.compute as pc
for path in sys.argv[1:]:
    pf = pq.ParquetFile(path)
    print("==", path.split('/')[-1], "rows", pf.metadata.num_rows, "row_groups", pf.metadata.num_row_groups)
    print(pf.schema_arrow)
    t = pf.read(columns=['subset','license','source','dataset'])
    for c in ['subset','license','source','dataset']:
        vc = pc.value_counts(t[c]).to_pylist()
        print(c, vc)
    # cross tab subset x source
    import collections
    ct = collections.Counter(zip(t['subset'].to_pylist(), t['source'].to_pylist(), t['license'].to_pylist()))
    print("subset x source x license", dict(ct))
