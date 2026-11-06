import sys, json, pyarrow.parquet as pq
path, idx = sys.argv[1], int(sys.argv[2])
pf = pq.ParquetFile(path)
t = pf.read_row_group(0)
r = t.slice(idx,1).to_pylist()[0]
def trunc(s, n=600):
    if s is None: return None
    return s if len(s) <= n else s[:n//2] + f" …[{len(s)} chars]… " + s[-n//2:]
for k,v in r.items():
    if k == 'messages':
        print("messages: n=", len(v))
        for m in v:
            print("  role=", m['role'], "| name=", m['name'], "| tool_call_id=", m['tool_call_id'], "| tool_calls=", None if m['tool_calls'] is None else len(m['tool_calls']))
            print("    content:", repr(trunc(m['content'])))
            print("    reasoning_content:", repr(trunc(m['reasoning_content'])))
            if m['tool_calls']:
                for tc in m['tool_calls'][:2]: print("    tc:", trunc(json.dumps(tc), 300))
    elif k == 'tools':
        print("tools:", None if v is None else [trunc(json.dumps(x),300) for x in v])
    else:
        print(f"{k}:", repr(trunc(v) if isinstance(v,str) else v))
