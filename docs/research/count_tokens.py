import sys, json, statistics
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
ctx = open(sys.argv[2]).read()
print("vocab_size(with added)", tok.get_vocab_size(with_added_tokens=True))
print("minerva 4-shot prompt tokens (doc0):", len(tok.encode(ctx).ids))
rows = [json.loads(l) for l in open(sys.argv[3])]
pl = [len(tok.encode(r["problem"]).ids) for r in rows]
sl = [len(tok.encode(r["solution"]).ids) for r in rows]
q = lambda xs, p: sorted(xs)[int(p*(len(xs)-1))]
print("MATH-500 problem tokens: median", statistics.median(pl), "p95", q(pl,.95), "max", max(pl))
print("MATH-500 reference solution tokens: median", statistics.median(sl), "p95", q(sl,.95), "max", max(sl))
