import sys, time, re, pandas as pd, numpy as np
from transformers import AutoTokenizer
TOK, SAMPLE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
tk = AutoTokenizer.from_pretrained(TOK)
S = pd.read_parquet(SAMPLE)
def tmpl_b(r): return f"Problem:\n{r.problem}\n\nSolution:\n<think>\n{r.reasoning_content}\n</think>\n\n{r.content}"
def tmpl_a(r): return f"Problem:\n{r.problem}\n\nSolution:\n{r.content}"
def tmpl_q(r): return f"Problem:\n{r.problem}\n\nSolution:\n"   # prompt part (loss-masked)
fields = {
  'tok_full_b': [tmpl_b(r) for r in S.itertuples()],
  'tok_full_a': [tmpl_a(r) for r in S.itertuples()],
  'tok_prompt': [tmpl_q(r) for r in S.itertuples()],
  'tok_rc':     S.reasoning_content.tolist(),
  'tok_ct':     S.content.tolist(),
}
S['chars_full_b'] = [len(x) for x in fields['tok_full_b']]
t0 = time.time()
for k, texts in fields.items():
    enc = tk(texts, add_special_tokens=False)['input_ids']
    S[k] = [len(e) for e in enc]
    print(k, "done", f"{time.time()-t0:.0f}s", flush=True)
num_re = re.compile(r'(?<![A-Za-z_\\])\d+(?:\.\d+)?')
S['n_numbers_rc'] = [len(num_re.findall(x)) for x in S.reasoning_content]
S['n_numbers_ct'] = [len(num_re.findall(x)) for x in S.content]
S.drop(columns=['reasoning_content','content']).to_parquet(OUT)
print("wrote", OUT)
