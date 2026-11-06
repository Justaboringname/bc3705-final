import sys, pandas as pd
S = pd.read_parquet(sys.argv[1]); T = pd.read_parquet(sys.argv[2])[['uuid','tok_full_b','tok_rc','tok_ct','tok_prompt']]
M = S.merge(T, on='uuid')
c = M[(M.source=='Math StackExchange') & (M.tok_full_b.between(700, 1000))].sort_values('uuid').iloc[0]
def tr(s, a=500, b=300): return s if len(s) <= a+b else s[:a] + f"\n…[{len(s)-a-b} chars omitted]…\n" + s[-b:]
print("uuid:", c.uuid, "| shard", c.shard, "row", c.row_in_shard, "| source:", c.source, "| url:", c.url)
print("tokens: full_b", c.tok_full_b, "prompt", c.tok_prompt, "reasoning", c.tok_rc, "content", c.tok_ct)
print("expected_answer:", repr(c.expected_answer))
print("problem:", repr(c.problem))
print("messages[0] (user).content = problem + '\\nPlease reason step by step, and put your final answer within \\\\boxed{}.'")
print("messages[1] (assistant).reasoning_content (truncated):\n" + tr(c.reasoning_content))
print("messages[1] (assistant).content (truncated):\n" + tr(c.content, 400, 300))
