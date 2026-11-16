import sys, pandas as pd, numpy as np
R = pd.read_parquet(sys.argv[1])
print("rows", len(R))
print("role sequences:", R.roles.value_counts().to_dict())
print("tool calls total:", int(R.n_tool_calls.sum()))
print("reasoning_content null:", int(R.rc_null.sum()), " empty:", int(R.rc_empty.sum()))
print("'<think>' or '</think>' literal in content:", int(R.think_in_ct.sum()), " in reasoning_content:", int(R.think_in_rc.sum()))
print("user msg == problem + '\\nPlease reason step by step, and put your final answer within \\boxed{}.':", R.user_eq_problem_plus_suffix.mean(), int((~R.user_eq_problem_plus_suffix).sum()), "exceptions")
def dist(s):
    return {'0': int((s==0).sum()), '1': int((s==1).sum()), '>=2': int((s>=2).sum())}
for name, g in [('ALL', R)] + list(R.groupby('source')):
    n = len(g)
    d = dist(g.n_boxed_ct)
    print(f"[{name}] n={n} \\boxed in content: {d} | share exactly one = {d['1']/n:.4f}")
    multi = g[g.n_boxed_ct >= 2]
    print(f"    of >=2: all-identical boxed contents = {int((multi.n_boxed_distinct_ct==1).sum())} / {len(multi)}; unparsed boxed (no brace / unbalanced) rows = {int((g.boxed_unparsed_ct>0).sum())}")
    print(f"    rows with >=1 \\boxed in reasoning_content: {int((g.n_boxed_rc>0).sum())} ({(g.n_boxed_rc>0).mean():.4f})")
    # 'one final answer' under a looser definition: >=1 boxed and all boxed in content identical
    loose = ((g.n_boxed_ct>=1) & (g.n_boxed_distinct_ct==1)).mean()
    print(f"    share with >=1 boxed and all identical (single distinct answer) = {loose:.4f}")
    for c in ['rc_chars','ct_chars','user_chars']:
        q = g[c].quantile([.1,.25,.5,.75,.9,.99]).round(0).astype(int).to_dict()
        print(f"    {c} pctl {q} mean {g[c].mean():.0f}")
# samples with 0 boxed: show 2 contents
z = R[R.n_boxed_ct==0].head(3)
print("zero-boxed examples uuids:", z.uuid.tolist())
