import sys, math, pandas as pd, numpy as np
S = pd.read_parquet(sys.argv[1]); R = pd.read_parquet(sys.argv[2])
N_COT = 285516; N_SRC = {'AoPS': 51961, 'Math StackExchange': 233555}
def wilson(k, n, z=1.959964):
    p = k/n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    return (c-h)/d, (c+h)/d
TH = [2048, 4096, 6144, 8192]
P = [.1,.25,.5,.75,.9,.99]
print("sample n =", len(S), "| by source:", S.source.value_counts().to_dict())
for col, label in [('tok_full_b','(b) Problem+<think>reasoning</think>+content'), ('tok_full_a','(a) Problem+content only'),
                   ('tok_rc','reasoning_content alone'), ('tok_ct','content alone'), ('tok_prompt','prompt part "Problem:\\n{problem}\\n\\nSolution:\\n"')]:
    print(f"\n### {label} [{col}]")
    for name, g in [('ALL', S)] + list(S.groupby('source')):
        q = g[col].quantile(P).round(0).astype(int).tolist()
        print(f"  {name:20s} n={len(g):5d} p10/25/50/75/90/99 = {q}  mean={g[col].mean():.0f} max={g[col].max()}")
print("\n### Threshold shares for (b) full training text (tokens, no EOS) with Wilson 95% CI")
for name, g in [('ALL', S)] + list(S.groupby('source')):
    n = len(g)
    parts = []
    for T in TH:
        k = int((g.tok_full_b <= T).sum()); lo, hi = wilson(k, n)
        parts.append(f"<= {T}: {k}/{n} = {k/n:.4f} [{lo:.4f}, {hi:.4f}]")
    print(f"  {name}: " + " | ".join(parts))
print("\n  with EOS appended (tokens+1 <= T), ALL:", {T: round(float((S.tok_full_b+1 <= T).mean()),4) for T in TH})
print("\n### Threshold shares for (a) content-only text, ALL:", {T: round(float((S.tok_full_a <= T).mean()),4) for T in TH})
print("\n### Extrapolation of COT rows with (b) <= T to the full COT population (share x population; per-source then summed)")
for T in TH:
    tot = 0; lo_t = 0; hi_t = 0; segs = []
    for src, Np in N_SRC.items():
        g = S[S.source==src]; k = int((g.tok_full_b <= T).sum()); n = len(g); lo, hi = wilson(k, n)
        tot += k/n*Np; lo_t += lo*Np; hi_t += hi*Np; segs.append(f"{src}≈{k/n*Np:,.0f}")
    k = int((S.tok_full_b<=T).sum()); lo, hi = wilson(k, len(S))
    print(f"  <= {T}: stratified ≈ {tot:,.0f} rows (CI-bounds summed {lo_t:,.0f}–{hi_t:,.0f}); simple ≈ {k/len(S)*N_COT:,.0f} [{lo*N_COT:,.0f}, {hi*N_COT:,.0f}]; " + ", ".join(segs))
print("\n### Source mix inside the (b) <= T subset (sample)")
for T in TH:
    g = S[S.tok_full_b <= T]
    print(f"  <= {T}: n={len(g)} ", (g.source.value_counts(normalize=True).round(4)).to_dict(), "| full COT mix AoPS=0.1820")
# chars/token
S['cpt'] = S.chars_full_b / S.tok_full_b
print("\n### chars per token (b):", {k: round(v,3) for k, v in S.groupby('source').cpt.median().to_dict().items()}, "overall median", round(S.cpt.median(),3), "p1/p99", round(S.cpt.quantile(.01),3), round(S.cpt.quantile(.99),3))
# calibrated population estimate: char cutoff per threshold chosen on the sample to match share, check agreement
R['chars_full_b'] = len("Problem:\n") + R.problem.str.len() + len("\n\nSolution:\n<think>\n") + R.rc_chars + len("\n</think>\n\n") + R.ct_chars
SS = S.merge(R[['uuid','chars_full_b']].rename(columns={'chars_full_b':'chars_chk'}), on='uuid')
assert (SS.chars_chk == SS.chars_full_b).all(), "char recompute mismatch"
print("\n### Calibrated (char-based) population estimate — NOT exact, model-based")
for T in TH:
    best = None
    for C in np.arange(T*2.0, T*4.5, 10):
        agree = ((S.chars_full_b <= C) == (S.tok_full_b <= T)).mean()
        if best is None or agree > best[1]: best = (C, agree)
    C, agree = best
    pop = R[R.chars_full_b <= C]
    print(f"  <= {T}: char cutoff {C:.0f} (sample agreement {agree:.4f}) -> population rows {len(pop):,} ({len(pop)/N_COT:.4f}); by source {pop.source.value_counts().to_dict()}; unique problems {pop.problem.nunique():,}")
print("\n### numbers per reasoning trace (regex \\d+(\\.\\d+)?), relevant to the number-corruption control")
for name, g in [('ALL', S), ('(b)<=4096', S[S.tok_full_b<=4096])]:
    print(f"  {name}: n_numbers_rc p10/50/90 = {g.n_numbers_rc.quantile([.1,.5,.9]).round(0).astype(int).tolist()} ; n_numbers_ct p50 = {int(g.n_numbers_ct.median())}")
# problem-level in the sample
print("\n### rows per problem among sampled rows:", S.problem.value_counts().value_counts().to_dict())
