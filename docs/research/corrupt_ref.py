"""Reference implementation of the C1k number corruption and S1k step shuffle (protocol v1 draft).
Usage: python -I corrupt_ref.py            -> runs the toy example
       python -I corrupt_ref.py SAMPLE TOKDIR -> measures on the <=4096 rows of the 5,000-row sample
"""
import hashlib, math, re, sys
import numpy as np

MASTER_SEED = 3705
NUM_RE = re.compile(r'(?<![A-Za-z_\\\d])\d+(?:\.\d+)?')
INSTR = "\nPlease reason step by step, and put your final answer within \\boxed{}."

def example_rng(uid, tag):
    h = hashlib.sha256(f"{MASTER_SEED}:{tag}:{uid}".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))

def last_boxed_span(s):
    """(start, end) of the last brace-balanced \\boxed{...} in s, or None."""
    i = s.rfind("\\boxed{")
    while i != -1:
        j, depth = i + len("\\boxed{"), 1
        while j < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0); j += 1
        if depth == 0:
            return (i, j)
        i = s.rfind("\\boxed{", 0, i)
    return None

def new_number(old, rng):
    ip, _, fp = old.partition(".")
    while True:
        digs = []
        for pos, ch in enumerate(ip):
            lo = 1 if (pos == 0 and len(ip) > 1) else 0
            digs.append(str(rng.integers(lo, 10)))
        new = "".join(digs)
        if fp:
            new += "." + "".join(str(rng.integers(0, 10)) for _ in fp)
        if new != old:
            return new

def corrupt(uid, reasoning, content, rate=0.5):
    """Corrupt ceil(rate*m) of the m numbers found in reasoning + content,
    never touching the last \\boxed{...} of content. Returns (reasoning', content', m, k)."""
    protect = last_boxed_span(content)
    spans = []  # (field, start, end, text)
    for fname, text in (("r", reasoning), ("c", content)):
        for mt in NUM_RE.finditer(text):
            if fname == "c" and protect and mt.start() < protect[1] and mt.end() > protect[0]:
                continue
            spans.append((fname, mt.start(), mt.end(), mt.group()))
    m = len(spans)
    k = math.ceil(rate * m)
    rng = example_rng(uid, "c1k")
    chosen = set(rng.choice(m, size=k, replace=False).tolist()) if k else set()
    out = {"r": list(reasoning), "c": list(content)}
    for idx in sorted(chosen):
        f, a, b, old = spans[idx]
        new = new_number(old, rng)
        assert len(new) == len(old)
        out[f][a:b] = list(new)
    return "".join(out["r"]), "".join(out["c"]), m, k

def shuffle_steps(uid, reasoning):
    """S1k: split on blank lines; keep first and last paragraph; permute the middle ones."""
    paras = reasoning.split("\n\n")
    if len(paras) < 4:
        return reasoning, len(paras), False
    mid = paras[1:-1]
    rng = example_rng(uid, "s1k")
    perm = rng.permutation(len(mid)).tolist()
    while perm == list(range(len(mid))):  # redraw identity permutations
        perm = rng.permutation(len(mid)).tolist()
    return "\n\n".join([paras[0]] + [mid[i] for i in perm] + [paras[-1]]), len(paras), perm != list(range(len(mid)))

def train_text(problem, reasoning, content):
    prompt = f"Problem:\n{problem}{INSTR}\n\nSolution:\n<think>\n"
    target = f"{reasoning}\n</think>\n\n{content}"
    return prompt, target

if __name__ == "__main__":
    if len(sys.argv) == 1:
        r = ("We need 3x + 5 = 20, so 3x = 15 and x = 5.\n\nWait, let me check: 3(5) + 5 = 20. Yes.\n\n"
             "So the answer is 5.")
        c = "Subtract 5 from both sides: 3x = 15. Divide by 3: x = 5.\n\n\\boxed{5}"
        r2, c2, m, k = corrupt("toy-0001", r, c)
        print("m =", m, "k =", k)
        print("REASONING BEFORE:\n" + r + "\nREASONING AFTER:\n" + r2)
        print("CONTENT BEFORE:\n" + c + "\nCONTENT AFTER:\n" + c2)
        s, n, changed = shuffle_steps("toy-0001", "P0\n\nP1\n\nP2\n\nP3\n\nP4")
        print("S1k toy:", repr(s), n, changed)
        sys.exit()
    import pandas as pd
    from transformers import AutoTokenizer
    S = pd.read_parquet(sys.argv[1]); tk = AutoTokenizer.from_pretrained(sys.argv[2])
    assert tk("<think>\n", add_special_tokens=False)["input_ids"] == [151667, 198]
    eos = tk.convert_tokens_to_ids("<|endoftext|>"); assert eos == 151643
    def ntok(s): return len(tk(s, add_special_tokens=False)["input_ids"])
    rows = []
    for r in S.itertuples():
        p, t = train_text(r.problem, r.reasoning_content, r.content)
        n_final = ntok(p) + ntok(t) + 1  # + EOS
        rows.append((r.uuid, r.source, n_final, ntok(p)))
    L = pd.DataFrame(rows, columns=["uuid", "src2", "n_final", "n_prompt"])
    S = S.merge(L, on="uuid")
    E = S[S.n_final <= 4096].copy()
    print(f"final template incl. instruction + EOS: <=4096 share = {len(E)}/{len(S)} = {len(E)/len(S):.4f}")
    print("eligible AoPS share:", round((E.source == "AoPS").mean(), 4))
    print("eligible n_final mean/p50/p90:", round(E.n_final.mean(), 1), int(E.n_final.median()), int(E.n_final.quantile(.9)))
    print("eligible prompt tokens p50/p90/max:", int(E.n_prompt.median()), int(E.n_prompt.quantile(.9)), int(E.n_prompt.max()))
    ms, dtok, fr_dig, boxed_ok, npara, shuf_changed = [], [], [], 0, [], 0
    for r in E.itertuples():
        r2, c2, m, k = corrupt(r.uuid, r.reasoning_content, r.content)
        ms.append(m)
        b0, b1 = last_boxed_span(r.content), last_boxed_span(c2)
        if b0 and b1 and r.content[b0[0]:b0[1]] == c2[b1[0]:b1[1]]: boxed_ok += 1
        d_old = sum(ch.isdigit() for ch in r.reasoning_content + r.content)
        d_diff = sum(a != b for a, b in zip(r.reasoning_content + r.content, r2 + c2))
        fr_dig.append(d_diff / d_old if d_old else 0)
        p, t = train_text(r.problem, r.reasoning_content, r.content)
        p2, t2 = train_text(r.problem, r2, c2)
        dtok.append(ntok(t2) - ntok(t))
        s, n, ch = shuffle_steps(r.uuid, r.reasoning_content); npara.append(n); shuf_changed += ch
    ms, dtok, fr_dig, npara = map(np.array, (ms, dtok, fr_dig, npara))
    print(f"n eligible rows = {len(E)}")
    print("numbers per example (reasoning+content, excl. final box) p10/p50/p90/min:", np.percentile(ms, [10, 50, 90]).tolist(), ms.min())
    print("rows with 0 numbers:", int((ms == 0).sum()), "; rows with < 10 numbers:", int((ms < 10).sum()))
    print("share of digit characters changed p10/p50/p90:", np.round(np.percentile(fr_dig, [10, 50, 90]), 3).tolist())
    print("final \\boxed{} identical after corruption:", boxed_ok, "/", len(E))
    print("target token delta after corruption: min/max/nonzero:", dtok.min(), dtok.max(), int((dtok != 0).sum()))
    print("paragraphs per reasoning (split on blank line) p10/p50/p90:", np.percentile(npara, [10, 50, 90]).tolist())
    print("rows with < 4 paragraphs (S1k leaves unchanged):", int((npara < 4).sum()), "; rows actually permuted:", shuf_changed)
