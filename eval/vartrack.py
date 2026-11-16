"""Synthetic two-hop variable-tracking items (RULER Variable Tracking style) and their scorer.

Each item hides `n_chains` variable chains in filler text:

    VAR ROOT = 12345.      (root line)
    VAR ALIAS = ROOT.      (alias line)

Order 1: every chain's root line comes before its alias line ("B=5 ... A=B ... A=?").
Order 2: every chain's alias line comes before its root line ("A=B ... B=5 ... A=?").
One-hop asks for a root variable's value; two-hop asks for an alias variable's value.

Design choices that differ from the gate-1 Colab generator (see results/2026-11-05-gate1.md):
- The candidate values always have distinct first digits, and the scorer asserts that the
  candidates' token sequences diverge at a single position, so a 4-way comparison is never tied.
- `target_len` is the length of the test portion only; in-context examples are extra and their
  tokens are reported separately, so length labels stay accurate.
- Order 1 and order 2 versions of an item can be built from the same structure (same names,
  values, filler and positions; only the line order inside each chain differs), which allows a
  paired order-1 vs order-2 comparison.

SmolLM2's tokenizer splits " 12345" into " " + one token per digit, so the scorer reads the
digit token, not the shared space token.
"""

import random
import string

NOISE = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again."
HEADER = ("Read the text below. It hides some variable assignments. A variable is assigned either a "
          "number or another variable.\n\n")
QUESTION = "Question: What is the value of VAR {name}? Answer:"


def _names(rng, k, length=5):
    out = set()
    while len(out) < k:
        out.add("".join(rng.choice(string.ascii_uppercase) for _ in range(length)))
    return list(out)


def _values(rng, k):
    """k five-digit values whose first digits are all different."""
    firsts = rng.sample(range(1, 10), k)
    return [str(f) + "".join(str(rng.randrange(10)) for _ in range(4)) for f in firsts]


class Structure:
    """Everything about an item except the order, so both orders can be rendered from it."""

    def __init__(self, rng, n_chains=4):
        names = _names(rng, 2 * n_chains)
        self.roots = names[:n_chains]
        self.aliases = names[n_chains:]
        self.values = _values(rng, n_chains)
        seq = [i for i in range(n_chains) for _ in range(2)]
        rng.shuffle(seq)
        self.line_seq = seq          # chain index for each of the 2*n_chains line slots
        self.target = rng.randrange(n_chains)
        self.gap_u = sorted(rng.random() for _ in seq)  # relative positions in the filler, in [0, 1)

    def lines(self, order):
        seen, out = set(), []
        for c in self.line_seq:
            first = c not in seen
            seen.add(c)
            root_line = f"VAR {self.roots[c]} = {self.values[c]}."
            alias_line = f"VAR {self.aliases[c]} = {self.roots[c]}."
            if order == 1:
                out.append(root_line if first else alias_line)
            else:
                out.append(alias_line if first else root_line)
        return out

    def body(self, order, n_noise):
        lines = self.lines(order)
        gaps = [min(int(u * (n_noise + 1)), n_noise) for u in self.gap_u]
        units, li = [], 0
        for g in range(n_noise + 1):
            while li < len(lines) and gaps[li] == g:
                units.append(lines[li])
                li += 1
            if g < n_noise:
                units.append(NOISE)
        return " ".join(units)

    def question(self, hop):
        name = self.roots[self.target] if hop == 1 else self.aliases[self.target]
        return QUESTION.format(name=name)


def n_tokens(tok, text):
    return len(tok(text, add_special_tokens=False)["input_ids"])


def build_test_text(tok, struct, order, hop, target_len, noise_tokens):
    """Header + body + question, padded with filler toward target_len tokens."""
    q = struct.question(hop)
    render = lambda k: HEADER + struct.body(order, k) + "\n\n" + q
    base = n_tokens(tok, render(0))
    n_noise = max(0, round((target_len - base) / noise_tokens))
    if n_noise:  # one correction pass, since joined filler tokenizes slightly differently
        actual = n_tokens(tok, render(n_noise))
        n_noise = max(0, n_noise + round((target_len - actual) / noise_tokens))
    return render(n_noise)


def make_examples(tok, rng, n_shots, noise_tokens, example_len=160):
    """Solved short examples to prepend (few-shot)."""
    blocks = []
    for _ in range(n_shots):
        s = Structure(rng)
        text = build_test_text(tok, s, rng.choice([1, 2]), rng.choice([1, 2]), example_len, noise_tokens)
        blocks.append(text + " " + s.values[s.target])
    return "\n\n".join(blocks) + ("\n\n" if blocks else "")


def make_pair(tok, seed, hop, target_len, n_shots=0, n_chains=4):
    """Order-1 and order-2 items built from one structure (paired)."""
    rng = random.Random(seed)
    noise_tokens = n_tokens(tok, NOISE + " ")
    struct = Structure(rng, n_chains)
    shots = make_examples(tok, rng, n_shots, noise_tokens)
    items = {}
    for order in (1, 2):
        test = build_test_text(tok, struct, order, hop, target_len, noise_tokens)
        items[order] = {
            "prompt": shots + test,
            "answer": struct.values[struct.target],
            "candidates": list(struct.values),
            "target": struct.target,
            "order": order,
            "hop": hop,
            "target_len": target_len,
            "test_tokens": n_tokens(tok, test),
            "shot_tokens": n_tokens(tok, shots) if shots else 0,
            "seed": seed,
        }
    return items


def make_train_example(tok, rng, lengths, two_hop_frac, noise_tokens):
    """One zero-shot training sequence: (input_ids, labels) with loss on the answer only."""
    s = Structure(rng)
    order = rng.choice([1, 2])
    hop = 2 if rng.random() < two_hop_frac else 1
    text = build_test_text(tok, s, order, hop, rng.choice(lengths), noise_tokens)
    prompt_ids = tok(text, add_special_tokens=False)["input_ids"]
    ans_ids = tok(" " + s.values[s.target], add_special_tokens=False)["input_ids"]
    return prompt_ids + ans_ids, [-100] * len(prompt_ids) + ans_ids


def candidate_split(tok, item):
    """Shared prefix ids, the divergence position's token id per candidate, and the target's index."""
    seqs = [tok(item["prompt"] + " " + c, add_special_tokens=False)["input_ids"] for c in item["candidates"]]
    d = 0
    while all(len(s) > d for s in seqs) and len({s[d] for s in seqs}) == 1:
        d += 1
    prefix = seqs[0][:d]
    assert all(s[:d] == prefix for s in seqs), "candidates do not share a common prefix"
    cand_tok = [s[d] for s in seqs]
    assert len(set(cand_tok)) == len(cand_tok), "candidates collide at the divergence token"
    return prefix, cand_tok, item["target"]


def score(logits_last, cand_tok, target):
    """logits_last: 1-D tensor over the vocabulary at the divergence position."""
    lp = logits_last.float().log_softmax(-1)
    cand_lp = [lp[t].item() for t in cand_tok]
    pred = max(range(len(cand_lp)), key=lambda i: cand_lp[i])
    top1 = int(lp.argmax().item())
    return {
        "pred": pred,
        "correct": pred == target,
        "top1_correct": top1 == cand_tok[target],
        "cand_logprobs": cand_lp,
    }
