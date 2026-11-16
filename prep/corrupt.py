r"""§3.4 C1k number corruption and §3.5 S1k step shuffle.

The functions follow docs/research/corrupt_ref.py, the reference implementation that produced
Appendix B, with one difference: the number regex is compiled with re.ASCII, because §3.4 defines a
number as "a run of ASCII digits". The reference script's `\d` also matches non-ASCII decimal digits
such as U+1D7D9, and replacing one of those with an ASCII digit changes the token count. On text
without such digits the two give identical output (prep/tests checks this); materialize.py counts the
examples where they differ. Randomness is one numpy Generator per example, so the numpy build must be
the one pinned in requirements-prep.lock (§3.6).
"""
from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

# A run of ASCII digits with an optional decimal part, not directly preceded by a letter,
# underscore, backslash or digit (§3.4).
NUM_RE = re.compile(r"(?<![A-Za-z_\\\d])\d+(?:\.\d+)?", re.ASCII)


def example_rng(uid: str, tag: str) -> np.random.Generator:
    h = hashlib.sha256(f"{C.DATA_SEED}:{tag}:{uid}".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def new_number(old: str, rng: np.random.Generator) -> str:
    """Redraw every digit; no leading zero on an integer part of two or more digits; never equal to `old`."""
    ip, _, fp = old.partition(".")
    while True:
        digs = []
        for pos in range(len(ip)):
            lo = 1 if (pos == 0 and len(ip) > 1) else 0
            digs.append(str(rng.integers(lo, 10)))
        new = "".join(digs)
        if fp:
            new += "." + "".join(str(rng.integers(0, 10)) for _ in fp)
        if new != old:
            return new


def number_spans(reasoning: str, content: str) -> list[tuple[str, int, int, str]]:
    """Every number in the reasoning and the write-up, except those inside the final \\boxed{} of the write-up."""
    protect = C.last_boxed_span(content)
    spans = []
    for field, text in (("r", reasoning), ("c", content)):
        for mt in NUM_RE.finditer(text):
            if field == "c" and protect and mt.start() < protect[1] and mt.end() > protect[0]:
                continue
            spans.append((field, mt.start(), mt.end(), mt.group()))
    return spans


def corrupt(uid: str, reasoning: str, content: str, rate: float = 0.5):
    """Corrupt ceil(rate * m) of the m numbers. Returns (reasoning', content', m, k)."""
    spans = number_spans(reasoning, content)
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


def shuffle_steps(uid: str, reasoning: str):
    """Split on blank lines; keep the first and last paragraph; permute the middle ones (never the identity).
    Returns (reasoning', n_paragraphs, changed)."""
    paras = reasoning.split("\n\n")
    if len(paras) < 4:
        return reasoning, len(paras), False
    mid = paras[1:-1]
    rng = example_rng(uid, "s1k")
    perm = rng.permutation(len(mid)).tolist()
    while perm == list(range(len(mid))):
        perm = rng.permutation(len(mid)).tolist()
    return "\n\n".join([paras[0]] + [mid[i] for i in perm] + [paras[-1]]), len(paras), True


def corruption_stats(reasoning: str, content: str, reasoning2: str, content2: str, m: int, k: int) -> dict:
    """Per-example numbers for manifests/c1k_stats.json."""
    old, new = reasoning + content, reasoning2 + content2
    assert len(old) == len(new)
    diff = [(a, b) for a, b in zip(old, new) if a != b]
    assert all(a.isdigit() and b.isdigit() for a, b in diff), "a non-digit character changed"
    n_digits = sum(ch.isascii() and ch.isdigit() for ch in old)
    spans_old = number_spans(reasoning, content)
    spans_new = number_spans(reasoning2, content2)
    assert [s[:3] for s in spans_old] == [s[:3] for s in spans_new], "number positions moved"
    return {"m": m, "k": k, "numbers_changed": sum(a[3] != b[3] for a, b in zip(spans_old, spans_new)),
            "digits": n_digits, "digits_changed": len(diff)}
