"""Shared constants and helpers for the data pipeline (protocol §3).

No heavy imports at module level, so the unit tests run anywhere.
"""
from __future__ import annotations

import hashlib
import json
import string
from pathlib import Path

# ---------------------------------------------------------------- pins (§3.1)

DATA_SEED = "3705"
DATASET = "nvidia/Nemotron-SFT-Math-v4"
DATASET_REV = "84d42ad0cb960f07f951b9baa9ed2b46a5a18c66"
N_SHARDS = 12
COT_SHARDS = tuple(range(8))            # COT rows live only in shards 0-7 [D]
TOKENIZER = "Qwen/Qwen3-4B-Base"
TOKENIZER_REV = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
MATH500 = "HuggingFaceH4/MATH-500"
MATH500_REV = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MATH500_SHA256 = "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"
GSM8K = "openai/gsm8k"
GSM8K_REV = "740312add88f781978c0658806c59bc2815b9866"
GSM8K_FILE = "main/test-00000-of-00001.parquet"

EXPECT_COT_ROWS = 285_516               # [D], dataset card
EXPECT_COT_BY_SOURCE = {"AoPS": 51_961, "Math StackExchange": 233_555}

# ---------------------------------------------------------------- template (Appendix A.1)

INSTR = "\nPlease reason step by step, and put your final answer within \\boxed{}."
MAX_LEN = 4096
EOS_ID = 151643
THINK_OPEN_IDS = [151667, 198]          # "<think>\n"
THINK_CLOSE_IDS = [198, 151668, 271]    # "\n</think>\n\n"

# ---------------------------------------------------------------- sizes (§3.2 steps 10-11)

N_DEV = 200
N_EXEMPLARS = 16
EXEMPLAR_SETS = 4
EXEMPLAR_MAX_PROBLEM_TOK = 150
EXEMPLAR_MAX_CONTENT_TOK = 400
SUBSETS = {"N100": (1, 100), "N300": (1, 300), "N1k": (1, 1000), "N3k": (1, 3000), "N100-d1": (3001, 3100)}
LAST_USED_RANK = 3100
MIN_ELIGIBLE = LAST_USED_RANK + N_DEV + N_EXEMPLARS   # 3,316, gate 1a (b)

# ---------------------------------------------------------------- paths

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"                    # gitignored: dataset text never goes into git (§3.7)
RAW = DATA / "raw"
POOL = DATA / "pool"
MANIFESTS = ROOT / "manifests"          # ids, counts and hashes only; committed (§3.6)


def shard_name(i: int) -> str:
    return f"train-{i:05d}-of-{N_SHARDS:05d}.parquet"


# ---------------------------------------------------------------- hashing and order (§3.2 steps 7, 9)

def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def problem_id(problem: str) -> str:
    """sha256 of the exact `problem` string (§3.2 step 7)."""
    return sha256_hex(problem)


def order_key(x: str) -> str:
    """Sort key of the fixed order: sha256("3705:" + x), for a problem_id or a uuid (§3.2 step 9)."""
    return sha256_hex(f"{DATA_SEED}:{x}")


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- template

def train_text(problem: str, reasoning: str, content: str) -> tuple[str, str]:
    """Appendix A.1. Identical to docs/research/corrupt_ref.py::train_text."""
    prompt = f"Problem:\n{problem}{INSTR}\n\nSolution:\n<think>\n"
    target = f"{reasoning}\n</think>\n\n{content}"
    return prompt, target


def check_tokenizer(tok) -> None:
    """§3.2 step 3. Guards the tokenizer.json trap (raw `tokenizers` splits <think>)."""
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    assert enc("<think>\n") == THINK_OPEN_IDS, enc("<think>\n")
    assert enc("\n</think>\n\n") == THINK_CLOSE_IDS, enc("\n</think>\n\n")
    assert tok.eos_token_id == EOS_ID, tok.eos_token_id


def load_tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REV)
    check_tokenizer(tok)
    return tok


# ---------------------------------------------------------------- \boxed{} (§3.2 step 6, §3.4, §5.6)

BOXED = "\\boxed{"


def last_boxed_span(s: str):
    """(start, end) of the last brace-balanced \\boxed{...} in s, or None.
    Same matcher as docs/research/corrupt_ref.py, so C1k protects the same span."""
    i = s.rfind(BOXED)
    while i != -1:
        j, depth = i + len(BOXED), 1
        while j < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        if depth == 0:
            return (i, j)
        i = s.rfind(BOXED, 0, i)
    return None


def single_boxed(content: str):
    """The `\\boxed{X}` string if `content` has exactly one \\boxed and it is brace-balanced, else None.
    Counting every `\\boxed` occurrence (also unbraced or unbalanced ones) makes this the strict reading
    of "exactly one brace-balanced \\boxed{}" (§3.2 step 6)."""
    if content.count("\\boxed") != 1:
        return None
    span = last_boxed_span(content)
    return content[span[0]:span[1]] if span else None


def wrap_gold(expected_answer: str) -> str:
    """Gold string for Math-Verify (§3.2 step 6): as it is if already delimited, else wrapped in $...$."""
    return expected_answer if expected_answer.startswith(("\\(", "\\[", "$")) else "$" + expected_answer + "$"


# ---------------------------------------------------------------- normalisation (§3.3)

_PUNCT_TO_SPACE = str.maketrans({c: " " for c in string.punctuation})


def norm_tokens(s: str) -> list[str]:
    """Lower-case, every ASCII punctuation character -> space, split on whitespace ([D]'s "space" variant)."""
    return s.lower().translate(_PUNCT_TO_SPACE).split()


def norm_text(s: str) -> str:
    return " ".join(norm_tokens(s))


# ---------------------------------------------------------------- blocklist (§3.6)

def benchmark_of(matched_id: str) -> str:
    return "GSM8K" if matched_id.startswith("gsm8k-test/") else "MATH-500"


def checks_by_benchmark(entries) -> dict:
    """{benchmark: {check: number of blocked problems}} from blocklist lines (their "hits" field)."""
    out: dict[str, dict[str, int]] = {}
    for e in entries:
        for check, ids in e["hits"].items():
            for bench in sorted({benchmark_of(i) for i in ids}):
                out.setdefault(bench, {}).setdefault(check, 0)
                out[bench][check] += 1
    return {b: dict(sorted(c.items())) for b, c in sorted(out.items())}


# ---------------------------------------------------------------- files

def write_jsonl(path: str | Path, rows) -> int:
    """One JSON object per line, UTF-8, "\\n" line ends, keys in insertion order.
    The byte layout is part of the contract: manifests/hashes.json pins the sha256 of every built file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
