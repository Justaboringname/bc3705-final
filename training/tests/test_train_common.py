"""CPU unit tests for training/train_common.py (no GPU, no model download).

The real tokenizer is checked by setup_env.sh verify and at the start of every run;
here a tiny fake tokenizer with the same special-token ids exercises the logic.
"""
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training"))
import train_common as C  # noqa: E402

SPECIALS = {"<think>": 151667, "</think>": 151668, "<|endoftext|>": 151643, "<|vision_pad|>": 151654}


class FakeTok:
    """Specials -> their Qwen ids, '\\n\\n' -> 271, '\\n' -> 198, other chars -> 1000 + ord."""
    eos_token_id = C.EOS_ID

    def __call__(self, s, add_special_tokens=False):
        assert add_special_tokens is False
        ids, i = [], 0
        while i < len(s):
            for sp, tid in SPECIALS.items():
                if s.startswith(sp, i):
                    ids.append(tid)
                    i += len(sp)
                    break
            else:
                if s.startswith("\n\n", i):
                    ids.append(271)
                    i += 2
                elif s[i] == "\n":
                    ids.append(198)
                    i += 1
                else:
                    ids.append(1000 + ord(s[i]))
                    i += 1
        return {"input_ids": ids}

    def convert_tokens_to_ids(self, t):
        return SPECIALS[t]


ROW = {"uuid": "u0", "problem": "What is 1+1?", "reasoning_content": "1+1=2.", "content": "\\boxed{2}"}


def test_template_matches_research_reference():
    p, t = C.train_text("P", "R", "S")
    assert p == "Problem:\nP\nPlease reason step by step, and put your final answer within \\boxed{}.\n\nSolution:\n<think>\n"
    assert t == "R\n</think>\n\nS"


def test_check_tokenizer_accepts_fake():
    C.check_tokenizer(FakeTok())


def test_encode_example_labels():
    tok = FakeTok()
    ex = C.encode_example(tok, ROW)
    ids, lab, n_p = ex["input_ids"], ex["labels"], ex["n_prompt"]
    assert ids[n_p - 2:n_p] == C.THINK_OPEN_IDS
    assert lab[:n_p] == [C.IGNORE] * n_p
    assert lab[n_p:] == ids[n_p:]
    assert ids[-1] == C.EOS_ID and lab[-1] == C.EOS_ID
    assert ids.count(C.THINK_CLOSE_ID) == 1
    assert ex["n_target"] == len(ids) - n_p


def test_encode_example_never_truncates():
    row = dict(ROW, reasoning_content="x" * 5000)
    with pytest.raises(ValueError, match="4096"):
        C.encode_example(FakeTok(), row)


def test_encode_example_rejects_think_tags_in_data():
    with pytest.raises(ValueError):
        C.encode_example(FakeTok(), dict(ROW, reasoning_content="a</think>b"))


def _batch(rows):
    tok = FakeTok()
    exs = [C.encode_example(tok, r) for r in rows]
    feats = [{"input_ids": e["input_ids"], "labels": e["labels"], "example_idx": i} for i, e in enumerate(exs)]
    batch = C.Collator(tensor_fn=lambda x: x)(feats)
    return exs, batch


def test_collator_pads_and_check_batch_passes():
    rows = [ROW, dict(ROW, uuid="u1", reasoning_content="longer reasoning here.")]
    exs, batch = _batch(rows)
    L = max(len(e["input_ids"]) for e in exs)
    assert all(len(r) == L for r in batch["input_ids"])
    short = batch["input_ids"][0]
    assert short[len(exs[0]["input_ids"]):] == [C.PAD_ID] * (L - len(exs[0]["input_ids"]))
    assert batch["example_idx"] == [0, 1]
    assert C.check_batch(batch, exs) == 2


def test_check_batch_catches_unmasked_prompt():
    exs, batch = _batch([ROW])
    batch["labels"][0][0] = batch["input_ids"][0][0]
    with pytest.raises(AssertionError, match="labels differ"):
        C.check_batch(batch, exs)


def test_check_batch_catches_missing_eos():
    exs, batch = _batch([ROW])
    exs[0]["labels"][-1] = C.IGNORE        # e.g. a collator that masks the EOS
    batch["labels"][0][len(exs[0]["labels"]) - 1] = C.IGNORE
    with pytest.raises(AssertionError, match="not EOS"):
        C.check_batch(batch, exs)


@pytest.mark.parametrize("n,epochs,total,warm", [
    (100, 3, 39, 1), (300, 3, 114, 3), (1000, 3, 375, 11), (1000, 1, 125, 4), (3000, 3, 1125, 34)])
def test_protocol_4_4_table(n, epochs, total, warm):
    assert epochs * C.steps_per_epoch(n) == total
    assert C.warmup_steps(total) == warm


def test_lora_param_count():
    assert C.EXPECTED_LORA_PARAMS == 132_120_576


@pytest.mark.parametrize("name", ["_template.yaml", "smoke-s0.yaml"])
def test_shipped_configs_are_valid(name):
    cfg = yaml.safe_load((ROOT / "configs" / "runs" / name).read_text())
    errs = C.validate_config(cfg, allow_null_precision=True)
    if name == "_template.yaml":   # the template has no sha yet; everything else must hold
        errs = [e for e in errs if "train_file_sha256" not in e]
    assert errs == []


def test_validate_config_catches_changed_hyperparameter():
    cfg = yaml.safe_load((ROOT / "configs" / "runs" / "smoke-s0.yaml").read_text())
    cfg["fixed"]["learning_rate"] = 2e-4
    cfg["run"]["warmup_steps"] = 0.03
    errs = C.validate_config(cfg, allow_null_precision=True)
    assert any("learning_rate" in e for e in errs)
    assert any("warmup_steps" in e for e in errs)


def test_load_rows_rejects_duplicates(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text("\n".join(json.dumps(ROW) for _ in range(2)))
    with pytest.raises(ValueError, match="duplicate"):
        C.load_rows(p)


# ---- deviation 5 (setup 2), conditional: e* loader and config check

def test_load_think_patch_checks_length_and_sha(tmp_path):
    import hashlib
    raw = bytes(range(256)) * 20                      # 5,120 bytes = bf16 x 2,560
    f = tmp_path / "e.bf16"
    f.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    assert C.load_think_patch(f, sha) == raw
    with pytest.raises(ValueError, match="sha256"):
        C.load_think_patch(f, "0" * 64)
    (tmp_path / "short.bf16").write_bytes(raw[:-2])
    with pytest.raises(ValueError, match="bytes"):
        C.load_think_patch(tmp_path / "short.bf16", sha)


def test_validate_think_patch():
    assert C.validate_think_patch({}) == []
    ok = {"think_patch": {"row": 151668, "file": "x", "sha256": "y"}}
    assert C.validate_think_patch(ok) == []
    assert C.validate_think_patch({"think_patch": {"row": 151667, "file": "x", "sha256": "y"}})
    assert C.validate_think_patch({"think_patch": {"row": 151668}})
