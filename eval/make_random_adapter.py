#!/usr/bin/env python
"""The randomly initialised r = 64 PEFT adapter of the week-1 LoRA parity test (protocol §5.3).

  python eval/make_random_adapter.py                       # -> checkpoints/random-r64/, prints the sha256
  python eval/make_random_adapter.py --out DIR --seed 3705

§5.3: "use a randomly initialised r = 64 PEFT adapter built on the Mac (B ~ N(0, 0.02)), so the eval line does not
wait for a trained adapter". The adapter has the trained adapters' shape and format, so the parity test exercises
the same serving path (§4.3, training/train_common.py FIXED; docs/decisions.md: the trained adapters are fp32):
  - LoRA on q, k, v, o, gate, up, down of all 36 layers, r = 64, lora_alpha = 64, dropout 0, no bias:
    132,120,576 parameters (C.T.EXPECTED_LORA_PARAMS), shapes from the pinned config.json;
  - A (r x in) as PEFT's default init, kaiming_uniform_(a=sqrt(5)), i.e. U(-1/sqrt(in), 1/sqrt(in));
    B (out x r) ~ Normal(mean 0, std 0.02) instead of PEFT's zeros, so the adapter changes the model;
  - one numpy Generator, default_rng(seed), drawn layer by layer in FIXED["target_modules"] order, A then B;
  - adapter_model.safetensors in float32 with PEFT's key names
    (base_model.model.model.layers.<i>.<self_attn|mlp>.<proj>.lora_<A|B>.weight), and an adapter_config.json that
    PEFT loads and that vLLM's PEFTHelper accepts (bias none, no modules_to_save, no DoRA, init_lora_weights true).
No torch and no PEFT are needed: numpy and safetensors build the files; the base weights are never downloaded
(only config.json, for the shapes). The sha256 of adapter_model.safetensors is printed for the --adapter-sha256
flags of logprob_ref.py and logprob_vllm.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

R = C.T.FIXED["lora_r"]                        # 64
ALPHA = C.T.FIXED["lora_alpha"]                # 64
TARGETS = tuple(C.T.FIXED["target_modules"])   # q, k, v, o, gate, up, down
B_STD = 0.02                                   # §5.3 "B ~ N(0, 0.02)", read as a standard deviation
SEED = 3705
DEFAULT_OUT = ROOT / "checkpoints" / "random-r64"
# §4.2 architecture from the pinned config.json
ARCH_4_2 = {"num_hidden_layers": 36, "hidden_size": 2560, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "intermediate_size": 9728}

# ---------------------------------------------------------------- shapes


def module_shapes(cfg: dict) -> dict[str, tuple[int, int]]:
    """{module path: (in_features, out_features)} of every LoRA target of a Qwen3 decoder, in layer order and
    TARGETS order. Paths are those of Qwen3ForCausalLM (model.layers.<i>.self_attn.q_proj, ...)."""
    h, inter = cfg["hidden_size"], cfg["intermediate_size"]
    hd = cfg.get("head_dim") or h // cfg["num_attention_heads"]
    q, kv = cfg["num_attention_heads"] * hd, cfg["num_key_value_heads"] * hd
    io = {"q_proj": ("self_attn", h, q), "k_proj": ("self_attn", h, kv), "v_proj": ("self_attn", h, kv),
          "o_proj": ("self_attn", q, h), "gate_proj": ("mlp", h, inter), "up_proj": ("mlp", h, inter),
          "down_proj": ("mlp", inter, h)}
    return {f"model.layers.{i}.{io[m][0]}.{m}": io[m][1:] for i in range(cfg["num_hidden_layers"]) for m in TARGETS}


def n_lora_params(shapes: dict[str, tuple[int, int]], r: int = R) -> int:
    return sum(r * (i + o) for i, o in shapes.values())


def check_arch(cfg: dict) -> None:
    """The pinned config must be the §4.2 architecture, and the adapter must have §4.3's parameter count."""
    bad = {k: cfg.get(k) for k, v in ARCH_4_2.items() if cfg.get(k) != v}
    if bad:
        raise ValueError(f"config.json differs from §4.2: {bad}")
    n = n_lora_params(module_shapes(cfg))
    if n != C.T.EXPECTED_LORA_PARAMS:
        raise ValueError(f"{n:,} LoRA parameters, §4.3 expects {C.T.EXPECTED_LORA_PARAMS:,}")

# ---------------------------------------------------------------- weights and config


def lora_key(module: str, which: str) -> str:
    """PEFT's saved name (adapter name removed), as vLLM's parse_fine_tuned_lora_name reads it."""
    return f"base_model.model.{module}.lora_{which}.weight"


def random_lora_state(shapes: dict[str, tuple[int, int]], r: int = R, seed: int = SEED, b_std: float = B_STD) -> dict:
    """float32 numpy arrays by PEFT key: A [r, in] ~ U(-1/sqrt(in), 1/sqrt(in)) (PEFT's default init of A),
    B [out, r] ~ Normal(0, b_std). One Generator; modules in `shapes` order, A before B."""
    import numpy as np
    rng = np.random.default_rng(seed)
    out = {}
    for module, (fan_in, fan_out) in shapes.items():
        bound = 1.0 / np.sqrt(fan_in)
        out[lora_key(module, "A")] = rng.uniform(-bound, bound, size=(r, fan_in)).astype(np.float32)
        out[lora_key(module, "B")] = rng.normal(0.0, b_std, size=(fan_out, r)).astype(np.float32)
    return out


def adapter_config(r: int = R, alpha: int = ALPHA) -> dict:
    """adapter_config.json: the fields of a PEFT LoraConfig that describe this adapter. Missing fields take PEFT's
    defaults; vLLM's PEFTHelper reads r, lora_alpha, target_modules and rejects bias, DoRA, modules_to_save and
    non-default inits."""
    return {"alpha_pattern": {}, "base_model_name_or_path": C.BASE_MODEL, "bias": "none", "fan_in_fan_out": False,
            "inference_mode": True, "init_lora_weights": True, "layers_pattern": None, "layers_to_transform": None,
            "lora_alpha": alpha, "lora_bias": False, "lora_dropout": C.T.FIXED["lora_dropout"],
            "modules_to_save": None, "peft_type": "LORA", "r": r, "rank_pattern": {}, "revision": C.BASE_REVISION,
            "target_modules": list(TARGETS), "task_type": "CAUSAL_LM", "use_dora": False, "use_rslora": False}


def save_adapter(out_dir: Path, state: dict, config: dict, recipe: dict, overwrite: bool = False) -> str:
    """Write adapter_model.safetensors (float32, metadata format=pt as PEFT writes it), adapter_config.json and
    random_adapter_recipe.json. Returns the sha256 of adapter_model.safetensors."""
    from safetensors.numpy import save_file
    out_dir = Path(out_dir)
    st = out_dir / "adapter_model.safetensors"
    if st.exists() and not overwrite:
        raise ValueError(f"{st} exists; pass --overwrite to replace it")
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(state, str(st), metadata={"format": "pt"})
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    sha = C.sha256_file(st)
    (out_dir / "random_adapter_recipe.json").write_text(json.dumps({**recipe, "adapter_sha256": sha}, indent=2)
                                                        + "\n", encoding="utf-8")
    return sha


def load_base_config(local_files_only: bool = False) -> dict:
    """config.json of the pinned base (no weights)."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(C.BASE_MODEL, "config.json", revision=C.BASE_REVISION, local_files_only=local_files_only)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build(cfg: dict, out_dir: Path, seed: int = SEED, b_std: float = B_STD, overwrite: bool = False) -> dict:
    """Shapes from `cfg`, random weights, files. Returns the recipe with the sha256."""
    import numpy as np
    shapes = module_shapes(cfg)
    recipe = {"purpose": "week-1 LoRA parity test (protocol §5.3)", "base": f"{C.BASE_MODEL}@{C.BASE_REVISION}",
              "r": R, "lora_alpha": ALPHA, "target_modules": list(TARGETS), "n_params": n_lora_params(shapes),
              "dtype": "float32", "seed": seed, "generator": "numpy.random.default_rng",
              "numpy": np.__version__, "A": "uniform(-1/sqrt(in_features), 1/sqrt(in_features)), PEFT's default init",
              "B": f"normal(mean=0, std={b_std})", "order": "layers 0..L-1, modules in target order, A then B"}
    sha = save_adapter(out_dir, random_lora_state(shapes, R, seed, b_std), adapter_config(), recipe, overwrite)
    return {**recipe, "adapter_dir": str(out_dir), "adapter_sha256": sha}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    a = ap.parse_args(argv)
    try:
        cfg = load_base_config(a.local_files_only)
        check_arch(cfg)
        rec = build(cfg, a.out, a.seed, B_STD, a.overwrite)
    except ValueError as e:
        sys.exit(f"make_random_adapter: {e}")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
