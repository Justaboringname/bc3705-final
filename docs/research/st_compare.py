# Compare sampled tensor bytes between two HF safetensors repos via HTTP range requests.
import json, struct, subprocess, sys, hashlib
UA = "Mozilla/5.0 (research-script)"
REPOS = {
    "official": ("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539",
                 ["model-00001-of-00003.safetensors", "model-00002-of-00003.safetensors", "model-00003-of-00003.safetensors"]),
    "unsloth16": ("unsloth/Qwen3-4B-Base", "0573b584bc6b32adc84bb9c91bf9b71bea71fc40",
                  ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]),
}
def rng(url, a, b):
    out = subprocess.run(["curl", "-sL", "-A", UA, "-r", f"{a}-{b}", url], capture_output=True, check=True).stdout
    assert len(out) == b - a + 1, (url, a, b, len(out))
    return out
def headers(repo, rev, files):
    idx = {}
    for f in files:
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{f}"
        n = struct.unpack("<Q", rng(url, 0, 7))[0]
        h = json.loads(rng(url, 8, 8 + n - 1))
        h.pop("__metadata__", None)
        for k, v in h.items():
            idx[k] = (url, 8 + n, v)
    return idx
H = {k: headers(*v) for k, v in REPOS.items()}
ko, ku = set(H["official"]), set(H["unsloth16"])
print("tensors official", len(ko), "unsloth16", len(ku), "same names", ko == ku)
print("only official:", sorted(ko - ku)[:5], "only unsloth:", sorted(ku - ko)[:5])
mism = [k for k in ko & ku if (H["official"][k][2]["dtype"], H["official"][k][2]["shape"]) != (H["unsloth16"][k][2]["dtype"], H["unsloth16"][k][2]["shape"])]
print("dtype/shape mismatches:", len(mism), mism[:5])
picks = ["model.norm.weight", "model.layers.0.input_layernorm.weight", "model.layers.0.self_attn.q_norm.weight",
         "model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", "model.layers.17.mlp.gate_proj.weight",
         "model.layers.35.mlp.down_proj.weight", "model.layers.35.self_attn.o_proj.weight", "model.layers.20.self_attn.k_proj.weight"]
CH = 65536
for k in picks:
    res = []
    for name in ("official", "unsloth16"):
        url, base, meta = H[name][k]
        s, e = meta["data_offsets"]
        size = e - s
        parts = []
        if size <= 2 * CH:
            parts.append(rng(url, base + s, base + e - 1))
        else:
            parts.append(rng(url, base + s, base + s + CH - 1))
            mid = s + size // 2
            parts.append(rng(url, base + mid, base + mid + CH - 1))
            parts.append(rng(url, base + e - CH, base + e - 1))
        res.append(hashlib.sha256(b"".join(parts)).hexdigest()[:16])
    print(f"{k:45s} {H['official'][k][2]['dtype']} {H['official'][k][2]['shape']} official={res[0]} unsloth16={res[1]} equal={res[0]==res[1]}")
