#!/usr/bin/env python
"""Deviation 3 (docs/deviations.md): the </think> tie class of a checkpoint and its one-entry logit_bias.

  python eval/think_tie.py build --model base [--write] [--write-hashes manifests/hashes.json]   # Mac or Kaggle
  python eval/think_tie.py build --model ref --write      # Kaggle, before Ref's first generation (C_Ref)
  python eval/think_tie.py check [--m1 [--rebuild]]       # consistency; --m1: the pre-declared base values (row 4)
  python eval/think_tie.py status adopted|withdrawn --note "..." --write-hashes manifests/hashes.json

The tie class C(checkpoint) is the set of token ids whose `model.embed_tokens.weight` row lies within L2 distance
1e-3 of row 151668 (</think>), with the bf16 rows of the pinned safetensors compared in fp32. Embeddings and
lm_head are tied in both checkpoints, so for every hidden state the ids of C get logits within |h| x 1e-3 of each
other. The rule (C.tie_bias): logit_bias = {151668: ln|C|} if |C| > 1, else no logit_bias at all.

The weights are read straight from the safetensors file: header, then the bf16 bytes of the one tensor as uint16,
widened to fp32 by a 16-bit shift (exact). No torch, no model load: about 0.8 GB memory-mapped plus one fp32 chunk
at a time, so it runs in the Mac prep env as well as on Kaggle.

manifests/think_tie.json holds one entry per checkpoint (C.think_tie_entry checks it before every use):
  ids (sorted), ids_sha256 (json.dumps(sorted ids), default separators), n_class, n_class_at the four reported
  thresholds, n_bit_identical, row_sha256 (bf16 bytes of row 151668), eos_distance, bias {"151668": ln|C|} and
  logit_bias_sha256 (C.bias_sha256), plus the shard file name, its sha256 and the tensor shape.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

CHUNK_ROWS = 8192
# the values deviation 3 quotes for the base and row 4's M1 asserts (measured 2026-11-21 from the pinned shard)
M1_BASE = {"n_class": 2228, "ids_sha256_prefix": "b3c4dc4d8d118b18", "bias": 7.708859601047175}
RULE_TEXT = ("deviation 3: C = ids whose embed_tokens row is within L2 1e-3 of row 151668 (bf16 rows compared in "
             "fp32); logit_bias = {151668: ln|C|} if |C| > 1, else none")

# ---------------------------------------------------------------- safetensors, without torch


def read_header(path: Path) -> tuple[dict, int]:
    """(header dict, byte offset where the data section starts) of a safetensors file."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if not 0 < n < 100_000_000:
            raise ValueError(f"{path}: implausible safetensors header length {n}")
        header = json.loads(f.read(n).decode("utf-8"))
    return header, 8 + n


def tensor_rows_bf16(path: Path, name: str = C.THINK_TIE_TENSOR):
    """A read-only uint16 memmap [rows, cols] of a BF16 tensor (the raw bf16 bit patterns)."""
    import numpy as np
    header, base = read_header(path)
    if name not in header:
        raise ValueError(f"{path}: no tensor {name!r}")
    info = header[name]
    if info.get("dtype") != "BF16":
        raise ValueError(f"{path}: {name} is {info.get('dtype')}, expected BF16 (the pinned checkpoints store bf16)")
    rows, cols = info["shape"]
    start, end = info["data_offsets"]
    if end - start != rows * cols * 2:
        raise ValueError(f"{path}: {name} has {end - start} bytes for shape {info['shape']}")
    return np.memmap(path, dtype=np.uint16, mode="r", offset=base + start, shape=(rows, cols))


def bf16_to_f32(u16):
    """bf16 bit patterns (uint16) -> float32, exactly: bf16 is the top half of an fp32."""
    import numpy as np
    return (np.asarray(u16, dtype=np.uint32) << 16).view(np.float32)

# ---------------------------------------------------------------- the class (pure, tested on small arrays)


def tie_class(rows_u16, target: int = C.THINK_CLOSE_ID, thresholds=C.THINK_TIE_THRESHOLDS_REPORTED,
              threshold: float = C.THINK_TIE_THRESHOLD, chunk: int = CHUNK_ROWS) -> dict:
    """The tie class of `target` in a [V, H] bf16 (uint16) matrix: L2 distances in fp32, chunked."""
    import numpy as np
    v_u16 = np.asarray(rows_u16[target])
    v = bf16_to_f32(v_u16)
    n = rows_u16.shape[0]
    dist = np.empty(n, dtype=np.float64)
    same = np.zeros(n, dtype=bool)
    for i in range(0, n, chunk):
        block = np.asarray(rows_u16[i:i + chunk])
        dist[i:i + chunk] = np.linalg.norm(bf16_to_f32(block) - v, axis=1)
        same[i:i + chunk] = (block == v_u16).all(axis=1)
    ids = [int(i) for i in np.nonzero(dist <= threshold)[0]]
    if target not in ids:
        raise ValueError("the target row is not within the threshold of itself")
    bias = C.tie_bias(len(ids))
    return {"target_id": target, "threshold": threshold, "ids": ids, "n_class": len(ids),
            "ids_sha256": C.tie_ids_sha256(ids),
            "n_class_at": {f"{t:g}": int((dist <= t).sum()) for t in thresholds},
            "n_bit_identical": int(same.sum()),
            "row_sha256": C.sha256_hex_bytes(v_u16.astype("<u2").tobytes()),
            "row_norm": float(np.linalg.norm(v)),
            "eos_in_class": C.EOS_ID in ids,
            "eos_distance": float(dist[C.EOS_ID]) if C.EOS_ID < n else None,
            "bias": {str(k): b for k, b in bias.items()},
            "logit_bias_sha256": C.bias_sha256(bias)}

# ---------------------------------------------------------------- checkpoint files


def snapshot_dir(model: str, revision: str, local_files_only: bool = True) -> Path:
    """The local snapshot folder of a pinned checkpoint (hub cache). With local_files_only=False it may download
    (on Kaggle, where run_session.py predownloads the weights anyway)."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model, revision=revision, local_files_only=local_files_only,
                                  allow_patterns=["*.json", "*.safetensors"]))


def embed_shard(snap: Path, name: str = C.THINK_TIE_TENSOR) -> Path:
    """The safetensors file that holds the embedding: from model.safetensors.index.json, or the single file."""
    idx = snap / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        if name not in wm:
            raise ValueError(f"{idx}: no {name}")
        return snap / wm[name]
    single = snap / "model.safetensors"
    if single.exists():
        return single
    raise ValueError(f"{snap}: no safetensors index or model.safetensors")


def check_tied(snap: Path) -> None:
    """Both pinned checkpoints tie lm_head to embed_tokens; the rule is about the shared row, so refuse otherwise."""
    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    if cfg.get("tie_word_embeddings") is not True:
        raise ValueError(f"{snap}/config.json: tie_word_embeddings is {cfg.get('tie_word_embeddings')!r}; the "
                         f"deviation-3 rule assumes a tied lm_head")


def build_entry(model: str, revision: str, snap: Path | None = None, local_files_only: bool = True) -> dict:
    snap = Path(snap) if snap else snapshot_dir(model, revision, local_files_only)
    check_tied(snap)
    shard = embed_shard(snap)
    rows = tensor_rows_bf16(shard)
    entry = tie_class(rows)
    entry.update(model=model, revision=revision, tensor=C.THINK_TIE_TENSOR, shape=list(rows.shape),
                 shard=shard.name, shard_sha256=C.sha256_file(shard.resolve()), built_utc=C.utc_now(),
                 builder_sha256=C.sha256_file(Path(__file__)), built_at_head=C.git_commit(),
                 tree_dirty=_tree_dirty())
    return entry


def _tree_dirty() -> bool | None:
    """True if the checkout has uncommitted changes (the builder itself may then be uncommitted), None without git."""
    import subprocess
    try:
        p = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return bool(p.stdout.strip()) if p.returncode == 0 else None


REBUILD_KEYS = ("ids_sha256", "n_class", "row_sha256", "shard_sha256", "bias", "logit_bias_sha256")


def rebuild_errors(entry: dict, rebuilt: dict) -> list[str]:
    """M1 on Kaggle: the class rebuilt from that machine's copy of the weights equals the committed entry."""
    return [f"{k}: committed {entry.get(k)!r}, rebuilt {rebuilt.get(k)!r}" for k in REBUILD_KEYS
            if entry.get(k) != rebuilt.get(k)]


def set_status(doc: dict, status: str, note: str) -> dict:
    """Deviation 4 / 5: proposed -> adopted (the pilot passed and both of us signed) or -> withdrawn. Each change is
    appended to status_history with its note and time; an adopted or withdrawn rule never goes back to proposed."""
    if status not in C.THINK_TIE_STATUSES:
        raise ValueError(f"status must be one of {C.THINK_TIE_STATUSES}")
    old = doc.get("status", "proposed")
    if status == "proposed" and old != "proposed":
        raise ValueError(f"the rule is {old}; it cannot go back to proposed")
    if old == "withdrawn":
        raise ValueError("the rule is withdrawn (deviation 5); that is final")
    if not note.strip():
        raise ValueError("--note: say what decided it (e.g. the decisions.md entry of the pilot)")
    hist = list(doc.get("status_history") or [])
    hist.append({"from": old, "to": status, "note": note, "utc": C.utc_now()})
    return {**doc, "status": status, "status_history": hist}


def merge_entry(doc: dict | None, entry: dict, replace: bool = False) -> dict:
    """Add one checkpoint's entry to the manifest. An existing entry with other ids or bias is refused unless
    `replace` (a changed class would be a new deviation)."""
    doc = dict(doc or {})
    doc.setdefault("status", "proposed")
    doc.setdefault("rule", RULE_TEXT)
    doc.setdefault("threshold", C.THINK_TIE_THRESHOLD)
    doc.setdefault("target_id", C.THINK_CLOSE_ID)
    doc.setdefault("checkpoints", {})
    key = C.checkpoint_key(entry["model"], entry["revision"])
    old = doc["checkpoints"].get(key)
    if old and not replace and (old.get("ids_sha256") != entry["ids_sha256"] or old.get("bias") != entry["bias"]):
        raise ValueError(f"{key}: the manifest already holds another class (ids {old.get('ids_sha256')[:16]}); "
                         f"pass --replace only with a logged deviation")
    if old and not replace:
        return doc                     # same class: keep the first build's record
    doc["checkpoints"] = {**doc["checkpoints"], key: entry}
    return doc


def m1_errors(entry: dict) -> list[str]:
    """Row 4, M1: the base entry matches the values deviation 3 declared before the pilot."""
    errs = []
    if entry.get("n_class") != M1_BASE["n_class"]:
        errs.append(f"|C| = {entry.get('n_class')}, declared {M1_BASE['n_class']}")
    if not str(entry.get("ids_sha256", "")).startswith(M1_BASE["ids_sha256_prefix"]):
        errs.append(f"ids sha256 {str(entry.get('ids_sha256'))[:16]}, declared {M1_BASE['ids_sha256_prefix']}")
    bias = {int(k): float(v) for k, v in (entry.get("bias") or {}).items()}
    if bias != {C.THINK_CLOSE_ID: M1_BASE["bias"]}:
        errs.append(f"bias {bias}, declared {{151668: {M1_BASE['bias']}}} (one entry)")
    if C.EOS_ID in (entry.get("ids") or []):
        errs.append("EOS 151643 is in C")
    return errs

# ---------------------------------------------------------------- CLI


def record_hashes(manifest: Path, hashes: Path) -> None:
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    C.update_eval_files(hashes, C.THINK_TIE_HASH_KEY, {"sha256": C.sha256_file(manifest),
                                                       "checkpoints": sorted(doc["checkpoints"]),
                                                       "status": doc.get("status", "proposed")})
    print(f"recorded the manifest in {hashes}")


def summary(entry: dict) -> dict:
    return {k: entry.get(k) for k in ("model", "revision", "n_class", "n_class_at", "n_bit_identical", "ids_sha256",
                                      "row_norm", "eos_in_class", "eos_distance", "bias", "logit_bias_sha256",
                                      "shard", "shard_sha256")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="compute a checkpoint's tie class from its safetensors")
    b.add_argument("--model", required=True, choices=["base", "ref"])
    b.add_argument("--snapshot", type=Path, help="local snapshot folder (default: the hub cache)")
    b.add_argument("--download", action="store_true", help="allow a hub download (Kaggle); default: cache only")
    b.add_argument("--write", action="store_true", help="add the entry to --manifest")
    b.add_argument("--replace", action="store_true", help="overwrite a different existing entry (needs a deviation)")
    b.add_argument("--write-hashes", type=Path, help="also record the manifest's sha256 in this hashes.json")
    c = sub.add_parser("check", help="check every manifest entry (and, with --m1, the declared base values)")
    c.add_argument("--m1", action="store_true", help="row 4, M1: the base entry has the values deviation 3 declared")
    c.add_argument("--rebuild", action="store_true",
                   help="with --m1 (on Kaggle): rebuild the base class from this machine's weights and compare")
    c.add_argument("--download", action="store_true", help="with --rebuild: allow a hub download")
    s = sub.add_parser("status", help="set the rule's status (deviation 4: adopted; deviation 5: withdrawn)")
    s.add_argument("status", choices=C.THINK_TIE_STATUSES)
    s.add_argument("--note", required=True)
    s.add_argument("--write-hashes", type=Path, help="also record the manifest's new sha256 in this hashes.json")
    for p in (b, c, s):
        p.add_argument("--manifest", type=Path, default=C.THINK_TIE)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "build":
            model, rev = (C.BASE_MODEL, C.BASE_REVISION) if a.model == "base" else (C.REF_MODEL, C.REF_REVISION)
            entry = build_entry(model, rev, a.snapshot, local_files_only=not a.download)
            print(json.dumps(summary(entry), indent=2))
            if a.write:
                doc = json.loads(a.manifest.read_text(encoding="utf-8")) if a.manifest.exists() else None
                C.write_json(a.manifest, merge_entry(doc, entry, a.replace))
                C.think_tie_entry(model, rev, a.manifest)            # re-read and check what was written
                print(f"wrote {a.manifest}")
                if a.write_hashes:
                    record_hashes(a.manifest, a.write_hashes)
        elif a.cmd == "status":
            doc = json.loads(a.manifest.read_text(encoding="utf-8"))
            C.write_json(a.manifest, set_status(doc, a.status, a.note))
            print(f"{a.manifest}: status {doc.get('status', 'proposed')} -> {a.status}")
            if a.write_hashes:
                record_hashes(a.manifest, a.write_hashes)
        else:
            doc = C.load_think_tie(a.manifest)
            out, errs = {}, []
            for key in sorted(doc.get("checkpoints") or {}):
                model, _, rev = key.partition("@")
                entry = C.think_tie_entry(model, rev, a.manifest)
                out[key] = summary(entry)
            out["status"] = doc.get("status", "proposed")
            if a.m1:
                base = C.think_tie_entry(C.BASE_MODEL, C.BASE_REVISION, a.manifest)
                errs = m1_errors(base)
                if a.rebuild:
                    errs += rebuild_errors(base, build_entry(C.BASE_MODEL, C.BASE_REVISION,
                                                             local_files_only=not a.download))
                out["M1"] = {"pass": not errs, "errors": errs, "declared": M1_BASE, "rebuilt": a.rebuild}
            print(json.dumps(out, indent=2))
            if errs:
                return 1
    except ValueError as e:
        sys.exit(f"think_tie.py: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
