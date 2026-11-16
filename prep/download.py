#!/usr/bin/env python
"""§3.2 step 1: download the pinned inputs into data/raw/ and verify their sha256.

  shards 0-7 of nvidia/Nemotron-SFT-Math-v4 (COT rows live only there) and the GSM8K test split, each
  checked against the LFS oid from the Hugging Face tree API; MATH-500 test.jsonl, checked against the
  protocol's pin.

Anonymous requests with a generic User-Agent; no token is sent. Finished files are skipped on rerun.

  python prep/download.py            # about 3.7 GB
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

UA = {"User-Agent": "Mozilla/5.0 (research-script)"}


def get_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def fetch(url: str, dest: Path, sha256: str | None, size: int | None = None) -> str:
    """Download url to dest unless dest already has the expected sha256. Returns the file's sha256."""
    if dest.exists() and (sha256 is None or C.sha256_file(dest) == sha256):
        return C.sha256_file(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    h, n = hashlib.sha256(), 0
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(part, "wb") as f:
        while b := r.read(1 << 20):
            f.write(b)
            h.update(b)
            n += len(b)
    got = h.hexdigest()
    if size is not None and n != size:
        raise SystemExit(f"{dest.name}: {n} bytes, expected {size}")
    if sha256 is not None and got != sha256:
        raise SystemExit(f"{dest.name}: sha256 {got}, expected {sha256}")
    part.replace(dest)
    return got


def main() -> None:
    tree = get_json(f"https://huggingface.co/api/datasets/{C.DATASET}/tree/{C.DATASET_REV}/data")
    lfs = {Path(e["path"]).name: e["lfs"] for e in tree if e.get("lfs")}
    total = sum(v["size"] for v in lfs.values())
    assert len(lfs) == C.N_SHARDS and total == 5_537_896_707, (len(lfs), total)   # §3.1

    jobs = []
    for i in C.COT_SHARDS:
        name = C.shard_name(i)
        url = f"https://huggingface.co/datasets/{C.DATASET}/resolve/{C.DATASET_REV}/data/{name}"
        jobs.append((url, C.RAW / "nemotron" / name, lfs[name]["oid"], lfs[name]["size"]))
    jobs.append((f"https://huggingface.co/datasets/{C.MATH500}/resolve/{C.MATH500_REV}/test.jsonl",
                 C.RAW / "math500-test.jsonl", C.MATH500_SHA256, None))
    gsm_dir = C.GSM8K_FILE.rsplit("/", 1)[0]
    gsm = {e["path"]: e for e in get_json(f"https://huggingface.co/api/datasets/{C.GSM8K}/tree/{C.GSM8K_REV}/{gsm_dir}")}
    gsm_lfs = gsm[C.GSM8K_FILE]["lfs"]              # the pin is the revision; the oid is the file's sha256 there
    jobs.append((f"https://huggingface.co/datasets/{C.GSM8K}/resolve/{C.GSM8K_REV}/{C.GSM8K_FILE}",
                 C.RAW / "gsm8k-main-test.parquet", gsm_lfs["oid"], gsm_lfs["size"]))

    def run(job):
        url, dest, sha, size = job
        got = fetch(url, dest, sha, size)
        print(f"ok  {dest.name}  {dest.stat().st_size:>12,} bytes  sha256 {got[:16]}…", flush=True)
        return dest.name, {"sha256": got, "bytes": dest.stat().st_size}

    with ThreadPoolExecutor(4) as ex:
        inputs = dict(ex.map(run, jobs))
    C.write_json(C.POOL / "inputs.json", {"dataset_rev": C.DATASET_REV, "math500_rev": C.MATH500_REV,
                                         "gsm8k_rev": C.GSM8K_REV, "files": inputs})
    print(f"all {len(jobs)} inputs verified; wrote {C.POOL / 'inputs.json'}")


if __name__ == "__main__":
    main()
