"""Shared test setup for eval/tests.

Deviation 3: every base-model group is sampled with the tie-merge logit_bias from manifests/think_tie.json, and a
checkpoint without an entry is refused. The committed manifest holds the base entry only: Ref's entry is built
from its own weights on Kaggle before its first generation. So every test here reads a temporary copy of the real
manifest plus a stand-in Ref entry with a singleton class (no bias), which is what Ref's trained </think> row is
expected to give. Tests of the real manifest read C.MANIFESTS / "think_tie.json" explicitly (REAL_THINK_TIE).
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402

REAL_THINK_TIE = C.MANIFESTS / "think_tie.json"


def stand_in_ref_entry() -> dict:
    ids = [C.THINK_CLOSE_ID]
    return {"model": C.REF_MODEL, "revision": C.REF_REVISION, "target_id": C.THINK_CLOSE_ID,
            "threshold": C.THINK_TIE_THRESHOLD, "ids": ids, "n_class": 1, "ids_sha256": C.tie_ids_sha256(ids),
            "bias": {}, "logit_bias_sha256": None, "stand_in": "tests only: a singleton class, no bias"}


@pytest.fixture(autouse=True)
def think_tie_manifest(tmp_path_factory, monkeypatch):
    doc = json.loads(REAL_THINK_TIE.read_text(encoding="utf-8"))
    doc["checkpoints"][C.checkpoint_key(C.REF_MODEL, C.REF_REVISION)] = stand_in_ref_entry()
    path = tmp_path_factory.mktemp("think_tie") / "think_tie.json"
    path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    monkeypatch.setattr(C, "THINK_TIE", path)
    return path
