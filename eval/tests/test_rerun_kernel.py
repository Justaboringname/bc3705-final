"""The §5.9 byte-identity re-run kernel, eval/kaggle/rerun_math500.py, in its plan-only mode.

  python -m pytest -q eval/tests/test_rerun_kernel.py

Toy input folders only: no model, no data/ folder and no MATH-500 output is read. The kernel's EXPECT values are
replaced by the hashes of the toy files, so the test does not depend on the code version that is pinned there.
"""
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval import common as C  # noqa: E402
from eval import generate as G  # noqa: E402

KERNEL = ROOT / "eval" / "kaggle" / "rerun_math500.py"
EXPECT_LINE = re.compile(r'^    "([^"]+)": "[0-9a-f]{64}",$', re.M)


def _inputs(tmp_path: Path, rerun_rows: bool = False, original: bool = True) -> Path:
    """A toy /kaggle/input: the code, the data, N1k-s0's adapter, and the dataset with the students' raw parts."""
    inp = tmp_path / "input"
    files = {"bc3705-data/raw/math500-test.jsonl": "{}\n",
             "bc3705-adapter-n1k-s0/adapter_model.safetensors": "w",
             "bc3705-code/results/summary/logprobs/parity-n1k-s0.json": "{}",
             "bc3705-out-students/raw/N300-s0.part-0.jsonl": "{}\n"}
    for rel in EXPECT_LINE.findall(KERNEL.read_text()):
        files[f"bc3705-code/{rel}"] = f"toy {rel}\n"
    if original:
        files.update({f"bc3705-out-students/raw/N1k-s0.part-{g}.jsonl": "{}\n" for g in (0, 1)})
    if rerun_rows:
        files["earlier-version/results/raw/N1k-s0-rerun.part-0.jsonl"] = "{}\n"
    for rel, text in files.items():
        p = inp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return inp


def _run(tmp_path: Path, inp: Path, version: int = 1) -> subprocess.CompletedProcess:
    text = KERNEL.read_text()
    assert len(EXPECT_LINE.findall(text)) == 7 and text.count("\nVERSION = 1 ") == 1
    text = EXPECT_LINE.sub(lambda m: '    "%s": "%s",' % (m.group(1), hashlib.sha256(
        (inp / "bc3705-code" / m.group(1)).read_bytes()).hexdigest()), text)
    kernel = tmp_path / "kernel.py"
    kernel.write_text(text.replace("\nVERSION = 1 ", f"\nVERSION = {version} "))
    env = {**os.environ, "BC3705_INPUT": str(inp), "BC3705_WORK": str(tmp_path / "work"), "BC3705_PLAN_ONLY": "1"}
    return subprocess.run([sys.executable, str(kernel)], env=env, capture_output=True, text=True)


def test_kernel_names_the_registry_run():
    text = KERNEL.read_text()
    assert f'RUN, RUN_OF = "{G.RERUN}", "{G.RERUN_OF}"' in text
    run = C.get_run(G.RERUN)
    assert run.problems == "anchor100" and run.only_sample == 0 and run.config == C.get_run(G.RERUN_OF).config


def test_plan_copies_only_the_original_parts_and_runs_the_rerun(tmp_path):
    inp = _inputs(tmp_path)
    p = _run(tmp_path, inp)
    assert p.returncode == 0, p.stderr
    plan = [line for line in p.stdout.splitlines() if line.startswith("PLAN ")]
    copies = [line for line in plan if line.startswith("PLAN copy ")]
    assert len(copies) == 2 and all("/raw/N1k-s0.part-" in c for c in copies) and "N300-s0" not in p.stdout
    cmd = plan[-1].split()
    sid = cmd[cmd.index("--session-id") + 1]
    assert C.SESSION_ID_RE.fullmatch(sid) and sid.endswith("-n1k-s0-rerun-v1")
    assert cmd[cmd.index("--runs") + 1] == "N1k-s0-rerun" and cmd[cmd.index("--dataset") + 1] == "math500"
    assert cmd[cmd.index("--adapter") + 1] == f"N1k-s0-rerun={inp}/bc3705-adapter-n1k-s0"
    assert cmd[cmd.index("--shard-size") + 1] == "10" and "--resume-from" not in cmd
    assert "student=242.0" in cmd and "B0=22.2" in cmd and "--gate-record" in cmd and "--prereg-commit" in cmd


def test_kernel_refuses_without_the_original_rows(tmp_path):
    p = _run(tmp_path, _inputs(tmp_path, original=False))
    assert p.returncode == 1 and "N1k-s0's original rows" in p.stderr


def test_version_and_attached_outputs_must_agree(tmp_path):
    inp = _inputs(tmp_path, rerun_rows=True)
    p = _run(tmp_path, inp, version=1)
    assert p.returncode == 1 and "VERSION is 1 but earlier N1k-s0-rerun rows are attached" in p.stderr
    p = _run(tmp_path, inp, version=2)
    assert p.returncode == 0, p.stderr
    cmd = [line for line in p.stdout.splitlines() if line.startswith("PLAN ")][-1].split()
    assert cmd[cmd.index("--resume-from") + 1] == f"{inp}/earlier-version/results"
    p = _run(tmp_path, _inputs(tmp_path / "b"), version=2)
    assert p.returncode == 1 and "no earlier N1k-s0-rerun output is attached" in p.stderr


def test_kernel_refuses_another_code_version(tmp_path):
    inp = _inputs(tmp_path)
    text = KERNEL.read_text()
    kernel = tmp_path / "kernel.py"
    kernel.write_text(text)                                  # the pinned hashes against the toy code input
    env = {**os.environ, "BC3705_INPUT": str(inp), "BC3705_WORK": str(tmp_path / "work"), "BC3705_PLAN_ONLY": "1"}
    p = subprocess.run([sys.executable, str(kernel)], env=env, capture_output=True, text=True)
    assert p.returncode == 1 and "the code input is not dca6d22" in p.stderr
