# Kaggle T4 x2 session: ONE student on MATH-500 at k = 1. The same file for all four accounts (deviation rows 14-15);
# only RUN and VERSION below change. How to run it: eval/kaggle/README.md section 6.
#   run_session.py generates this session's anchor first (§5.9), then RUN, in shards of 10 problems with the
#   deadline guard (deviation 8). generate.py itself checks the adapter's sha256 against configs/runs/<RUN>.yaml,
#   the §5.3 parity record of N1k-s0, the pre-registration commit, the adoption of deviation 3 and the §5.12
#   checklist, and stops if any of them fails.
# Nothing is scored here and no output text is printed. Students stay unscored until the single pass (§8).
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import time

VERSION_START = time.time()      # deviation 8's version clock: the first thing the version does

RUN = "N1k-s0"       # <- the student this version generates
VERSION = 1          # <- 1 for the run's first version; 2, 3, ... for each resume (see the README)

STUDENTS = ("N1k-s0", "C1k-s0", "N300-s0", "N100-s0", "N100-s1", "E1-s0", "H1k-s0", "N3k-s0", "N300-s1",
            "N100-d1")                                        # the §9.5 order
K = 1                                                        # docs/decisions.md 2026-11-22 (row 6)
EVAL_COMMIT = "b88555d3e0189232351b8afa2d1c554a53739c5c"     # the commit of the bc3705-code version in force
PREREG_COMMIT = "2a81e0e0e9992118a2907569b3cbb4d3c2be5885"   # the pre-registration commit (§8)
# Deviation 8 reference per-output times (wall seconds per output per GPU), the slower part of each run in the P1
# session k1122-row3: N1k-s0 6,048.8 s / 25 outputs (every student uses N1k-s0's), B0 2,224.6 s / 100 (the anchor).
REF_SECONDS = ["student=242.0", "B0=22.2"]
GATE_RECORD = "results/summary/logprobs/parity-n1k-s0.json"  # §5.3 parity summary of the N1k-s0 adapter
# The code input must be the git archive of EVAL_COMMIT: these files decide what is generated.
EXPECT = {
    "eval/generate.py": "dd93dd45addfb72cee1d1f7ba5e87800d113751f13692b4ddfec6f028235743f",
    "eval/common.py": "6406c982762c64991d3c7333b30a2bac63af4ae94733c172d91f6a034acb5bc1",
    "eval/engines.py": "2c6debb6d48c1ae37d8c82ccf5c5701a1c4d03597a78266e082f6266b08a42e6",
    "eval/prompts.py": "370cbbf4a81df3e0db8120efb4cab546f1b8ae297ddc9972993fb9c7ad422d01",
    "eval/kaggle/run_session.py": "e5e0a3594d994e90b7afd692927f28d753c3d2772444bccf97684146506dbdd5",
    "manifests/hashes.json": "2edef69cbff4f899f7619d4391120348cc459966ccbd055868964b8b4ae16d3f",
    "manifests/think_tie.json": "7827d36404d63afc3d035e5ab8609276399c1125171dc707762f8cf4cc6a90a1",
}
INPUT = os.environ.get("BC3705_INPUT", "/kaggle/input")      # the two overrides and PLAN_ONLY are for the check
WORK = os.environ.get("BC3705_WORK", "/kaggle/working")      # on the Mac only; Kaggle never sets them
PLAN_ONLY = os.environ.get("BC3705_PLAN_ONLY") == "1"        # resolve the inputs, print the command, stop

if RUN not in STUDENTS:
    raise SystemExit(f"RUN must be one of {STUDENTS}, got {RUN!r}")
if not (isinstance(VERSION, int) and VERSION >= 1):
    raise SystemExit(f"VERSION must be 1, 2, 3, ..., got {VERSION!r}")
SESSION = f"k{time.strftime('%m%d', time.gmtime(VERSION_START))}-{RUN.lower()}-v{VERSION}"
RESULTS = f"{WORK}/results"


def roots_of(marker):
    """Every folder under the inputs that contains `marker` (a relative path, glob allowed in its last part)."""
    out = set()
    for hit in glob.glob(f"{INPUT}/**/{marker}", recursive=True):
        out.add(hit.rsplit("/", marker.count("/") + 1)[0])
    return sorted(out)


def one(what, hits):
    if len(hits) != 1:
        raise SystemExit(f"need exactly one {what} among the inputs, found {len(hits)}: {hits}")
    return hits[0]


code_root = one("bc3705-code input (eval/generate.py)", roots_of("eval/generate.py"))
data_root = one("bc3705-data input (raw/math500-test.jsonl)", roots_of("raw/math500-test.jsonl"))
adapters = roots_of("adapter_model.safetensors")
if len(adapters) > 1:                                        # several attached: take the one named after RUN
    adapters = [d for d in adapters if RUN.lower() in d.lower()]
adapter_dir = one(f"adapter input for {RUN} (adapter_model.safetensors)", adapters)
prev_roots = roots_of(f"raw/{RUN}.part-*.jsonl")             # results/ folders of this run's earlier versions
if VERSION == 1 and prev_roots:
    raise SystemExit(f"VERSION is 1 but earlier {RUN} rows are attached ({prev_roots}): set VERSION to the next number")
if VERSION > 1 and not prev_roots:
    raise SystemExit(f"VERSION is {VERSION} but no earlier {RUN} output is attached: add the previous version's "
                     f"notebook output as an input, or the session would start {RUN} again from the first problem")
for r in prev_roots:
    if os.path.exists(f"{r}/sessions/{SESSION}.json"):
        raise SystemExit(f"session id {SESSION} was already used ({r}): raise VERSION")
print("session:", SESSION, "| code:", code_root, "| data:", data_root, "| adapter:", adapter_dir,
      "| resume from:", prev_roots or "nothing (first version)", flush=True)
for rel, want in EXPECT.items():
    got = hashlib.sha256(open(f"{code_root}/{rel}", "rb").read()).hexdigest()
    if got != want:
        raise SystemExit(f"the code input is not {EVAL_COMMIT[:7]}: {rel} sha256 {got[:16]} != {want[:16]}")
if not os.path.exists(f"{code_root}/{GATE_RECORD}"):
    raise SystemExit(f"the code input has no {GATE_RECORD}")
print(f"code input matches {EVAL_COMMIT[:7]} on {len(EXPECT)} files", flush=True)

py = sys.executable
cmd = [py, "eval/kaggle/run_session.py", "run", "--session-id", SESSION, "--dataset", "math500", "--k", str(K),
       "--runs", RUN, "--adapter", f"{RUN}={adapter_dir}", "--gate-record", GATE_RECORD,
       "--prereg-commit", PREREG_COMMIT, "--eval-commit", EVAL_COMMIT,
       "--data-root", data_root, "--results-root", RESULTS,
       "--shard-size", "10", "--version-start-epoch", str(VERSION_START),
       *[x for r in REF_SECONDS for x in ("--ref-seconds-per-output", r)]]
if prev_roots:
    cmd += ["--resume-from", *prev_roots]
if PLAN_ONLY:
    print("PLAN " + " ".join(cmd), flush=True)
    raise SystemExit(0)

repo = f"{WORK}/repo"
shutil.copytree(code_root, repo, dirs_exist_ok=True)
os.chdir(repo)
codes = {}


def step(name, argv):
    print(f"===== {name}: {' '.join(argv)}", flush=True)
    t = time.time()
    codes[name] = subprocess.call(argv)
    print(f"===== {name}: exit {codes[name]}, {time.time() - t:.0f} s", flush=True)
    return codes[name]


if step("pip", [py, "-m", "pip", "install", "-q", "-r", "eval/requirements-eval.txt"]) != 0:
    raise SystemExit("pip install failed")
os.makedirs(RESULTS, exist_ok=True)
status = step(f"math500-{RUN}", cmd)

print("EXIT CODES", codes, flush=True)
if status == 3:
    print("EXIT 3: the §5.8 token-id rule fired. Stop: start no other version, and tell Yihan and Emily.", flush=True)
elif status != 0:
    print(f"run_session.py failed (exit {status}). Do not start the next version before the log has been read.",
          flush=True)
else:
    print(f"{SESSION} done. If the completeness count above is below 500, run the next version (VERSION + 1) with "
          f"this version's output attached.", flush=True)
shutil.rmtree(repo, ignore_errors=True)  # keep the version output to results/ only
