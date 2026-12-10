# Kaggle T4 x2 session: the §5.9 byte-identity re-run (run id N1k-s0-rerun). N1k-s0, sample seed 0, on the 100
# anchor problems of MATH-500, in a fresh session with N1k-s0's settings. How to run it: eval/kaggle/README.md
# section 8. Only VERSION below changes between versions.
#   The inputs are the code, the data, N1k-s0's adapter, and an input that holds N1k-s0's original raw parts
#   (raw/N1k-s0.part-*.jsonl; `bc3705-out-students` or the output of N1k-s0's own session). Only those part files
#   are copied into results/raw/, unchanged: generate.py compares the settings of their rows with this session's
#   (check_rerun_plan, rerun_engine_check) and refuses a session that generated any of them.
#   run_session.py generates this session's anchor first (§5.9), then the re-run, in shards of 10 with the deadline
#   guard (deviation 8), as N1k-s0 itself was generated. generate.py also checks the adapter's sha256 against
#   configs/runs/N1k-s0.yaml, the §5.3 parity record, the pre-registration commit, the adoption of deviation 3 and
#   the §5.12 checklist, and stops if any of them fails.
# Nothing is scored here and no output text is printed. The share of byte-identical outputs is computed on the Mac
# (`eval/generate.py byte-identity`), the accuracy difference by the bonus pass (eval/README.md step 6).
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import time

VERSION_START = time.time()      # deviation 8's version clock: the first thing the version does

VERSION = 1          # <- 1 for the first version; 2, 3, ... for each resume (attach every earlier output)

RUN, RUN_OF = "N1k-s0-rerun", "N1k-s0"                       # eval/generate.py RERUN, RERUN_OF
K = 1                                                        # the re-run is sample 0 only (§5.9)
# The bc3705-code version in force since 2026-12-03 (the budget-forcing follow-up). N1k-s0 itself was generated with
# b88555d; generate.py, engines.py, prompts.py and run_session.py are byte-identical in the two commits (the same
# sha256 as in student_math500.py), and common.py differs only by the follow-up's additions.
EVAL_COMMIT = "dca6d220dd1c244aa946494ef165539181b19111"
PREREG_COMMIT = "2a81e0e0e9992118a2907569b3cbb4d3c2be5885"   # the pre-registration commit (§8)
# Deviation 8 reference per-output times, as for the students (k1122-row3): N1k-s0 242.0 s, B0 22.2 s (the anchor).
REF_SECONDS = ["student=242.0", "B0=22.2"]
GATE_RECORD = "results/summary/logprobs/parity-n1k-s0.json"  # §5.3 parity summary of the N1k-s0 adapter
# The code input must be the git archive of EVAL_COMMIT: these files decide what is generated.
EXPECT = {
    "eval/generate.py": "dd93dd45addfb72cee1d1f7ba5e87800d113751f13692b4ddfec6f028235743f",
    "eval/common.py": "f754c73ccf8369e4b9b63b53bf77920110a0e503b0a409573cc623c0ea8929e0",
    "eval/engines.py": "2c6debb6d48c1ae37d8c82ccf5c5701a1c4d03597a78266e082f6266b08a42e6",
    "eval/prompts.py": "370cbbf4a81df3e0db8120efb4cab546f1b8ae297ddc9972993fb9c7ad422d01",
    "eval/kaggle/run_session.py": "e5e0a3594d994e90b7afd692927f28d753c3d2772444bccf97684146506dbdd5",
    "manifests/hashes.json": "2edef69cbff4f899f7619d4391120348cc459966ccbd055868964b8b4ae16d3f",
    "manifests/think_tie.json": "7827d36404d63afc3d035e5ab8609276399c1125171dc707762f8cf4cc6a90a1",
}
INPUT = os.environ.get("BC3705_INPUT", "/kaggle/input")      # the two overrides and PLAN_ONLY are for the check
WORK = os.environ.get("BC3705_WORK", "/kaggle/working")      # on the Mac only; Kaggle never sets them
PLAN_ONLY = os.environ.get("BC3705_PLAN_ONLY") == "1"        # resolve the inputs, print the command, stop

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


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


code_root = one("bc3705-code input (eval/generate.py)", roots_of("eval/generate.py"))
data_root = one("bc3705-data input (raw/math500-test.jsonl)", roots_of("raw/math500-test.jsonl"))
adapters = roots_of("adapter_model.safetensors")
if len(adapters) > 1:                                        # several attached: take N1k-s0's
    adapters = [d for d in adapters if RUN_OF.lower() in d.lower()]
adapter_dir = one(f"adapter input for {RUN_OF} (adapter_model.safetensors)", adapters)
prev_roots = roots_of(f"raw/{RUN}.part-*.jsonl")             # results/ folders of this run's earlier versions
if VERSION == 1 and prev_roots:
    raise SystemExit(f"VERSION is 1 but earlier {RUN} rows are attached ({prev_roots}): set VERSION to the next number")
if VERSION > 1 and not prev_roots:
    raise SystemExit(f"VERSION is {VERSION} but no earlier {RUN} output is attached: add the previous version's "
                     f"notebook output as an input, or the session would start {RUN} again from the first problem")
for r in prev_roots:
    if os.path.exists(f"{r}/sessions/{SESSION}.json"):
        raise SystemExit(f"session id {SESSION} was already used ({r}): raise VERSION")
# N1k-s0's original rows: the input that holds its part files and is not an earlier version of this re-run
orig_root = one(f"input with {RUN_OF}'s original rows (raw/{RUN_OF}.part-0.jsonl)",
                [r for r in roots_of(f"raw/{RUN_OF}.part-0.jsonl") if r not in prev_roots])
orig_parts = sorted(glob.glob(f"{orig_root}/raw/{RUN_OF}.part-*.jsonl"))
print("session:", SESSION, "| code:", code_root, "| data:", data_root, "| adapter:", adapter_dir,
      f"| {RUN_OF} rows:", orig_root, "| resume from:", prev_roots or "nothing (first version)", flush=True)
for rel, want in EXPECT.items():
    got = sha256_file(f"{code_root}/{rel}")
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
    for f in orig_parts:
        print(f"PLAN copy {f} -> {RESULTS}/raw/{os.path.basename(f)}", flush=True)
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
os.makedirs(f"{RESULTS}/raw", exist_ok=True)
for f in orig_parts:                                         # N1k-s0's rows, unchanged; never overwritten
    dst = f"{RESULTS}/raw/{os.path.basename(f)}"
    if os.path.exists(dst):
        raise SystemExit(f"{dst} exists already: {RUN_OF}'s rows are copied in once, from one input")
    shutil.copy2(f, dst)
    print(f"copied {os.path.basename(f)} sha256 {sha256_file(dst)} ({sum(1 for _ in open(dst, 'rb'))} rows)", flush=True)
status = step(f"math500-{RUN}", cmd)

print("EXIT CODES", codes, flush=True)
if status == 3:
    print("EXIT 3: the §5.8 token-id rule fired. Stop: start no other version, and tell Yihan and Emily.", flush=True)
elif status != 0:
    print(f"run_session.py failed (exit {status}). Do not start the next version before the log has been read.",
          flush=True)
else:
    print(f"{SESSION} done. If the completeness count of {RUN} above is below 100, run the next version "
          f"(VERSION + 1) with this version's output attached.", flush=True)
shutil.rmtree(repo, ignore_errors=True)  # keep the version output to results/ only
