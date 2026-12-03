# Kaggle T4 x2 session: the budget-forcing continuations of ONE source student (docs/followup-budget-forcing.md,
# exploratory, after the single scoring pass). How to run it: eval/kaggle/README.md section 7. Only SOURCE, VERSION and
# DATASET below change between versions; EXPECT is filled in once, after the code is frozen. EVAL_COMMIT is filled in
# for the DEV pilot, then once more for MATH-500: the later commit that holds the pilot's three passed check records
# (the MATH-500 gate reads them from the code input; EXPECT stays the same if no pinned file changed in between).
#   MATH-500: run_session.py generates this session's anchor first (§5.9: `--runs B0-anchor-<session>` alone), then
#   eval/budget_force.py generate runs on both T4s, every budget the plan gives SOURCE in one engine load.
#   DATASET = "dev": the plan's §6 mechanics pilot: the first 50 DEV problems, no anchor, no pre-registration.
# budget_force.py itself checks the follow-up's predictions file, the passed DEV pilot, guard (i), the adoption of
# deviation 3, the adapter's sha256 against configs/runs/<SOURCE>.yaml, the N1k-s0 parity record, the anchor, the source
# rows and the §5.12 checklist, and stops if any of them fails. Nothing is scored here and no output text is printed.
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

VERSION_START = time.time()      # deviation 8's version clock: the first thing the version does

SOURCE = "N1k-s0"       # <- the source student of this version
VERSION = 1             # <- 1 for the first version; 2, 3, ... for each resume (attach every earlier output)
DATASET = "math500"     # <- "dev" runs the plan's §6 DEV mechanics pilot instead

SOURCES = ("N100-s0", "N100-s1", "N100-d1", "N300-s0", "N300-s1", "N1k-s0", "E1-s0", "C1k-s0", "N3k-s0", "H1k-s0")
DEV_LIMIT = 50                                               # plan §6: the 50 DEV problems of the row-4 pilot
# Set on 2026-12-03 for MATH-500: this commit holds the DEV pilot's three passed check records and the follow-up's
# predictions file, and its git archive is the bc3705-code upload. (The DEV pilot ran with 0edab38.)
EVAL_COMMIT = "dca6d220dd1c244aa946494ef165539181b19111"
PREREG_COMMIT = "2a81e0e0e9992118a2907569b3cbb4d3c2be5885"   # §8; every MATH-500 row carries it (score.py's bonus pass)
SHARD = 10                                                   # deviation 8: shards of 10
DEADLINE_HOURS = 11.5                                        # deviation 8: no shard projected past 11.5 h
REF_SECONDS_ANCHOR = "B0=22.2"                               # deviation 8: B0's per-output time (k1122-row3)
REF_SECONDS_BF = 242.0     # deviation 8: the students' per-output time (N1k-s0, k1122-row3); a continuation is at most
                           # 4,093 tokens, so this full-output value is conservative: a version may stop a shard early
GATE_RECORD = "results/summary/logprobs/parity-n1k-s0.json"  # §5.3 parity summary of the N1k-s0 adapter
# plan §6: the DEV pilot's three check records (budget_force.DEV_PILOT_CHECKS), all passed with M2 run; checked here
# before pip and the anchor so a closed gate costs no quota (budget_force.py generate checks them again, fully)
DEV_PILOT_CHECKS = [f"results/summary/bf/dev/N1k-s0@bf{b}.check.json" for b in (4096, 2048, 1024)]
# The code input must be the git archive of EVAL_COMMIT: these files decide what is generated.
EXPECT = {
    "eval/budget_force.py": "403c23bac9fb5d5e7545b307c10ab35cd558e7cba05cef86e5c3e366fb59fa61",
    "eval/generate.py": "dd93dd45addfb72cee1d1f7ba5e87800d113751f13692b4ddfec6f028235743f",
    "eval/common.py": "f754c73ccf8369e4b9b63b53bf77920110a0e503b0a409573cc623c0ea8929e0",
    "eval/engines.py": "2c6debb6d48c1ae37d8c82ccf5c5701a1c4d03597a78266e082f6266b08a42e6",
    "eval/prompts.py": "370cbbf4a81df3e0db8120efb4cab546f1b8ae297ddc9972993fb9c7ad422d01",
    "eval/kaggle/run_session.py": "e5e0a3594d994e90b7afd692927f28d753c3d2772444bccf97684146506dbdd5",
    "training/train_common.py": "05afe6a66c107cebb6e53504f30bd12d75f7307ae89cc43ae25f4215fe2c92c9",
    "manifests/hashes.json": "2edef69cbff4f899f7619d4391120348cc459966ccbd055868964b8b4ae16d3f",
    "manifests/think_tie.json": "7827d36404d63afc3d035e5ab8609276399c1125171dc707762f8cf4cc6a90a1",
}
INPUT = os.environ.get("BC3705_INPUT", "/kaggle/input")      # the two overrides and PLAN_ONLY are for the check
WORK = os.environ.get("BC3705_WORK", "/kaggle/working")      # on the Mac only; Kaggle never sets them
PLAN_ONLY = os.environ.get("BC3705_PLAN_ONLY") == "1"        # resolve the inputs, print the commands, stop

unfilled = ([] if re.fullmatch(r"[0-9a-f]{40}", EVAL_COMMIT) else ["EVAL_COMMIT"]) + \
    [f"EXPECT[{k}]" for k, v in EXPECT.items() if not re.fullmatch(r"[0-9a-f]{64}", v)]
if unfilled:
    raise SystemExit(f"placeholders not filled in: {unfilled}. They are set once the code is frozen; until then "
                     f"this cell refuses to run.")
if SOURCE not in SOURCES:
    raise SystemExit(f"SOURCE must be one of {SOURCES}, got {SOURCE!r}")
if not (isinstance(VERSION, int) and VERSION >= 1):
    raise SystemExit(f"VERSION must be 1, 2, 3, ..., got {VERSION!r}")
if DATASET not in ("math500", "dev"):
    raise SystemExit(f"DATASET must be 'math500' or 'dev', got {DATASET!r}")
MATH500 = DATASET == "math500"
SESSION = f"k{time.strftime('%m%d', time.gmtime(VERSION_START))}-bf{'' if MATH500 else 'dev'}-{SOURCE.lower()}-v{VERSION}"
RESULTS = f"{WORK}/results"
RAW = "raw" if MATH500 else "raw/dev"                        # where the source rows and the forced rows live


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
if len(adapters) > 1:                                        # several attached: take the one named after SOURCE
    adapters = [d for d in adapters if SOURCE.lower() in d.lower()]
adapter_dir = one(f"adapter input for {SOURCE} (adapter_model.safetensors)", adapters)
source_root = one(f"input with the source rows ({RAW}/{SOURCE}.part-0.jsonl)", roots_of(f"{RAW}/{SOURCE}.part-0.jsonl"))
prev_roots = roots_of(f"{RAW}/bf/{SOURCE}@bf*.forced.part-*.jsonl")     # results/ folders of earlier versions
if VERSION == 1 and prev_roots:
    raise SystemExit(f"VERSION is 1 but earlier forced rows of {SOURCE} are attached ({prev_roots}): raise VERSION")
if VERSION > 1 and not prev_roots:
    raise SystemExit(f"VERSION is {VERSION} but no earlier output of this run is attached: add every earlier "
                     f"version's notebook output as an input")
for r in prev_roots:
    if os.path.exists(f"{r}/sessions/{SESSION}.json"):
        raise SystemExit(f"session id {SESSION} was already used ({r}): raise VERSION")
print("session:", SESSION, "| dataset:", DATASET, "| code:", code_root, "| data:", data_root, "| adapter:",
      adapter_dir, "| source rows:", source_root, "| resume from:", prev_roots or "nothing (first version)", flush=True)
for rel, want in EXPECT.items():
    got = hashlib.sha256(open(f"{code_root}/{rel}", "rb").read()).hexdigest()
    if got != want:
        raise SystemExit(f"the code input is not {EVAL_COMMIT[:7]}: {rel} sha256 {got[:16]} != {want[:16]}")
if MATH500:
    if not glob.glob(f"{code_root}/predictions/*-budget-forcing.md"):
        raise SystemExit("the code input has no predictions/<date>-budget-forcing.md: MATH-500 stays closed")
    if not os.path.exists(f"{code_root}/{GATE_RECORD}"):
        raise SystemExit(f"the code input has no {GATE_RECORD}")
    for rel in DEV_PILOT_CHECKS:
        try:
            rec = json.load(open(f"{code_root}/{rel}", encoding="utf-8"))
        except (OSError, ValueError):
            raise SystemExit(f"the code input has no readable {rel}: the DEV pilot (plan §6) must pass first")
        if rec.get("all_pass") is not True or ((rec.get("tests") or {}).get("M2") or {}).get("ran") is not True:
            raise SystemExit(f"{rel}: the DEV pilot did not pass (all_pass, M2 run); MATH-500 stays closed")
print(f"code input matches {EVAL_COMMIT[:7]} on {len(EXPECT)} files", flush=True)

py = sys.executable
deadline = VERSION_START + 3600.0 * DEADLINE_HOURS
anchor_cmd = [py, "eval/kaggle/run_session.py", "run", "--session-id", SESSION, "--dataset", "math500", "--k", "1",
              "--runs", f"B0-anchor-{SESSION}", "--prereg-commit", PREREG_COMMIT, "--eval-commit", EVAL_COMMIT,
              "--data-root", data_root, "--results-root", RESULTS, "--shard-size", str(SHARD),
              "--version-start-epoch", str(VERSION_START), "--ref-seconds-per-output", REF_SECONDS_ANCHOR]


def bf_cmd(gpu):
    cmd = [py, "eval/budget_force.py", "generate", "--source", SOURCE, "--dataset", DATASET, "--gpu", str(gpu),
           "--n-gpus", "2", "--session-id", SESSION, "--eval-commit", EVAL_COMMIT, "--adapter-dir", adapter_dir,
           "--source-root", source_root, "--data-root", data_root, "--results-root", RESULTS,
           "--shard-size", str(SHARD), "--deadline-epoch", f"{deadline:.3f}",
           "--ref-seconds-per-output", f"{REF_SECONDS_BF:g}"]
    if MATH500:
        return cmd + ["--prereg-commit", PREREG_COMMIT, "--gate-record", GATE_RECORD]
    return cmd + ["--limit", str(DEV_LIMIT)]


predownload_cmd = [py, "-c", "import sys; sys.path.insert(0, '.'); from eval import common as C; "
                             "from huggingface_hub import snapshot_download; "
                             "snapshot_download(C.BASE_MODEL, revision=C.BASE_REVISION)"]
if PLAN_ONLY:
    for c in ([anchor_cmd] if MATH500 else [predownload_cmd]) + [bf_cmd(0), bf_cmd(1)]:
        print("PLAN " + " ".join(c), flush=True)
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


def copy_earlier(roots):
    """Resume: copy the earlier versions' forced rows, side records, anchors and session files that are not here yet
    (run_session.py's --resume-from does not look in raw/bf/). Never overwrites."""
    pats = [f"{RAW}/bf/*.jsonl", "sessions/*.json", "sessions/*.txt"] + (["raw/B0-anchor-*.jsonl"] if MATH500 else [])
    for src in roots:
        for pat in pats:
            for f in sorted(glob.glob(f"{src}/{pat}")):
                dst = f"{RESULTS}/{os.path.relpath(f, src)}"
                if os.path.exists(dst):
                    print(f"resume: keeping {dst} (already present)", flush=True)
                    continue
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(f, dst)


def both_gpus():
    """budget_force.py generate on both T4s at once, one process per GPU; logs in results/raw/logs/<session>/."""
    log_dir = f"{RESULTS}/raw/logs/{SESSION}"
    os.makedirs(log_dir, exist_ok=True)
    procs = []
    for gpu in (0, 1):
        log = open(f"{log_dir}/budget_force.part-{gpu}.log", "w", encoding="utf-8")
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        print(f"===== budget_force part {gpu}: {' '.join(bf_cmd(gpu))}", flush=True)
        procs.append((gpu, subprocess.Popen(bf_cmd(gpu), env=env, stdout=log, stderr=subprocess.STDOUT), log))
    t = time.time()
    for gpu, p, log in procs:
        codes[f"budget_force-{gpu}"] = p.wait()
        log.close()
    for gpu, _, _ in procs:
        tail = open(f"{log_dir}/budget_force.part-{gpu}.log", encoding="utf-8", errors="replace").read()[-3000:]
        print(f"----- budget_force part {gpu} (exit {codes[f'budget_force-{gpu}']}, {time.time() - t:.0f} s) -----\n"
              f"{tail}", flush=True)
    return max(codes[f"budget_force-{g}"] for g in (0, 1))


if step("pip", [py, "-m", "pip", "install", "-q", "-r", "eval/requirements-eval.txt"]) != 0:
    raise SystemExit("pip install failed")
os.makedirs(RESULTS, exist_ok=True)
copy_earlier(prev_roots)
status = step("anchor", anchor_cmd) if MATH500 else step("predownload", predownload_cmd)
if status == 0:
    status = both_gpus()

print("EXIT CODES", codes, flush=True)
if status != 0:
    print(f"a step failed (exit {status}). Do not start the next version before the log has been read.", flush=True)
else:
    print(f"{SESSION} done. If a part above says it stopped at the deadline, run the next version (VERSION + 1) "
          f"with every earlier version's output attached.", flush=True)
shutil.rmtree(repo, ignore_errors=True)  # keep the version output to results/ only
