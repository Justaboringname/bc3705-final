#!/usr/bin/env bash
# Day-1 setup of the training environment on the lab RTX 3060 (WSL2 Ubuntu).
# Protocol §4.1 (software), §4.2 (base model), §12 (day-1 checks).
#
# Run from the repo root, inside WSL2 (the repo must live on ext4, not /mnt/c):
#   bash training/setup_env.sh check     # read-only checks: WSL, GPU, RAM, disk, paths
#   bash training/setup_env.sh install   # venv + torch + unsloth (no model download)
#   bash training/setup_env.sh verify    # imports, versions, CUDA, model download, tokenizer checks, lock file
#   bash training/setup_env.sh           # all three, in order
#
# Overrides (environment variables):
#   VENV=~/venvs/bc3705-train   where the venv goes (must be on ext4)
#   HF_HOME=~/hf                Hugging Face cache (must be on ext4)
#   TORCH_CUDA=cu128            torch wheel tag; default chosen from the driver's CUDA version
#   PYTHON=python3.12           interpreter used to create the venv
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${VENV:-$HOME/venvs/bc3705-train}"
export HF_HOME="${HF_HOME:-$HOME/hf}"
UNSLOTH_VER="2026.11.2"
MODEL_ID="Qwen/Qwen3-4B-Base"
MODEL_REV="906bfd4b4dc7f14ee4320094d8b41684abff8539"
STAMP="$(date +%Y-%m-%d)"
REPORT="$REPO/results/env/3060-$STAMP.txt"

ok()   { printf '  \033[32mOK\033[0m    %s\n' "$*"; }
warn() { printf '  \033[33mWARN\033[0m  %s\n' "$*"; WARNINGS=$((WARNINGS+1)); }
fail() { printf '  \033[31mFAIL\033[0m  %s\n' "$*"; FAILURES=$((FAILURES+1)); }
hdr()  { printf '\n== %s\n' "$*"; }
WARNINGS=0; FAILURES=0

on_ext4() {  # path on a Linux filesystem, not a Windows drive
  case "$(realpath -m "$1")" in /mnt/[a-z]/*|/mnt/[a-z]) return 1 ;; *) return 0 ;; esac
}

# ------------------------------------------------------------------ check
do_check() {
  mkdir -p "$(dirname "$REPORT")"
  {
    echo "# Training env day-1 report ($STAMP), written by training/setup_env.sh"
    echo "host_kernel: $(uname -r)"
  } > "$REPORT"

  hdr "WSL2"
  if grep -qi microsoft /proc/version; then ok "running under WSL ($(uname -r))"
  else warn "not WSL; fine on native Linux, but the protocol assumes WSL2"; fi

  hdr "Paths on ext4 (§12)"
  for p in "$REPO" "$VENV" "$HF_HOME"; do
    if on_ext4 "$p"; then ok "$p"; else fail "$p is on a Windows drive; move it under \$HOME (ext4)"; fi
  done

  hdr "GPU (§12: must be the 12 GB RTX 3060)"
  if ! command -v nvidia-smi >/dev/null; then
    fail "nvidia-smi not found: install the NVIDIA Windows driver with WSL support (do NOT install a Linux driver inside WSL)"
  else
    local q name mem used drv cuda ngpu
    q="$(nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader,nounits)"
    ngpu="$(echo "$q" | wc -l)"
    cuda="$(driver_cuda)"; cuda="${cuda:-not in header (install infers it from the driver branch)}"
    echo "$q" | while IFS=, read -r name mem used drv; do echo "  gpu:$name,$mem MiB total,$used MiB used, driver$drv"; done
    IFS=, read -r name mem used drv <<< "$(echo "$q" | head -1)"
    mem="${mem// /}"; used="${used// /}"
    { echo "gpu: $name"; echo "gpu_memory_total_mib: $mem"; echo "driver: ${drv// /}"; echo "driver_cuda: $cuda"; } >> "$REPORT"
    [[ "$name" == *3060* ]] && ok "GPU is $name" || warn "GPU 0 is '$name', not an RTX 3060"
    if [[ "$mem" == "12288" ]]; then ok "total memory 12288 MiB"
    else fail "total memory $mem MiB, protocol requires 12,288 MiB (an 8 GB 3060 changes the plan)"; fi
    if ! [[ "$used" =~ ^[0-9]+$ ]]; then warn "could not read memory in use ($used)"
    elif (( used > 600 )); then warn "$used MiB already in use: close other GPU apps; drive the monitor from another GPU if possible"
    else ok "$used MiB in use before training"; fi
    (( ngpu > 1 )) && warn "$ngpu GPUs visible: set CUDA_VISIBLE_DEVICES to the 3060 for every run"
    ok "driver ${drv// /}, supports CUDA $cuda"
    echo "  processes on the GPU (often empty under WSL):"
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/    /' || true
  fi

  hdr "Memory (§12: .wslconfig)"
  local ram swap host
  ram="$(free -g | awk '/^Mem:/{print $2}')"; swap="$(free -g | awk '/^Swap:/{print $2}')"
  host="$(powershell.exe -NoProfile -Command '[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)' 2>/dev/null | tr -d '\r' || true)"
  [[ "$host" =~ ^[0-9]+$ ]] || host=""
  echo "wsl_ram_gib: $ram"$'\n'"wsl_swap_gib: $swap"$'\n'"host_ram_gib: ${host:-unknown}" >> "$REPORT"
  echo "  WSL sees ${ram} GiB RAM, ${swap} GiB swap; Windows host has ${host:-?} GB"
  if [[ -n "$host" ]] && (( ram < host - 6 )) || (( swap < 15 )); then
    warn "WSL gets only part of the host RAM by default. In Windows, create %UserProfile%\\.wslconfig with:"
    printf '        [wsl2]\n        memory=%sGB\n        swap=16GB\n' "$(( ${host:-20} - 4 ))"
    echo "        then run 'wsl --shutdown' in PowerShell and reopen Ubuntu."
  else ok "RAM and swap look configured"; fi

  hdr "Disk"
  local avail
  avail="$(df -BG --output=avail "$HOME" | tail -1 | tr -dc '0-9')"
  echo "home_disk_avail_gib: $avail" >> "$REPORT"
  if (( avail >= 60 )); then ok "${avail} GiB free in \$HOME"
  else warn "${avail} GiB free; budget ~60 GiB (venv ~10, model ~8, checkpoints ~2 per run x2, adapters, data)"; fi

  hdr "Python"
  PYTHON="${PYTHON:-$(command -v python3.12 || command -v python3.11 || command -v python3)}"
  echo "  $("$PYTHON" -V) at $PYTHON"
  "$PYTHON" -c 'import sys; assert (3,10) <= sys.version_info[:2] <= (3,13)' \
    && ok "Python version is in the range Unsloth supports" \
    || warn "Python $("$PYTHON" -V) may be outside Unsloth's range; install python3.12 (e.g. via uv) and set PYTHON="
  "$PYTHON" -c 'import venv, ensurepip' 2>/dev/null && ok "venv available" \
    || fail "python venv missing: sudo apt install python3-venv  (needs admin; check lab rights)"

  printf '\ncheck: %d failure(s), %d warning(s). Report: %s\n' "$FAILURES" "$WARNINGS" "$REPORT"
}

# ------------------------------------------------------------------ install
driver_cuda() {  # e.g. "13.0" from the nvidia-smi header ("CUDA Version" or, R610+, "CUDA UMD Version"); empty if neither
  nvidia-smi 2>/dev/null | grep -oiP 'CUDA (UMD )?Version\W*\K[0-9]+\.[0-9]+' | head -1 || true
}

torch_cuda_candidates() {  # torch wheel tags to try, newest first
  if [[ -n "${TORCH_CUDA:-}" ]]; then echo "$TORCH_CUDA"; return; fi
  local v drv maj min
  v="$(driver_cuda)"
  if [[ -z "$v" ]]; then  # infer from the driver branch: R580+ supports CUDA 13.0, R570 12.8, R560 12.6
    drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)"
    if   (( drv >= 580 )); then v=13.0
    elif (( drv >= 570 )); then v=12.8
    elif (( drv >= 560 )); then v=12.6
    else v=0.0; fi
  fi
  maj="${v%%.*}"; min="${v#*.}"
  if   (( maj >= 13 ));             then echo "cu130 cu128 cu126"
  elif (( maj == 12 && min >= 8 )); then echo "cu128 cu126"
  elif (( maj == 12 && min >= 6 )); then echo "cu126"
  fi
}

do_install() {
  hdr "venv at $VENV"
  PYTHON="${PYTHON:-$(command -v python3.12 || command -v python3.11 || command -v python3)}"
  on_ext4 "$VENV" || { echo "VENV must be on ext4"; exit 1; }
  [[ -d "$VENV" ]] || "$PYTHON" -m venv "$VENV"
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  python -m pip install -q --upgrade pip wheel

  # Environment for every run (§12), set on every activation.
  if ! grep -q 'bc3705-train env' "$VENV/bin/activate"; then
    cat >> "$VENV/bin/activate" <<EOF
# --- bc3705-train env (added by training/setup_env.sh) ---
export UNSLOTH_DISABLE_PINNED_MEMORY=1
export HF_HOME="$HF_HOME"
export TOKENIZERS_PARALLELISM=false
EOF
  fi
  export UNSLOTH_DISABLE_PINNED_MEMORY=1

  hdr "torch (CUDA build for this driver; Unsloth cap: torch < 2.15)"
  local tags tag installed=""
  tags="$(torch_cuda_candidates)"
  [[ -n "$tags" ]] || { echo "Driver supports CUDA < 12.6: update the NVIDIA Windows driver, or set TORCH_CUDA."; exit 1; }
  for tag in $tags; do
    echo "  trying wheel index https://download.pytorch.org/whl/$tag"
    if python -m pip install "torch<2.15" torchvision --index-url "https://download.pytorch.org/whl/$tag"; then
      installed="$tag"; break
    fi
  done
  [[ -n "$installed" ]] || { echo "No torch<2.15 wheel found for: $tags"; exit 1; }
  mkdir -p "$(dirname "$REPORT")"
  echo "torch_cuda_wheel: $installed" >> "$REPORT"
  local tv; tv="$(python -c 'import torch; print(torch.__version__.split("+")[0])')"
  local tvv; tvv="$(python -c 'import torchvision; print(torchvision.__version__.split("+")[0])')"

  hdr "unsloth $UNSLOTH_VER within its caps (§4.1)"
  local cons="$VENV/constraints-train.txt"
  cat > "$cons" <<EOF
torch==$tv
torchvision==$tvv
transformers<=5.17.0
trl<=1.15.0
datasets<5.0
peft>=0.18.0
EOF
  python -m pip install -c "$cons" \
    "unsloth==$UNSLOTH_VER" "unsloth_zoo==$UNSLOTH_VER" \
    bitsandbytes wandb pyyaml pyarrow huggingface_hub pytest
  echo "  installed. Activate later with: source $VENV/bin/activate"
}

# ------------------------------------------------------------------ verify
do_verify() {
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  export UNSLOTH_DISABLE_PINNED_MEMORY=1
  cd "$REPO"

  hdr "Imports, versions, CUDA"
  python - <<'EOF' | tee -a "$REPORT"
import os
assert os.environ.get("UNSLOTH_DISABLE_PINNED_MEMORY") == "1"
import unsloth  # must come before transformers / trl
import torch, transformers, trl, peft, datasets, bitsandbytes
from packaging.version import Version as V
print(f"unsloth: {unsloth.__version__}")
print(f"torch: {torch.__version__} (cuda {torch.version.cuda})")
for m in (transformers, trl, peft, datasets, bitsandbytes):
    print(f"{m.__name__}: {m.__version__}")
caps = [(V(torch.__version__.split('+')[0]) < V("2.15"), "torch < 2.15"),
        (V(transformers.__version__) <= V("5.17.0"), "transformers <= 5.17.0"),
        (V(trl.__version__) <= V("1.15.0"), "trl <= 1.15.0"),
        (V(datasets.__version__) < V("5.0"), "datasets < 5.0"),
        (V(peft.__version__) >= V("0.18.0"), "peft >= 0.18.0")]
for good, what in caps:
    assert good, f"version cap violated: {what}"
assert torch.cuda.is_available(), "CUDA not available inside WSL"
p = torch.cuda.get_device_properties(0)
print(f"device: {p.name}, {p.total_memory/2**30:.2f} GiB, capability {p.major}.{p.minor}")
assert (p.major, p.minor) >= (8, 0), "bf16 training needs compute capability >= 8.0"
assert torch.cuda.is_bf16_supported()
free, total = torch.cuda.mem_get_info()
print(f"free now: {free/2**30:.2f} of {total/2**30:.2f} GiB")
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16); (x @ x).sum().item()
print("bf16 matmul on GPU: ok")
EOF

  hdr "Base model at the pinned revision (~8 GB into $HF_HOME)"
  python - <<EOF
from huggingface_hub import snapshot_download
p = snapshot_download("$MODEL_ID", revision="$MODEL_REV")
print("  cached at", p)
EOF

  hdr "Tokenizer assertions (§3.2 step 3)"
  python - <<EOF | tee -a "$REPORT"
import sys; sys.path.insert(0, "training")
from transformers import AutoTokenizer
import train_common as C
tok = AutoTokenizer.from_pretrained("$MODEL_ID", revision="$MODEL_REV")
C.check_tokenizer(tok)
print("tokenizer_checks: pass")
EOF

  hdr "Unit tests (CPU)"
  python -m pytest -q training/tests

  hdr "Lock file (§4.1)"
  python -m pip freeze > training/requirements-train.lock
  local h; h="$(sha256sum training/requirements-train.lock | cut -c1-16)"
  echo "pip_freeze_sha256_prefix: $h" >> "$REPORT"
  ok "wrote training/requirements-train.lock (sha256 $h…). Commit it together with $REPORT."
  echo
  echo "Next: build data/reserve/ with prep/materialize.py, then the week-1 tests in training/README.md."
}

case "${1:-all}" in
  check)   do_check ;;
  install) do_install ;;
  verify)  do_verify ;;
  all)     do_check; (( FAILURES == 0 )) || { echo "Fix the failures above first."; exit 1; }; do_install; do_verify ;;
  *) echo "usage: $0 [check|install|verify|all]"; exit 2 ;;
esac
