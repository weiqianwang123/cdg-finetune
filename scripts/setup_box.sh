#!/bin/bash
# A fresh rented GPU machine (Lambda, RunPod, ...) made ready to train, from nothing: uv and git-lfs, the
# openpi fork at its pinned commit beside this repo (work/openpi), its environment, a check that JAX sees the
# GPUs, and, with an argument, the data that fetch.py takes for it (work/data). Safe to run again.
#   bash scripts/setup_box.sh                 # code and environment only
#   HF_TOKEN=... bash scripts/setup_box.sh droid        # + the real-robot runs' data (DROID ~387 GiB)
#   HF_TOKEN=... bash scripts/setup_box.sh both_stats   # + the ABC-Sim runs' data (~130 GB)
#   HF_TOKEN=... bash scripts/setup_box.sh real_base    # + the real-data-only base's data (8 parts + pi05_base, ~82 GiB)
# HF_TOKEN is needed for the data: qweiw/cdg-checkpoints (the base checkpoints) is gated.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(dirname "$HERE")
PIN=df653adb3e1bf957ed5897fb7b62a6209f872be2
ONLY=${1:-}
log() { echo "$(date '+%m-%d %H:%M') $*"; }
if ! command -v uv >/dev/null; then
  log "installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH=$HOME/.local/bin:$PATH
command -v git-lfs >/dev/null || { log "installing git-lfs"; sudo apt-get update -qq && sudo apt-get install -y -qq git-lfs; }
cd "$WORK"
[ -d openpi/.git ] || { log "cloning the openpi fork"; git clone -q https://github.com/weiqianwang123/openpi.git; }
cd openpi
git fetch -q origin && git checkout -q "$PIN"
log "openpi at $(git rev-parse --short HEAD); syncing its environment"
GIT_LFS_SKIP_SMUDGE=1 uv sync -q
GIT_LFS_SKIP_SMUDGE=1 uv pip install -q -e .
uv run python -c "import jax; d = jax.devices(); print(len(d), 'devices:', d[0].device_kind)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sort | uniq -c
df -h "$WORK" | tail -n 1
if [ -n "$ONLY" ]; then
  [ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is needed to fetch the data (the checkpoints repo is gated)" >&2; exit 2; }
  cd "$HERE"
  log "fetching the data for '$ONLY' into $WORK/data"
  uv run --with huggingface_hub python scripts/fetch.py --root ../data --only "$ONLY"
  uv run --with huggingface_hub python scripts/fetch.py --root ../data --only "$ONLY" --check
fi
log "ready: cd $HERE && bash scripts/train.sh <run> --fsdp-devices <N> ..."
