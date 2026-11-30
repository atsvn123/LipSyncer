#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV="${LIPSYNC_VENV:-/opt/venv}"
cd -- "$ROOT"

export LIPSYNC_ROOT="${LIPSYNC_ROOT:-$ROOT}"
export LIPSYNC_DATA="${LIPSYNC_DATA:-$ROOT/data}"
export LIPSYNC_WORK="${LIPSYNC_WORK:-/tmp/lipsync_work}"
export PYTHONPATH="$ROOT/vendor/VieNeu-TTS/src:$ROOT/vendor/MuseTalk:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
mkdir -p "$LIPSYNC_WORK" "$LIPSYNC_DATA/videos"
exec "$VENV/bin/python" -m uvicorn lipsync.app:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
