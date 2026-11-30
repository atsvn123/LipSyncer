#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$ROOT"
VENV="${LIPSYNC_VENV:-/opt/venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/tmp/uv-cache}"

for cmd in git ffmpeg ffprobe uv nvidia-smi; do
  command -v "$cmd" >/dev/null || { echo "Missing command: $cmd" >&2; exit 1; }
done
nvidia-smi -L

fetch_source() {
  local url=$1 dir=$2 revision=$3
  local cache="/tmp/lipsync_sources/$(basename -- "$dir")"
  mkdir -p /tmp/lipsync_sources
  if [[ ! -d "$cache/.git" ]]; then
    git clone -q "$url" "$cache"
  fi
  if [[ "$(git -C "$cache" rev-parse HEAD 2>/dev/null || true)" != "$revision" ]]; then
    git -C "$cache" fetch -q --depth=1 origin "$revision"
    git -C "$cache" checkout -q --detach FETCH_HEAD
  fi
  mkdir -p "$dir"
  find "$dir" -mindepth 1 -maxdepth 1 ! -name .git -exec rm -rf {} +
  tar --exclude=.git -cf - -C "$cache" . | tar -xf - -C "$dir"
}

mkdir -p vendor
fetch_source https://github.com/TMElyralab/MuseTalk.git vendor/MuseTalk 2536eaf06b85f775d8e04b7fd81bf6699155a58d
fetch_source https://github.com/pnnbao97/VieNeu-TTS.git vendor/VieNeu-TTS 2e3532fd65c00fc1862cf8ba89f309899453b4f7

mkdir -p "$(dirname -- "$VENV")" /tmp/lipsync_work
uv venv --allow-existing --python 3.11 "$VENV"
uv pip install --python "$VENV/bin/python" --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
uv pip install --python "$VENV/bin/python" -r requirements.txt
# Use the pinned SDK source; no Gradio or CPU ONNX wheel is needed.
PYTHONPATH="$ROOT/vendor/VieNeu-TTS/src:$ROOT/vendor/MuseTalk:$ROOT" \
LIPSYNC_ROOT="$ROOT" "$VENV/bin/python" -m lipsync.bootstrap
touch "$ROOT/.lipsync-setup-complete"
