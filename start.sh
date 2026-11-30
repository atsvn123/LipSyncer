#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LIPSYNC_ROOT="$ROOT"
export LIPSYNC_DATA="${LIPSYNC_DATA:-$ROOT/data}"
export LIPSYNC_WORK="${LIPSYNC_WORK:-/tmp/lipsync_work}"
export LIPSYNC_VENV="${LIPSYNC_VENV:-/opt/venv}"
mkdir -p "$LIPSYNC_WORK" "$LIPSYNC_DATA" "$(dirname -- "$LIPSYNC_VENV")"

if ! command -v uv >/dev/null 2>&1; then
  command -v curl >/dev/null 2>&1 || { echo "Missing uv and curl" >&2; exit 1; }
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

for command_name in git ffmpeg ffprobe nvidia-smi; do
  command -v "$command_name" >/dev/null 2>&1 || {
    echo "Missing command: $command_name" >&2
    exit 1
  }
done

if [[ ! -x "$LIPSYNC_VENV/bin/python" \
   || ! -f "$ROOT/.lipsync-setup-complete" \
   || ! -f "$ROOT/vendor/MuseTalk/models/musetalkV15/unet.pth" \
   || ! -f "$ROOT/vendor/MuseTalk/models/dwpose/dw-ll_ucoco_384.onnx" \
   || ! -f "$ROOT/vendor/MuseTalk/models/face-parse-bisent/79999_iter.pth" \
   || ! -f "$ROOT/vendor/VieNeu-TTS/models/turbo/update/model.safetensors" \
   || "${LIPSYNC_FORCE_SETUP:-0}" == "1" ]]; then
  bash "$ROOT/setup.sh"
fi

exec bash "$ROOT/run.sh"
