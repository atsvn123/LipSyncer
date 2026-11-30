#!/usr/bin/env bash
set -euo pipefail

APP="${APP:-/opt/lipsyncer}"
VENV="${VENV:-/opt/venv}"
MODEL_ROOT="${MODEL_ROOT:-/workspace/models}"
UV_CACHE_DIR="${LIPSYNC_UV_CACHE_DIR:-/tmp/uv-cache}"
export UV_CACHE_DIR

if ! command -v git >/dev/null 2>&1 || ! command -v ffmpeg >/dev/null 2>&1 \
  || ! command -v ffprobe >/dev/null 2>&1; then
  command -v apt-get >/dev/null 2>&1 || {
    echo "Missing git/ffmpeg and apt-get is unavailable; install them in the Pod image." >&2
    exit 1
  }
  apt-get update
  apt-get install -y git ffmpeg
fi

for command_name in curl nvidia-smi; do
  command -v "$command_name" >/dev/null 2>&1 || {
    echo "Missing required command: $command_name" >&2
    exit 1
  }
done

if [[ ! -d "$APP/.git" ]]; then
  if [[ -e "$APP" ]]; then
    echo "Refusing to clone over existing path: $APP" >&2
    exit 1
  fi
  git clone https://github.com/atsvn123/LipSyncer.git "$APP"
fi

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

mkdir -p "$APP/vendor" "$MODEL_ROOT" /tmp/lipsync_work /tmp/lipsync_data/videos \
  /tmp/huggingface/hub /tmp/huggingface/modules "$UV_CACHE_DIR"

fetch_source() {
  local url="$1" destination="$2" revision="$3"
  if [[ ! -d "$destination/.git" ]]; then
    git clone -q "$url" "$destination"
    git -C "$destination" checkout -q --detach "$revision"
  fi
}

fetch_source https://github.com/TMElyralab/MuseTalk.git \
  "$APP/vendor/MuseTalk" 2536eaf06b85f775d8e04b7fd81bf6699155a58d
fetch_source https://github.com/pnnbao97/VieNeu-TTS.git \
  "$APP/vendor/VieNeu-TTS" 2e3532fd65c00fc1862cf8ba89f309899453b4f7

link_models() {
  local source="$1" link="$2"
  if [[ -L "$link" ]]; then
    [[ "$(readlink -f "$link")" == "$(readlink -f "$source")" ]] || {
      echo "Model link points somewhere unexpected: $link" >&2
      exit 1
    }
  elif [[ -e "$link" ]]; then
    echo "Expected a model symlink but found an existing path: $link" >&2
    exit 1
  else
    ln -s "$source" "$link"
  fi
}

[[ -d "$MODEL_ROOT/MuseTalk" && -d "$MODEL_ROOT/VieNeu-TTS" ]] || {
  echo "Expected existing model folders under $MODEL_ROOT/MuseTalk and $MODEL_ROOT/VieNeu-TTS" >&2
  exit 1
}
link_models "$MODEL_ROOT/MuseTalk" "$APP/vendor/MuseTalk/models"
link_models "$MODEL_ROOT/VieNeu-TTS" "$APP/vendor/VieNeu-TTS/models"

for model in \
  "$MODEL_ROOT/MuseTalk/musetalkV15/unet.pth" \
  "$MODEL_ROOT/MuseTalk/dwpose/dw-ll_ucoco_384.onnx" \
  "$MODEL_ROOT/MuseTalk/face-parse-bisent/79999_iter.pth" \
  "$MODEL_ROOT/VieNeu-TTS/turbo/update/model.safetensors"; do
  [[ -f "$model" ]] || { echo "Missing model file: $model" >&2; exit 1; }
done

uv venv --allow-existing --python 3.11 "$VENV"
uv pip install --python "$VENV/bin/python" \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0
uv pip install --python "$VENV/bin/python" -r "$APP/requirements.txt"

sed -i 's/torch.load(model_path)/torch.load(model_path, weights_only=False)/' \
  "$APP/vendor/MuseTalk/musetalk/utils/face_parsing/resnet.py"

if [[ -f /tmp/lipsync-api.pid ]] && kill -0 "$(cat /tmp/lipsync-api.pid)" 2>/dev/null; then
  echo "LipSyncer API is already running with PID $(cat /tmp/lipsync-api.pid)."
else
  cd "$APP"
  nohup env \
    LIPSYNC_ROOT="$APP" \
    LIPSYNC_DATA=/tmp/lipsync_data \
    LIPSYNC_WORK=/tmp/lipsync_work \
    PYTHONPATH="$APP/vendor/VieNeu-TTS/src:$APP/vendor/MuseTalk:$APP" \
    CUDA_VISIBLE_DEVICES=0 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_OFFLINE=1 \
    HF_HOME=/tmp/huggingface \
    HF_HUB_CACHE=/tmp/huggingface/hub \
    HF_MODULES_CACHE=/tmp/huggingface/modules \
    "$VENV/bin/python" -m uvicorn lipsync.app:app \
    --host 0.0.0.0 --port "${PORT:-8000}" --workers 1 \
    > /tmp/lipsync-api.log 2>&1 &

  echo $! > /tmp/lipsync-api.pid
  echo "LipSyncer starting (PID $(cat /tmp/lipsync-api.pid))."
fi

if [[ ! -x /tmp/cloudflared ]]; then
  curl -L --fail --silent --show-error \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
    -o /tmp/cloudflared
  chmod +x /tmp/cloudflared
fi

if [[ -f /tmp/cloudflared.pid ]] && kill -0 "$(cat /tmp/cloudflared.pid)" 2>/dev/null; then
  echo "Cloudflare Tunnel is already running with PID $(cat /tmp/cloudflared.pid)."
else
  nohup /tmp/cloudflared tunnel --no-autoupdate \
    --url "http://127.0.0.1:${PORT:-8000}" \
    > /tmp/cloudflared.log 2>&1 &
  echo $! > /tmp/cloudflared.pid
  echo "Cloudflare Tunnel starting (PID $(cat /tmp/cloudflared.pid))."
fi

sleep 2
echo "Cloudflare URL:"
grep -o 'https://[-a-z0-9]*\.trycloudflare\.com' /tmp/cloudflared.log | tail -1 || \
  echo "URL not available yet; run: grep trycloudflare /tmp/cloudflared.log"
echo "Follow startup: tail -f /tmp/lipsync-api.log"
echo "Check readiness: curl http://127.0.0.1:${PORT:-8000}/health"
echo "Follow tunnel: tail -f /tmp/cloudflared.log"
