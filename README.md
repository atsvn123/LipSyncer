# LipSyncer

API and lightweight dashboard for Vietnamese speech videos, using the VieNeu-TTS v3 Turbo and MuseTalk 1.5 GPU inference code. Model weights are loaded once when the server starts. Persistent source, repositories, model files, configuration, and output history live under `/workspace`; the virtual environment is on local Pod storage at `/opt/venv`, while upload/render scratch files use `/tmp/lipsync_work`.

The service reads available voices from `Vieneu.list_preset_voices()`. A face can be preprocessed once with `/api/faces/prewarm`, which returns a one-shot `face_id`. The prepared avatar exists only in RAM/VRAM, expires after a TTL, and is removed as soon as a render consumes it. There is no persistent face cache and no face cache key is written to `/workspace`.

## Linux Pod Setup

Use a Linux x86-64 RunPod with an NVIDIA GPU, a current NVIDIA driver, network access for the first weight download, and preferably 24 GiB or more of GPU memory. A smaller GPU may require a lower batch size and disabling CUDA graphs. Install Python 3.11, Git, FFmpeg (including `ffprobe`), and ensure the Global Volume is mounted at `/workspace`.

```bash
sudo apt-get update
sudo apt-get install -y git ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone <this-project-repository> /workspace
bash /workspace/start.sh
```

RunPod startup is one command:

```bash
bash /workspace/start.sh
```

`start.sh` creates `/opt/venv` only when needed, installs the environment there, fetches pinned inference sources and downloads only the model files used by the service into `/workspace/vendor/*`. It then starts the server using weights on the Global Volume. Temporary files are created under `/tmp/lipsync_work` and removed after each request. The MuseTalk FaceParsing checkpoint is hosted on Google Drive and is fetched by its upstream file ID. If that download is unavailable in the Pod, download it manually to `/workspace/vendor/MuseTalk/models/face-parse-bisent/79999_iter.pth` and rerun setup.

The first setup downloads several gigabytes of model files; allow enough free disk space. This is a direct source/venv setup, not a container build. Start the API and dashboard with:

`start.sh` starts the service directly; `run.sh` is also available when the local environment and weights already exist.

Open `http://<pod-host>:8000/`. On a hosted Pod, expose port `8000` in its network/port settings. API docs are at `/docs`; health is at `/health`.

The service binds to all interfaces and intentionally has no login or API-key check, as requested. Keep the port behind the Pod's own network controls if it should not be publicly reachable. Uploads are bounded to 32 MiB per face file and 8 MiB per voice clip. Video inputs are limited to 5 seconds by default, audio to 30 seconds, and text to 400 characters.

## API

List preset voices:

```bash
curl http://localhost:8000/api/voices
```

Preprocess a face first. This is recommended when the same face is used for a 5-second video, because landmark, mask, and VAE preparation happens before the render request:

```bash
curl -X POST http://localhost:8000/api/faces/prewarm \
  -F 'face=@face.jpg'
```

The response contains a temporary, one-use `face_id`. It is held only in memory/VRAM, expires after `LIPSYNC_FACE_TTL`, and is deleted when consumed. Create a video from a preset with that ID:

The create form and `POST /api/videos` also accept custom pause lengths in seconds: `silence_minor` (default `0.3`), `silence_sentence` (default `0.5`) and `silence_para` (default `0.7`). Each value is limited to 0–5 seconds. These are minimum pauses; natural silence already present in the generated speech is preserved.

`word_delay` (default `0.2`, range 0–5 seconds) inserts silence after every whitespace-separated word. A nonzero value synthesizes each word separately, which increases generation time and may make isolated words sound less connected. Set it to `0` to synthesize the full text normally.

```bash
curl -X POST http://localhost:8000/api/videos \
  -F 'face_id=<face-id-from-prewarm>' \
  -F 'text=Xin chào, hôm nay chúng ta cùng bắt đầu.' \
  -F 'voice_id=Mai Anh' \
  --output result.mp4
```

For a single request without prewarm, upload `face` directly. That path also uses `/tmp` only and does not add anything to the persistent volume.

To receive JSON metadata instead of the MP4 body, use `?response=json`. The JSON includes `video_url`, `download_url`, per-stage timings in milliseconds, the selected voice, and whether the one-shot pre-warmed face was used. Fetch the result or recent history with:

```bash
curl http://localhost:8000/api/videos
curl http://localhost:8000/api/videos/<video-id> --output result.mp4
```

Use `reference_audio` instead of `voice_id` to clone the voice from a short clip:

```bash
curl -X POST 'http://localhost:8000/api/videos?response=json' \
  -F 'face=@face.png' \
  -F 'text=Xin chào, đây là giọng đọc đã chọn.' \
  -F 'reference_audio=@reference.wav'
```

The `response=json` option applies to `POST /api/videos`; `GET /api/videos` always returns recent history. The POST default streams the completed MP4 directly. POST responses set `X-Video-ID`, `X-Face-Prepared`, and `Server-Timing` headers.

Example Python client:

```python
import requests

with open("face.jpg", "rb") as face:
    response = requests.post(
        "http://localhost:8000/api/videos",
        files={"face": face},
        data={"text": "Xin chào các bạn.", "voice_id": "Mai Anh"},
        timeout=120,
    )
response.raise_for_status()
with open("result.mp4", "wb") as output:
    output.write(response.content)
print(response.headers.get("Server-Timing"))
```

## Runtime Tuning

The performance target of under ten seconds is a hardware-dependent goal, not a guaranteed service-level objective. The prewarm path moves face detection, landmarks, mask generation, and VAE encoding before the render request. The render request then performs TTS, Whisper features, MuseTalk frames, and MP4 encoding. Model loading and CUDA graph capture occur during server startup, before the server reports ready.

Useful environment variables:

| Variable | Default | Effect |
| --- | --- | --- |
| `LIPSYNC_BATCH` | `8` | MuseTalk frames per GPU batch; reduce to `4` or `2` if memory is limited. |
| `LIPSYNC_MAX_EDGE` | `768` | Maximum input dimension after decode. |
| `LIPSYNC_CLIP_SECONDS` | `5` | Maximum duration sampled from a face video. |
| `LIPSYNC_FACE_STORE_MIB` | `768` | RAM/VRAM budget for one-shot prepared face avatars. |
| `LIPSYNC_FACE_TTL` | `900` | Seconds before an unused `face_id` expires. |
| `LIPSYNC_CUDA_GRAPH` | `1` | Capture MuseTalk's static FP16 GPU graph at startup. Set `0` if capture runs out of VRAM. |
| `LIPSYNC_ENCODER` | `auto` | Select `h264_nvenc` or `libx264`; automatic mode checks NVENC at startup. |
| `LIPSYNC_MAX_PENDING` | `3` | Maximum requests accepted or waiting for the GPU. |
| `PORT` | `8000` | HTTP port. |

For example, when memory is tight:

```bash
LIPSYNC_BATCH=2 LIPSYNC_CUDA_GRAPH=0 bash run.sh
```

The UI separates upload, prewarm, queue, TTS, face preparation, and render time. The API's `Server-Timing` header has the render stage measurements. The prewarm response has its own decode, prepare, upload, and total timings. The total covers server-side request processing and video creation; the dashboard's elapsed time also includes network upload and download.

## Implementation Notes

- MuseTalk 1.5's realtime script prepares frame latents and segmentation masks once, then encodes Whisper audio and runs the one-step UNet/VAE frame loop. This service exposes that preparation as a one-shot prewarm request, keeps it only in memory, and replaces the script's interactive avatar setup, image-folder I/O, and intermediate PNG sequence with a temporary workspace and FFmpeg raw-frame pipe.
- Face crops use MuseTalk's S3FD detector, DWPose whole-body ONNX landmarks, 256 x 256 VAE input, and jaw-region parsing. DWPose and parsing weights are loaded on startup.
- The API serializes GPU model calls through one worker. This avoids unsafe concurrent GPU access in upstream TTS/model implementations; up to three requests can wait by default. A `face_id` is consumed at render start, so it cannot be reused or persist as a disk cache.
- The server has no authentication or API-key middleware. Request sizes, file types, frame dimensions, clip length, text length, and queue size are bounded. Face preprocessing data is never written to the persistent volume; only completed videos and their metadata are retained in `/workspace/data/videos`.
- MuseTalk's upstream repository notes that its weights use HDTF and private data and advises contacting the HDTF owners about commercialization. Check the licenses and model terms for every upstream component before commercial distribution.

Sources are pinned in `setup.sh` and `lipsync/bootstrap.py` to the upstream revisions inspected for this implementation. Updating those pins should be accompanied by checking the model paths and inference API again.
