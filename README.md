# LipSyncer

API and lightweight dashboard for Vietnamese speech videos, using VieNeu-TTS v3 Turbo and MuseTalk 1.5 GPU inference. Model weights are loaded once when the server starts. Source and the Python virtual environment live on the Pod at `/opt/lipsyncer` and `/opt/venv`; reusable model weights live on the Global Volume at `/workspace/models`; request scratch files and Hugging Face's runtime cache live under `/tmp`.

The service reads available voices from `Vieneu.list_preset_voices()`. A face can be preprocessed with `/api/faces/prewarm`, which returns a reusable `face_id`. The same ID can be used for multiple renders until its TTL expires; the prepared avatar exists only in RAM/VRAM and is removed when it expires or is evicted for memory. There is no persistent face cache and no face cache key is written to `/workspace`.

## Linux Pod Setup

Use a Linux x86-64 RunPod with an NVIDIA GPU, a current NVIDIA driver, and Global Volume mounted at `/workspace`. Python 3.11, Git, FFmpeg (including `ffprobe`), and `uv` are installed or bootstrapped by `pod-start.sh`. The model folders must already exist at `/workspace/models/MuseTalk` and `/workspace/models/VieNeu-TTS`.

```bash
curl -fsSL https://raw.githubusercontent.com/atsvn123/LipSyncer/refs/heads/main/pod-start.sh -o /tmp/pod-start.sh
bash /tmp/pod-start.sh
```

The script clones the app to `/opt/lipsyncer`, installs dependencies in `/opt/venv`, fetches pinned inference source to the Pod disk, links model folders from `/workspace/models`, sets Hugging Face's runtime caches to `/tmp`, starts the API, and starts a Cloudflare Quick Tunnel to port 8000. It does not download weights. Request files, model module cache, and generated-video history are on local Pod storage; copy anything that must persist elsewhere before terminating the Pod.

Expose port `8000` in the Pod's network settings. The dashboard is at `/`, interactive API docs at `/docs`, and health at `/health`.

The script prints a temporary public URL such as `https://random-name.trycloudflare.com`. The same URL is also visible with:

```bash
grep trycloudflare /tmp/cloudflared.log
```

The API log is `/tmp/lipsync-api.log`; the tunnel log is `/tmp/cloudflared.log`. Stop only the tunnel with `kill "$(cat /tmp/cloudflared.pid)"`, or stop the API with `kill "$(cat /tmp/lipsync-api.pid)"`. Quick Tunnel URLs change after the tunnel or Pod stops. The tunnel is public and the app currently has no authentication, so anyone with the URL can submit GPU jobs.

The service binds to all interfaces and intentionally has no login or API-key check, as requested. Keep the port behind the Pod's own network controls if it should not be publicly reachable. Uploads are bounded to 32 MiB per face file and 8 MiB per voice clip. Video inputs are limited to 5 seconds by default, audio to 30 seconds, and text to 400 characters.

## API

For the complete integration reference, including every endpoint, field, response shape, errors, limits, and client examples, see [API.md](API.md). The server also publishes interactive docs at `/docs` and an OpenAPI schema at `/openapi.json`.

## Runtime Tuning

The performance target of under ten seconds is a hardware-dependent goal, not a guaranteed service-level objective. The prewarm path moves face detection, landmarks, mask generation, and VAE encoding before the render request. The render request then performs TTS, Whisper features, MuseTalk frames, and MP4 encoding. Model loading and CUDA graph capture occur during server startup, before the server reports ready.

Useful environment variables:

| Variable | Default | Effect |
| --- | --- | --- |
| `LIPSYNC_BATCH` | `8` | MuseTalk frames per GPU batch; reduce to `4` or `2` if memory is limited. |
| `LIPSYNC_MAX_EDGE` | `768` | Maximum input dimension after decode. |
| `LIPSYNC_CLIP_SECONDS` | `5` | Maximum duration sampled from a face video. |
| `LIPSYNC_FACE_STORE_MIB` | `768` | RAM/VRAM budget for prepared face avatars. |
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

- MuseTalk 1.5's realtime script prepares frame latents and segmentation masks once, then encodes Whisper audio and runs the one-step UNet/VAE frame loop. This service exposes that preparation as a reusable in-memory prewarm request, keeps it until TTL expiry or memory eviction, and replaces the script's interactive avatar setup, image-folder I/O, and intermediate PNG sequence with a temporary workspace and FFmpeg raw-frame pipe.
- Face crops use MuseTalk's S3FD detector, DWPose whole-body ONNX landmarks, 256 x 256 VAE input, and jaw-region parsing. DWPose and parsing weights are loaded on startup.
- The API serializes GPU model calls through one worker. This avoids unsafe concurrent GPU access in upstream TTS/model implementations; up to three requests can wait by default. A prepared `face_id` remains reusable in memory until its TTL expires or it is evicted; it is never written as a disk cache.
- The server has no authentication or API-key middleware. Request sizes, file types, frame dimensions, clip length, text length, and queue size are bounded. Face preprocessing data and completed videos are stored on local Pod disk and are lost when the Pod is terminated.
- MuseTalk's upstream repository notes that its weights use HDTF and private data and advises contacting the HDTF owners about commercialization. Check the licenses and model terms for every upstream component before commercial distribution.

Inference sources are pinned in `pod-start.sh`, and model revisions are pinned in `lipsync/bootstrap.py`. Updating those pins should be accompanied by checking model paths and inference APIs again.
