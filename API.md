# LipSyncer API Reference

## Base URL and conventions

The API is served from the same origin as the dashboard. Set `BASE_URL` to the Pod's exposed HTTP/HTTPS URL, for example:

```text
https://<pod-id>-8000.proxy.runpod.net
```

Interactive OpenAPI documentation is available at `/docs`; the machine-readable schema is at `/openapi.json`. Paths below are relative to `BASE_URL`.

File requests use `multipart/form-data`. Let the HTTP client create the multipart boundary; do not manually set the `Content-Type` header. Responses are JSON (`application/json`) unless the endpoint returns a video (`video/mp4`). There is currently no API key or authentication middleware. Restrict network access at the Pod or proxy level if the API should be private.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Readiness and queue status. |
| `GET` | `/api/voices` | List preset voices and default voice ID. |
| `POST` | `/api/faces/prewarm` | Preprocess a face and return a reusable `face_id`. |
| `POST` | `/api/videos` | Generate a talking-face video. |
| `GET` | `/api/videos` | List the 30 most recently completed videos. |
| `GET` | `/api/videos/{video_id}` | Stream or download a generated MP4. |

## Readiness

### `GET /health`

Call this after starting the Pod or before sending work. A successful response means model initialization is complete.

```json
{
  "status": "ready",
  "encoder": "h264_nvenc",
  "pending": 0
}
```

`encoder` is `h264_nvenc` or `libx264`. `pending` counts accepted video/prewarm requests that are queued or running.

## Preset voices

### `GET /api/voices`

Returns model-provided voice IDs and display labels. Fetch this list at runtime; do not assume IDs based on labels.

```json
{
  "voices": [
    {"id": "<voice-id>", "label": "Mai Anh"}
  ],
  "default_voice_id": "<default-voice-id>",
  "voice_clone": true
}
```

Use a returned `id` as `voice_id` when generating a video. If `voice_id` is omitted, the model's default preset is used.

## Prewarm a face

### `POST /api/faces/prewarm`

Content type: `multipart/form-data`.

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `face` | file | Yes | Face image or short video to preprocess. |

Example:

```bash
curl -X POST "$BASE_URL/api/faces/prewarm" \
  -F 'face=@face.jpg'
```

Success response:

```json
{
  "face_id": "<reusable-id>",
  "expires_in_seconds": 900,
  "timings_ms": {
    "decode": 120,
    "prepare": 850,
    "upload": 30,
    "queue": 2,
    "total": 1005
  }
}
```

Pass `face_id` to `POST /api/videos` instead of uploading `face` again. The same ID can be reused for multiple videos while it remains within the configured TTL (default 900 seconds). It is held in server memory, expires automatically after the TTL, and does not survive an API restart or Pod replacement. A new prewarm or a newer face may also evict it when the in-memory face budget is full. Prewarming is optional; direct face upload during video generation is also supported.

## Generate a video

### `POST /api/videos`

Content type: `multipart/form-data`.

Supply exactly one face input (`face` or `face_id`). For the voice, select either a preset with `voice_id` or cloning with `reference_audio`; omit both to use the default preset. Do not supply both voice fields.

### Query parameters

| Parameter | Values | Default | Description |
| --- | --- | --- | --- |
| `response` | `mp4`, `json` | `mp4` | `mp4` streams the generated file. `json` returns metadata and result URLs. |

### Multipart fields

| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `face` | file | Conditional | - | Face image/video. Required if `face_id` is omitted. |
| `face_id` | string | Conditional | - | One-use ID returned by `/api/faces/prewarm`. Required if `face` is omitted. |
| `text` | string | Yes | - | Speech text. 1-400 characters after trimming. |
| `voice_id` | string | No | Model default | Preset ID returned by `/api/voices`. Mutually exclusive with `reference_audio`. |
| `reference_audio` | file | No | - | Audio for voice cloning. Mutually exclusive with `voice_id`; at least 1 second is required, and at most 8 seconds are used. |
| `silence_minor` | number | No | `0.3` | Minimum pause in seconds at minor phrase boundaries. Range: 0-5. |
| `silence_sentence` | number | No | `0.5` | Minimum pause in seconds between sentences. Range: 0-5. |
| `silence_para` | number | No | `0.7` | Minimum pause in seconds between paragraphs. Range: 0-5. |
| `word_delay` | number | No | `0.2` | Silence in seconds inserted between whitespace-separated words. Range: 0-5. Set to `0` to synthesize the whole text as one utterance. |
| `tts_volume_percent` | number | No | `100` | TTS waveform gain in percent. Range: 0-200. `100` preserves generated amplitude; `200` doubles it before samples are clamped to the valid audio range; `0` mutes the generated audio. |

The `silence_*` values configure VieNeu's minimum pauses at phrase/sentence/paragraph boundaries. `word_delay` is different: its nonzero default splits the text at whitespace, synthesizes each word independently, then inserts silence between words. This takes longer and may sound disconnected. For connected, natural speech, send `word_delay=0`; use punctuation and the `silence_*` values for pauses instead. Punctuation stays attached to its word when word splitting is enabled.

`tts_volume_percent` is applied to the generated waveform before it is written into the MP4 and before lip-sync audio features are extracted. Increasing it does not change the TTS model's speaking style or model inference time. Values above 100% may reach the audio peak limit and be clipped.

### Example: direct MP4 response

```bash
curl -X POST "$BASE_URL/api/videos" \
  -F 'face=@face.jpg' \
  -F 'text=Xin chào, hôm nay chúng ta cùng bắt đầu.' \
  -F 'voice_id=<voice-id-from-api-voices>' \
  -F 'word_delay=0' \
  -F 'tts_volume_percent=100' \
  --output result.mp4
```

### Example: prewarmed face and JSON response

```bash
curl -X POST "$BASE_URL/api/videos?response=json" \
  -F 'face_id=<face-id-from-prewarm>' \
  -F 'text=Xin chào. Hôm nay chúng ta cùng bắt đầu.' \
  -F 'voice_id=<voice-id-from-api-voices>' \
  -F 'silence_minor=0.3' \
  -F 'silence_sentence=0.8' \
  -F 'silence_para=1.0' \
  -F 'word_delay=0' \
  -F 'tts_volume_percent=125'
```

### Example: cloned voice

```bash
curl -X POST "$BASE_URL/api/videos?response=json" \
  -F 'face=@face.png' \
  -F 'text=Xin chào, đây là video thử nghiệm.' \
  -F 'reference_audio=@reference.wav' \
  -F 'word_delay=0'
```

### Success response with `response=json`

```json
{
  "face_prepared": false,
  "voice_id": "<voice-id>",
  "voice_clone": false,
  "encoder": "h264_nvenc",
  "audio_seconds": 3.42,
  "timings_ms": {
    "tts": 1200,
    "face": 900,
    "render": 2400,
    "upload": 30,
    "queue": 2,
    "total": 4600
  },
  "id": "<video-id>",
  "created_at": "2026-01-01T00:00:00+00:00",
  "video_url": "/api/videos/<video-id>",
  "download_url": "/api/videos/<video-id>?download=true"
}
```

For cloned voices, `voice_id` is `null` and `voice_clone` is `true`. All `timings_ms` values are milliseconds. URLs are relative to the API origin. Both response modes include `X-Video-ID`, `X-Face-Prepared`, and `Server-Timing` headers. The default response has `Content-Type: video/mp4`; JSON mode has `Content-Type: application/json`.

## Video history and retrieval

### `GET /api/videos`

Returns the 30 most recently completed videos, newest first. This endpoint is not paginated.

```json
{
  "videos": [
    {
      "id": "<video-id>",
      "created_at": "...",
      "video_url": "/api/videos/<video-id>",
      "download_url": "/api/videos/<video-id>?download=true"
    }
  ]
}
```

### `GET /api/videos/{video_id}`

Streams the MP4 for a video ID returned by generation or history. Append `?download=true` to request a download filename. Returns `404` if the video is not present on this server.

```bash
curl "$BASE_URL/api/videos/<video-id>" --output result.mp4
```

## Input formats and limits

| Input | Accepted formats | Limits |
| --- | --- | --- |
| Face image | `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp` | 32 MiB; 24 megapixels. |
| Face video | `.mp4`, `.mov`, `.webm`, `.mkv`, `.avi` | 32 MiB; 12 megapixels per frame; samples up to 5 seconds by default. |
| Voice reference | `.wav`, `.mp3`, `.m4a`, `.flac`, `.ogg`, `.aac`, `.webm` | 8 MiB; at least 1 second; up to 8 seconds are used. |
| Text | UTF-8 form field | 1-400 characters after trimming. |
| Generated speech | - | Maximum 30 seconds. |
| Total request body | - | Approximately 41 MiB. |

The face-video sampling duration can be changed using the server-side `LIPSYNC_CLIP_SECONDS` setting. Input videos may be larger in duration; only the configured initial sample is processed.

## Errors and client behavior

API errors generally return JSON with a `detail` string:

```json
{"detail":"GPU đang bận. Hãy thử lại sau."}
```

| Status | Meaning |
| --- | --- |
| `400` | Malformed multipart request. |
| `404` | Video ID not found. |
| `413` | Total request or per-file size limit exceeded. |
| `415` | Unsupported content type or filename extension. |
| `422` | Missing/invalid field, unknown voice, invalid/expired/evicted face ID, or invalid media. |
| `429` | Request queue is full. Honor the `Retry-After` header before retrying. |
| `500` | Inference or video generation failed. Inspect the Pod log for the server-side traceback. |

GPU inference is serialized through one worker. Up to `LIPSYNC_MAX_PENDING` requests (default 3, including the active request) can be accepted; additional requests receive `429`. Set an HTTP client timeout long enough for speech generation, face preparation, rendering, and file transfer. If a client disconnects after a request is accepted, the server may finish that generation; check `GET /api/videos` before retrying to avoid duplicate work.

## Python client example

This example requests JSON metadata, then downloads the generated MP4. Replace the voice ID with one returned from `GET /api/voices`.

```python
import requests

base_url = "https://<pod-id>-8000.proxy.runpod.net"

with open("face.jpg", "rb") as face:
    response = requests.post(
        f"{base_url}/api/videos",
        params={"response": "json"},
        files={"face": face},
        data={
            "text": "Xin chào các bạn.",
            "voice_id": "<voice-id-from-api-voices>",
            "word_delay": "0",
            "tts_volume_percent": "100",
            "silence_sentence": "0.8",
        },
        timeout=300,
    )
response.raise_for_status()
video = response.json()
print(video["id"], video["audio_seconds"], video["timings_ms"])

download = requests.get(base_url + video["download_url"], timeout=120)
download.raise_for_status()
with open("result.mp4", "wb") as output:
    output.write(download.content)
```
