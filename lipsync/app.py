import asyncio
import json
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, UploadFile

from .config import MIB, MUSE, ROOT, InputError, Settings
from .media import AUDIO_EXTENSIONS, IMAGE_EXTENSIONS, VIDEO_EXTENSIONS


LOG = logging.getLogger(__name__)
STATIC = ROOT / "web"
FACE_LIMIT = 32 * MIB
REFERENCE_LIMIT = 8 * MIB
BODY_LIMIT = FACE_LIMIT + REFERENCE_LIMIT + MIB
TEXT_LIMIT = 400


class UploadLimit:
    """Cap the multipart stream, including requests without Content-Length."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        upload_paths = {"/api/videos", "/api/faces/prewarm"}
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"].rstrip("/") not in upload_paths:
            await self.app(scope, receive, send)
            return
        scope.setdefault("state", {})["started"] = perf_counter()
        length = Headers(scope=scope).get("content-length", "0")
        if not length.isascii() or not length.isdigit() or len(length) > 10 or int(length) > BODY_LIMIT:
            await JSONResponse({"detail": "Dung lượng upload vượt giới hạn."}, status_code=413)(scope, receive, send)
            return
        total = 0

        async def limited_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > BODY_LIMIT:
                # MultiPartException makes Starlette close any already spooled files.
                from starlette.formparsers import MultiPartException
                raise MultiPartException("Dung lượng upload vượt giới hạn.")
            return message

        try:
            await self.app(scope, limited_receive, send)
        except Exception as error:
            from starlette.formparsers import MultiPartException
            if not isinstance(error, MultiPartException):
                raise
            await JSONResponse({"detail": "Dung lượng upload vượt giới hạn."}, status_code=413)(scope, receive, send)


def load_pipeline(settings: Settings):
    # Upstream FaceParsing and load_all_model resolve their weights from cwd.
    os.chdir(MUSE)
    from .pipeline import Pipeline
    return Pipeline(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    for directory in (settings.data / "videos", settings.work):
        directory.mkdir(parents=True, exist_ok=True)
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lipsync-gpu")
    loop = asyncio.get_running_loop()
    cleanup_task = None
    try:
        engine = await loop.run_in_executor(worker, load_pipeline, settings)
        app.state.settings = settings
        app.state.worker = worker
        app.state.engine = engine
        app.state.pending = 0

        async def expire_faces():
            try:
                while True:
                    await asyncio.sleep(min(60, settings.face_ttl_seconds / 2))
                    await loop.run_in_executor(worker, engine.expire_faces)
            except asyncio.CancelledError:
                return

        cleanup_task = asyncio.create_task(expire_faces())
        yield
        cleanup_task.cancel()
        await asyncio.gather(cleanup_task, return_exceptions=True)
        await loop.run_in_executor(worker, engine.close)
    finally:
        if cleanup_task is not None and not cleanup_task.done():
            cleanup_task.cancel()
        worker.shutdown(wait=True)


app = FastAPI(title="LipSyncer", lifespan=lifespan)
app.add_middleware(UploadLimit)
app.mount("/assets", StaticFiles(directory=STATIC), name="assets")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
async def health(request: Request):
    return {"status": "ready", "encoder": request.app.state.engine.encoder,
            "pending": request.app.state.pending}


@app.get("/api/voices")
async def voices(request: Request):
    engine = request.app.state.engine
    return {"voices": engine.voices, "default_voice_id": engine.default_voice, "voice_clone": True}


def save_upload(upload: UploadFile, target: Path, size_limit: int) -> None:
    total = 0
    with target.open("wb") as output:
        while chunk := upload.file.read(MIB):
            total += len(chunk)
            if total > size_limit:
                raise HTTPException(413, f"File vượt giới hạn {size_limit // MIB} MiB.")
            output.write(chunk)
    if not total:
        raise HTTPException(422, "File upload trống.")


def extension(upload, allowed: set[str], label: str) -> str:
    if not isinstance(upload, UploadFile):
        raise HTTPException(422, f"Thiếu file {label}.")
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(415, f"Định dạng {label} không được hỗ trợ.")
    return suffix


async def inputs(request: Request, work: Path) -> tuple:
    if request.headers.get("content-type", "").split(";", 1)[0].lower() != "multipart/form-data":
        raise HTTPException(415, "Dùng multipart/form-data.")
    async with request.form(max_files=2, max_fields=9, max_part_size=FACE_LIMIT) as form:
        text = form.get("text", "")
        if not isinstance(text, str) or not 1 <= len(text.strip()) <= TEXT_LIMIT:
            raise HTTPException(422, f"Văn bản phải có từ 1 đến {TEXT_LIMIT} ký tự.")
        voice = form.get("voice_id") or None
        reference = form.get("reference_audio")
        if voice is not None and reference is not None:
            raise HTTPException(422, "Chọn preset hoặc audio mẫu.")
        if voice is not None and not any(item["id"] == voice for item in request.app.state.engine.voices):
            raise HTTPException(422, "Không tìm thấy preset. Xem danh sách tại /api/voices.")
        silence = {}
        for key, default in (("minor", 0.30), ("sentence", 0.50), ("para", 0.70)):
            try:
                value = float(form.get(f"silence_{key}", default))
            except (TypeError, ValueError):
                raise HTTPException(422, f"Khoảng nghỉ {key} phải là số từ 0 đến 5 giây.") from None
            if not math.isfinite(value) or not 0 <= value <= 5:
                raise HTTPException(422, f"Khoảng nghỉ {key} phải là số từ 0 đến 5 giây.")
            silence[key] = value
        try:
            word_delay = float(form.get("word_delay", 0.20))
        except (TypeError, ValueError):
            raise HTTPException(422, "Delay giữa mỗi từ phải là số từ 0 đến 5 giây.") from None
        if not math.isfinite(word_delay) or not 0 <= word_delay <= 5:
            raise HTTPException(422, "Delay giữa mỗi từ phải là số từ 0 đến 5 giây.")
        try:
            volume_percent = float(form.get("tts_volume_percent", 100))
        except (TypeError, ValueError):
            raise HTTPException(422, "Âm lượng TTS phải là số từ 0 đến 200 phần trăm.") from None
        if not math.isfinite(volume_percent) or not 0 <= volume_percent <= 200:
            raise HTTPException(422, "Âm lượng TTS phải là số từ 0 đến 200 phần trăm.")
        face_id = form.get("face_id") or None
        face = form.get("face")
        if face_id and face is not None:
            raise HTTPException(422, "Chọn face_id hoặc upload khuôn mặt, không chọn cả hai.")
        if not face_id and face is None:
            raise HTTPException(422, "Thiếu face hoặc face_id.")
        face_path = None
        if face is not None:
            suffix = extension(face, IMAGE_EXTENSIONS | VIDEO_EXTENSIONS, "khuôn mặt")
            face_path = work / f"face{suffix}"
        reference_path = None
        if reference is not None:
            reference_path = work / f"sample{extension(reference, AUDIO_EXTENSIONS, 'audio mẫu')}"
            await run_in_threadpool(save_upload, reference, reference_path, REFERENCE_LIMIT)
        if face_path is not None:
            await run_in_threadpool(save_upload, face, face_path, FACE_LIMIT)
        return (face_path, face_id, text.strip(), voice, reference_path,
                silence, word_delay, volume_percent)


async def face_input(request: Request, work: Path) -> Path:
    if request.headers.get("content-type", "").split(";", 1)[0].lower() != "multipart/form-data":
        raise HTTPException(415, "Dùng multipart/form-data.")
    async with request.form(max_files=1, max_fields=0, max_part_size=FACE_LIMIT) as form:
        face = form.get("face")
        suffix = extension(face, IMAGE_EXTENSIONS | VIDEO_EXTENSIONS, "khuôn mặt")
        target = work / f"face{suffix}"
        await run_in_threadpool(save_upload, face, target, FACE_LIMIT)
        return target


def process(engine, args, work: Path, videos: Path, started: float, submitted: float) -> dict:
    now = perf_counter()
    result = engine.render(*args, work=work)
    video_id = uuid4().hex
    artifact = work / "result"
    artifact.mkdir()
    (work / "video.mp4").replace(artifact / "video.mp4")
    result.update({"id": video_id, "created_at": datetime.now(timezone.utc).isoformat(),
                   "video_url": f"/api/videos/{video_id}", "download_url": f"/api/videos/{video_id}?download=true"})
    result["timings_ms"].update({"upload": round((submitted - started) * 1000),
                                 "queue": round((now - submitted) * 1000),
                                 "total": round((perf_counter() - started) * 1000)})
    (artifact / "info.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    artifact.replace(videos / video_id)
    return result


def prewarm_process(engine, face_path: Path, started: float, submitted: float) -> dict:
    worker_started = perf_counter()
    result = engine.prepare_face(face_path)
    result["timings_ms"].update({
        "upload": round((submitted - started) * 1000),
        "queue": round((worker_started - submitted) * 1000),
        "total": round((perf_counter() - started) * 1000),
    })
    return result


MULTIPART_SCHEMA = {
    "requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["text"], "properties": {
            "face": {"type": "string", "format": "binary"},
            "face_id": {"type": "string"},
            "text": {"type": "string", "maxLength": TEXT_LIMIT},
            "voice_id": {"type": "string"},
            "reference_audio": {"type": "string", "format": "binary"},
            "silence_minor": {"type": "number", "minimum": 0, "maximum": 5, "default": 0.3},
            "silence_sentence": {"type": "number", "minimum": 0, "maximum": 5, "default": 0.5},
            "silence_para": {"type": "number", "minimum": 0, "maximum": 5, "default": 0.7},
            "word_delay": {"type": "number", "minimum": 0, "maximum": 5, "default": 0.2},
            "tts_volume_percent": {"type": "number", "minimum": 0, "maximum": 200, "default": 100},
        },
    }}}},
}


@app.post("/api/videos", openapi_extra=MULTIPART_SCHEMA,
          responses={200: {"content": {"video/mp4": {"schema": {"type": "string", "format": "binary"}}}}})
async def generate(request: Request, response: Literal["mp4", "json"] = "mp4"):
    state = request.app.state
    if state.pending >= state.settings.pending:
        raise HTTPException(429, "GPU đang bận. Hãy thử lại sau.", headers={"Retry-After": "1"})
    state.pending += 1
    try:
        with TemporaryDirectory(dir=state.settings.work) as directory:
            work = Path(directory)
            args = await inputs(request, work)
            future = asyncio.get_running_loop().run_in_executor(
                state.worker, process, state.engine, args, work, state.settings.data / "videos",
                request.state.started, perf_counter(),
            )
            try:
                result = await asyncio.shield(future)
            except asyncio.CancelledError:
                # The GPU worker may still use the input files after a disconnect.
                await asyncio.gather(future, return_exceptions=True)
                raise
    except InputError as error:
        raise HTTPException(422, str(error)) from error
    except HTTPException as error:
        if error.status_code == 400 and error.detail == "Dung lượng upload vượt giới hạn.":
            raise HTTPException(413, error.detail) from error
        raise
    except Exception as error:
        LOG.exception("Video generation failed")
        raise HTTPException(500, "Không tạo được video. Xem log trên Pod để biết chi tiết.") from error
    finally:
        state.pending -= 1

    headers = {"X-Video-ID": result["id"], "X-Face-Prepared": "true" if result["face_prepared"] else "false",
               "Server-Timing": ", ".join(f"{stage};dur={ms}" for stage, ms in result["timings_ms"].items())}
    if response == "json":
        return JSONResponse(result, headers=headers)
    return video_file(request, UUID(result["id"]), download=True, headers=headers)


@app.post("/api/faces/prewarm")
async def prewarm_face(request: Request):
    state = request.app.state
    if state.pending >= state.settings.pending:
        raise HTTPException(429, "GPU đang bận. Hãy thử lại sau.", headers={"Retry-After": "1"})
    state.pending += 1
    started = request.state.started
    try:
        with TemporaryDirectory(dir=state.settings.work) as directory:
            face_path = await face_input(request, Path(directory))
            submitted = perf_counter()
            future = asyncio.get_running_loop().run_in_executor(
                state.worker, prewarm_process, state.engine, face_path, started, submitted
            )
            try:
                result = await asyncio.shield(future)
            except asyncio.CancelledError:
                await asyncio.gather(future, return_exceptions=True)
                raise
        return result
    except InputError as error:
        raise HTTPException(422, str(error)) from error
    except HTTPException:
        raise
    except Exception as error:
        LOG.exception("Face prewarm failed")
        raise HTTPException(500, "Không tiền xử lý được khuôn mặt.") from error
    finally:
        state.pending -= 1


@app.get("/api/videos")
def history(request: Request):
    root = request.app.state.settings.data / "videos"
    entries = sorted(root.glob("*/info.json"), key=lambda path: path.stat().st_mtime_ns, reverse=True)
    return {"videos": [json.loads(path.read_text(encoding="utf-8")) for path in entries[:30]]}


def video_file(request: Request, video_id: UUID, download: bool = False, headers=None) -> FileResponse:
    path = request.app.state.settings.data / "videos" / video_id.hex / "video.mp4"
    if not path.is_file():
        raise HTTPException(404, "Không tìm thấy video.")
    return FileResponse(path, media_type="video/mp4", headers=headers,
                        filename=f"lipsync-{video_id.hex}.mp4" if download else None)


@app.get("/api/videos/{video_id}")
def get_video(request: Request, video_id: UUID, download: bool = False):
    return video_file(request, video_id, download)
