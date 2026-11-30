import json
import logging
import subprocess
from concurrent.futures import Executor
from pathlib import Path
from threading import Timer

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import FPS, InputError


LOG = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".webm"}
VIDEO_FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi"
AUDIO_FORMATS = "wav,mp3,mov,mp4,m4a,3gp,3g2,mj2,flac,ogg,aac,matroska,webm"
FFMPEG = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]


def output_size(width: float, height: float, edge: int) -> tuple[int, int]:
    scale = min(1, edge / max(width, height))
    return max(2, round(width * scale / 2) * 2), max(2, round(height * scale / 2) * 2)


def read_frames(path: Path, max_edge: int, clip_seconds: int) -> np.ndarray:
    if path.suffix in IMAGE_EXTENSIONS:
        try:
            with Image.open(path) as image:
                if image.width * image.height > 24_000_000:
                    raise InputError("Ảnh vượt giới hạn 24 megapixel.")
                image = ImageOps.exif_transpose(image).convert("RGB")
                size = output_size(*image.size, max_edge)
                image = image.resize(size, Image.Resampling.LANCZOS)
                return np.ascontiguousarray(np.asarray(image)[None, ..., ::-1])
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
            raise InputError("Không đọc được ảnh khuôn mặt.") from error

    try:
        input_args = ["-protocol_whitelist", "file", "-format_whitelist", VIDEO_FORMATS, "-i", str(path)]
        probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "V:0", "-show_entries",
            "stream=width,height,sample_aspect_ratio:stream_side_data=rotation", "-of", "json",
            *input_args,
        ], timeout=12, stderr=subprocess.PIPE)
        stream = json.loads(probe)["streams"][0]
        width, height = stream["width"], stream["height"]
        if min(width, height) < 2 or width * height > 12_000_000:
            raise InputError("Kích thước video không hợp lệ hoặc vượt 12 megapixel/frame.")
        sar = stream.get("sample_aspect_ratio", "1:1")
        if ":" in sar:
            numerator, denominator = map(int, sar.split(":"))
            if numerator > 0 and denominator > 0:
                width *= numerator / denominator
        rotation = next((s["rotation"] for s in stream.get("side_data_list", []) if "rotation" in s), 0)
        if round(rotation / 90) % 2:
            width, height = height, width
        width, height = output_size(width, height, max_edge)
        raw = subprocess.check_output([
            *FFMPEG, "-threads", "2", "-filter_threads", "2", *input_args, "-map", "0:V:0",
            "-an", "-sn", "-dn", "-vf", f"fps={FPS}:round=up,scale={width}:{height},setsar=1",
            "-frames:v", str(clip_seconds * FPS), "-c:v", "rawvideo", "-threads:v", "1",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
        ], timeout=30, stderr=subprocess.PIPE)
        if not raw:
            raise InputError("Video không có frame đọc được.")
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1, height, width, 3)
    except InputError:
        raise
    except (subprocess.SubprocessError, IndexError, KeyError, ValueError) as error:
        raise InputError("Không đọc được video khuôn mặt.") from error


def normalize_reference(source: Path, target: Path) -> None:
    try:
        subprocess.run([
            *FFMPEG, "-protocol_whitelist", "file", "-format_whitelist", AUDIO_FORMATS,
            "-i", str(source), "-map", "0:a:0", "-vn", "-t", "8", "-ac", "1", "-ar", "48000",
            "-c:a", "pcm_s16le", "-map_metadata", "-1", "-fflags", "+bitexact", str(target),
        ], capture_output=True, timeout=15, check=True)
    except subprocess.SubprocessError as error:
        raise InputError("Không đọc được file audio mẫu.") from error


ENCODERS = {
    "h264_nvenc": ["-c:v", "h264_nvenc", "-preset", "p3", "-tune", "ll", "-rc", "vbr", "-cq", "20",
                   "-b:v", "0", "-bf", "0"],
    "libx264": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-threads:v", "4"],
}


def select_encoder(preference: str) -> str:
    candidates = tuple(ENCODERS) if preference == "auto" else (preference,)
    for name in candidates:
        if name not in ENCODERS:
            raise ValueError("LIPSYNC_ENCODER must be auto, h264_nvenc or libx264")
        check = subprocess.run([
            *FFMPEG, "-f", "lavfi", "-i", "color=c=black:s=128x128:r=25", "-frames:v", "1",
            *ENCODERS[name], "-pix_fmt", "yuv420p", "-f", "null", "-",
        ], capture_output=True, timeout=15)
        if check.returncode == 0:
            return name
        LOG.info("Encoder %s unavailable: %s", name, check.stderr.decode(errors="replace").strip())
    raise RuntimeError("FFmpeg could not start an H.264 encoder")


def blend(frame: np.ndarray, mouth: np.ndarray, box: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = box
    output = frame.copy()
    region = output[y1:y2, x1:x2]
    resized = cv2.resize(mouth, (x2 - x1, y2 - y1))
    weight = alpha[..., None].astype(np.uint16)
    region[:] = (weight * resized + (255 - weight) * region + 127) // 255
    return output


def write_mp4(batches, avatar, audio: Path, output: Path, encoder: str, cpu: Executor) -> None:
    height, width = avatar.frames.shape[1:3]
    command = [
        *FFMPEG, "-filter_threads", "2", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-framerate", str(FPS), "-i", "pipe:0", "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
        *ENCODERS[encoder], "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
        str(output),
    ]

    def write_batch(indexes, mouths):
        for index, mouth in zip(indexes, mouths):
            frame = avatar.frames[index]
            if avatar.masks[index] is not None:
                frame = blend(frame, mouth, avatar.boxes[index], avatar.masks[index])
            process.stdin.write(memoryview(frame).cast("B"))

    # stderr goes to a file to avoid filling a pipe while writing large frames.
    with (output.parent / "ffmpeg.log").open("w+b") as errors, subprocess.Popen(
        command, stdin=subprocess.PIPE, stderr=errors, stdout=subprocess.DEVNULL,
    ) as process:
        watchdog = Timer(180, process.kill)
        watchdog.start()
        pending = None
        try:
            for indexes, mouths in batches:
                if pending is not None:
                    pending.result()
                pending = cpu.submit(write_batch, indexes, mouths)
            if pending is not None:
                pending.result()
            process.stdin.close()
            if process.wait() != 0:
                raise BrokenPipeError
        except BrokenPipeError as error:
            process.wait(timeout=5)
            errors.seek(0)
            raise RuntimeError(f"FFmpeg could not write MP4: {errors.read(4096).decode(errors='replace')}") from error
        finally:
            watchdog.cancel()
            if process.poll() is None:
                process.kill()
            if pending is not None:
                # A failed GPU batch may leave the previous write in flight.
                from concurrent.futures import wait
                wait([pending])
