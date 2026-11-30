import os
from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(os.environ.get("LIPSYNC_ROOT", Path(__file__).resolve().parents[1])).resolve()
MUSE = ROOT / "vendor" / "MuseTalk"
VIENEU = ROOT / "vendor" / "VieNeu-TTS"
FPS = 25
MAX_AUDIO_SECONDS = 30
MIB = 1024 ** 2


def env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    value = int(os.environ.get(name, default))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


@dataclass(frozen=True)
class Settings:
    data: Path = field(default_factory=lambda: Path(
        os.environ.get("LIPSYNC_DATA", ROOT / "data")
    ).resolve())
    work: Path = field(default_factory=lambda: Path(
        os.environ.get("LIPSYNC_WORK", "/tmp/lipsync_work")
    ).resolve())
    batch_size: int = field(default_factory=lambda: env_int("LIPSYNC_BATCH", 8, 1, 16))
    max_edge: int = field(default_factory=lambda: env_int("LIPSYNC_MAX_EDGE", 768, 256, 1920))
    clip_seconds: int = field(default_factory=lambda: env_int("LIPSYNC_CLIP_SECONDS", 5, 1, 10))
    face_store_bytes: int = field(default_factory=lambda: env_int("LIPSYNC_FACE_STORE_MIB", 768, 64, 8192) * MIB)
    face_ttl_seconds: int = field(default_factory=lambda: env_int("LIPSYNC_FACE_TTL", 900, 30, 86_400))
    pending: int = field(default_factory=lambda: env_int("LIPSYNC_MAX_PENDING", 3, 1, 16))
    encoder: str = field(default_factory=lambda: os.environ.get("LIPSYNC_ENCODER", "auto"))
    cuda_graph: bool = field(default_factory=lambda: os.environ.get("LIPSYNC_CUDA_GRAPH", "1") == "1")


class InputError(ValueError):
    """The uploaded file or request cannot be used by the pipeline."""
