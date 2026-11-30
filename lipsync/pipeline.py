import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
from musetalk.utils.utils import load_all_model
from transformers import WhisperFeatureExtractor, WhisperModel
from vieneu import Vieneu

from .avatar import Avatar, AvatarBuilder, PreparedFaceStore
from .config import FPS, MAX_AUDIO_SECONDS, MUSE, VIENEU, InputError, Settings
from .media import normalize_reference, read_frames, select_encoder, write_mp4


LOG = logging.getLogger(__name__)
WHISPER_RATE = 16_000


class MuseRenderer:
    def __init__(self, settings: Settings):
        models = MUSE / "models"
        self.device = torch.device("cuda:0")
        self.dtype = torch.float16
        vae, unet, position = load_all_model(device=self.device)
        self.vae = vae
        self.vae.vae.eval().to(dtype=self.dtype, memory_format=torch.channels_last)
        self.unet = unet.model.eval().to(dtype=self.dtype, memory_format=torch.channels_last)
        self.position = position.eval().to(self.device, self.dtype)
        self.timestep = torch.zeros(1, dtype=torch.long, device=self.device)
        self.extractor = WhisperFeatureExtractor.from_pretrained(models / "whisper")
        model = WhisperModel.from_pretrained(models / "whisper", torch_dtype=self.dtype,
                                             attn_implementation="sdpa")
        self.whisper = model.encoder.eval().to(self.device)
        self.builder = AvatarBuilder(models, self.vae, settings)
        self.batch_size = settings.batch_size
        self.graph = None

    @torch.inference_mode()
    def audio_features(self, waveform: np.ndarray, source_rate: int, count: int) -> torch.Tensor:
        samples = soxr.resample(waveform, source_rate, WHISPER_RATE, quality="HQ")
        # Round video up to the next frame so the last syllable isn't truncated.
        samples = np.pad(samples, (0, max(0, count * (WHISPER_RATE // FPS) - len(samples))))
        audio_length = len(samples)
        chunk_size = 30 * WHISPER_RATE
        encoded = []
        for start in range(0, len(samples), chunk_size):
            inputs = self.extractor(samples[start:start + chunk_size], sampling_rate=WHISPER_RATE,
                                    return_tensors="pt").input_features
            layers = self.whisper(inputs.to(self.device, self.dtype), output_hidden_states=True).hidden_states
            encoded.append(torch.stack(layers, dim=2))
        actual_length = min(int(audio_length / WHISPER_RATE * 50), count * 2)
        encoded = torch.cat(encoded, dim=1)[0, :actual_length]
        # MuseTalk uses 50 Hz Whisper states, 2 states per video frame, and a
        # window of five video frames (2 previous + current + 2 next).
        padded = F.pad(encoded, (0, 0, 0, 0, 2, 6))
        windows = padded.unfold(0, 10, 2)[:count].permute(0, 3, 1, 2)
        return self.position(windows.flatten(1, 2).contiguous())

    def render_faces(self, audio: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        latent = self.unet(reference, self.timestep, encoder_hidden_states=audio).sample
        rgb = self.vae.vae.decode(latent / self.vae.scaling_factor).sample
        # Quantize on GPU; transfer one byte per channel instead of floating-point RGB.
        return (rgb.float() * 0.5 + 0.5).clamp_(0, 1).mul_(255).round_().to(torch.uint8).permute(0, 2, 3, 1)

    @torch.inference_mode()
    def warm(self, cuda_graph: bool) -> None:
        self.builder.warm()
        features = self.audio_features(np.zeros(4800, dtype=np.float32), 48000, 3)
        self.static_audio = torch.zeros((self.batch_size, *features.shape[1:]), device=self.device, dtype=self.dtype)
        self.static_latents = torch.zeros((self.batch_size, 8, 32, 32), device=self.device, dtype=self.dtype)
        self.static_latents = self.static_latents.contiguous(memory_format=torch.channels_last)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.render_faces(self.static_audio, self.static_latents)
        stream.synchronize()
        if cuda_graph:
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph, stream=stream):
                    output = self.render_faces(self.static_audio, self.static_latents)
                self.graph_output = output
                self.graph = graph
            except RuntimeError:
                LOG.warning("MuseTalk CUDA graph unavailable; using eager FP16", exc_info=True)

    @torch.inference_mode()
    def batches(self, avatar: Avatar, features: torch.Tensor):
        for start in range(0, len(features), self.batch_size):
            audio = features[start:start + self.batch_size]
            size = len(audio)
            indexes = avatar.indexes(np.arange(start, start + size))
            if len(avatar.frames) == 1:
                reference = avatar.latents.expand(size, -1, -1, -1)
            else:
                reference = avatar.latents.index_select(0, torch.as_tensor(indexes, device=self.device))
            if self.graph is not None and (size == self.batch_size or size > self.batch_size // 2):
                self.static_audio[:size].copy_(audio)
                self.static_latents[:size].copy_(reference)
                self.graph.replay()
                faces = self.graph_output[:size]
            else:
                faces = self.render_faces(audio, reference.contiguous(memory_format=torch.channels_last))
            yield indexes, faces.contiguous().cpu().numpy()[..., ::-1]


class Pipeline:
    """Created and used on the same dedicated GPU worker thread."""

    def __init__(self, settings: Settings):
        if not torch.cuda.is_available():
            raise RuntimeError("LipSyncer requires an NVIDIA CUDA device")
        torch.cuda.set_device(0)
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        self.settings = settings
        self.encoder = select_encoder(settings.encoder)
        self.tts = Vieneu(mode="v3turbo", backend="pytorch", device="cuda", max_batch_size=4,
                          backbone_repo=str(VIENEU / "models" / "turbo"),
                          moss_tokenizer=str(VIENEU / "models" / "moss"))
        self.voices = [{"id": voice, "label": label} for label, voice in self.tts.list_preset_voices()]
        self.default_voice = self.tts._default_voice
        self.muse = MuseRenderer(settings)
        self.faces = PreparedFaceStore(settings.face_store_bytes, settings.face_ttl_seconds)
        self.warm()
        self.cpu = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-cpu")
        LOG.info("Ready: %s, encoder=%s, MuseTalk graph=%s, %d voices", torch.cuda.get_device_name(),
                 self.encoder, self.muse.graph is not None, len(self.voices))

    def warm(self) -> None:
        # The pinned SDK exposes warm_fused on its internal batch engine. B=1
        # is the hot path; pre-capture the remaining normally used buckets too.
        engine = self.tts._get_batch_engine()
        engine.warm_fused(batch_sizes=(1, 2), max_len=1024)
        self.tts.infer("Xin chào, chúc bạn một ngày tốt lành.", apply_watermark=False)
        sample = next((VIENEU / "src" / "vieneu" / "assets" / "samples").glob("*.wav"))
        self.tts.encode_reference(sample)
        self.muse.warm(self.settings.cuda_graph)
        torch.cuda.synchronize()

    def close(self) -> None:
        self.cpu.shutdown(wait=True)
        self.faces.clear()

    def expire_faces(self) -> None:
        self.faces.expire()

    def decode_face(self, path: Path) -> tuple[np.ndarray, float]:
        start = perf_counter()
        frames = read_frames(path, self.settings.max_edge, self.settings.clip_seconds)
        return frames, perf_counter() - start

    def prepare_face(self, path: Path) -> dict:
        started = perf_counter()
        frames, decode_seconds = self.decode_face(path)
        face_started = perf_counter()
        avatar = self.muse.builder.build(frames)
        torch.cuda.synchronize()
        prepare_ms = round((perf_counter() - face_started) * 1000)
        face_id = self.faces.put(avatar, {"decode": round(decode_seconds * 1000), "prepare": prepare_ms})
        del frames
        return {
            "face_id": face_id,
            "expires_in_seconds": self.settings.face_ttl_seconds,
            "timings_ms": {
                "decode": round(decode_seconds * 1000),
                "prepare": prepare_ms,
                "total": round((perf_counter() - started) * 1000),
            },
        }

    def synthesize(self, text: str, voice: str | None, reference: Path | None, target: Path,
                   silence: dict[str, float], word_delay: float,
                   volume_percent: float) -> tuple[np.ndarray, int]:
        if reference is not None:
            normalized = target.with_name("reference.wav")
            normalize_reference(reference, normalized)
            if sf.info(normalized).duration < 1:
                raise InputError("Audio mẫu cần ít nhất 1 giây; nên dùng khoảng 3–8 giây.")
            speaker, codes = self.tts.encode_reference(normalized)
            voice = {"speaker_emb": speaker, "codes": codes}
        from vieneu_utils import core_utils

        original_silence = core_utils.V3_GAP_SILENCE
        core_utils.V3_GAP_SILENCE = silence
        try:
            if word_delay == 0:
                waveform = self.tts.infer(text, voice=voice, apply_watermark=False)
            else:
                words = text.split()
                gap = np.zeros(round(self.tts.sample_rate * word_delay), dtype=np.float32)
                parts = []
                total_samples = 0
                for index, word in enumerate(words):
                    spoken = self.tts.infer(word, voice=voice, apply_watermark=False)
                    parts.append(spoken)
                    total_samples += len(spoken)
                    if index < len(words) - 1:
                        parts.append(gap)
                        total_samples += len(gap)
                    if total_samples > self.tts.sample_rate * MAX_AUDIO_SECONDS:
                        raise InputError(f"Tiếng nói dài hơn {MAX_AUDIO_SECONDS} giây; hãy giảm delay hoặc rút ngắn văn bản.")
                waveform = np.concatenate(parts)
        finally:
            core_utils.V3_GAP_SILENCE = original_silence
        rate = self.tts.sample_rate
        if waveform.size == 0 or not np.isfinite(waveform).all():
            raise InputError("Không tạo được tiếng nói từ văn bản này.")
        waveform = np.clip(waveform * (volume_percent / 100), -1.0, 1.0)
        if len(waveform) > rate * MAX_AUDIO_SECONDS:
            raise InputError(f"Tiếng nói dài hơn {MAX_AUDIO_SECONDS} giây; hãy rút ngắn văn bản.")
        sf.write(target, waveform, rate, subtype="PCM_16")
        return waveform, rate

    def render(self, face: Path | None, face_id: str | None, text: str,
               voice: str | None, reference: Path | None, silence: dict[str, float],
               word_delay: float, volume_percent: float, work: Path) -> dict:
        output = work / "video.mp4"
        audio = work / "speech.wav"
        prepared_item = self.faces.take(face_id) if face_id else None
        avatar = prepared_item[0] if prepared_item else None
        prepared_timings = prepared_item[1] if prepared_item else None
        prepared = avatar is not None
        decode = self.cpu.submit(self.decode_face, face) if avatar is None and face is not None else None
        if avatar is None and decode is None:
            raise InputError("face_id không tồn tại, đã hết hạn hoặc đã được sử dụng.")
        try:
            stage = perf_counter()
            waveform, rate = self.synthesize(text, voice, reference, audio, silence,
                                             word_delay, volume_percent)
            tts_seconds = perf_counter() - stage

            face_seconds = 0.0
            if decode is not None:
                frames, decode_seconds = decode.result()
                stage = perf_counter()
                avatar = self.muse.builder.build(frames)
                torch.cuda.synchronize()
                face_seconds = decode_seconds + perf_counter() - stage
            elif prepared_timings is not None:
                face_seconds = (prepared_timings["decode"] + prepared_timings["prepare"]) / 1000

            stage = perf_counter()
            frame_count = (len(waveform) * FPS + rate - 1) // rate
            features = self.muse.audio_features(waveform, rate, frame_count)
            write_mp4(self.muse.batches(avatar, features), avatar, audio, output, self.encoder, self.cpu)
            render_seconds = perf_counter() - stage
        finally:
            if decode is not None and not decode.cancel():
                # Keep the uploaded input alive even if synthesis failed first.
                from concurrent.futures import wait
                wait([decode])
        return {"face_prepared": prepared,
                "voice_id": None if reference else (voice or self.default_voice),
                "voice_clone": reference is not None, "encoder": self.encoder,
                "audio_seconds": round(len(waveform) / rate, 3),
                "timings_ms": {"tts": round(tts_seconds * 1000), "face": round(face_seconds * 1000),
                               "render": round(render_seconds * 1000)}}
