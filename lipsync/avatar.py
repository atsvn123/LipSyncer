from collections import OrderedDict
from dataclasses import dataclass
import secrets
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from musetalk.utils.blending import get_crop_box
from musetalk.utils.face_detection.detection.sfd import sfd_detector
from musetalk.utils.face_parsing import FaceParsing

from .config import InputError, Settings


@dataclass
class Avatar:
    frames: np.ndarray
    boxes: np.ndarray
    masks: list[np.ndarray | None]
    latents: torch.Tensor

    @property
    def size(self) -> int:
        return (self.frames.nbytes + self.boxes.nbytes + self.latents.nbytes
                + sum(mask.nbytes for mask in self.masks if mask is not None))

    def indexes(self, frame_numbers):
        count = len(self.frames)
        phase = frame_numbers % (2 * count)
        return np.minimum(phase, 2 * count - 1 - phase)


class PreparedFaceStore:
    """One-shot in-memory face store. Nothing in this class is serialized."""

    def __init__(self, budget: int, ttl_seconds: int):
        self.entries = OrderedDict()
        self.size = 0
        self.budget = budget
        self.ttl_seconds = ttl_seconds

    def put(self, avatar: Avatar, timings_ms: dict[str, int]) -> str:
        self.expire()
        face_id = secrets.token_urlsafe(18)
        size = avatar.size
        if size > self.budget:
            raise InputError("Khuôn mặt vượt giới hạn bộ nhớ tạm của Pod.")
        while self.size + size > self.budget and self.entries:
            _, (old_avatar, _, _) = self.entries.popitem(last=False)
            self.size -= old_avatar.size
        self.entries[face_id] = (avatar, monotonic() + self.ttl_seconds, timings_ms)
        self.size += size
        return face_id

    def take(self, face_id: str) -> tuple[Avatar, dict[str, int]] | None:
        self.expire()
        item = self.entries.pop(face_id, None)
        if item is None:
            return None
        avatar, _, timings_ms = item
        self.size -= avatar.size
        return avatar, timings_ms

    def expire(self) -> None:
        now = monotonic()
        expired = [key for key, (_, expires, _) in self.entries.items() if expires <= now]
        for key in expired:
            avatar, _, _ = self.entries.pop(key)
            self.size -= avatar.size

    def clear(self) -> None:
        self.entries.clear()
        self.size = 0


class AvatarBuilder:
    """MuseTalk 1.5 landmarks, face latents, and jaw mask, without temporary PNGs."""

    def __init__(self, models: Path, vae, settings: Settings):
        self.vae = vae
        self.batch = min(settings.batch_size, 4)
        self.parse_batch_size = 2
        # The pinned MuseTalk SFD module calls torch.load without importing the
        # torch symbol itself. Keep that upstream module untouched and provide it
        # explicitly here.
        sfd_detector.torch = torch
        self.detector = sfd_detector.SFDDetector("cuda:0", str(models / "s3fd.pth"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.pose = ort.InferenceSession(
            str(models / "dwpose" / "dw-ll_ucoco_384.onnx"), sess_options=options,
            providers=[("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"})],
        )
        if "CUDAExecutionProvider" not in self.pose.get_providers():
            raise RuntimeError("DWPose could not start the ONNX Runtime CUDA provider")
        node = self.pose.get_inputs()[0]
        self.pose_input = node.name
        self.pose_height, self.pose_width = node.shape[2:]
        # The ONNX graph returns SimCC x then SimCC y. Preserve graph order.
        outputs = self.pose.get_outputs()
        self.pose_outputs = [item.name for item in outputs]
        self.pose_mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        self.pose_std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        self.parser = FaceParsing(left_cheek_width=90, right_cheek_width=90)
        self.parser.net.to(dtype=torch.float16, memory_format=torch.channels_last)
        self.parse_mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float16, device="cuda")[:, None, None]
        self.parse_std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float16, device="cuda")[:, None, None]

    def detect(self, frame: np.ndarray) -> np.ndarray | None:
        height, width = frame.shape[:2]
        scale = min(640 / max(width, height), 1.0)
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        canvas = np.zeros((640, 640, 3), dtype=np.uint8)
        canvas[:size[1], :size[0]] = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        try:
            found = self.detector.detect_from_batch(canvas[None, ..., ::-1].copy())[0]
        finally:
            # The upstream detector enables benchmarking for each call. Our other
            # models use fixed shapes or CUDA graphs and don't need that global setting.
            torch.backends.cudnn.benchmark = False
        return np.rint(found[0][:4] / scale).astype(np.int32) if found else None

    def landmarks(self, frame: np.ndarray, face: np.ndarray) -> np.ndarray | None:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = face
        center_x, center_y = (x1 + x2) / 2, (y1 + y2) / 2
        scale_x, scale_y = (x2 - x1) * 1.25, (y2 - y1) * 1.25
        aspect = self.pose_width / self.pose_height
        if scale_x > scale_y * aspect:
            scale_y = scale_x / aspect
        else:
            scale_x = scale_y * aspect
        scale = min(self.pose_width / scale_x, self.pose_height / scale_y)
        dx = self.pose_width / 2 - center_x * scale
        dy = self.pose_height / 2 - center_y * scale
        transform = np.array([[scale, 0, dx], [0, scale, dy]], dtype=np.float32)
        crop = cv2.warpAffine(frame, transform, (self.pose_width, self.pose_height))
        rgb = crop[..., ::-1].astype(np.float32)
        tensor = ((rgb - self.pose_mean) / self.pose_std).transpose(2, 0, 1)[None]
        simcc_x, simcc_y = self.pose.run(self.pose_outputs, {self.pose_input: np.ascontiguousarray(tensor)})
        simcc_x, simcc_y = simcc_x[0, 23:91], simcc_y[0, 23:91]
        if np.count_nonzero(np.minimum(simcc_x.max(axis=1), simcc_y.max(axis=1)) > 0) < 50:
            return None
        points = np.stack((simcc_x.argmax(axis=1), simcc_y.argmax(axis=1)), axis=1) * 0.5
        return ((points - [dx, dy]) / scale).astype(np.int32)

    @staticmethod
    def face_box(points, shape, fallback=None) -> np.ndarray | None:
        height, width = shape[:2]
        if points is not None:
            x1, _ = points.min(axis=0)
            x2, y2 = points.max(axis=0)
            y1 = 2 * points[29, 1] - y2
            box = np.array([x1, y1, x2, y2 + 10], dtype=np.int32)
            box = np.clip(box, 0, [width, height, width, height]).astype(np.int32)
            if np.all(box[2:] - box[:2] >= 24):
                return box
        if fallback is not None:
            box = np.clip(fallback + [0, 0, 0, 10], 0, [width, height, width, height]).astype(np.int32)
            if np.all(box[2:] - box[:2] >= 24):
                return box
        return None

    @torch.inference_mode()
    def build(self, frames: np.ndarray) -> Avatar:
        # S3FD verifies a face is present and provides the fallback box. DWPose
        # supplies per-frame contours so movement is retained at the source FPS.
        anchor = next((box for i in dict.fromkeys((0, len(frames) // 2, len(frames) - 1))
                       if (box := self.detect(frames[i])) is not None), None)
        if anchor is None:
            raise InputError("Không tìm thấy khuôn mặt. Hãy dùng ảnh hoặc clip thấy rõ mặt.")

        boxes = np.zeros((len(frames), 4), dtype=np.int32)
        masks = [None] * len(frames)
        latents = torch.zeros((len(frames), 8, 32, 32), dtype=torch.float16, device="cuda")
        for start in range(0, len(frames), self.batch):
            indexes, crops = [], []
            for i in range(start, min(start + self.batch, len(frames))):
                frame = frames[i]
                # DWPose receives a centered, aspect-preserving 1.25x crop of
                # the last valid face box. This also avoids running S3FD on each frame.
                detected = anchor
                points = self.landmarks(frame, detected)
                box = self.face_box(points, frame.shape)
                if box is None:
                    box = self.face_box(None, frame.shape, anchor if detected is None else detected)
                if box is None:
                    continue
                x1, y1, x2, y2 = boxes[i] = box
                indexes.append(i)
                crops.append(cv2.resize(frame[y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4))
            if indexes:
                latents[indexes] = self.encode_faces(crops)
                for part in range(0, len(indexes), self.parse_batch_size):
                    current = indexes[part:part + self.parse_batch_size]
                    parse_boxes = [get_crop_box(boxes[index], expand=1.5)[0] for index in current]
                    parse_crops = [self.parse_crop(frames[index], parse_box)
                                   for index, parse_box in zip(current, parse_boxes)]
                    parsed = self.parse_batch(parse_crops)
                    for index, labels, parse_box in zip(current, parsed, parse_boxes):
                        masks[index] = self.jaw_mask(labels, boxes[index], parse_box)
        if not any(mask is not None for mask in masks):
            raise InputError("Không tạo được vùng khẩu hình từ file khuôn mặt.")
        return Avatar(frames, boxes, masks, latents)

    @staticmethod
    def parse_crop(frame, parse_box):
        x1, y1, x2, y2 = parse_box
        height, width = frame.shape[:2]
        cut = frame[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
        padded = cv2.copyMakeBorder(cut, max(0, -y1), max(0, y2 - height),
                                    max(0, -x1), max(0, x2 - width), cv2.BORDER_CONSTANT)
        return np.asarray(Image.fromarray(padded[..., ::-1]).resize((512, 512), Image.Resampling.BILINEAR))

    def encode_faces(self, crops) -> torch.Tensor:
        rgb = np.ascontiguousarray(np.stack(crops)[..., ::-1])
        full = torch.from_numpy(rgb).to(device="cuda", dtype=torch.float16).permute(0, 3, 1, 2)
        full = full / 127.5 - 1
        masked = full.clone()
        masked[:, :, 128:] = -1
        # The VAE reference order matches upstream: masked image, then full image.
        latents = self.vae.encode_latents(torch.cat((masked, full), dim=0))
        return torch.cat(latents.chunk(2), dim=1)

    def parse_batch(self, crops) -> np.ndarray:
        inputs = torch.from_numpy(np.stack(crops)).to(device="cuda", dtype=torch.float16).permute(0, 3, 1, 2)
        inputs = (inputs / 255 - self.parse_mean) / self.parse_std
        return self.parser.net(inputs)[0].argmax(dim=1).to(torch.uint8).cpu().numpy()

    def jaw_mask(self, labels, box, parse_box) -> np.ndarray | None:
        # Same 1.5 jaw morphology/blur as FaceParsing and get_image_prepare_material.
        surface = (labels == 1).astype(np.uint8) * 255
        surface = cv2.dilate(surface, self.parser.kernel)
        cheek = self.parser.cheek_mask
        eroded = cv2.erode(surface, self.parser.cheek_kernel, iterations=2)
        surface = (eroded & cheek) | (surface & ~cheek)
        jaw = (surface != 0) & (labels != 10)
        jaw |= np.isin(labels, [11, 12, 13])
        sx, sy, ex, ey = parse_box
        size = (ex - sx, ey - sy)
        x1, y1, x2, y2 = box - [sx, sy, sx, sy]
        # get_crop_box uses integer centering; an edge may overhang by one pixel.
        height, width = box[3] - box[1], box[2] - box[0]
        x2, y2 = min(x2, size[0]), min(y2, size[1])
        full_mask = np.asarray(Image.fromarray(jaw.astype(np.uint8) * 255).resize(size, Image.Resampling.BILINEAR))
        mask = np.zeros((size[1], size[0]), dtype=np.uint8)
        top = (size[1] // 2 - y1) if size[1] // 2 > y1 else 0
        mask[y1 + top:y2, x1:x2] = full_mask[y1 + top:y2, x1:x2]
        if not mask.any():
            return None
        kernel = int(0.1 * size[0] // 2 * 2) + 1
        alpha = np.zeros((height, width), dtype=np.uint8)
        blurred = cv2.GaussianBlur(mask, (kernel, kernel), 0)
        alpha[:, :] = blurred[y1:y2, x1:x2]
        return alpha

    @torch.inference_mode()
    def warm(self) -> None:
        self.detect(np.zeros((384, 384, 3), np.uint8))
        self.landmarks(np.zeros((384, 384, 3), np.uint8), np.array([96, 60, 288, 324]))
        for batch in sorted({1, self.batch, self.parse_batch_size}):
            self.encode_faces([np.zeros((256, 256, 3), np.uint8)] * batch)
            self.parse_batch([np.zeros((512, 512, 3), np.uint8)] * min(batch, self.parse_batch_size))
