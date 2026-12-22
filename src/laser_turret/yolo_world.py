"""YOLO-World open-vocabulary detection and single-object association.

Shared by the offline perception study and the live turret. The engine wraps
Ultralytics ``YOLOWorld`` (text-prompted classes, imported lazily) and runs on
CUDA, Apple Silicon MPS, or the CPU. If an MPS operator fails at inference time
the engine falls back to the CPU once and records why.

The engine detects whatever classes it is given; callers decide which classes may
be targets. People and faces are never target classes, but the live turret does
ask for ``person`` as a veto class so it can refuse to emit near people.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

from .accelerator import describe_device, enable_mps_fallback, resolve_device, validate_device
from .tracking.single_target import BoundingBox


@dataclass(frozen=True, slots=True)
class Detection:
    box: BoundingBox
    score: float
    label: str


@dataclass(frozen=True, slots=True)
class DetectorSettings:
    model: str = "yolov8s-worldv2.pt"
    """Ultralytics weight name (downloaded on first use) or a local path."""
    device: str = "auto"
    image_size: int = 640
    detection_confidence: float = 0.05
    nms_iou: float = 0.5
    max_detections: int = 50
    half: bool = False
    """FP16 inference; CUDA only (MPS and CPU run FP32)."""

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model must not be empty")
        validate_device(self.device)
        if self.image_size < 32 or self.image_size % 32:
            raise ValueError("image_size must be a positive multiple of 32")
        if not 0.0 < self.detection_confidence < 1.0 or not 0.0 < self.nms_iou <= 1.0:
            raise ValueError("detection_confidence must be in (0, 1) and nms_iou in (0, 1]")
        if self.max_detections < 1:
            raise ValueError("max_detections must be positive")


class DetectionEngine(Protocol):
    @property
    def model_revision(self) -> str: ...

    def describe(self) -> dict[str, object]: ...

    def set_classes(self, classes: Sequence[str]) -> None: ...

    def detect(self, image_bgr: Any) -> list[Detection]: ...

    def peak_memory_bytes(self) -> int | None: ...


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _file_digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def box_from_xyxy(x1: float, y1: float, x2: float, y2: float) -> BoundingBox | None:
    width, height = x2 - x1, y2 - y1
    if not all(math.isfinite(value) for value in (x1, y1, width, height)):
        return None
    if width <= 0.0 or height <= 0.0:
        return None
    return BoundingBox(float(x1), float(y1), float(width), float(height))


class UltralyticsYoloWorld:
    """``ultralytics.YOLOWorld`` inference (checked against the Ultralytics 8.3 API)."""

    def __init__(self, settings: DetectorSettings) -> None:
        enable_mps_fallback()
        try:
            import torch
            from ultralytics import YOLOWorld
        except ImportError as error:
            raise RuntimeError(
                "YOLO-World needs the optional environment: "
                "python -m pip install -e '.[yolo_world]'"
            ) from error
        self._torch = torch
        self._settings = settings
        self.device = resolve_device(settings.device, torch=torch)
        if settings.half and not self.device.startswith("cuda"):
            raise ValueError("half precision is only supported on CUDA")
        started = perf_counter()
        self._model = YOLOWorld(settings.model)
        self.load_seconds = perf_counter() - started
        checkpoint = Path(str(getattr(self._model, "ckpt_path", None) or settings.model))
        self._weights_sha256 = _file_digest(checkpoint)
        self._classes: tuple[str, ...] = ()
        self.mps_fallback_reason: str | None = None

    @property
    def model_revision(self) -> str:
        if self._weights_sha256 is not None:
            return f"{Path(self._settings.model).name}@sha256:{self._weights_sha256[:16]}"
        return Path(self._settings.model).name

    def describe(self) -> dict[str, object]:
        return {
            "implementation": "ultralytics.YOLOWorld",
            "task": "open_vocabulary_detection",
            "model": self._settings.model,
            "weights_sha256": self._weights_sha256,
            "image_size": self._settings.image_size,
            "detection_confidence": self._settings.detection_confidence,
            "nms_iou": self._settings.nms_iou,
            "half": self._settings.half,
            "classes": list(self._classes),
            "model_load_s": self.load_seconds,
            "mps_fallback_reason": self.mps_fallback_reason,
            "ultralytics_version": _package_version("ultralytics"),
            **describe_device(self.device, torch=self._torch),
        }

    def set_classes(self, classes: Sequence[str]) -> None:
        requested = tuple(classes)
        if not requested or any(not name.strip() for name in requested):
            raise ValueError("at least one non-empty class prompt is required")
        if requested != self._classes:
            self._model.set_classes(list(requested))
            self._classes = requested

    def _predict(self, image_bgr: Any) -> Any:
        settings = self._settings
        options = {
            "conf": settings.detection_confidence,
            "iou": settings.nms_iou,
            "imgsz": settings.image_size,
            "max_det": settings.max_detections,
            "device": self.device,
            "verbose": False,
        }
        # FP32 is the default. Omitting the false legacy keyword avoids a warning
        # on every frame with recent Ultralytics, while retaining older CUDA FP16.
        if settings.half:
            options["half"] = True
        return self._model.predict(image_bgr, **options)

    def detect(self, image_bgr: Any) -> list[Detection]:
        if not self._classes:
            raise RuntimeError("set_classes() must be called before detect()")
        try:
            results = self._predict(image_bgr)
        except (RuntimeError, NotImplementedError, TypeError) as error:
            if self.device != "mps":
                raise
            # Some Ultralytics/PyTorch combinations still miss MPS kernels.
            self.mps_fallback_reason = f"{type(error).__name__}: {error}".splitlines()[0]
            self.device = "cpu"
            results = self._predict(image_bgr)
        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        names = result.names
        coordinates = boxes.xyxy.detach().cpu().tolist()
        scores = boxes.conf.detach().cpu().tolist()
        classes = boxes.cls.detach().cpu().tolist()
        detections = []
        for (x1, y1, x2, y2), score, index in zip(coordinates, scores, classes, strict=True):
            box = box_from_xyxy(x1, y1, x2, y2)
            if box is not None:
                detections.append(Detection(box, float(score), str(names[int(index)])))
        return detections

    def peak_memory_bytes(self) -> int | None:
        if self.device.startswith("cuda"):
            return int(self._torch.cuda.max_memory_allocated(self.device))
        return None


def box_iou(first: BoundingBox, second: BoundingBox) -> float:
    left = max(first.x, second.x)
    top = max(first.y, second.y)
    right = min(first.x + first.width, second.x + second.width)
    bottom = min(first.y + first.height, second.y + second.height)
    overlap = max(0.0, right - left) * max(0.0, bottom - top)
    union = first.width * first.height + second.width * second.height - overlap
    return overlap / union if union > 0.0 else 0.0


@dataclass(frozen=True, slots=True)
class AssociationSettings:
    accept_confidence: float = 0.15
    """Minimum detector score for a detection to continue the track."""
    min_iou: float = 0.1
    """IoU with the predicted box that counts as the same object."""
    gate_diagonals: float = 1.5
    """Otherwise, nearest centre within this many box diagonals (grows per miss)."""
    max_missed_frames: int = 15
    """Consecutive misses after which the track is lost for good."""

    def __post_init__(self) -> None:
        if not 0.0 <= self.accept_confidence <= 1.0 or not 0.0 <= self.min_iou <= 1.0:
            raise ValueError("accept_confidence and min_iou must be in [0, 1]")
        if self.gate_diagonals <= 0.0 or self.max_missed_frames < 0:
            raise ValueError("gate_diagonals must be positive and max_missed_frames >= 0")


class SingleObjectAssociator:
    """Follow one object through per-frame detections (no reacquisition once lost).

    The predicted box moves with the last measured centre velocity, so a thrown
    object that jumps several box widths per frame can still be associated.
    """

    def __init__(self, settings: AssociationSettings | None = None) -> None:
        self.settings = settings or AssociationSettings()
        self._box: BoundingBox | None = None
        self._velocity = (0.0, 0.0)
        self.missed = 0

    @property
    def box(self) -> BoundingBox | None:
        return self._box

    @property
    def lost(self) -> bool:
        return self._box is None or self.missed > self.settings.max_missed_frames

    def start(self, box: BoundingBox) -> None:
        self._box = box
        self._velocity = (0.0, 0.0)
        self.missed = 0

    def predicted_box(self) -> BoundingBox | None:
        if self._box is None:
            return None
        steps = self.missed + 1
        return BoundingBox(
            self._box.x + self._velocity[0] * steps,
            self._box.y + self._velocity[1] * steps,
            self._box.width,
            self._box.height,
        )

    def update(self, detections: Sequence[Detection]) -> Detection | None:
        if self.lost:
            return None
        assert self._box is not None
        predicted = self.predicted_box()
        assert predicted is not None
        candidates = [d for d in detections if d.score >= self.settings.accept_confidence]
        match: Detection | None = None
        if candidates:
            best = max(candidates, key=lambda d: (box_iou(d.box, predicted), d.score))
            if box_iou(best.box, predicted) >= self.settings.min_iou:
                match = best
            else:
                px, py = predicted.center
                gate = (
                    self.settings.gate_diagonals
                    * math.hypot(predicted.width, predicted.height)
                    * (1 + self.missed)
                )
                nearest = min(
                    candidates,
                    key=lambda d: math.hypot(d.box.center[0] - px, d.box.center[1] - py),
                )
                distance = math.hypot(nearest.box.center[0] - px, nearest.box.center[1] - py)
                if distance <= gate:
                    match = nearest
        if match is None:
            self.missed += 1
            return None
        steps = self.missed + 1
        old_x, old_y = self._box.center
        new_x, new_y = match.box.center
        self._velocity = ((new_x - old_x) / steps, (new_y - old_y) / steps)
        self._box = match.box
        self.missed = 0
        return match
