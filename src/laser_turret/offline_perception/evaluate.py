"""Score offline predictions against independent ground-truth annotations.

Conventions (documented in docs/YOLO_WORLD_PERCEPTION.md):

- Only annotated frames after the prompt frame are scored; the prompt frame is an
  input to both backends and is excluded by default. When a frame limit truncates a
  recording, annotated frames past the window are excluded, not counted as misses.
- An annotated frame without a successful prediction scores IoU 0 and counts against
  coverage, matching ``evaluation/tracking_metrics.py``.
- Mask metrics are reported only for mask-producing backends on frames whose
  annotation includes a mask. CSRT and YOLO-World produce boxes, so their mask
  metrics are ``None``.
- Timing uses frames after the prompt frame, so model warm-up on the prompt frame
  does not enter the latency distribution.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from math import hypot
from statistics import mean, median
from typing import Any

from laser_turret.evaluation.tracking_metrics import Distribution
from laser_turret.tracking.single_target import BoundingBox

from .config import EvaluationSettings
from .datasets import SPLITS, GroundTruthFrame
from .masks import boundary_f_score, mask_iou
from .records import OfflinePrediction, ProcessingStatus


def summarize_values(values: Iterable[float]) -> Distribution:
    data = sorted(float(value) for value in values)
    if not data:
        return Distribution(0, None, None, None, None)
    p95_index = round(0.95 * (len(data) - 1))
    return Distribution(len(data), mean(data), median(data), data[p95_index], data[-1])


def bbox_iou(first: BoundingBox, second: BoundingBox) -> float:
    intersection_width = max(
        0.0, min(first.x + first.width, second.x + second.width) - max(first.x, second.x)
    )
    intersection_height = max(
        0.0, min(first.y + first.height, second.y + second.height) - max(first.y, second.y)
    )
    intersection = intersection_width * intersection_height
    union = first.width * first.height + second.width * second.height - intersection
    return intersection / union if union > 0.0 else 0.0


@dataclass(frozen=True, slots=True)
class FrameScore:
    frame_index: int
    has_prediction: bool
    bbox_iou: float
    center_error_px: float | None
    mask_iou: float | None
    boundary_f: float | None
    identity_consistent: bool | None


@dataclass(frozen=True, slots=True)
class SessionEvaluation:
    session_id: str
    split: str
    backend: str
    produces_masks: bool
    records: int
    status_counts: dict[str, int]
    ground_truth_frames: int
    excluded_before_prompt: int
    excluded_prompt_frame: int
    excluded_after_window: int
    frames: tuple[FrameScore, ...]
    processing_durations_ms: tuple[float, ...]
    identity_switches: int
    peak_gpu_memory_bytes: int | None
    iou_success_threshold: float

    @property
    def evaluated_frames(self) -> int:
        return len(self.frames)

    @property
    def covered_frames(self) -> int:
        return sum(score.has_prediction for score in self.frames)

    def to_dict(self) -> dict[str, object]:
        ious = [score.bbox_iou for score in self.frames]
        return {
            "session_id": self.session_id,
            "split": self.split,
            "backend": self.backend,
            "records": self.records,
            "status_counts": self.status_counts,
            "ground_truth_frames": self.ground_truth_frames,
            "excluded_before_prompt": self.excluded_before_prompt,
            "excluded_prompt_frame": self.excluded_prompt_frame,
            "excluded_after_window": self.excluded_after_window,
            "evaluated_frames": self.evaluated_frames,
            "annotation_coverage": (
                self.covered_frames / self.evaluated_frames if self.frames else None
            ),
            "bbox_iou": asdict(summarize_values(ious)),
            "bbox_success_rate": (
                sum(value >= self.iou_success_threshold for value in ious) / len(ious)
                if ious
                else None
            ),
            "identity_switches": self.identity_switches,
            "processing_ms": asdict(summarize_values(self.processing_durations_ms)),
            "peak_gpu_memory_bytes": self.peak_gpu_memory_bytes,
            "frames": [asdict(score) for score in self.frames],
        }


def evaluate_session(
    *,
    session_id: str,
    split: str,
    backend: str,
    produces_masks: bool,
    predictions: Sequence[OfflinePrediction],
    ground_truth: Mapping[int, GroundTruthFrame],
    prompt_frame_index: int,
    settings: EvaluationSettings,
    last_frame_index: int | None = None,
    prediction_mask: Callable[[OfflinePrediction], Any] | None = None,
    truth_mask: Callable[[GroundTruthFrame], Any] | None = None,
    peak_gpu_memory_bytes: int | None = None,
) -> SessionEvaluation:
    by_frame: dict[int, OfflinePrediction] = {}
    for prediction in predictions:
        if prediction.frame_index in by_frame:
            raise ValueError(f"duplicate prediction for frame {prediction.frame_index}")
        by_frame[prediction.frame_index] = prediction

    status_counts = {status.value: 0 for status in ProcessingStatus}
    status_counts.update(Counter(prediction.status.value for prediction in predictions))

    successes = sorted(
        (p for p in predictions if p.status is ProcessingStatus.SUCCESS),
        key=lambda p: p.frame_index,
    )
    reference_instance = successes[0].instance_id if successes else None
    identity_switches = sum(
        earlier.instance_id is not None
        and later.instance_id is not None
        and earlier.instance_id != later.instance_id
        for earlier, later in pairwise(successes)
    )
    durations_ms = tuple(
        prediction.processing_duration_s * 1000.0
        for prediction in sorted(predictions, key=lambda p: p.frame_index)
        if prediction.frame_index > prompt_frame_index
        and prediction.processing_duration_s is not None
    )

    scores: list[FrameScore] = []
    excluded_before = 0
    excluded_prompt = 0
    excluded_after = 0
    for frame_index in sorted(ground_truth):
        truth = ground_truth[frame_index]
        if frame_index < prompt_frame_index:
            excluded_before += 1
            continue
        if frame_index == prompt_frame_index and settings.exclude_prompt_frame:
            excluded_prompt += 1
            continue
        if last_frame_index is not None and frame_index > last_frame_index:
            excluded_after += 1
            continue
        prediction = by_frame.get(frame_index)
        predicted = prediction is not None and prediction.status is ProcessingStatus.SUCCESS
        overlap = 0.0
        center_error = None
        if predicted and prediction.bbox is not None:
            overlap = bbox_iou(prediction.bbox, truth.bbox)
            predicted_x, predicted_y = prediction.bbox.center
            truth_x, truth_y = truth.bbox.center
            center_error = hypot(predicted_x - truth_x, predicted_y - truth_y)

        frame_mask_iou = None
        frame_boundary_f = None
        if produces_masks and truth.mask_path is not None and truth_mask is not None:
            frame_mask_iou, frame_boundary_f = 0.0, 0.0
            if predicted and prediction.mask_ref is not None and prediction_mask is not None:
                truth_array = truth_mask(truth)
                predicted_array = prediction_mask(prediction)
                frame_mask_iou = mask_iou(predicted_array, truth_array)
                frame_boundary_f = boundary_f_score(
                    predicted_array, truth_array, settings.boundary_tolerance_fraction
                )

        identity_consistent = None
        if predicted:
            identity_consistent = overlap >= settings.iou_success_threshold and (
                reference_instance is None or prediction.instance_id == reference_instance
            )
        scores.append(
            FrameScore(
                frame_index=frame_index,
                has_prediction=predicted,
                bbox_iou=overlap,
                center_error_px=center_error,
                mask_iou=frame_mask_iou,
                boundary_f=frame_boundary_f,
                identity_consistent=identity_consistent,
            )
        )

    return SessionEvaluation(
        session_id=session_id,
        split=split,
        backend=backend,
        produces_masks=produces_masks,
        records=len(predictions),
        status_counts=status_counts,
        ground_truth_frames=len(ground_truth),
        excluded_before_prompt=excluded_before,
        excluded_prompt_frame=excluded_prompt,
        excluded_after_window=excluded_after,
        frames=tuple(scores),
        processing_durations_ms=durations_ms,
        identity_switches=identity_switches,
        peak_gpu_memory_bytes=peak_gpu_memory_bytes,
        iou_success_threshold=settings.iou_success_threshold,
    )


@dataclass(frozen=True, slots=True)
class BackendSummary:
    """Frame-pooled results for one backend on one split."""

    backend: str
    split: str
    sessions: int
    records: int
    status_counts: dict[str, int]
    evaluated_frames: int
    annotation_coverage: float | None
    bbox_iou: Distribution
    bbox_success_rate: float | None
    center_error_px: Distribution
    produces_masks: bool
    mask_frames: int
    mask_iou: Distribution | None
    boundary_f: Distribution | None
    identity_consistency: float | None
    identity_switches: int
    processing_ms: Distribution
    inference_fps: float | None
    peak_gpu_memory_bytes: int | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _split_order(split: str) -> int:
    return SPLITS.index(split) if split in SPLITS else len(SPLITS)


def summarize(evaluations: Sequence[SessionEvaluation]) -> list[BackendSummary]:
    groups: dict[tuple[str, str], list[SessionEvaluation]] = {}
    for evaluation in evaluations:
        groups.setdefault((evaluation.split, evaluation.backend), []).append(evaluation)

    summaries: list[BackendSummary] = []
    for (split, backend), members in sorted(
        groups.items(), key=lambda item: (_split_order(item[0][0]), item[0][1])
    ):
        frames = [score for member in members for score in member.frames]
        predicted = [score for score in frames if score.has_prediction]
        threshold = members[0].iou_success_threshold
        produces_masks = members[0].produces_masks
        masked = [score for score in frames if score.mask_iou is not None]
        durations = [value for member in members for value in member.processing_durations_ms]
        status_counts: Counter[str] = Counter()
        for member in members:
            status_counts.update(member.status_counts)
        peaks = [m.peak_gpu_memory_bytes for m in members if m.peak_gpu_memory_bytes is not None]
        summaries.append(
            BackendSummary(
                backend=backend,
                split=split,
                sessions=len(members),
                records=sum(member.records for member in members),
                status_counts=dict(status_counts),
                evaluated_frames=len(frames),
                annotation_coverage=len(predicted) / len(frames) if frames else None,
                bbox_iou=summarize_values(score.bbox_iou for score in frames),
                bbox_success_rate=(
                    sum(score.bbox_iou >= threshold for score in frames) / len(frames)
                    if frames
                    else None
                ),
                center_error_px=summarize_values(
                    score.center_error_px for score in predicted if score.center_error_px is not None
                ),
                produces_masks=produces_masks,
                mask_frames=len(masked),
                mask_iou=summarize_values(s.mask_iou for s in masked) if masked else None,
                boundary_f=summarize_values(s.boundary_f for s in masked) if masked else None,
                identity_consistency=(
                    sum(bool(score.identity_consistent) for score in predicted) / len(predicted)
                    if predicted
                    else None
                ),
                identity_switches=sum(member.identity_switches for member in members),
                processing_ms=summarize_values(durations),
                inference_fps=len(durations) / (sum(durations) / 1000.0) if sum(durations) else None,
                peak_gpu_memory_bytes=max(peaks) if peaks else None,
            )
        )
    return summaries


def lowest_iou_frames(
    evaluations: Sequence[SessionEvaluation], limit: int = 5
) -> dict[str, list[tuple[str, int, float, bool]]]:
    """Worst-scoring annotated frames per backend, for the qualitative failure list."""

    worst: dict[str, list[tuple[str, int, float, bool]]] = {}
    for evaluation in evaluations:
        for score in evaluation.frames:
            worst.setdefault(evaluation.backend, []).append(
                (evaluation.session_id, score.frame_index, score.bbox_iou, score.has_prediction)
            )
    return {
        backend: sorted(items, key=lambda item: (item[2], item[0], item[1]))[:limit]
        for backend, items in sorted(worst.items())
    }
