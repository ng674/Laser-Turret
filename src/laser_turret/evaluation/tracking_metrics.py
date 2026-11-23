from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from itertools import pairwise
from math import hypot, sqrt
from pathlib import Path
from statistics import mean, median
from typing import Any


@dataclass(frozen=True, slots=True)
class Distribution:
    count: int
    mean: float | None
    median: float | None
    p95: float | None
    maximum: float | None


@dataclass(frozen=True, slots=True)
class TrackingEvaluation:
    samples: int
    tracked_samples: int
    lost_samples: int
    loss_events: int
    reacquisition_events: int
    reacquisition_time_ms: Distribution
    duration_s: float
    effective_sample_fps: float | None
    median_interval_fps: float | None
    sample_interval_ms: Distribution
    processing_latency_ms: Distribution
    filter_offset_px: Distribution
    aim_offset_px: Distribution
    raw_step_px: Distribution
    filtered_step_px: Distribution
    best_filter_lag_frames: int | None
    best_filter_lag_ms: float | None
    ground_truth_frames: int
    aim_center_error_px: Distribution
    filtered_center_error_px: Distribution
    bbox_iou: Distribution
    bbox_success_rate_iou_50: float | None
    stationary_window_s: float
    stationary_samples: int
    stationary_aim_jitter_px: Distribution
    stationary_filtered_jitter_px: Distribution

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _distribution(values: Iterable[float]) -> Distribution:
    data = sorted(float(value) for value in values)
    if not data:
        return Distribution(0, None, None, None, None)
    p95_index = round(0.95 * (len(data) - 1))
    return Distribution(len(data), mean(data), median(data), data[p95_index], data[-1])


def load_target_samples(path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("event") == "target_sample":
                samples.append(record)
            elif record.get("event") == "target_selected":
                # Selection is an initialization event, not a processed frame.
                continue
            elif "event" not in record:
                raise ValueError(f"missing event field on line {line_number}")
    return samples


def load_ground_truth(path: Path) -> dict[int, dict[str, Any]]:
    annotations: dict[int, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("event") != "ground_truth":
                raise ValueError(f"unexpected event on ground-truth line {line_number}")
            frame_id = int(record["frame_id"])
            if frame_id in annotations:
                raise ValueError(f"duplicate ground truth for frame {frame_id}")
            annotations[frame_id] = record
    return annotations


def _position(record: dict[str, Any], prefix: str) -> tuple[float, float] | None:
    x = record.get(f"{prefix}_x")
    y = record.get(f"{prefix}_y")
    if x is None or y is None:
        return None
    return float(x), float(y)


def _step_distances(
    samples: list[dict[str, Any]], prefix: str
) -> list[float]:
    distances: list[float] = []
    previous: tuple[float, float] | None = None
    for sample in samples:
        current = _position(sample, prefix)
        if current is not None and previous is not None:
            distances.append(hypot(current[0] - previous[0], current[1] - previous[1]))
        previous = current
    return distances


def _best_filter_lag(
    samples: list[dict[str, Any]], maximum_lag: int = 10
) -> int | None:
    tracked = [
        sample
        for sample in samples
        if _position(sample, "measured") is not None and _position(sample, "filtered") is not None
    ]
    if len(tracked) < 3:
        return None
    scores: list[tuple[float, int]] = []
    for lag in range(min(maximum_lag, len(tracked) - 2) + 1):
        squared_errors: list[float] = []
        for index in range(lag, len(tracked)):
            filtered = _position(tracked[index], "filtered")
            measured = _position(tracked[index - lag], "measured")
            if filtered is None or measured is None:
                continue
            squared_errors.append(
                (filtered[0] - measured[0]) ** 2 + (filtered[1] - measured[1]) ** 2
            )
        if squared_errors:
            scores.append((sqrt(mean(squared_errors)), lag))
    return min(scores)[1] if scores else None


def _bbox_center(bbox: dict[str, Any]) -> tuple[float, float]:
    return (
        float(bbox["x"]) + float(bbox["width"]) / 2.0,
        float(bbox["y"]) + float(bbox["height"]) / 2.0,
    )


def _bbox_iou(first: dict[str, Any], second: dict[str, Any]) -> float:
    first_x1, first_y1 = float(first["x"]), float(first["y"])
    second_x1, second_y1 = float(second["x"]), float(second["y"])
    first_x2 = first_x1 + float(first["width"])
    first_y2 = first_y1 + float(first["height"])
    second_x2 = second_x1 + float(second["width"])
    second_y2 = second_y1 + float(second["height"])
    intersection_width = max(0.0, min(first_x2, second_x2) - max(first_x1, second_x1))
    intersection_height = max(0.0, min(first_y2, second_y2) - max(first_y1, second_y1))
    intersection = intersection_width * intersection_height
    union = (
        float(first["width"]) * float(first["height"])
        + float(second["width"]) * float(second["height"])
        - intersection
    )
    return intersection / union if union > 0.0 else 0.0


def _stationary_jitter(
    samples: list[dict[str, Any]], prefix: str, window_s: float
) -> tuple[int, Distribution]:
    if window_s <= 0.0:
        return 0, _distribution([])
    positioned = [sample for sample in samples if _position(sample, prefix) is not None]
    if not positioned:
        return 0, _distribution([])
    started_at = float(positioned[0]["timestamp_s"])
    window = [
        sample
        for sample in positioned
        if float(sample["timestamp_s"]) <= started_at + window_s
    ]
    positions = [_position(sample, prefix) for sample in window]
    valid_positions = [position for position in positions if position is not None]
    if not valid_positions:
        return 0, _distribution([])
    center_x = median(position[0] for position in valid_positions)
    center_y = median(position[1] for position in valid_positions)
    deviations = [
        hypot(position[0] - center_x, position[1] - center_y)
        for position in valid_positions
    ]
    return len(valid_positions), _distribution(deviations)


def evaluate_tracking(
    samples: list[dict[str, Any]],
    ground_truth: dict[int, dict[str, Any]] | None = None,
    stationary_window_s: float = 0.0,
) -> TrackingEvaluation:
    if not samples:
        raise ValueError("tracking log contains no target_sample events")
    timestamps = [float(sample["timestamp_s"]) for sample in samples]
    intervals_s = [later - earlier for earlier, later in pairwise(timestamps)]
    if any(interval < 0.0 for interval in intervals_s):
        raise ValueError("tracking timestamps must be monotonic")
    duration_s = timestamps[-1] - timestamps[0]
    effective_fps = (len(samples) - 1) / duration_s if duration_s > 0.0 else None
    interval_distribution = _distribution(interval * 1000.0 for interval in intervals_s)
    median_interval_fps = (
        1000.0 / interval_distribution.median
        if interval_distribution.median is not None and interval_distribution.median > 0.0
        else None
    )

    states = [sample.get("state") for sample in samples]
    lost_samples = sum(state == "lost" for state in states)
    loss_events = sum(
        state == "lost" and (index == 0 or states[index - 1] != "lost")
        for index, state in enumerate(states)
    )
    reacquisition_times_ms: list[float] = []
    lost_started_at: float | None = None
    for sample, state in zip(samples, states):
        timestamp = float(sample["timestamp_s"])
        if state == "lost" and lost_started_at is None:
            lost_started_at = timestamp
        elif state == "reacquired" and lost_started_at is not None:
            reacquisition_times_ms.append((timestamp - lost_started_at) * 1000.0)
            lost_started_at = None

    filter_offsets: list[float] = []
    aim_offsets: list[float] = []
    latencies: list[float] = []
    for sample in samples:
        measured = _position(sample, "measured")
        filtered = _position(sample, "filtered")
        aim = _position(sample, "aim")
        if measured is not None and filtered is not None:
            filter_offsets.append(hypot(filtered[0] - measured[0], filtered[1] - measured[1]))
        if measured is not None and aim is not None:
            aim_offsets.append(hypot(aim[0] - measured[0], aim[1] - measured[1]))
        latency = sample.get("processing_latency_ms")
        if latency is not None:
            latencies.append(float(latency))

    lag_frames = _best_filter_lag(samples)
    stationary_samples, stationary_aim_jitter = _stationary_jitter(
        samples, "aim", stationary_window_s
    )
    _, stationary_filtered_jitter = _stationary_jitter(
        samples, "filtered", stationary_window_s
    )
    annotations = ground_truth or {}
    samples_by_frame = {int(sample["frame_id"]): sample for sample in samples}
    aim_errors: list[float] = []
    filtered_errors: list[float] = []
    overlaps: list[float] = []
    successful_overlaps = 0
    for frame_id, annotation in annotations.items():
        sample = samples_by_frame.get(frame_id)
        truth_bbox = annotation["bbox"]
        truth_center = _bbox_center(truth_bbox)
        if sample is None or sample.get("bbox") is None:
            overlaps.append(0.0)
            continue
        overlap = _bbox_iou(sample["bbox"], truth_bbox)
        overlaps.append(overlap)
        successful_overlaps += overlap >= 0.5
        aim = _position(sample, "aim")
        filtered = _position(sample, "filtered")
        if aim is not None:
            aim_errors.append(hypot(aim[0] - truth_center[0], aim[1] - truth_center[1]))
        if filtered is not None:
            filtered_errors.append(
                hypot(filtered[0] - truth_center[0], filtered[1] - truth_center[1])
            )
    return TrackingEvaluation(
        samples=len(samples),
        tracked_samples=len(samples) - lost_samples,
        lost_samples=lost_samples,
        loss_events=loss_events,
        reacquisition_events=len(reacquisition_times_ms),
        reacquisition_time_ms=_distribution(reacquisition_times_ms),
        duration_s=duration_s,
        effective_sample_fps=effective_fps,
        median_interval_fps=median_interval_fps,
        sample_interval_ms=interval_distribution,
        processing_latency_ms=_distribution(latencies),
        filter_offset_px=_distribution(filter_offsets),
        aim_offset_px=_distribution(aim_offsets),
        raw_step_px=_distribution(_step_distances(samples, "measured")),
        filtered_step_px=_distribution(_step_distances(samples, "filtered")),
        best_filter_lag_frames=lag_frames,
        best_filter_lag_ms=(
            lag_frames * 1000.0 / effective_fps
            if lag_frames is not None and effective_fps is not None
            else None
        ),
        ground_truth_frames=len(annotations),
        aim_center_error_px=_distribution(aim_errors),
        filtered_center_error_px=_distribution(filtered_errors),
        bbox_iou=_distribution(overlaps),
        bbox_success_rate_iou_50=(
            successful_overlaps / len(annotations) if annotations else None
        ),
        stationary_window_s=stationary_window_s,
        stationary_samples=stationary_samples,
        stationary_aim_jitter_px=stationary_aim_jitter,
        stationary_filtered_jitter_px=stationary_filtered_jitter,
    )
