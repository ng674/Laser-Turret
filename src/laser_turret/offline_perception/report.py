"""Comparison summaries and annotated visualizations for offline runs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from laser_turret.evaluation.tracking_metrics import Distribution

from .datasets import GroundTruthFrame
from .evaluate import BackendSummary, SessionEvaluation, lowest_iou_frames, summarize_values
from .records import OfflinePrediction, ProcessingStatus
from .video import RecordedVideoReader

BANNER = "OFFLINE ANALYSIS - recorded video - no actuation"
_BACKEND_COLORS_BGR = {"csrt": (0, 200, 0), "yolo_world": (255, 128, 0)}
_TRUTH_COLOR_BGR = (0, 255, 255)


def _number(value: float | None, digits: int = 3, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def _median(distribution: Distribution | None, digits: int = 3) -> str:
    return "n/a" if distribution is None else _number(distribution.median, digits)


def _megabytes(value: int | None) -> str:
    return "n/a" if value is None else f"{value / 2**20:.0f}"


def evaluation_payload(
    summaries: Sequence[BackendSummary], evaluations: Sequence[SessionEvaluation]
) -> dict[str, object]:
    return {
        "summaries": [summary.to_dict() for summary in summaries],
        "sessions": [evaluation.to_dict() for evaluation in evaluations],
    }


def _backend_line(name: str, description: Mapping[str, Any]) -> str:
    details = [str(description.get("model_revision", "unknown revision"))]
    for key in ("model_id", "device", "dtype", "accelerator"):
        if description.get(key):
            details.append(f"{key}={description[key]}")
    return f"- `{name}`: " + ", ".join(details)


def format_markdown(
    summaries: Sequence[BackendSummary],
    evaluations: Sequence[SessionEvaluation],
    run_metadata: Mapping[str, Any],
) -> str:
    environment = run_metadata.get("environment", {})
    git = environment.get("git", {})
    threshold = run_metadata.get("config", {}).get("evaluation", {}).get(
        "iou_success_threshold", 0.5
    )
    lines = [
        "# Offline perception comparison: CSRT baseline vs YOLO-World",
        "",
        "> Offline analysis of recorded benign-object video. These numbers describe image-space",
        "> annotation quality and compute cost only. They are not aiming, control, or hardware",
        "> results, and nothing in this run is consumed by the live tracker or controller.",
        "",
        (
            f"- Dataset: `{run_metadata.get('dataset_id')}` "
            f"(manifest SHA-256 `{run_metadata.get('manifest_sha256')}`)"
        ),
        f"- Split filter: {run_metadata.get('split') or 'all sessions'}",
        f"- Repository commit: `{git.get('commit')}`"
        + (" (uncommitted changes present)" if git.get("dirty") else ""),
        f"- Platform: {environment.get('platform')}, Python {environment.get('python')}",
        f"- Source time base: {run_metadata.get('time_base')}",
        "- Backends:",
    ]
    for name, description in run_metadata.get("backends", {}).items():
        lines.append("  " + _backend_line(name, description))

    for split in dict.fromkeys(summary.split for summary in summaries):
        lines += [
            "",
            f"## Results: {split} split",
            "",
            (
                "| Backend | Sessions | Scored frames | Coverage | Box IoU (median) "
                f"| Success@{threshold:.2f} | Center error px (median) | Mask IoU (median) "
                "| Boundary F (median) | Identity consistency | Latency ms (median / p95) "
                "| Inference FPS | Peak GPU MB |"
            ),
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for summary in (item for item in summaries if item.split == split):
            mask_iou = _median(summary.mask_iou)
            boundary = _median(summary.boundary_f)
            if not summary.produces_masks:
                mask_iou = boundary = "n/a (box tracker)"
            lines.append(
                f"| {summary.backend} | {summary.sessions} | {summary.evaluated_frames} "
                f"| {_number(summary.annotation_coverage)} | {_median(summary.bbox_iou)} "
                f"| {_number(summary.bbox_success_rate)} | {_median(summary.center_error_px, 1)} "
                f"| {mask_iou} | {boundary} | {_number(summary.identity_consistency)} "
                f"| {_number(summary.processing_ms.median, 1)} / "
                f"{_number(summary.processing_ms.p95, 1)} "
                f"| {_number(summary.inference_fps, 1)} | {_megabytes(summary.peak_gpu_memory_bytes)} |"
            )

    mask_frames = {summary.backend: summary.mask_frames for summary in summaries}
    lines += [
        "",
        "## How to read this",
        "",
        "- **Scored frames** are independently annotated frames after the prompt frame. The",
        "  prompt frame is an input to both backends and is not scored.",
        "- An annotated frame without a successful prediction scores box IoU 0 and lowers",
        "  **coverage**. Annotations exist only where the object was boxed, so false",
        "  detections on frames without the object are not measured.",
        "- CSRT is a box tracker and produces no masks. No box-derived mask baseline is",
        "  included, so mask IoU and boundary F are not a CSRT comparison.",
        f"- Mask metrics need mask annotations; frames with masks per backend: {mask_frames}.",
        "- **Identity consistency** is the share of predicted scored frames whose box overlaps",
        "  the annotation at the success threshold and keeps the prompt instance id. Instance",
        "  ids and presence scores are model outputs, not proof of physical identity.",
        "- **Latency** is backend compute per frame after the prompt frame (decode and mask",
        "  writing excluded). **Inference FPS** is frames divided by that compute time.",
        "- Neither offline backend reacquires after loss: CSRT keeps no re-init and the",
        "  YOLO-World association stops after its miss limit. Neither is the live",
        "  tracker's full behaviour.",
        "",
        "## Lowest-IoU annotated frames",
        "",
    ]
    for backend, items in lowest_iou_frames(evaluations).items():
        lines.append(f"- `{backend}`:")
        for session_id, frame_index, overlap, has_prediction in items:
            note = "" if has_prediction else " (no prediction)"
            lines.append(f"  - {session_id} frame {frame_index}: IoU {overlap:.3f}{note}")
    if not evaluations or all(not evaluation.frames for evaluation in evaluations):
        lines.append("- No annotated frames were scored.")

    lines += [
        "",
        "## Sessions",
        "",
        (
            "| Session | Split | Backend | Records | success / missing / failure | Scored "
            "| Coverage | Box IoU (median) |"
        ),
        "|---|---|---|---:|---|---:|---:|---:|",
    ]
    for evaluation in evaluations:
        counts = evaluation.status_counts
        coverage = (
            evaluation.covered_frames / evaluation.evaluated_frames if evaluation.frames else None
        )
        lines.append(
            f"| {evaluation.session_id} | {evaluation.split} | {evaluation.backend} "
            f"| {evaluation.records} | {counts.get('success', 0)} / {counts.get('missing', 0)} / "
            f"{counts.get('failure', 0)} | {evaluation.evaluated_frames} | {_number(coverage)} "
            f"| {_median(summarize_values(score.bbox_iou for score in evaluation.frames))} |"
        )
    return "\n".join(lines) + "\n"


def write_annotated_video(
    *,
    video_path: Path,
    output_path: Path,
    start_index: int,
    max_frames: int | None,
    predictions: Mapping[str, Mapping[int, OfflinePrediction]],
    load_prediction_mask: Callable[[str, OfflinePrediction], Any],
    ground_truth: Mapping[int, GroundTruthFrame],
) -> None:
    """Overlay each backend's boxes/masks and the annotations on the recording."""

    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise RuntimeError("OpenCV and NumPy are required for annotated videos") from error

    with RecordedVideoReader(video_path, cv2=cv2) as reader:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            reader.fps,
            (reader.width, reader.height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"could not create annotated video: {output_path}")
        try:
            for frame in reader.frames(start_index, max_frames):
                image = frame.image.copy()
                for row, (backend, by_frame) in enumerate(predictions.items()):
                    color = _BACKEND_COLORS_BGR.get(backend, (200, 200, 200))
                    prediction = by_frame.get(frame.frame_index)
                    state = "no record"
                    if prediction is not None:
                        state = prediction.status.value
                    if prediction is not None and prediction.status is ProcessingStatus.SUCCESS:
                        if prediction.mask_ref is not None:
                            mask = load_prediction_mask(backend, prediction)
                            image[mask] = (
                                image[mask] * 0.5 + np.array(color, dtype=np.float64) * 0.5
                            ).astype(np.uint8)
                        if prediction.bbox is not None:
                            x, y, width, height = (round(v) for v in prediction.bbox.as_xywh())
                            cv2.rectangle(image, (x, y), (x + width, y + height), color, 2)
                    _put_text(cv2, image, f"{backend}: {state}", 2 + row, color)
                truth = ground_truth.get(frame.frame_index)
                if truth is not None:
                    x, y, width, height = (round(v) for v in truth.bbox.as_xywh())
                    cv2.rectangle(image, (x, y), (x + width, y + height), _TRUTH_COLOR_BGR, 1)
                    _put_text(cv2, image, "ground truth (yellow)", 2 + len(predictions), _TRUTH_COLOR_BGR)
                _put_text(cv2, image, BANNER, 0, (0, 220, 255))
                _put_text(cv2, image, f"frame {frame.frame_index}", 1, (255, 255, 255))
                writer.write(image)
        finally:
            writer.release()


def _put_text(cv2: Any, image: Any, text: str, row: int, color: tuple[int, int, int]) -> None:
    y = 28 + row * 26
    cv2.putText(image, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
    cv2.putText(image, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 1)
