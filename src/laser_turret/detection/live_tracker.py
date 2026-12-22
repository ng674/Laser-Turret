from __future__ import annotations

import argparse
import json
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Any

from laser_turret.tracking.single_target import (
    BoundingBox,
    SingleTargetEstimator,
    SingleTargetSample,
)

from .appearance import AppearanceReacquirer
from .frame_source import CaptureRateMonitor, OpenCVCameraSource
from .safety import PersonFaceSafetyGate

APPROVED_TARGET_LABELS = (
    "bottle",
    "plush_toy",
    "sign",
    "mask_prop",
    "calibration_target",
)
WINDOW_NAME = "Laser Turret - VISION_ONLY"


def _create_csrt_tracker(cv2: Any) -> Any:
    if hasattr(cv2, "TrackerCSRT_create"):
        return cv2.TrackerCSRT_create()
    legacy = getattr(cv2, "legacy", None)
    if legacy is not None and hasattr(legacy, "TrackerCSRT_create"):
        return legacy.TrackerCSRT_create()
    raise RuntimeError(
        "CSRT is unavailable. Install opencv-contrib-python with the project's vision extra."
    )


def _tracker_bbox(bbox: BoundingBox, scale: float) -> tuple[int, int, int, int]:
    if not 0.0 < scale <= 1.0:
        raise ValueError("tracking scale must be in (0, 1]")
    x, y, width, height = bbox.as_xywh()
    return tuple(round(value * scale) for value in (x, y, width, height))


def _full_resolution_bbox(raw_bbox: Sequence[float], scale: float) -> BoundingBox:
    if not 0.0 < scale <= 1.0:
        raise ValueError("tracking scale must be in (0, 1]")
    return BoundingBox(*(float(value) / scale for value in raw_bbox))


def _tracking_frame(cv2: Any, image: Any, scale: float) -> Any:
    if scale == 1.0:
        return image
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def _bbox_visible_fraction(frame: Any, bbox: Sequence[float]) -> float:
    frame_height, frame_width = frame.shape[:2]
    x, y, width, height = (float(value) for value in bbox)
    if not all(isfinite(v) for v in (x, y, width, height)) or width <= 0.0 or height <= 0.0:
        return 0.0
    visible_width = max(0.0, min(x + width, frame_width) - max(x, 0.0))
    visible_height = max(0.0, min(y + height, frame_height) - max(y, 0.0))
    return visible_width * visible_height / (width * height)


def _bbox_trackable(frame: Any, bbox: Sequence[float], minimum_visible_fraction: float) -> bool:
    if not 0.0 < minimum_visible_fraction <= 1.0:
        raise ValueError("minimum visible fraction must be in (0, 1]")
    return _bbox_visible_fraction(frame, bbox) >= minimum_visible_fraction


def _draw_text(cv2: Any, image: Any, text: str, row: int, color: tuple[int, int, int]) -> None:
    y = 28 + row * 26
    cv2.putText(image, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
    cv2.putText(image, text, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 1)


def _draw_sample(
    cv2: Any,
    image: Any,
    sample: SingleTargetSample,
    trail: deque[tuple[int, int]],
) -> None:
    if sample.state == "lost":
        return
    if sample.bbox is not None:
        x, y, width, height = (round(value) for value in sample.bbox.as_xywh())
        cv2.rectangle(image, (x, y), (x + width, y + height), (0, 220, 0), 2)
    if sample.aim_x is None or sample.aim_y is None:
        return
    aim_center = (round(sample.aim_x), round(sample.aim_y))
    filtered_center = (round(sample.filtered_x), round(sample.filtered_y))
    trail.append(aim_center)
    cv2.circle(image, aim_center, 8, (0, 255, 255), 2)
    cv2.line(
        image,
        (aim_center[0] - 12, aim_center[1]),
        (aim_center[0] + 12, aim_center[1]),
        (0, 255, 255),
        2,
    )
    cv2.line(
        image,
        (aim_center[0], aim_center[1] - 12),
        (aim_center[0], aim_center[1] + 12),
        (0, 255, 255),
        2,
    )
    cv2.circle(image, filtered_center, 4, (255, 255, 0), -1)
    for start, end in zip(trail, list(trail)[1:]):
        cv2.line(image, start, end, (255, 180, 0), 2)


class SessionRecorder:
    """Write the raw live feed and timestamped target samples for replay."""

    def __init__(
        self,
        cv2: Any,
        output_root: Path,
        frame_size: tuple[int, int],
        requested_fps: float,
        tracking_scale: float,
        display_scale: float,
        display_every: int,
        reacquire_threshold: float,
        foreground_reacquire_threshold: float,
        reacquire_confirmations: int,
        appearance_every: int,
        reference_every: int,
        camera_index: int,
        label: str,
    ) -> None:
        session_name = datetime.now().astimezone().strftime("%Y-%m-%dT%H-%M-%S%z_c920_live")
        self.directory = output_root / session_name
        self.directory.mkdir(parents=True, exist_ok=False)
        self._tracks = (self.directory / "tracks.jsonl").open("w", encoding="utf-8")
        width, height = frame_size
        self._video = cv2.VideoWriter(
            str(self.directory / "capture.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            requested_fps,
            (width, height),
        )
        if not self._video.isOpened():
            self._tracks.close()
            raise RuntimeError("could not create the session video writer")
        self._metadata_path = self.directory / "session.json"
        self._metadata: dict[str, object] = {
            "mode": "VISION_ONLY",
            "started_at": datetime.now().astimezone().isoformat(),
            "camera_index": camera_index,
            "frame_size": [width, height],
            "requested_fps": requested_fps,
            "tracking_scale": tracking_scale,
            "display_scale": display_scale,
            "display_every": display_every,
            "automatic_reacquisition": {
                "method": "template_histogram_plus_empty_scene_foreground",
                "template_score_threshold": reacquire_threshold,
                "foreground_score_threshold": foreground_reacquire_threshold,
                "required_confirmations": reacquire_confirmations,
            },
            "appearance_telemetry": {
                "sample_every_frames": appearance_every,
                "reference_every_frames": reference_every,
                "reference_update_min_score": 0.55,
                "features": [
                    "template_score",
                    "histogram_score",
                    "aspect_score",
                    "combined_score",
                ],
                "controls_tracking_state": False,
            },
            "reacquisition_safety_gate": "block_on_face_or_scene_motion",
            "label": label,
            "tracker": "CSRT",
            "filter": "constant_velocity_kalman_2d",
            "aim_point": "current_bbox_center_unfiltered",
            "people_and_faces_allowed": False,
            "video": "capture.mp4",
            "tracks": "tracks.jsonl",
        }
        self._write_metadata()

    def _write_metadata(self) -> None:
        self._metadata_path.write_text(
            json.dumps(self._metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    def write_frame(self, image: Any) -> None:
        self._video.write(image)

    def write_event(self, event: str, **fields: object) -> None:
        self._tracks.write(json.dumps({"event": event, **fields}, sort_keys=True) + "\n")
        self._tracks.flush()

    def write_sample(self, sample: SingleTargetSample) -> None:
        self.write_event("target_sample", **sample.to_record())

    def close(self, measured_fps: float | None, total_frames: int) -> None:
        self._video.release()
        self._tracks.close()
        self._metadata.update(
            {
                "ended_at": datetime.now().astimezone().isoformat(),
                "measured_capture_fps": measured_fps,
                "total_frames": total_frames,
            }
        )
        self._write_metadata()


def _record_sample(
    recorder: SessionRecorder,
    sample: SingleTargetSample,
    sample_sink: Callable[[SingleTargetSample], None] | None,
) -> None:
    recorder.write_sample(sample)
    if sample_sink is not None:
        sample_sink(sample)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Select and track one approved object in the live C920 feed."
    )
    parser.add_argument("--camera", type=int, default=0, help="AVFoundation camera index")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument(
        "--tracking-scale",
        type=float,
        default=0.5,
        help="CSRT working-image scale; capture and coordinates remain full resolution",
    )
    parser.add_argument(
        "--display-scale",
        type=float,
        default=0.5,
        help="preview scale; saved video and logged coordinates remain full resolution",
    )
    parser.add_argument(
        "--display-every",
        type=int,
        default=1,
        help="refresh preview every N captured frames; tracking and recording still use every frame",
    )
    parser.add_argument(
        "--min-visible-fraction",
        type=float,
        default=0.90,
        help="fraction of the tracked box that must remain inside the image",
    )
    parser.add_argument("--reacquire-threshold", type=float, default=0.88)
    parser.add_argument("--foreground-reacquire-threshold", type=float, default=0.70)
    parser.add_argument("--reacquire-confirmations", type=int, default=15)
    parser.add_argument("--reference-every", type=int, default=30)
    parser.add_argument("--appearance-every", type=int, default=5)
    parser.add_argument("--label", choices=APPROVED_TARGET_LABELS, default="bottle")
    parser.add_argument("--output", type=Path, default=Path("runs/live_tracking"))
    return parser


def run(
    args: argparse.Namespace,
    *,
    sample_sink: Callable[[SingleTargetSample], None] | None = None,
) -> int:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError(
            "OpenCV is required; install it with python -m pip install -e '.[vision,dev]'"
        ) from error
    if not 0.0 < args.tracking_scale <= 1.0:
        raise ValueError("--tracking-scale must be in (0, 1]")
    if not 0.0 < args.display_scale <= 1.0:
        raise ValueError("--display-scale must be in (0, 1]")
    if args.display_every < 1:
        raise ValueError("--display-every must be at least one")
    if not 0.0 <= args.reacquire_threshold <= 1.0:
        raise ValueError("--reacquire-threshold must be in [0, 1]")
    if not 0.0 <= args.foreground_reacquire_threshold <= 1.0:
        raise ValueError("--foreground-reacquire-threshold must be in [0, 1]")
    if args.reacquire_confirmations < 1:
        raise ValueError("--reacquire-confirmations must be positive")
    if args.reference_every < 1:
        raise ValueError("--reference-every must be positive")
    if args.appearance_every < 1:
        raise ValueError("--appearance-every must be positive")

    if not 0.0 < args.min_visible_fraction <= 1.0:
        raise ValueError("--min-visible-fraction must be in (0, 1]")

    rate_monitor = CaptureRateMonitor()
    safety_gate = PersonFaceSafetyGate(cv2)
    safety_blocked_last_frame = False
    trail: deque[tuple[int, int]] = deque(maxlen=90)
    tracker: Any | None = None
    reacquirer: AppearanceReacquirer | None = None
    estimator: SingleTargetEstimator | None = None
    latest_sample: SingleTargetSample | None = None
    status = "Press S or Space to select a non-person target"
    recorder: SessionRecorder | None = None

    source = OpenCVCameraSource(
        args.camera, width=args.width, height=args.height, frames_per_second=args.fps
    )
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    try:
        first = source.read()
        if first is None:
            raise RuntimeError("camera opened but did not provide a frame")
        frame_height, frame_width = first.image.shape[:2]
        recorder = SessionRecorder(
            cv2,
            args.output,
            (frame_width, frame_height),
            args.fps,
            args.tracking_scale,
            args.display_scale,
            args.display_every,
            args.reacquire_threshold,
            args.foreground_reacquire_threshold,
            args.reacquire_confirmations,
            args.appearance_every,
            args.reference_every,
            args.camera,
            args.label,
        )
        recorder.write_event(
            "visibility_policy", minimum_visible_fraction=args.min_visible_fraction
        )
        packet = first
        while packet is not None:
            rate_monitor.add(packet.timestamp_s)
            recorder.write_frame(packet.image)

            if tracker is not None and estimator is not None:
                working_frame = _tracking_frame(cv2, packet.image, args.tracking_scale)
                ok, raw_bbox = tracker.update(working_frame)
                visible_fraction = _bbox_visible_fraction(working_frame, raw_bbox) if ok else 0.0
                if ok and _bbox_trackable(working_frame, raw_bbox, args.min_visible_fraction):
                    appearance_match = None
                    if reacquirer is not None and packet.frame_id % args.appearance_every == 0:
                        appearance_match = reacquirer.score_bbox(working_frame, raw_bbox)
                        if appearance_match is not None:
                            recorder.write_event(
                                "appearance_observation",
                                frame_id=packet.frame_id,
                                timestamp_s=packet.timestamp_s,
                                score=appearance_match.score,
                                template_score=appearance_match.template_score,
                                histogram_score=appearance_match.histogram_score,
                                aspect_score=appearance_match.aspect_score,
                            )
                    bbox = _full_resolution_bbox(raw_bbox, args.tracking_scale)
                    processing_latency_ms = (monotonic() - packet.received_monotonic_s) * 1000.0
                    latest_sample = estimator.update(
                        bbox,
                        packet.timestamp_s,
                        packet.frame_id,
                        processing_latency_ms=processing_latency_ms,
                    )
                    if reacquirer is not None and packet.frame_id % args.reference_every == 0:
                        if appearance_match is None:
                            appearance_match = reacquirer.score_bbox(working_frame, raw_bbox)
                        # Avoid learning obvious background drift into the rolling reference set.
                        if (
                            visible_fraction >= 0.90
                            and appearance_match is not None
                            and appearance_match.score >= 0.55
                        ):
                            reacquirer.update_reference(working_frame, raw_bbox)
                    status = f"TRACKING: {args.label}"
                else:
                    if ok:
                        recorder.write_event(
                            "tracker_invalid",
                            frame_id=packet.frame_id,
                            timestamp_s=packet.timestamp_s,
                            reason="bbox_below_visibility_threshold",
                            minimum_visible_fraction=args.min_visible_fraction,
                            visible_fraction=visible_fraction,
                            working_bbox=[float(value) for value in raw_bbox],
                        )
                    processing_latency_ms = (monotonic() - packet.received_monotonic_s) * 1000.0
                    latest_sample = estimator.miss(
                        packet.timestamp_s,
                        packet.frame_id,
                        processing_latency_ms=processing_latency_ms,
                    )
                    if reacquirer is not None:
                        reacquirer.start_loss()
                    tracker = None
                    status = "TARGET LOST - press S to reselect"
                _record_sample(recorder, latest_sample, sample_sink)
            elif (
                estimator is not None
                and latest_sample is not None
                and latest_sample.state == "lost"
            ):
                working_frame = _tracking_frame(cv2, packet.image, args.tracking_scale)
                safety = safety_gate.inspect(working_frame)
                search_allowed = safety.automatic_reacquisition_allowed
                if not search_allowed and reacquirer is not None:
                    reacquirer.note_scene_change()
                    reacquirer.reset_pending()
                candidate = (
                    reacquirer.search(working_frame)
                    if search_allowed and reacquirer is not None
                    else None
                )
                processing_latency_ms = (monotonic() - packet.received_monotonic_s) * 1000.0
                if candidate is not None:
                    tracker = _create_csrt_tracker(cv2)
                    tracker.init(working_frame, candidate.bbox)
                    bbox = _full_resolution_bbox(candidate.bbox, args.tracking_scale)
                    estimator = SingleTargetEstimator(args.label)
                    latest_sample = estimator.initialize(bbox, packet.timestamp_s, packet.frame_id)
                    latest_sample = replace(
                        latest_sample,
                        state="reacquired",
                        processing_latency_ms=processing_latency_ms,
                    )
                    reacquirer.update_reference(working_frame, candidate.bbox)
                    recorder.write_event(
                        "auto_reacquired",
                        frame_id=packet.frame_id,
                        timestamp_s=packet.timestamp_s,
                        score=candidate.score,
                        template_score=candidate.template_score,
                        histogram_score=candidate.histogram_score,
                        confirmations=candidate.confirmations,
                        source=candidate.source,
                    )
                    _record_sample(recorder, latest_sample, sample_sink)
                    trail.clear()
                    status = f"AUTO REACQUIRED: {args.label} ({candidate.score:.2f})"
                else:
                    latest_sample = estimator.miss(
                        packet.timestamp_s,
                        packet.frame_id,
                        processing_latency_ms=processing_latency_ms,
                    )
                    _record_sample(recorder, latest_sample, sample_sink)
                    pending = reacquirer.last_candidate if reacquirer is not None else None
                    if not search_allowed:
                        status = "SEARCH PAUSED - face or scene motion"
                        if not safety_blocked_last_frame:
                            recorder.write_event(
                                "reacquisition_safety_blocked",
                                frame_id=packet.frame_id,
                                timestamp_s=packet.timestamp_s,
                                face_count=len(safety.face_boxes),
                                motion_fraction=safety.motion_fraction,
                            )
                    else:
                        status = (
                            "SEARCHING - press S for manual selection"
                            if pending is None
                            else f"SEARCHING candidate={pending.score:.2f} "
                            f"confirm={pending.confirmations}/{args.reacquire_confirmations}"
                        )
                    safety_blocked_last_frame = not search_allowed

            key = 255
            if packet.frame_id % args.display_every == 0:
                display = packet.image.copy()
                if (
                    latest_sample is not None
                    and latest_sample.aim_x is not None
                    and latest_sample.aim_y is not None
                ):
                    _draw_sample(cv2, display, latest_sample, trail)
                preview = _tracking_frame(cv2, display, args.display_scale)

                measured_fps = rate_monitor.frames_per_second
                fps_text = "measuring" if measured_fps is None else f"{measured_fps:.1f}"
                fps_color = (0, 220, 0)
                if (
                    rate_monitor.sample_count >= 30
                    and measured_fps is not None
                    and measured_fps < 27.0
                ):
                    fps_color = (0, 0, 255)
                mode_banner = getattr(args, "mode_banner", "VISION_ONLY - no actuation")
                _draw_text(cv2, preview, mode_banner, 0, (0, 220, 255))
                _draw_text(cv2, preview, status, 1, (255, 255, 255))
                _draw_text(
                    cv2,
                    preview,
                    f"Capture FPS: {fps_text} (requested {args.fps:.1f})",
                    2,
                    fps_color,
                )
                _draw_text(
                    cv2, preview, "S/Space select | R reset | Q/Esc quit", 3, (255, 255, 255)
                )
                if (
                    latest_sample is not None
                    and latest_sample.aim_x is not None
                    and latest_sample.aim_y is not None
                    and latest_sample.processing_latency_ms is not None
                ):
                    _draw_text(
                        cv2,
                        preview,
                        f"aim=({latest_sample.aim_x:.1f}, {latest_sample.aim_y:.1f}) px  "
                        f"velocity=({latest_sample.velocity_x_px_s:.1f}, "
                        f"{latest_sample.velocity_y_px_s:.1f}) px/s  "
                        f"latency={latest_sample.processing_latency_ms:.1f} ms",
                        4,
                        (255, 255, 0),
                    )
                cv2.imshow(WINDOW_NAME, preview)
                key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                tracker = None
                reacquirer = None
                estimator = None
                latest_sample = None
                trail.clear()
                status = "RESET - press S or Space to select"
                recorder.write_event(
                    "target_reset", frame_id=packet.frame_id, timestamp_s=packet.timestamp_s
                )
            elif key in (ord("s"), ord(" ")):
                selection = cv2.selectROI(
                    WINDOW_NAME,
                    _tracking_frame(cv2, packet.image, args.display_scale),
                    showCrosshair=True,
                    fromCenter=False,
                )
                rate_monitor.reset()
                if selection[2] > 0 and selection[3] > 0:
                    is_reacquisition = latest_sample is not None and latest_sample.state == "lost"
                    bbox = _full_resolution_bbox(selection, args.display_scale)
                    working_frame = _tracking_frame(cv2, packet.image, args.tracking_scale)
                    tracker_bbox = _tracker_bbox(bbox, args.tracking_scale)
                    tracker = _create_csrt_tracker(cv2)
                    tracker.init(working_frame, tracker_bbox)
                    reacquirer = AppearanceReacquirer(
                        cv2,
                        working_frame,
                        tracker_bbox,
                        score_threshold=args.reacquire_threshold,
                        foreground_score_threshold=args.foreground_reacquire_threshold,
                        required_confirmations=args.reacquire_confirmations,
                    )
                    estimator = SingleTargetEstimator(args.label)
                    latest_sample = estimator.initialize(bbox, packet.timestamp_s, packet.frame_id)
                    trail.clear()
                    if is_reacquisition:
                        latest_sample = replace(latest_sample, state="reacquired")
                        recorder.write_event(
                            "manual_reacquired",
                            frame_id=packet.frame_id,
                            timestamp_s=packet.timestamp_s,
                            bbox={
                                "x": bbox.x,
                                "y": bbox.y,
                                "width": bbox.width,
                                "height": bbox.height,
                            },
                        )
                        _record_sample(recorder, latest_sample, sample_sink)
                    else:
                        recorder.write_event("target_selected", **latest_sample.to_record())
                        if sample_sink is not None:
                            sample_sink(latest_sample)
                    status = f"TRACKING: {args.label}"
                else:
                    status = "Selection cancelled"

            packet = source.read()
    finally:
        measured_fps = rate_monitor.frames_per_second
        if recorder is not None:
            recorder.close(measured_fps, source.frames_read)
            print(f"Saved session: {recorder.directory}")
        source.close()
        cv2.destroyAllWindows()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
