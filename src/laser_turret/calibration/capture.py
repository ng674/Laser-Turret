from __future__ import annotations

import argparse
import json
import shutil
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from laser_turret.detection.frame_source import OpenCVCameraSource

from .intrinsics import CalibrationThresholds, calibrate_checkerboard

WINDOW_NAME = "C920 intrinsic calibration"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture measured C920 checkerboard views.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--camera-name", help="named FFmpeg camera, matching the live agent backend"
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--columns", type=int, default=9, help="inner-corner columns")
    parser.add_argument("--rows", type=int, default=6, help="inner-corner rows")
    parser.add_argument("--square-mm", type=float, default=20.0)
    parser.add_argument("--min-views", type=int, default=18)
    parser.add_argument("--max-rms-error", type=float, default=0.75)
    parser.add_argument("--output-root", type=Path, default=Path("runs/calibration"))
    parser.add_argument("--output", type=Path, help="accepted calibration JSON path")
    parser.add_argument(
        "--resume-session", type=Path, help="reuse views from a matching earlier session"
    )
    return parser


def open_calibration_camera(args: argparse.Namespace):
    if args.camera_name:
        from laser_turret.detection.named_source import LatestFrameSource

        return LatestFrameSource(
            width=args.width, height=args.height, fps=args.fps, camera_name=args.camera_name
        )
    return OpenCVCameraSource(
        args.camera, width=args.width, height=args.height, frames_per_second=args.fps
    )


def initial_calibration_frame(source, *, timeout_s=10.0, clock=time.monotonic, sleep=time.sleep):
    deadline = clock() + timeout_s
    while True:
        packet = source.read()
        if packet is not None:
            return packet
        if clock() >= deadline:
            raise RuntimeError("camera did not deliver an initial calibration frame")
        sleep(0.02)


def load_resume_views(args, frames_directory: Path, cv2):
    previous = args.resume_session
    metadata = json.loads((previous / "session.json").read_text())
    expected = {
        "camera_name": args.camera_name,
        "camera_index": args.camera if not args.camera_name else None,
        "requested_size": [args.width, args.height],
        "actual_size": [args.width, args.height],
        "pattern": [args.columns, args.rows],
        "square_size_mm": args.square_mm,
    }
    if any(metadata.get(key) != value for key, value in expected.items()):
        raise ValueError("resume session camera, resolution or checkerboard does not match")
    points, frames = [], []
    for name in metadata["accepted_frames"]:
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".png"):
            raise ValueError("invalid resume frame name")
        original = previous / "frames" / name
        image = cv2.imread(str(original))
        if image is None or image.shape[:2] != (args.height, args.width):
            raise ValueError(f"invalid resume image: {name}")
        found, corners = cv2.findChessboardCornersSB(
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
            (args.columns, args.rows),
            flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY,
        )
        if not found:
            raise ValueError(f"checkerboard no longer detectable in resume image: {name}")
        destination = frames_directory / f"view_{len(points):03d}.png"
        shutil.copyfile(original, destination)
        points.append(corners.copy())
        frames.append(destination)
    return points, frames


def _draw_text(cv2: Any, image: Any, text: str, row: int, color: tuple[int, int, int]) -> None:
    cv2.putText(
        image,
        text,
        (14, 28 + 26 * row),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        4,
    )
    cv2.putText(
        image,
        text,
        (14, 28 + 26 * row),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        1,
    )


def run(args: argparse.Namespace) -> int:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("camera calibration requires the vision extra") from error
    if args.columns < 2 or args.rows < 2 or args.square_mm <= 0.0:
        raise ValueError("checkerboard dimensions and square size must be positive")
    thresholds = CalibrationThresholds(
        min_views=args.min_views,
        max_rms_error_px=args.max_rms_error,
    )
    session_name = datetime.now().astimezone().strftime("%Y-%m-%dT%H-%M-%S%z_c920_intrinsics")
    session = args.output_root / session_name
    frames_directory = session / "frames"
    frames_directory.mkdir(parents=True, exist_ok=False)
    detected_points = []
    accepted_frames = []
    pattern = (args.columns, args.rows)
    if args.resume_session is not None:
        detected_points, accepted_frames = load_resume_views(args, frames_directory, cv2)
        print(f"resumed {len(detected_points)} prior views", flush=True)
    source = open_calibration_camera(args)
    reported_mode = getattr(source, "reported_mode", None)
    source_metadata = (
        source.describe() if hasattr(source, "describe") else {"backend": "opencv-avfoundation"}
    )
    actual_size: tuple[int, int] | None = None
    try:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        packet = initial_calibration_frame(source)
        while packet is not None:
            frame = packet.image
            frame_size = (int(frame.shape[1]), int(frame.shape[0]))
            if actual_size is None:
                actual_size = frame_size
            elif frame_size != actual_size:
                raise RuntimeError(f"camera frame size changed from {actual_size} to {frame_size}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCornersSB(
                gray,
                pattern,
                flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY,
            )
            display = frame.copy()
            if found:
                cv2.drawChessboardCorners(display, pattern, corners, found)
            _draw_text(
                cv2,
                display,
                f"accepted {len(detected_points)}/{args.min_views}  "
                f"board {'DETECTED' if found else 'not detected'}",
                0,
                (0, 220, 0) if found else (0, 0, 255),
            )
            _draw_text(cv2, display, "C/Space capture | U undo | Q calibrate", 1, (255, 255, 255))
            if detected_points:
                centres = [points.reshape(-1, 2).mean(axis=0) for points in detected_points]
                xs, ys = [float(c[0]) for c in centres], [float(c[1]) for c in centres]
                x_span, y_span = (
                    (max(xs) - min(xs)) / frame_size[0],
                    (max(ys) - min(ys)) / frame_size[1],
                )
                _draw_text(
                    cv2,
                    display,
                    f"coverage X {x_span:.0%}/35%  Y {y_span:.0%}/25%",
                    2,
                    (0, 255, 255),
                )
            cv2.imshow(WINDOW_NAME, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("u") and detected_points:
                detected_points.pop()
                removed = accepted_frames.pop()
                removed.unlink(missing_ok=True)
            elif key in (ord("c"), ord(" ")) and found:
                frame_path = frames_directory / f"view_{len(detected_points):03d}.png"
                if not cv2.imwrite(str(frame_path), frame):
                    raise RuntimeError(f"could not save calibration frame: {frame_path}")
                detected_points.append(corners.copy())
                accepted_frames.append(frame_path)
            packet = source.read()
    finally:
        source.close()
        cv2.destroyAllWindows()

    metadata = {
        "mode": "VISION_ONLY",
        "camera_index": args.camera if not args.camera_name else None,
        "camera_name": args.camera_name,
        "source": source_metadata,
        "requested_size": [args.width, args.height],
        "reported_mode": list(reported_mode) if reported_mode is not None else None,
        "actual_size": list(actual_size) if actual_size is not None else None,
        "pattern": [args.columns, args.rows],
        "square_size_mm": args.square_mm,
        "accepted_frames": [path.name for path in accepted_frames],
        "resumed_from": str(args.resume_session) if args.resume_session is not None else None,
    }
    (session / "session.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if len(detected_points) < 3:
        print(f"calibration failed: only {len(detected_points)} usable views; saved {session}")
        return 2
    if actual_size is None:
        raise RuntimeError("camera returned no frames")

    result = calibrate_checkerboard(
        detected_points,
        actual_size,
        inner_corners=pattern,
        square_size_m=args.square_mm / 1000.0,
        thresholds=thresholds,
    )
    passed = bool(result["measured"])
    output = (
        args.output
        if passed and args.output is not None
        else session / ("intrinsics.json" if passed else "intrinsics_draft.json")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"views: {result['views']}")
    print(f"RMS reprojection error: {result['rms_reprojection_error_px']:.4f} px")
    print(f"quality failures: {result['quality_failures']}")
    print(f"saved: {output}")
    return 0 if passed else 2


def main(argv: Sequence[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
