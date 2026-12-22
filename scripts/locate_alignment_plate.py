"""Select a measured target plane. Opens only the camera, never hardware outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from laser_turret.calibration.alignment_target import fit_rectangular_target
from laser_turret.calibration.capture import initial_calibration_frame
from laser_turret.turret.app import build_intrinsics, open_camera
from laser_turret.turret.config import load_live_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width-cm", type=float, required=True)
    parser.add_argument("--height-cm", type=float, required=True)
    parser.add_argument("--config", type=Path, default=Path("config/live_turret.toml"))
    parser.add_argument(
        "--output", type=Path, default=Path("runs/hardware_checks/alignment_plate_pose.json")
    )
    args = parser.parse_args()
    config = load_live_config(args.config)
    intrinsics = build_intrinsics(config)
    camera = open_camera(config)
    window = "Plate position - CAMERA ONLY"
    scale, header = 1.5, 80
    points = []
    message = "Click top-left, top-right, bottom-right, bottom-left."
    try:
        packet = initial_calibration_frame(camera)
        frozen = packet.image.copy()
        height, width = frozen.shape[:2]
        if (width, height) != (intrinsics.width_px, intrinsics.height_px):
            raise RuntimeError("capture does not match accepted calibration resolution")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        selection_path = args.output.with_name(args.output.stem + "_selection.json")
        selection_reference = args.output.with_name(args.output.stem + "_selection.png")
        last_error = None
        last_attempt = None

        def save_selection(status):
            selection_path.write_text(
                json.dumps(
                    {
                        "status": status,
                        "corners_px": points,
                        "message": message,
                        "last_error": last_error,
                        "reference_image": str(selection_reference),
                        "image_size": [width, height],
                        "hardware_opened": False,
                    },
                    indent=2,
                )
                + "\n"
            )

        if not cv2.imwrite(str(selection_reference), frozen):
            raise RuntimeError("could not save selection reference")
        save_selection("selecting")

        def mouse(event, x, y, flags, param):
            if (
                event == cv2.EVENT_LBUTTONDOWN
                and len(points) < 4
                and 0 <= x < width * scale
                and header <= y < header + height * scale
            ):
                points.append([x / scale, (y - header) / scale])
                print(f"corner {len(points)}: {points[-1]}", flush=True)
                save_selection("selecting")
            elif event == cv2.EVENT_RBUTTONDOWN and points:
                points.pop()
                save_selection("selecting")

        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, mouse)
        while True:
            display = cv2.resize(frozen, (int(width * scale), int(height * scale)))
            canvas = np.zeros((header + display.shape[0] + 40, display.shape[1], 3), dtype=np.uint8)
            canvas[header : header + display.shape[0]] = display
            lines = [
                "CAMERA ONLY | E15 OFF | Keep plate still",
                "Click TL > TR > BR > BL | fourth valid click SAVES | R new view | right-click undo | Q quit",
                f"{len(points)}/4 corners | {message}",
            ]
            for row, line in enumerate(lines):
                cv2.putText(
                    canvas,
                    line,
                    (12, 20 + 24 * row),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (255, 255, 255),
                    1,
                )
            for index, point in enumerate(points):
                coordinate = (round(point[0] * scale), round(point[1] * scale) + header)
                cv2.circle(canvas, coordinate, 5, (0, 255, 0), 2)
                cv2.putText(
                    canvas,
                    str(index + 1),
                    (coordinate[0] + 7, coordinate[1] - 7),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
            if len(points) > 1:
                polygon = np.array(
                    [[round(p[0] * scale), round(p[1] * scale) + header] for p in points],
                    dtype=np.int32,
                )
                cv2.polylines(canvas, [polygon], len(points) == 4, (0, 255, 0), 1)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                save_selection("cancelled")
                print("Cancelled; selection and any error are preserved", flush=True)
                return 2
            if key == ord("r"):
                packet = initial_calibration_frame(camera)
                frozen = packet.image.copy()
                points.clear()
                message = "Fresh view; select four corners."
                last_error = last_attempt = None
                cv2.imwrite(str(selection_reference), frozen)
                save_selection("selecting")
            signature = tuple(tuple(p) for p in points)
            if len(points) == 4 and (signature != last_attempt or key in (10, 13)):
                last_attempt = signature
                try:
                    pose = fit_rectangular_target(
                        points, args.width_cm / 100, args.height_cm / 100, intrinsics
                    )
                except ValueError as error:
                    last_error = message = str(error)
                    save_selection("rejected")
                    print("Selection rejected: " + message, flush=True)
                    continue
                args.output.parent.mkdir(parents=True, exist_ok=True)
                reference = args.output.with_suffix(".png")
                if not cv2.imwrite(str(reference), frozen):
                    raise RuntimeError("could not save target reference frame")
                report = {
                    **pose.to_dict(),
                    "reference_image": str(reference),
                    "camera_name": config.camera.device_name,
                    "image_size": [width, height],
                    "camera_intrinsics": config.camera.intrinsics,
                    "intrinsics_sha256": hashlib.sha256(
                        Path(config.camera.intrinsics).read_bytes()
                    ).hexdigest(),
                    "hardware_opened": False,
                    "reference_pose_requires_stability_check": True,
                }
                args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
                last_error = None
                message = "Accepted and saved"
                save_selection("accepted")
                print(json.dumps(report, indent=2), flush=True)
                return 0
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
