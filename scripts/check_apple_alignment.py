"""Explicit short-pulse spot measurement/correction on one stationary apple."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from laser_turret.calibration.beam_observation import (
    find_red_flash,
    pulse_and_observe,
    require_target_still,
)
from laser_turret.calibration.capture import initial_calibration_frame
from laser_turret.calibration.pointing_trim import pixel_correction
from laser_turret.simulation.skeet import bearing_of
from laser_turret.turret.app import build_geometry, open_camera
from laser_turret.turret.config import load_live_config
from laser_turret.turret.geometry import load_axis_mappings
from laser_turret.turret.light import PicoLight
from laser_turret.turret.motion import SupervisedJoints
from laser_turret.turret.serial_port import SerialPort
from laser_turret.yolo_world import UltralyticsYoloWorld


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--correct", action="store_true")
    parser.add_argument("--trim", type=Path)
    parser.add_argument("--servo-port", required=True)
    parser.add_argument("--pico-port", required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("runs/hardware_checks/live_turret_slow_follow.toml")
    )
    parser.add_argument(
        "--verify-hit",
        action="store_true",
        help="require repeated spots inside central target ellipse",
    )
    args = parser.parse_args()
    if args.servo_port == args.pico_port:
        raise ValueError("distinct ports required")
    config = load_live_config(args.config)
    geometry = build_geometry(config)
    trim = (
        np.zeros(2)
        if args.trim is None
        else np.radians(json.loads(args.trim.read_text())["trim_deg"])
    )
    if trim.shape != (2,) or not np.isfinite(trim).all() or abs(trim).max() > math.radians(12):
        raise ValueError("invalid local pointing trim")
    output = Path("runs/hardware_checks") / ("spot_alignment_" + str(time.time_ns()))
    output.mkdir()
    report = {
        "mode": "measured manual stationary-apple pointing check",
        "samples": [],
        "passed": False,
        "correction_requested": args.correct,
        "criterion": "central ellipse, radii 35 percent of target width/height"
        if args.verify_hit
        else "fine pixel centering",
        "config_path": str(args.config),
        "initial_trim_deg": np.degrees(trim).tolist(),
    }
    try:
        with ExitStack() as resources:
            port = SerialPort(args.pico_port, 115200)
            resources.callback(port.close)
            light = PicoLight(port, pulse_ms=100)
            light.connect()
            resources.callback(light.off)
            detector = UltralyticsYoloWorld(config.detection.detector)
            detector.set_classes(["apple"])
            camera = open_camera(config)
            resources.callback(camera.close)
            for _ in range(12):
                packet = initial_calibration_frame(camera)
                detections = detector.detect(packet.image)
            cv2.imwrite(str(output / "inspection.png"), packet.image)
            report["detections"] = [
                {
                    "label": d.label,
                    "score": d.score,
                    "box": [d.box.x, d.box.y, d.box.width, d.box.height],
                }
                for d in detections
            ]
            apples = [d for d in detections if d.label == "apple" and d.score >= 0.25]
            if len(apples) != 1:
                raise RuntimeError("need exactly one stationary apple")
            box = apples[0].box
            if min(box.x, box.y, 640 - box.x - box.width, 360 - box.y - box.height) < 5:
                raise RuntimeError("whole apple must be visible")
            target = np.asarray(box.center)
            location = geometry.locate(box, 0.075)
            original = np.asarray(bearing_of(location.point_m))
            report.update(
                box_px=[box.x, box.y, box.width, box.height],
                target_px=target.tolist(),
                estimated_camera_depth_m=geometry.intrinsics.fx_px
                * 0.075
                / min(box.width, box.height),
                original_goal_deg=np.degrees(original).tolist(),
            )
            reference = packet.image.copy()
            cv2.imwrite(str(output / "reference.png"), reference)
            quad = np.array([[5, 5], [635, 5], [635, 355], [5, 355]], float)
            pan, tilt = load_axis_mappings(
                Path(config.servos.roles),
                pan_sign=config.servos.pan_sign,
                tilt_sign=config.servos.tilt_sign,
            )
            joints = SupervisedJoints(args.servo_port, config.servos, pan, tilt, 250)
            resources.callback(joints.close)
            resources.callback(light.off)
            joints.enable()
            while not joints.enabled:
                joints.read()
                time.sleep(0.01)
            confirmations = 0
            for iteration in range(8 if args.correct else 2):
                goal = original + trim
                if any(not low <= a <= high for a, (low, high) in zip(goal, joints.limits)):
                    raise RuntimeError("alignment command outside checked travel")
                started = time.monotonic()
                recent = deque()
                while True:
                    state = joints.read()
                    joints.command_observed(*goal, time.monotonic())
                    now = time.monotonic()
                    recent.append((now, state.pan_rad, state.tilt_rad))
                    while recent and now - recent[0][0] > 0.4:
                        recent.popleft()
                    settled = len(recent) >= 10 and all(
                        max(r[i] for r in recent) - min(r[i] for r in recent) <= math.radians(0.18)
                        for i in (1, 2)
                    )
                    error = max(abs(goal - np.array([state.pan_rad, state.tilt_rad])))
                    if now - started >= 1.4 and settled and error <= math.radians(0.75):
                        break
                    if now - started > 5:
                        raise RuntimeError("alignment motor did not settle")
                    time.sleep(0.02)

                def guard(p):
                    joints.read()
                    joints.hold()
                    require_target_still(reference, p.image, quad)

                baseline = []
                for _ in range(4):
                    packet = initial_calibration_frame(camera)
                    guard(packet)
                    baseline.append(packet.image.copy())
                median = np.median(np.stack(baseline), axis=0).astype(np.uint8)
                frames = pulse_and_observe(
                    light, lambda: initial_calibration_frame(camera, timeout_s=0.1), guard
                )
                actual = joints.read()
                for i, f in enumerate(frames):
                    joints.read()
                    joints.hold()
                    cv2.imwrite(str(output / f"check_{iteration:02d}_frame_{i:02d}.png"), f)
                cv2.imwrite(str(output / f"check_{iteration:02d}_baseline.png"), median)
                # Saturated red apple skin needs a smaller red increment than a wall.
                spot = find_red_flash(
                    median, frames, quad, min_score=12, min_red_delta=10, min_red_intensity=240
                )
                if spot is None:
                    raise RuntimeError("no confident transient spot; no trim accepted")
                pixel = np.asarray(spot["pixel"])
                pixel_error = target - pixel
                sample = {
                    "iteration": iteration,
                    "goal_deg": np.degrees(goal).tolist(),
                    "measured_deg": np.degrees([actual.pan_rad, actual.tilt_rad]).tolist(),
                    "spot": spot,
                    "pixel_error": pixel_error.tolist(),
                    "error_px": float(np.linalg.norm(pixel_error)),
                }
                report["samples"].append(sample)
                print(json.dumps(sample), flush=True)
                tolerance = max(4, min(7, 0.06 * min(box.width, box.height)))
                core_error = float(
                    np.linalg.norm(pixel_error / (0.35 * np.array([box.width, box.height])))
                )
                sample["central_ellipse_error"] = core_error
                success = (
                    core_error <= 1 if args.verify_hit else np.linalg.norm(pixel_error) <= tolerance
                )
                if success:
                    confirmations += 1
                    if confirmations >= 2:
                        report["passed"] = True
                        break
                elif args.correct:
                    confirmations = 0
                    trim += 0.8 * pixel_correction(
                        geometry, [actual.pan_rad, actual.tilt_rad], location.range_m, target, pixel
                    )
                    if abs(trim).max() > math.radians(12):
                        raise RuntimeError("required trim exceeds local supported correction")
                else:
                    confirmations = 0
            report["trim_deg"] = np.degrees(trim).tolist()
            report["final_pico"] = light._exchange("OFF")
            if args.correct and report["passed"]:
                candidate = {
                    "schema": "laser_turret.pointing_trim/v1",
                    "trim_deg": report["trim_deg"],
                    "accepted": False,
                    "calibration_run": str(output),
                    "reason": "requires independent position checks before demo use",
                }
                (output / "candidate_trim.json").write_text(json.dumps(candidate, indent=2) + "\n")
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print("RESULT", str(output), report.get("passed"), report.get("error"), flush=True)


if __name__ == "__main__":
    main()
