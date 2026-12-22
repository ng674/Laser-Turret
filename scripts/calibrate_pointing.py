"""Operator-started bounded optical calibration. Default is a camera-only dry check."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from laser_turret.calibration.alignment_target import fit_rectangular_target, pixel_on_target
from laser_turret.calibration.beam_observation import (
    find_red_flash,
    pulse_and_observe,
    register_rectangle,
    require_target_still,
)
from laser_turret.calibration.capture import initial_calibration_frame
from laser_turret.calibration.pointing_fit import fit_pointing_pose
from laser_turret.calibration.pointing_trim import pixel_correction
from laser_turret.simulation.skeet import bearing_of
from laser_turret.turret.app import build_geometry, build_intrinsics, open_camera
from laser_turret.turret.config import load_live_config
from laser_turret.turret.geometry import CameraGeometry, CameraMount, load_axis_mappings
from laser_turret.turret.light import PicoLight
from laser_turret.turret.motion import SupervisedJoints
from laser_turret.turret.serial_port import SerialPort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/live_turret.toml"))
    parser.add_argument(
        "--plate", type=Path, default=Path("runs/hardware_checks/alignment_plate_pose.json")
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="explicit operator request for the bounded calibration scan",
    )
    parser.add_argument("--servo-port")
    parser.add_argument("--pico-port")
    parser.add_argument("--pulse-ms", type=int, default=100, choices=range(1, 101))
    parser.add_argument(
        "--output", type=Path, default=Path("runs/hardware_checks/pointing_alignment.json")
    )
    parser.add_argument("--centre-from-plane", action="store_true")
    parser.add_argument("--initial-trim", type=Path)
    parser.add_argument("--grid-step-deg", type=float, default=3.0)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.grid_step_deg) or not 2.5 <= args.grid_step_deg <= 3:
        raise ValueError("grid step must be 2.5 to 3 degrees")
    if args.execute and (
        not args.servo_port or not args.pico_port or args.servo_port == args.pico_port
    ):
        raise ValueError("explicit distinct servo and Pico ports required")
    config = load_live_config(args.config)
    intrinsic_hash = hashlib.sha256(Path(config.camera.intrinsics).read_bytes()).hexdigest()
    data = json.loads(args.plate.read_text())
    if data["intrinsics_sha256"] != intrinsic_hash:
        raise ValueError("plate uses a different intrinsic calibration")
    reference = cv2.imread(data["reference_image"])
    if reference is None:
        raise ValueError("plate reference image is missing")
    intrinsics = build_intrinsics(config)
    report = {
        "mode": "bounded manual optical calibration" if args.execute else "camera-only dry check",
        "intrinsics_sha256": intrinsic_hash,
        "samples": [],
        "hardware_output": bool(args.execute),
        "person_veto": False,
        "scope": "operator-supervised calibration; user requested handheld plate",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources:
        camera = open_camera(config)
        resources.callback(camera.close)
        packet = initial_calibration_frame(camera)
        cv2.imwrite(str(args.output.with_name("dry_current.png")), packet.image)
        quad, registration = register_rectangle(reference, packet.image, data["image_corners_px"])
        pose = fit_rectangular_target(
            quad, data["width_m"], data["height_m"], intrinsics, allow_tracked_outside=True
        )
        baseline_reference = packet.image.copy()
        report.update(registration=registration, plate_pose=pose.to_dict())

        def scene_guard(packet):
            require_target_still(baseline_reference, packet.image, quad)
            # This manually started calibration permits the operator holding the plate.
            # Autonomous tracking/fire-mode person checks remain unchanged.
            if not 0 <= time.monotonic() - packet.received_monotonic_s <= 0.150:
                raise RuntimeError("camera/guard too slow for fresh optical input")

        packet = initial_calibration_frame(camera)
        scene_guard(packet)
        report["dry_ready"] = True
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            "DRY CHECK READY",
            json.dumps(
                {
                    "plate_centre_camera_m": pose.centre_camera_m.tolist(),
                    "registration": registration,
                }
            ),
            flush=True,
        )
        if not args.execute:
            return 0
        pan, tilt = load_axis_mappings(
            Path(config.servos.roles),
            pan_sign=config.servos.pan_sign,
            tilt_sign=config.servos.tilt_sign,
        )
        joints = SupervisedJoints(args.servo_port, config.servos, pan, tilt, 250)
        resources.callback(joints.close)
        pico = SerialPort(args.pico_port, 115200)
        resources.callback(pico.close)
        light = PicoLight(pico, pulse_ms=args.pulse_ms)
        resources.callback(light.off)
        report["pico"] = light.connect()
        start = joints.read()
        if not args.centre_from_plane and max(
            abs(start.pan_rad), abs(start.tilt_rad)
        ) > math.radians(2):
            raise RuntimeError("head is not near saved home")
        centre = np.zeros(2)
        base_geometry = build_geometry(config)
        if args.centre_from_plane:
            point = pose.centre_camera_m
            world = (
                base_geometry.position
                + point[0] * base_geometry.right
                - point[1] * base_geometry.up
                + point[2] * base_geometry.forward
            )
            centre = np.degrees(bearing_of(world))
            if args.initial_trim:
                centre += np.asarray(json.loads(args.initial_trim.read_text())["trim_deg"])
        report["initial_centre_deg"] = centre.tolist()
        report["collect_only"] = args.collect_only
        joints.enable()
        deadline = time.monotonic() + 2
        while not joints.enabled:
            joints.read()
            if time.monotonic() > deadline:
                raise RuntimeError("motor enable unconfirmed")
            time.sleep(0.01)
        waypoints = [
            (0, 0),
            (-3, -3),
            (-3, 0),
            (-3, 3),
            (0, -3),
            (0, 3),
            (3, -3),
            (3, 0),
            (3, 3),
            (1.5, 1.5),
        ]
        try:
            for index, offset in enumerate(waypoints):
                degrees = tuple(centre + np.asarray(offset) * args.grid_step_deg / 3)
                if any(
                    not low <= math.radians(v) <= high
                    for v, (low, high) in zip(degrees, joints.limits)
                ):
                    raise RuntimeError("calibration point outside checked travel")
                light.off()
                goal = tuple(math.radians(v) for v in degrees)
                began = time.monotonic()
                settled = False
                recent = []
                while time.monotonic() - began < 4.0:
                    state = joints.read()
                    joints.command_observed(*goal, time.monotonic())
                    error_rad = max(
                        abs(a - b) for a, b in zip((state.pan_rad, state.tilt_rad), goal)
                    )
                    now = time.monotonic()
                    recent.append((now, state.pan_rad, state.tilt_rad))
                    recent = [sample for sample in recent if now - sample[0] <= 0.4]
                    # Fit uses measured joint angles, so a stable small command offset
                    # does not become an assumed calibration bearing.
                    stable = len(recent) >= 10 and all(
                        max(sample[axis] for sample in recent)
                        - min(sample[axis] for sample in recent)
                        <= math.radians(0.18)
                        for axis in (1, 2)
                    )
                    if now - began >= 1.2 and error_rad <= math.radians(0.75) and stable:
                        settled = True
                        break
                    time.sleep(0.02)
                if not settled:
                    raise RuntimeError(
                        f"calibration pose did not settle: goal={degrees}, "
                        f"actual={tuple(math.degrees(v) for v in (state.pan_rad, state.tilt_rad))}"
                    )

                def guard(packet):
                    joints.hold()
                    scene_guard(packet)

                baseline = []
                for _ in range(4):
                    packet = initial_calibration_frame(camera)
                    guard(packet)
                    baseline.append(packet.image.copy())
                median = np.median(np.stack(baseline), axis=0).astype(np.uint8)
                if report["samples"]:
                    home = report["samples"][0]
                    expected = np.asarray(home["spot"]["pixel"]) + np.array(
                        [
                            intrinsics.fx_px * (state.pan_rad - home["joint_angles_rad"][0]),
                            -intrinsics.fy_px * (state.tilt_rad - home["joint_angles_rad"][1]),
                        ]
                    )
                    if (
                        cv2.pointPolygonTest(
                            quad.astype(np.float32), tuple(float(v) for v in expected), True
                        )
                        < 10
                    ):
                        raise RuntimeError(
                            "next calibration spot could leave the plate; output remains OFF"
                        )
                print(f"CALIBRATION {index + 1}/10 at {degrees} deg", flush=True)
                frames = pulse_and_observe(light, camera.read, guard)
                found = find_red_flash(median, frames, quad)
                if found is None:
                    cv2.imwrite(
                        str(args.output.with_name("flash_not_detected_baseline.png")), median
                    )
                    for number, image in enumerate(frames):
                        cv2.imwrite(
                            str(args.output.with_name(f"flash_not_detected_{number}.png")), image
                        )
                    raise RuntimeError(
                        "camera could not confidently locate the brief spot; output is OFF"
                    )
                state = joints.read()
                sample = {
                    "joint_angles_rad": [state.pan_rad, state.tilt_rad],
                    "point_camera_m": pixel_on_target(found["pixel"], pose, intrinsics).tolist(),
                    "spot": found,
                    "state": asdict(state),
                }
                report["samples"].append(sample)
                args.output.write_text(json.dumps(report, indent=2) + "\n")
                print("SPOT", json.dumps(sample), flush=True)
                if index == 0 and args.centre_from_plane:
                    target = np.asarray(quad).mean(axis=0)
                    move = pixel_correction(
                        base_geometry,
                        (state.pan_rad, state.tilt_rad),
                        float(np.linalg.norm(world)),
                        target,
                        found["pixel"],
                    )
                    centre += np.degrees(move)
                    report["recentered_centre_deg"] = centre.tolist()
            if args.collect_only:
                report["collection_complete"] = True
                return 0
            fit = fit_pointing_pose(
                [s["point_camera_m"] for s in report["samples"][:9]],
                [s["joint_angles_rad"] for s in report["samples"][:9]],
            )
            report["fit"] = fit
            fitted_geometry = CameraGeometry(
                intrinsics,
                CameraMount(
                    tuple(fit["camera_offset_m"]),
                    math.radians(fit["camera_yaw_deg"]),
                    math.radians(fit["camera_pitch_deg"]),
                    math.radians(fit["camera_roll_deg"]),
                ),
            )
            independent = report["samples"][9]
            point = np.asarray(independent["point_camera_m"])
            world = (
                fitted_geometry.position
                + point[0] * fitted_geometry.right
                - point[1] * fitted_geometry.up
                + point[2] * fitted_geometry.forward
            )
            measured = np.array(
                [
                    math.atan2(world[1], world[0]),
                    math.atan2(world[2], math.hypot(world[0], world[1])),
                ]
            )
            error = float(
                np.linalg.norm(np.degrees(measured - np.asarray(independent["joint_angles_rad"])))
            )
            report["independent_error_deg"] = error
            if error > 0.4:
                raise RuntimeError("independent pointing check failed; candidate remains disabled")
            # Preserve a separate candidate config. It is not released until the independent
            # sample and a physical follow check are reviewed.
            text = args.config.read_text()
            for key in ("camera_offset_m", "camera_yaw_deg", "camera_pitch_deg"):
                value = json.dumps(fit[key])
                text = re.sub(
                    r"^" + key + r"\s*=.*$", key + " = " + value, text, flags=re.MULTILINE
                )
            if "camera_roll_deg" not in text:
                text = text.replace(
                    "[geometry]", "[geometry]\ncamera_roll_deg = " + str(fit["camera_roll_deg"])
                )
            else:
                text = re.sub(
                    r"^camera_roll_deg\s*=.*$",
                    "camera_roll_deg = " + str(fit["camera_roll_deg"]),
                    text,
                    flags=re.MULTILINE,
                )
            candidate = Path("runs/hardware_checks/live_turret_alignment_candidate.toml")
            candidate.write_text(text)
            report["candidate_config"] = str(candidate)
            report["passed_collection"] = True
        finally:
            light.off()
            # Return home while keeping the independent lease fresh.
            try:
                if joints.enabled:
                    began = time.monotonic()
                    while time.monotonic() - began < 1.2:
                        joints.read()
                        joints.command_observed(0, 0, time.monotonic())
                        time.sleep(0.02)
            except Exception as error:  # noqa: BLE001 -- cleanup must preserve primary fault and report
                report["return_home_error"] = str(error)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
