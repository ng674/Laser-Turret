from __future__ import annotations

import math
from pathlib import Path

from laser_turret.control import ControlMode
from laser_turret.detection.live_tracker import build_parser as build_camera_parser
from laser_turret.detection.live_tracker import run as run_camera
from laser_turret.integration import CameraIntrinsics, VisionSimulationFollower
from laser_turret.simulation import MujocoPlant
from laser_turret.tracking.single_target import SingleTargetSample

SIMULATION_WINDOW_NAME = "Laser Turret - MuJoCo SIMULATION"


def main() -> int:
    parser = build_camera_parser()
    parser.description = "Track an approved live object and drive the MuJoCo twin."
    parser.add_argument(
        "--calibration",
        type=Path,
        help="optional measured C920 intrinsics JSON for the requested capture resolution",
    )
    parser.add_argument(
        "--horizontal-fov-deg",
        type=float,
        default=70.0,
        help="provisional horizontal field of view used when --calibration is omitted",
    )
    args = parser.parse_args()
    if args.calibration is None:
        try:
            intrinsics = CameraIntrinsics.from_horizontal_fov(
                args.width,
                args.height,
                args.horizontal_fov_deg,
                source="provisional C920 simulation mapping",
            )
        except ValueError as error:
            parser.error(str(error))
        print(
            "Using provisional camera field of view for simulation only; "
            "joint directions are meaningful but angles are approximate."
        )
    else:
        try:
            intrinsics = CameraIntrinsics.from_json(args.calibration, require_measured=True)
        except (KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
        if (args.width, args.height) != (intrinsics.width_px, intrinsics.height_px):
            parser.error(
                "capture resolution must match calibration: "
                f"requested {args.width}x{args.height}, calibrated "
                f"{intrinsics.width_px}x{intrinsics.height_px}"
            )

    args.mode_banner = "SIMULATION - no physical actuation"

    try:
        import cv2
        import mujoco
    except ImportError as error:
        raise RuntimeError("live simulation requires the vision and simulation extras") from error

    plant = MujocoPlant()
    follower = VisionSimulationFollower(plant, intrinsics)
    follower.set_mode(ControlMode.ACTIVE)
    renderer = mujoco.Renderer(plant.model, height=480, width=640)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.03, -0.05, 0.08]
    camera.distance = 0.55
    camera.azimuth = 45.0
    camera.elevation = -22.0
    previous_timestamp_s: float | None = None

    def accept_sample(sample: SingleTargetSample) -> None:
        nonlocal previous_timestamp_s
        dt = (
            1.0 / args.fps
            if previous_timestamp_s is None
            else max(0.0, sample.timestamp_s - previous_timestamp_s)
        )
        previous_timestamp_s = sample.timestamp_s
        result = follower.step(sample, dt)
        if result.bearing is not None and result.bearing.valid:
            plant.set_visual_target_from_bearing(result.bearing.pan_rad, result.bearing.tilt_rad)
        renderer.update_scene(plant.data, camera=camera)
        frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        cv2.putText(
            frame,
            f"mode {result.command.mode.value}  source {result.reason}",
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"pan {math.degrees(result.plant.pan_rad):+.1f} deg  "
            f"tilt {math.degrees(result.plant.tilt_rad):+.1f} deg",
            (16, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )
        cv2.imshow(SIMULATION_WINDOW_NAME, frame)

    try:
        return run_camera(args, sample_sink=accept_sample)
    finally:
        renderer.close()


if __name__ == "__main__":
    raise SystemExit(main())
