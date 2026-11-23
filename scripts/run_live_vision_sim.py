from __future__ import annotations

import sys
from pathlib import Path

from laser_turret.control import ControlMode
from laser_turret.detection.live_tracker import build_parser as build_camera_parser
from laser_turret.detection.live_tracker import run as run_camera
from laser_turret.integration import CameraIntrinsics, VisionSimulationFollower
from laser_turret.simulation import MujocoPlant
from laser_turret.tracking.single_target import SingleTargetSample


def main() -> int:
    parser = build_camera_parser()
    parser.description = "Track an approved live object and drive the MuJoCo twin."
    parser.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help="measured C920 intrinsics JSON for the requested capture resolution",
    )
    args = parser.parse_args()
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

    try:
        import mujoco.viewer
    except ImportError as error:
        raise RuntimeError("live simulation requires the simulation extra") from error
    if "mjpython" not in Path(sys.argv[0]).name and sys.platform == "darwin":
        print("macOS note: launch this script with .venv/bin/mjpython")

    plant = MujocoPlant()
    follower = VisionSimulationFollower(plant, intrinsics)
    follower.set_mode(ControlMode.ACTIVE)
    viewer = mujoco.viewer.launch_passive(plant.model, plant.data)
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
        if viewer.is_running():
            viewer.sync()

    try:
        return run_camera(args, sample_sink=accept_sample)
    finally:
        viewer.close()


if __name__ == "__main__":
    raise SystemExit(main())
