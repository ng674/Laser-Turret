from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

from laser_turret.control import ControlMode
from laser_turret.integration import CameraIntrinsics, VisionSimulationFollower
from laser_turret.simulation import MujocoPlant
from laser_turret.tracking.single_target import BoundingBox, SingleTargetSample

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION = ROOT / "simulation" / "fixtures" / "synthetic_camera_intrinsics.json"
DEFAULT_OUTPUT = ROOT / "runs" / "simulation" / "vision_sim_follow.mp4"


@dataclass(frozen=True, slots=True)
class PathPoint:
    x_px: float | None
    y_px: float | None
    state: str = "tracking"


def synthetic_path(time_s: float) -> PathPoint:
    """Deterministic image-space motion followed by a deliberate loss."""

    if time_s < 1.0:
        return PathPoint(640.0, 360.0)
    if time_s < 2.5:
        alpha = (time_s - 1.0) / 1.5
        return PathPoint(640.0 + 360.0 * alpha, 360.0 - 180.0 * alpha)
    if time_s < 4.0:
        alpha = (time_s - 2.5) / 1.5
        return PathPoint(1000.0 - 720.0 * alpha, 180.0 + 380.0 * alpha)
    if time_s < 5.0:
        alpha = time_s - 4.0
        return PathPoint(280.0 + 360.0 * alpha, 560.0 - 200.0 * alpha)
    return PathPoint(None, None, "lost")


def target_sample(frame_id: int, timestamp_s: float, point: PathPoint) -> SingleTargetSample:
    bbox = (
        None
        if point.x_px is None or point.y_px is None
        else BoundingBox(point.x_px - 24.0, point.y_px - 36.0, 48.0, 72.0)
    )
    return SingleTargetSample(
        frame_id=frame_id,
        timestamp_s=timestamp_s,
        target_id=1,
        label="synthetic_calibration_target",
        state=point.state,
        bbox=bbox,
        measured_x=point.x_px,
        measured_y=point.y_px,
        aim_x=point.x_px,
        aim_y=point.y_px,
        filtered_x=point.x_px or 0.0,
        filtered_y=point.y_px or 0.0,
        velocity_x_px_s=0.0,
        velocity_y_px_s=0.0,
        position_variance=0.0,
        misses=1 if point.state == "lost" else 0,
        processing_latency_ms=0.0,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a synthetic tracked-pixel to MuJoCo acceptance demo."
    )
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--duration", type=float, default=5.5)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.fps <= 0.0 or args.duration <= 0.0:
        raise ValueError("fps and duration must be positive")
    try:
        import cv2
        import mujoco
    except ImportError as error:
        raise RuntimeError("the integration demo requires vision and simulation extras") from error

    intrinsics = CameraIntrinsics.from_json(args.calibration, require_measured=False)
    if intrinsics.measured:
        raise ValueError("this acceptance demo requires a synthetic, non-live calibration")
    plant = MujocoPlant()
    follower = VisionSimulationFollower(plant, intrinsics)
    follower.set_mode(ControlMode.ACTIVE)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (640, 480)
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not create video: {args.output}")
    renderer = mujoco.Renderer(plant.model, height=480, width=640)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0.03, -0.05, 0.08]
    camera.distance = 0.55
    camera.azimuth = 45.0
    camera.elevation = -22.0
    dt = 1.0 / args.fps
    squared_errors: list[float] = []
    hold_frames = 0
    total_frames = round(args.duration * args.fps)
    try:
        for frame_id in range(total_frames):
            timestamp_s = frame_id * dt
            point = synthetic_path(timestamp_s)
            result = follower.step(target_sample(frame_id, timestamp_s, point), dt)
            if result.bearing is not None and result.bearing.valid:
                plant.set_visual_target_from_bearing(
                    result.bearing.pan_rad, result.bearing.tilt_rad
                )
                squared_errors.append(
                    (result.bearing.pan_rad - result.plant.pan_rad) ** 2
                    + (result.bearing.tilt_rad - result.plant.tilt_rad) ** 2
                )
            if result.command.mode is ControlMode.HOLD:
                hold_frames += 1
            renderer.update_scene(plant.data, camera=camera)
            frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
            pixel_text = (
                "LOST" if point.x_px is None else f"pixel ({point.x_px:.0f}, {point.y_px:.0f})"
            )
            cv2.putText(
                frame,
                f"{pixel_text}  mode {result.command.mode.value}",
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
            writer.write(frame)
    finally:
        renderer.close()
        writer.release()

    rms_error_deg = math.degrees(math.sqrt(sum(squared_errors) / len(squared_errors)))
    print(f"frames: {total_frames}")
    print(f"tracking RMS combined angular error: {rms_error_deg:.3f} deg")
    print(f"HOLD frames after deliberate loss: {hold_frames}")
    print(f"saved: {args.output}")
    if hold_frames == 0:
        raise RuntimeError("acceptance failure: lost target never entered HOLD")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
