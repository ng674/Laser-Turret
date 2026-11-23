from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from laser_turret.control import BoundedPID, ControlMode, bearing_from_degrees
from laser_turret.simulation.mujoco_plant import MujocoPlant

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE = ROOT / "simulation" / "fixtures" / "servo_sweep.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the simulation-only V8 servo sweep.")
    parser.add_argument("--fixture", type=Path, default=DEFAULT_FIXTURE)
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="open MuJoCo's viewer and keep it open after the scripted sweep",
    )
    parser.add_argument("--video", type=Path, help="write a 640x480 MP4 overview")
    parser.add_argument("--render-fps", type=float, default=30.0)
    return parser


def run(*, fixture: Path, viewer: bool, video: Path | None, render_fps: float) -> int:
    if render_fps <= 0.0:
        raise ValueError("render_fps must be positive")
    configuration = json.loads(fixture.read_text(encoding="utf-8"))
    dt = float(configuration["dt_s"])
    plant = MujocoPlant()
    controller = BoundedPID()
    controller.set_mode(ControlMode.ACTIVE)
    passive_viewer: Any | None = None
    renderer: Any | None = None
    video_writer: Any | None = None
    overview_camera: Any | None = None
    next_frame_s = 0.0
    if viewer:
        import mujoco.viewer

        passive_viewer = mujoco.viewer.launch_passive(plant.model, plant.data)
    if video is not None:
        try:
            import cv2
            import mujoco
        except ImportError as error:
            raise RuntimeError("MP4 output requires the vision and simulation extras") from error
        video.parent.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(plant.model, height=480, width=640)
        overview_camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(overview_camera)
        overview_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        overview_camera.lookat[:] = [0.05, 0.0, 0.08]
        overview_camera.distance = 0.5
        overview_camera.azimuth = 45.0
        overview_camera.elevation = -25.0
        video_writer = cv2.VideoWriter(
            str(video), cv2.VideoWriter_fourcc(*"mp4v"), render_fps, (640, 480)
        )
        if not video_writer.isOpened():
            renderer.close()
            raise RuntimeError(f"could not open MP4 writer: {video}")
    maximum_error_rad = 0.0
    try:
        for segment in configuration["segments"]:
            steps = round(float(segment["duration_s"]) / dt)
            for _ in range(steps):
                now = plant.time_s
                bearing = bearing_from_degrees(
                    timestamp_s=now,
                    pan_deg=float(segment["pan_deg"]),
                    tilt_deg=float(segment["tilt_deg"]),
                )
                measured_pan, measured_tilt = plant.measure()
                command = controller.update(bearing, measured_pan, measured_tilt, now)
                state = plant.step(command, dt)
                maximum_error_rad = max(
                    maximum_error_rad,
                    abs(bearing.pan_rad - state.pan_rad),
                    abs(bearing.tilt_rad - state.tilt_rad),
                )
                if passive_viewer is not None:
                    passive_viewer.sync()
                    time.sleep(dt)
                if renderer is not None and plant.time_s + 1e-12 >= next_frame_s:
                    renderer.update_scene(plant.data, camera=overview_camera)
                    frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                    cv2.putText(
                        frame,
                        f"pan {math.degrees(state.pan_rad):+.1f} deg  "
                        f"tilt {math.degrees(state.tilt_rad):+.1f} deg",
                        (18, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 255),
                        2,
                    )
                    video_writer.write(frame)
                    next_frame_s += 1.0 / render_fps
            print(
                f"target=({segment['pan_deg']:+.1f}, {segment['tilt_deg']:+.1f}) deg "
                f"state=({math.degrees(state.pan_rad):+.2f}, "
                f"{math.degrees(state.tilt_rad):+.2f}) deg"
            )
        if passive_viewer is not None:
            print("servo sweep complete; close the MuJoCo window to exit")
            while passive_viewer.is_running():
                passive_viewer.sync()
                time.sleep(0.02)
    finally:
        if passive_viewer is not None:
            passive_viewer.close()
        if video_writer is not None:
            video_writer.release()
        if renderer is not None:
            renderer.close()
    print(
        f"completed {plant.time_s:.2f} simulated seconds; max transient error "
        f"{math.degrees(maximum_error_rad):.2f} deg"
    )
    if video is not None:
        print(f"saved video: {video}")
    return 0


def main() -> int:
    args = build_parser().parse_args()
    return run(
        fixture=args.fixture,
        viewer=args.viewer,
        video=args.video,
        render_fps=args.render_fps,
    )


if __name__ == "__main__":
    raise SystemExit(main())
