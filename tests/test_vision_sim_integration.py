import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from laser_turret.control import ControlMode
from laser_turret.integration import (
    CameraIntrinsics,
    PinholeBearingAdapter,
    VisionSimulationFollower,
)
from laser_turret.simulation import MujocoPlant, TwoAxisPlant
from laser_turret.tracking.single_target import BoundingBox, SingleTargetSample

MUJOCO_AVAILABLE = importlib.util.find_spec("mujoco") is not None


def sample(
    frame_id: int,
    timestamp_s: float,
    x_px: float | None,
    y_px: float | None,
    *,
    state: str = "tracking",
) -> SingleTargetSample:
    bbox = None if x_px is None or y_px is None else BoundingBox(x_px - 20, y_px - 30, 40, 60)
    return SingleTargetSample(
        frame_id=frame_id,
        timestamp_s=timestamp_s,
        target_id=1,
        label="bottle",
        state=state,
        bbox=bbox,
        measured_x=x_px,
        measured_y=y_px,
        aim_x=x_px,
        aim_y=y_px,
        filtered_x=0.0 if x_px is None else x_px,
        filtered_y=0.0 if y_px is None else y_px,
        velocity_x_px_s=0.0,
        velocity_y_px_s=0.0,
        position_variance=1.0,
        misses=1 if state == "lost" else 0,
        processing_latency_ms=5.0,
    )


class VisionSimulationIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.intrinsics = CameraIntrinsics(
            width_px=1280,
            height_px=720,
            fx_px=900.0,
            fy_px=900.0,
            cx_px=640.0,
            cy_px=360.0,
            measured=False,
            source="synthetic-test-only",
        )

    def test_pixel_directions_match_pan_tilt_contract(self) -> None:
        adapter = PinholeBearingAdapter(self.intrinsics)
        center = adapter.bearing(timestamp_s=0.0, x_px=640.0, y_px=360.0)
        right_up = adapter.bearing(timestamp_s=0.0, x_px=900.0, y_px=160.0)
        left_down = adapter.bearing(timestamp_s=0.0, x_px=300.0, y_px=600.0)
        self.assertAlmostEqual(center.pan_rad, 0.0)
        self.assertAlmostEqual(center.tilt_rad, 0.0)
        self.assertGreater(right_up.pan_rad, 0.0)
        self.assertGreater(right_up.tilt_rad, 0.0)
        self.assertLess(left_down.pan_rad, 0.0)
        self.assertLess(left_down.tilt_rad, 0.0)

    def test_provisional_fov_model_centers_image_and_maps_right_edge(self) -> None:
        intrinsics = CameraIntrinsics.from_horizontal_fov(1280, 720, 70.0)
        self.assertFalse(intrinsics.measured)
        adapter = PinholeBearingAdapter(intrinsics)
        center = adapter.bearing(timestamp_s=0.0, x_px=640.0, y_px=360.0)
        near_right_edge = adapter.bearing(timestamp_s=0.0, x_px=1279.0, y_px=360.0)
        self.assertAlmostEqual(center.pan_rad, 0.0)
        self.assertAlmostEqual(near_right_edge.pan_rad, math.radians(35.0), delta=0.002)

    def test_provisional_fov_model_rejects_invalid_angle(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 1 and 179"):
            CameraIntrinsics.from_horizontal_fov(1280, 720, 180.0)

    def test_out_of_frame_pixel_is_invalid(self) -> None:
        bearing = PinholeBearingAdapter(self.intrinsics).bearing(
            timestamp_s=0.0, x_px=1280.0, y_px=360.0
        )
        self.assertFalse(bearing.valid)

    def test_live_loader_rejects_synthetic_calibration(self) -> None:
        record = {
            "image_size": [1280, 720],
            "camera_matrix": [[900, 0, 640], [0, 900, 360], [0, 0, 1]],
            "distortion": [0, 0, 0, 0, 0],
            "measured": False,
            "source": "synthetic-test-only",
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "intrinsics.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires a measured"):
                CameraIntrinsics.from_json(path)
            loaded = CameraIntrinsics.from_json(path, require_measured=False)
        self.assertFalse(loaded.measured)

    def test_synthetic_track_converges_in_dependency_free_plant(self) -> None:
        plant = TwoAxisPlant()
        follower = VisionSimulationFollower(plant, self.intrinsics)
        follower.set_mode(ControlMode.ACTIVE)
        dt = 1.0 / 30.0
        result = None
        for frame_id in range(120):
            result = follower.step(sample(frame_id, 10.0 + frame_id * dt, 900, 160), dt)
        assert result is not None and result.bearing is not None
        self.assertEqual(result.command.mode, ControlMode.ACTIVE)
        self.assertAlmostEqual(result.plant.pan_rad, result.bearing.pan_rad, delta=0.03)
        self.assertAlmostEqual(result.plant.tilt_rad, result.bearing.tilt_rad, delta=0.03)

    def test_lost_target_enters_hold(self) -> None:
        plant = TwoAxisPlant()
        follower = VisionSimulationFollower(plant, self.intrinsics)
        follower.set_mode(ControlMode.ACTIVE)
        dt = 0.05
        follower.step(sample(0, 0.0, 900, 200), dt)
        result = follower.step(sample(1, 0.05, None, None, state="lost"), dt)
        self.assertEqual(result.command.mode, ControlMode.HOLD)
        self.assertEqual(result.reason, "target_lost")

    def test_repeated_old_sample_becomes_stale(self) -> None:
        plant = TwoAxisPlant()
        follower = VisionSimulationFollower(plant, self.intrinsics)
        follower.set_mode(ControlMode.ACTIVE)
        current = sample(0, 4.0, 900, 200)
        result = follower.step(current, 0.05)
        for _ in range(4):
            result = follower.step(current, 0.05)
        self.assertEqual(result.command.mode, ControlMode.HOLD)
        self.assertEqual(result.reason, "stale_or_invalid")

    @unittest.skipUnless(MUJOCO_AVAILABLE, "MuJoCo is an optional simulation dependency")
    def test_mujoco_head_follows_image_right_and_up(self) -> None:
        plant = MujocoPlant()
        follower = VisionSimulationFollower(plant, self.intrinsics)
        follower.set_mode(ControlMode.ACTIVE)
        dt = 1.0 / 60.0
        result = None
        for frame_id in range(180):
            result = follower.step(sample(frame_id, frame_id * dt, 900, 160), dt)
        assert result is not None and result.bearing is not None
        self.assertGreater(result.plant.pan_rad, 0.0)
        self.assertGreater(result.plant.tilt_rad, 0.0)
        self.assertAlmostEqual(result.plant.pan_rad, result.bearing.pan_rad, delta=0.03)
        self.assertAlmostEqual(result.plant.tilt_rad, result.bearing.tilt_rad, delta=0.03)
        pan_rotation = plant.data.body("pan").xmat.reshape(3, 3)
        tilt_rotation = plant.data.body("tilt").xmat.reshape(3, 3)
        self.assertLess((pan_rotation @ (0.0, -1.0, 0.0))[0], 0.0)
        self.assertGreater((tilt_rotation @ (0.0, -1.0, 0.0))[2], 0.0)


if __name__ == "__main__":
    unittest.main()
