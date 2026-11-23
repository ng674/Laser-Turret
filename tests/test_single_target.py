import unittest

from laser_turret.tracking.single_target import BoundingBox, SingleTargetEstimator


class BoundingBoxTests(unittest.TestCase):
    def test_center_and_xywh(self) -> None:
        bbox = BoundingBox(10.0, 20.0, 30.0, 40.0)
        self.assertEqual(bbox.center, (25.0, 40.0))
        self.assertEqual(bbox.as_xywh(), (10.0, 20.0, 30.0, 40.0))

    def test_rejects_empty_box(self) -> None:
        with self.assertRaises(ValueError):
            BoundingBox(0.0, 0.0, 0.0, 10.0)


class SingleTargetEstimatorTests(unittest.TestCase):
    def test_tracks_motion_and_marks_a_miss(self) -> None:
        estimator = SingleTargetEstimator("bottle", process_variance=1.0)
        initial = estimator.initialize(BoundingBox(0.0, 0.0, 10.0, 10.0), 0.0, 0)
        self.assertEqual(initial.state, "initialized")
        self.assertEqual((initial.filtered_x, initial.filtered_y), (5.0, 5.0))
        self.assertEqual((initial.aim_x, initial.aim_y), (5.0, 5.0))

        for frame_id in range(1, 8):
            sample = estimator.update(
                BoundingBox(float(frame_id * 2), 0.0, 10.0, 10.0),
                frame_id * 0.1,
                frame_id,
                processing_latency_ms=4.5,
            )
        self.assertEqual(sample.state, "tracking")
        self.assertGreater(sample.velocity_x_px_s, 0.0)
        self.assertEqual(sample.processing_latency_ms, 4.5)
        self.assertEqual(sample.aim_x, sample.measured_x)

        lost = estimator.miss(0.8, 8)
        self.assertEqual(lost.state, "lost")
        self.assertIsNone(lost.bbox)
        self.assertIsNone(lost.aim_x)
        self.assertEqual(lost.misses, 1)

    def test_requires_initialization_and_monotonic_time(self) -> None:
        estimator = SingleTargetEstimator("bottle")
        with self.assertRaises(RuntimeError):
            estimator.miss(0.0, 0)
        estimator.initialize(BoundingBox(0.0, 0.0, 10.0, 10.0), 1.0, 1)
        with self.assertRaises(ValueError):
            estimator.update(BoundingBox(1.0, 0.0, 10.0, 10.0), 0.9, 2)


if __name__ == "__main__":
    unittest.main()
