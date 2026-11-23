import importlib.util
import math
import unittest

from laser_turret.calibration import CalibrationThresholds, calibrate_checkerboard

VISION_AVAILABLE = (
    importlib.util.find_spec("cv2") is not None and importlib.util.find_spec("numpy") is not None
)


@unittest.skipUnless(VISION_AVAILABLE, "OpenCV and NumPy are optional vision dependencies")
class CameraIntrinsicsTests(unittest.TestCase):
    def synthetic_views(self, count: int = 24):
        import cv2
        import numpy as np

        columns, rows = 9, 6
        object_points = np.zeros((columns * rows, 3), dtype=np.float32)
        object_points[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * 0.020
        matrix = np.asarray([[900.0, 0.0, 640.0], [0.0, 880.0, 360.0], [0.0, 0.0, 1.0]])
        distortion = np.asarray([-0.05, 0.015, 0.001, -0.001, 0.0])
        rng = np.random.default_rng(530)
        views = []
        for index in range(count):
            phase = 2.0 * math.pi * index / count
            rotation = np.asarray(
                [
                    0.30 * math.sin(phase),
                    0.36 * math.cos(phase * 1.3),
                    0.12 * math.sin(phase * 0.7),
                ]
            )
            translation = np.asarray(
                [
                    -0.18 + 0.36 * ((index % 6) / 5),
                    -0.06 + 0.12 * (((index // 6) % 4) / 3),
                    0.50 + 0.55 * ((index % 5) / 4),
                ]
            )
            projected, _ = cv2.projectPoints(
                object_points, rotation, translation, matrix, distortion
            )
            projected += rng.normal(0.0, 0.06, projected.shape)
            views.append(projected.astype(np.float32))
        return views

    def test_recovers_synthetic_intrinsics_and_passes_diversity_gates(self) -> None:
        result = calibrate_checkerboard(self.synthetic_views(), (1280, 720))
        self.assertTrue(result["measured"], result["quality_failures"])
        self.assertLess(result["rms_reprojection_error_px"], 0.2)
        matrix = result["camera_matrix"]
        self.assertAlmostEqual(matrix[0][0], 900.0, delta=30.0)
        self.assertAlmostEqual(matrix[1][1], 880.0, delta=30.0)
        self.assertAlmostEqual(matrix[0][2], 640.0, delta=20.0)
        self.assertAlmostEqual(matrix[1][2], 360.0, delta=20.0)

    def test_quality_gate_rejects_too_few_views(self) -> None:
        result = calibrate_checkerboard(
            self.synthetic_views(6),
            (1280, 720),
            thresholds=CalibrationThresholds(min_views=18),
        )
        self.assertFalse(result["measured"])
        self.assertIn("insufficient_views", result["quality_failures"])


if __name__ == "__main__":
    unittest.main()
