import math
import unittest

import numpy as np

from laser_turret.calibration.pointing_fit import fit_pointing_pose
from laser_turret.integration.vision_sim import CameraIntrinsics
from laser_turret.turret.geometry import CameraGeometry, CameraMount


class PointingFitTests(unittest.TestCase):
    def test_recovers_measured_pose_from_planar_beam_points(self):
        camera = CameraGeometry(
            CameraIntrinsics.from_horizontal_fov(640, 360, 66.6),
            CameraMount(
                (0.0375, -0.125, 0.046), math.radians(3), math.radians(-2), math.radians(1)
            ),
        )
        angles = []
        points = []
        for p in (-3, 0, 3):
            for t in (-3, 0, 3):
                p, t = math.radians(p), math.radians(t)
                d = np.array([math.cos(p) * math.cos(t), math.sin(p) * math.cos(t), math.sin(t)])
                world = d / d[0]
                q = world - camera.position
                points.append([q @ camera.right, -q @ camera.up, q @ camera.forward])
                angles.append([p, t])
        fit = fit_pointing_pose(points, angles)
        np.testing.assert_allclose(fit["camera_offset_m"], camera.position, atol=1e-5)
        self.assertAlmostEqual(fit["camera_yaw_deg"], 3, places=4)
        self.assertAlmostEqual(fit["camera_pitch_deg"], -2, places=4)
        self.assertAlmostEqual(fit["camera_roll_deg"], 1, places=4)
        self.assertLess(fit["rms_pointing_error_deg"], 1e-4)
        with self.assertRaises(ValueError):
            fit_pointing_pose(points, np.zeros((9, 2)))
