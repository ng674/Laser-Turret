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

    def test_two_depth_fit_reserves_independent_points_and_rejects_single_depth(self):
        from laser_turret.calibration.pointing_fit import fit_two_depth_scans

        camera = CameraGeometry(
            CameraIntrinsics.from_horizontal_fov(640, 360, 66.6),
            CameraMount((0.03, -0.13, 0.046), math.radians(2), math.radians(-3)),
        )
        scans = []
        for depth in (1.0, 1.4):
            samples = []
            angles = [(p, t) for p in (-3, 0, 3) for t in (-3, 0, 3)] + [(1.5, 1.5)]
            for pan, tilt in angles:
                pan, tilt = map(math.radians, (pan, tilt))
                ray = np.array(
                    [math.cos(pan) * math.cos(tilt), math.sin(pan) * math.cos(tilt), math.sin(tilt)]
                )
                relative = depth * ray / ray[0] - camera.position
                point = [relative @ camera.right, -relative @ camera.up, relative @ camera.forward]
                samples.append({"point_camera_m": point, "joint_angles_rad": [pan, tilt]})
            scans.append(
                {
                    "collection_complete": True,
                    "intrinsics_sha256": "same",
                    "plate_pose": {"centre_camera_m": [0, 0, depth]},
                    "samples": samples,
                }
            )
        result = fit_two_depth_scans(scans)
        self.assertLess(max(result["independent_errors_deg"]), 1e-4)
        self.assertEqual(result["fit"]["samples"], 18)
        with self.assertRaises(ValueError):
            fit_two_depth_scans([scans[0], scans[0]])
