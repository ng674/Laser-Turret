import math
import unittest

import numpy as np

from laser_turret.integration.vision_sim import CameraIntrinsics
from laser_turret.turret.geometry import CameraGeometry, CameraMount, project_travel_outline


class TravelOutlineTests(unittest.TestCase):
    def test_corners_match_projected_joint_bounds_and_reject_bad_range(self):
        intrinsics = CameraIntrinsics.from_horizontal_fov(640, 360, 70.4)
        geometry = CameraGeometry(intrinsics, CameraMount())
        limits = ((-0.2, 0.2), (-0.1, 0.1))
        points = project_travel_outline(geometry, limits, 0.46)
        self.assertEqual(len(points), 48)
        for index, joint in zip(
            (0, 12, 24, 36), ((-0.2, -0.1), (0.2, -0.1), (0.2, 0.1), (-0.2, 0.1))
        ):
            np.testing.assert_allclose(points[index], geometry.project_beam(*joint, 0.46))
        self.assertLess(points[0][0], points[12][0])
        self.assertGreater(points[12][1], points[24][1])
        for distance in (0, -1, math.nan, math.inf):
            self.assertEqual(project_travel_outline(geometry, limits, distance), [])
