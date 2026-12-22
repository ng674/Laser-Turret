import math
import unittest

import cv2
import numpy as np

from laser_turret.calibration.beam_observation import find_red_flash
from laser_turret.calibration.pointing_trim import pixel_correction
from laser_turret.integration.vision_sim import CameraIntrinsics
from laser_turret.turret.geometry import CameraGeometry, CameraMount


class PointingTrimTests(unittest.TestCase):
    def setUp(self):
        self.geometry = CameraGeometry(
            CameraIntrinsics.from_horizontal_fov(640, 360, 70.4), CameraMount((0.03, -0.12, 0.04))
        )

    def test_measured_pixel_correction_reduces_error_and_is_bounded(self):
        angles = np.radians([0, 0])
        desired = np.radians([2, -2])
        observed = np.array(self.geometry.project_beam(*angles, 0.46))
        target = np.array(self.geometry.project_beam(*desired, 0.46))
        change = pixel_correction(self.geometry, angles, 0.46, target, observed)
        corrected = np.array(self.geometry.project_beam(*(angles + change), 0.46))
        self.assertLess(np.linalg.norm(target - corrected), 0.1 * np.linalg.norm(target - observed))
        large = pixel_correction(self.geometry, angles, 0.46, target + [500, 500], observed)
        self.assertLessEqual(abs(large).max(), math.radians(3) + 1e-9)

    def test_weak_saturated_apple_spot_needs_transient_evidence(self):
        baseline = np.full((100, 140, 3), [41, 167, 231], dtype=np.uint8)
        flash = baseline.copy()
        cv2.circle(flash, (60, 50), 1, (33, 164, 248), -1)
        quad = np.array([[0, 0], [139, 0], [139, 99], [0, 99]])
        options = {"min_score": 12, "min_red_delta": 10, "min_red_intensity": 240}
        found = find_red_flash(baseline, [baseline, flash, flash, baseline], quad, **options)
        np.testing.assert_allclose(found["pixel"], [60, 50], atol=0.1)
        self.assertIsNone(find_red_flash(baseline, [flash] * 4, quad, **options))
        self.assertIsNone(
            find_red_flash(baseline, [flash, baseline, baseline, baseline], quad, **options)
        )
