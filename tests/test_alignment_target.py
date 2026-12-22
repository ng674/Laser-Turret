"""Synthetic metric target pose and ray intersections; no physical devices."""

import unittest
from dataclasses import replace

import cv2
import numpy as np

from laser_turret.calibration.alignment_target import fit_rectangular_target, pixel_on_target
from laser_turret.integration.vision_sim import CameraIntrinsics


class AlignmentTargetTests(unittest.TestCase):
    def setUp(self):
        self.intrinsics = replace(
            CameraIntrinsics.from_horizontal_fov(640, 360, 66.6),
            distortion=(0.04, -0.10, 0.001, -0.001, 0.05),
        )
        self.distortion = np.asarray(self.intrinsics.distortion)
        self.matrix = np.array(
            [
                [self.intrinsics.fx_px, 0, self.intrinsics.cx_px],
                [0, self.intrinsics.fy_px, self.intrinsics.cy_px],
                [0, 0, 1.0],
            ]
        )
        self.width, self.height = 0.44, 0.335
        self.rvec = np.array([0.13, -0.08, 0.03])
        self.rotation = cv2.Rodrigues(self.rvec)[0]
        self.translation = np.array([-0.22, -0.17, 1.2])
        self.object = np.array(
            [[0, 0, 0], [self.width, 0, 0], [self.width, self.height, 0], [0, self.height, 0]],
            dtype=float,
        )
        self.corners = cv2.projectPoints(
            self.object, self.rvec, self.translation, self.matrix, self.distortion
        )[0].reshape(4, 2)

    def test_recovers_metric_plane_and_internal_point_with_camera_distortion(self):
        pose = fit_rectangular_target(self.corners, self.width, self.height, self.intrinsics)
        np.testing.assert_allclose(pose.rotation_camera_from_target, self.rotation, atol=1e-6)
        np.testing.assert_allclose(pose.translation_camera_m, self.translation, atol=1e-6)
        centre = np.array([[self.width / 2, self.height / 2, 0.0]])
        pixel = cv2.projectPoints(
            centre, self.rvec, self.translation, self.matrix, self.distortion
        )[0].reshape(2)
        np.testing.assert_allclose(
            pixel_on_target(pixel, pose, self.intrinsics),
            self.rotation @ centre[0] + self.translation,
            atol=1e-6,
        )
        self.assertLess(pose.reprojection_rms_px, 1e-6)

    def test_rejects_bad_order_clipped_corners_invalid_dimensions_and_outside_rays(self):
        for corners in (
            self.corners[[0, 2, 1, 3]],
            np.full((4, 2), np.nan),
            np.array([[0, 0], [100, 0], [100, 100], [0, 100]]),
        ):
            with self.assertRaises(ValueError):
                fit_rectangular_target(corners, self.width, self.height, self.intrinsics)
        for width in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                fit_rectangular_target(self.corners, width, self.height, self.intrinsics)
        pose = fit_rectangular_target(self.corners, self.width, self.height, self.intrinsics)
        with self.assertRaisesRegex(ValueError, "outside"):
            pixel_on_target([5, 5], pose, self.intrinsics)
