"""Metric pose of a stationary rectangular target. Camera geometry only; no I/O."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RectangularTargetPose:
    width_m: float
    height_m: float
    image_corners_px: np.ndarray
    rotation_camera_from_target: np.ndarray
    translation_camera_m: np.ndarray
    reprojection_rms_px: float

    @property
    def centre_camera_m(self):
        return (
            self.rotation_camera_from_target @ np.array([self.width_m / 2, self.height_m / 2, 0.0])
            + self.translation_camera_m
        )

    def to_dict(self):
        return {
            "schema": "laser_turret.rectangular_target/v1",
            "width_m": self.width_m,
            "height_m": self.height_m,
            "image_corners_px": self.image_corners_px.tolist(),
            "rotation_camera_from_target": self.rotation_camera_from_target.tolist(),
            "translation_camera_m": self.translation_camera_m.tolist(),
            "centre_camera_m": self.centre_camera_m.tolist(),
            "reprojection_rms_px": self.reprojection_rms_px,
            "scope": "target plane relative to camera, not camera-to-servo calibration",
        }


def camera_matrix(intrinsics):
    return np.array(
        [
            [intrinsics.fx_px, 0, intrinsics.cx_px],
            [0, intrinsics.fy_px, intrinsics.cy_px],
            [0, 0, 1],
        ],
        dtype=float,
    )


def fit_rectangular_target(
    image_corners_px,
    width_m,
    height_m,
    intrinsics,
    *,
    max_error_px=2.0,
    allow_tracked_outside=False,
):
    import cv2

    if not all(math.isfinite(v) and v > 0 for v in (width_m, height_m, max_error_px)):
        raise ValueError("target dimensions/error threshold must be finite and positive")
    points = np.asarray(image_corners_px, dtype=float)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError(
            "select four finite corners: top-left, top-right, bottom-right, bottom-left"
        )
    if not allow_tracked_outside and (
        np.any(points[:, 0] < 3)
        or np.any(points[:, 0] > intrinsics.width_px - 4)
        or np.any(points[:, 1] < 3)
        or np.any(points[:, 1] > intrinsics.height_px - 4)
    ):
        raise ValueError("leave a visible border around all four target corners")
    edges = np.roll(points, -1, axis=0) - points
    crosses = (
        edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1]
        - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    )
    if not np.all(crosses > 0):
        raise ValueError("corners must form a convex clockwise rectangle in image coordinates")
    area = (
        abs(
            np.sum(
                points[:, 0] * np.roll(points[:, 1], -1) - points[:, 1] * np.roll(points[:, 0], -1)
            )
        )
        / 2
    )
    if area < 0.01 * intrinsics.width_px * intrinsics.height_px:
        raise ValueError("target is too small in the image")
    object_points = np.array(
        [[0, 0, 0], [width_m, 0, 0], [width_m, height_m, 0], [0, height_m, 0]], dtype=float
    )
    matrix = camera_matrix(intrinsics)
    distortion = np.asarray(intrinsics.distortion or (), dtype=float)
    result = cv2.solvePnPGeneric(object_points, points, matrix, distortion, flags=cv2.SOLVEPNP_IPPE)
    candidates = []
    for rotation_vector, translation in zip(result[1], result[2]):
        # IPPE supplies initial poses; noisy near-frontal manual corners need
        # nonlinear refinement before the unchanged reprojection gate is applied.
        try:
            rotation_vector, translation = cv2.solvePnPRefineLM(
                object_points,
                points,
                matrix,
                distortion,
                rotation_vector.copy(),
                translation.copy(),
            )
        except cv2.error:
            continue
        rotation = cv2.Rodrigues(rotation_vector)[0]
        translation = translation.reshape(3)
        located = (rotation @ object_points.T).T + translation
        if not np.isfinite(located).all() or np.any(located[:, 2] <= 0):
            continue
        projected = cv2.projectPoints(
            object_points, rotation_vector, translation, matrix, distortion
        )[0].reshape(4, 2)
        rms = float(np.sqrt(np.mean(np.sum((points - projected) ** 2, axis=1))))
        candidates.append((rms, rotation, translation))
    if not candidates:
        raise ValueError("could not locate a forward-facing target plane")
    error, rotation, translation = min(candidates, key=lambda row: row[0])
    if error > max_error_px:
        raise ValueError(
            f"corner fit error {error:.2f} px; check the selected corners and target dimensions"
        )
    return RectangularTargetPose(width_m, height_m, points, rotation, translation, error)


def pixel_on_target(pixel_px, pose, intrinsics):
    """Intersect an undistorted camera ray with the measured target plane."""
    import cv2

    pixels = np.asarray(pixel_px, dtype=float)
    if pixels.shape != (2,) or not np.isfinite(pixels).all():
        raise ValueError("invalid pixel")
    normalized = cv2.undistortPoints(
        pixels.reshape(1, 1, 2),
        camera_matrix(intrinsics),
        np.asarray(intrinsics.distortion or (), dtype=float),
    ).reshape(2)
    ray = np.array([normalized[0], normalized[1], 1.0])
    normal = pose.rotation_camera_from_target[:, 2]
    denominator = float(normal @ ray)
    if abs(denominator) < 1e-8:
        raise ValueError("ray is parallel to target plane")
    depth = float(normal @ pose.translation_camera_m) / denominator
    if depth <= 0:
        raise ValueError("target plane is behind this ray")
    point = depth * ray
    local = pose.rotation_camera_from_target.T @ (point - pose.translation_camera_m)
    if not (
        -0.001 <= local[0] <= pose.width_m + 0.001 and -0.001 <= local[1] <= pose.height_m + 0.001
    ):
        raise ValueError("pixel lies outside the measured target")
    return point
