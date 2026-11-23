"""Checkerboard camera-intrinsic calibration with explicit acceptance gates."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class CalibrationThresholds:
    min_views: int = 18
    max_rms_error_px: float = 0.75
    min_centroid_span_x: float = 0.35
    min_centroid_span_y: float = 0.25
    min_scale_ratio: float = 1.40
    min_normal_spread_deg: float = 18.0

    def __post_init__(self) -> None:
        if self.min_views < 3:
            raise ValueError("min_views must be at least three")
        if self.max_rms_error_px <= 0.0:
            raise ValueError("maximum RMS error must be positive")
        if self.min_scale_ratio < 1.0:
            raise ValueError("minimum scale ratio must be at least one")


def calibrate_checkerboard(
    image_points: list[Any],
    image_size: tuple[int, int],
    *,
    inner_corners: tuple[int, int] = (9, 6),
    square_size_m: float = 0.020,
    thresholds: CalibrationThresholds | None = None,
) -> dict[str, object]:
    """Calibrate a pinhole camera and report whether diversity/error gates pass."""

    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise RuntimeError("camera calibration requires the vision extra") from error
    thresholds = thresholds or CalibrationThresholds()
    width, height = image_size
    columns, rows = inner_corners
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if columns < 2 or rows < 2 or square_size_m <= 0.0:
        raise ValueError("checkerboard geometry must be positive")
    expected_corners = columns * rows
    normalized_points = []
    for points in image_points:
        array = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        if len(array) != expected_corners:
            raise ValueError(f"each view must contain {expected_corners} corners")
        normalized_points.append(array)
    if len(normalized_points) < 3:
        raise ValueError("at least three detected views are required to calibrate")

    object_template = np.zeros((expected_corners, 3), dtype=np.float32)
    object_template[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2) * square_size_m
    object_points = [object_template.copy() for _ in normalized_points]
    rms, matrix, distortion, rotation_vectors, translation_vectors = cv2.calibrateCamera(
        object_points,
        normalized_points,
        (width, height),
        None,
        None,
    )

    per_view_errors = []
    centroids = []
    area_fractions = []
    normals = []
    for object_view, image_view, rotation, translation in zip(
        object_points,
        normalized_points,
        rotation_vectors,
        translation_vectors,
        strict=True,
    ):
        projected, _ = cv2.projectPoints(object_view, rotation, translation, matrix, distortion)
        residual = image_view.reshape(-1, 2) - projected.reshape(-1, 2)
        per_view_errors.append(float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))))
        flat = image_view.reshape(-1, 2)
        centroids.append(flat.mean(axis=0))
        bounds = np.ptp(flat, axis=0)
        area_fractions.append(float(bounds[0] * bounds[1] / (width * height)))
        rotation_matrix, _ = cv2.Rodrigues(rotation)
        normals.append(rotation_matrix[:, 2])

    centroid_array = np.asarray(centroids)
    centroid_span_x = float(np.ptp(centroid_array[:, 0]) / width)
    centroid_span_y = float(np.ptp(centroid_array[:, 1]) / height)
    positive_areas = [area for area in area_fractions if area > 1e-9]
    scale_ratio = max(positive_areas) / min(positive_areas) if positive_areas else 1.0
    normal_spread_deg = 0.0
    for index, first in enumerate(normals):
        for second in normals[index + 1 :]:
            cosine = float(np.clip(np.dot(first, second), -1.0, 1.0))
            normal_spread_deg = max(normal_spread_deg, math.degrees(math.acos(cosine)))

    failures = []
    checks = (
        (len(normalized_points) >= thresholds.min_views, "insufficient_views"),
        (float(rms) <= thresholds.max_rms_error_px, "reprojection_error_too_high"),
        (centroid_span_x >= thresholds.min_centroid_span_x, "horizontal_coverage_too_small"),
        (centroid_span_y >= thresholds.min_centroid_span_y, "vertical_coverage_too_small"),
        (scale_ratio >= thresholds.min_scale_ratio, "distance_variation_too_small"),
        (normal_spread_deg >= thresholds.min_normal_spread_deg, "pose_diversity_too_small"),
    )
    failures.extend(name for passed, name in checks if not passed)
    return {
        "schema_version": 1,
        "measured": not failures,
        "source": "C920 checkerboard calibration",
        "image_size": [width, height],
        "camera_matrix": [[float(value) for value in row] for row in matrix],
        "distortion": [float(value) for value in distortion.reshape(-1)],
        "rms_reprojection_error_px": float(rms),
        "mean_view_error_px": sum(per_view_errors) / len(per_view_errors),
        "max_view_error_px": max(per_view_errors),
        "per_view_errors_px": per_view_errors,
        "views": len(normalized_points),
        "board": {
            "inner_corners": [columns, rows],
            "square_size_m": square_size_m,
        },
        "coverage": {
            "centroid_span_x_fraction": centroid_span_x,
            "centroid_span_y_fraction": centroid_span_y,
            "board_area_scale_ratio": scale_ratio,
            "normal_spread_deg": normal_spread_deg,
        },
        "thresholds": asdict(thresholds),
        "quality_failures": failures,
    }
