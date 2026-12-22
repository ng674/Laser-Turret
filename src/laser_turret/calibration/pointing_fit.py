"""Fit a camera pose from measured 3D beam points and observed servo bearings."""

from __future__ import annotations

import math

import cv2
import numpy as np


def fit_pointing_pose(points_camera_m, joint_angles_rad, *, max_error_deg=0.25):
    if not math.isfinite(max_error_deg) or max_error_deg <= 0:
        raise ValueError("pointing error threshold must be positive and finite")
    points = np.asarray(points_camera_m, dtype=float)
    angles = np.asarray(joint_angles_rad, dtype=float)
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or len(points) < 9
        or angles.shape != (len(points), 2)
    ):
        raise ValueError("need at least nine paired camera points and pan/tilt readings")
    if not np.isfinite(points).all() or not np.isfinite(angles).all() or np.any(points[:, 2] <= 0):
        raise ValueError("alignment observations must be finite and in front of camera")
    if np.any(np.ptp(angles, axis=0) < math.radians(4)):
        raise ValueError("alignment needs at least 4 degrees of variation on each axis")
    pan, tilt = angles[:, 0], angles[:, 1]
    directions = np.column_stack(
        [np.cos(pan) * np.cos(tilt), np.sin(pan) * np.cos(tilt), np.sin(tilt)]
    )
    if np.any(directions[:, 0] <= 0.5):
        raise ValueError("alignment outside forward working sector")
    virtual = np.column_stack(
        [directions[:, 1] / directions[:, 0], -directions[:, 2] / directions[:, 0]]
    )
    solved = cv2.solvePnPGeneric(points, virtual, np.eye(3), None, flags=cv2.SOLVEPNP_SQPNP)
    candidates = []
    basis = np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]], dtype=float)
    for r, t in zip(solved[1], solved[2]):
        r, t = cv2.solvePnPRefineLM(points, virtual, np.eye(3), None, r.copy(), t.copy())
        rotation = cv2.Rodrigues(r)[0]
        translation = t.reshape(3)
        located = (rotation @ points.T).T + translation
        if np.any(located[:, 2] <= 0):
            continue
        normalized = located / np.linalg.norm(located, axis=1)[:, None]
        expected = np.column_stack([directions[:, 1], -directions[:, 2], directions[:, 0]])
        errors = np.degrees(np.arccos(np.clip(np.sum(normalized * expected, axis=1), -1, 1)))
        rms = float(np.sqrt(np.mean(errors**2)))
        offset = basis.T @ translation
        forward = basis.T @ rotation[:, 2]
        right = basis.T @ rotation[:, 0]
        yaw = math.atan2(forward[1], forward[0])
        pitch = math.atan2(forward[2], math.hypot(forward[0], forward[1]))
        nominal_right = np.array([-math.sin(yaw), math.cos(yaw), 0])
        nominal_up = np.array(
            [-math.cos(yaw) * math.sin(pitch), -math.sin(yaw) * math.sin(pitch), math.cos(pitch)]
        )
        roll = math.atan2(float(right @ nominal_up), float(right @ nominal_right))
        candidates.append(
            {
                "camera_offset_m": offset.tolist(),
                "camera_yaw_deg": math.degrees(yaw),
                "camera_pitch_deg": math.degrees(pitch),
                "camera_roll_deg": math.degrees(roll),
                "rms_pointing_error_deg": rms,
                "max_pointing_error_deg": float(errors.max()),
                "samples": len(points),
            }
        )
    if not candidates:
        raise ValueError("no forward pointing fit")
    best = min(candidates, key=lambda c: c["rms_pointing_error_deg"])
    if (
        best["rms_pointing_error_deg"] > max_error_deg
        or best["max_pointing_error_deg"] > 2 * max_error_deg
    ):
        raise ValueError("observed pointing errors exceed alignment acceptance limits")
    if (
        np.linalg.norm(best["camera_offset_m"]) > 0.5
        or abs(best["camera_yaw_deg"]) > 45
        or abs(best["camera_pitch_deg"]) > 45
        or abs(best["camera_roll_deg"]) > 20
    ):
        raise ValueError("fitted pose outside the supported physical setup")
    return best
