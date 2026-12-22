"""Measured local boresight trim, independent of servo homes and learned policies."""

from __future__ import annotations

import math

import numpy as np


def pixel_correction(geometry, angles, distance, target_px, observed_px, max_step_deg=3):
    values = (*angles, distance, *target_px, *observed_px, max_step_deg)
    if not all(math.isfinite(v) for v in values) or distance <= 0 or not 0 < max_step_deg <= 4:
        raise ValueError("invalid optical correction inputs")
    columns = []
    angles = np.asarray(angles, dtype=float)
    for axis in (0, 1):
        delta = np.zeros(2)
        delta[axis] = 1e-4
        plus = geometry.project_beam(*(angles + delta), distance)
        minus = geometry.project_beam(*(angles - delta), distance)
        if plus is None or minus is None:
            raise ValueError("beam behind camera")
        columns.append((np.asarray(plus) - minus) / 2e-4)
    jacobian = np.asarray(columns).T
    if not np.isfinite(jacobian).all() or np.linalg.cond(jacobian) > 20:
        raise ValueError("optical correction is ill-conditioned")
    change = np.linalg.solve(jacobian, np.asarray(target_px) - observed_px)
    limit = math.radians(max_step_deg)
    return change * min(1, limit / max(float(abs(change).max()), 1e-12))
