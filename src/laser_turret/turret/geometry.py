"""Camera-to-turret geometry and joint/encoder mapping for the live turret.

Turret frame (same as the simulator): origin at the intersection of the pan
axis line and tilt shaft line (not the side horn face), ``x`` along
the home direction, ``y`` to the right, ``z`` up. Pan is positive to the right,
tilt positive up. The camera is fixed beside the turret; its offset and
orientation must be measured. Until then the values in config/live_turret.toml
are provisional and aiming error grows with the offset/range ratio (parallax).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..integration.vision_sim import CameraIntrinsics
from ..simulation.skeet import SensorConfig, aim_direction, spherical_covariance
from ..tracking.single_target import BoundingBox

STEPS_PER_REVOLUTION = 4096


@dataclass(frozen=True, slots=True)
class CameraMount:
    """Camera pose in the turret frame (provisional until measured)."""

    offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_rad: float = 0.0
    """Optical-axis pan relative to turret home (positive right)."""
    pitch_rad: float = 0.0
    roll_rad: float = 0.0
    """Optical-axis tilt relative to turret home (positive up)."""


@dataclass(frozen=True, slots=True)
class LocatedTarget:
    point_m: np.ndarray
    covariance: np.ndarray
    range_m: float


class CameraGeometry:
    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        mount: CameraMount,
        *,
        pixel_noise_px: float = 2.0,
        size_noise_px: float = 1.5,
    ) -> None:
        self.intrinsics = intrinsics
        self.mount = mount
        self.position = np.asarray(mount.offset_m, dtype=float)
        self.forward = aim_direction(mount.yaw_rad, mount.pitch_rad)
        self.right = aim_direction(mount.yaw_rad + math.pi / 2.0, 0.0)
        self.up = aim_direction(mount.yaw_rad, mount.pitch_rad + math.pi / 2.0)
        right, up = self.right.copy(), self.up.copy()
        self.right = math.cos(mount.roll_rad) * right + math.sin(mount.roll_rad) * up
        self.up = -math.sin(mount.roll_rad) * right + math.cos(mount.roll_rad) * up
        self.pixel_noise_px = pixel_noise_px
        self.size_noise_px = size_noise_px

    def _undistort(self, x_px: float, y_px: float) -> tuple[float, float]:
        intrinsics = self.intrinsics
        if not intrinsics.distortion or all(abs(v) <= 1e-15 for v in intrinsics.distortion):
            return x_px, y_px
        import cv2

        matrix = np.array(
            [
                [intrinsics.fx_px, 0.0, intrinsics.cx_px],
                [0.0, intrinsics.fy_px, intrinsics.cy_px],
                [0.0, 0.0, 1.0],
            ]
        )
        corrected = cv2.undistortPoints(
            np.array([[[x_px, y_px]]], dtype=float),
            matrix,
            np.asarray(intrinsics.distortion, dtype=float),
            P=matrix,
        )
        return float(corrected[0, 0, 0]), float(corrected[0, 0, 1])

    def ray(self, x_px: float, y_px: float) -> np.ndarray:
        """Unnormalized turret-frame ray with unit depth along the optical axis."""

        x_px, y_px = self._undistort(x_px, y_px)
        intrinsics = self.intrinsics
        xn = (x_px - intrinsics.cx_px) / intrinsics.fx_px
        yn = (y_px - intrinsics.cy_px) / intrinsics.fy_px
        return self.forward + xn * self.right - yn * self.up

    def locate(self, box: BoundingBox, diameter_m: float) -> LocatedTarget:
        """3D position from the box centre (bearing) and its size (depth)."""

        apparent_px = max(min(box.width, box.height), 1.0)
        depth_m = self.intrinsics.fx_px * diameter_m / apparent_px
        x_px, y_px = box.center
        point = self.position + depth_m * self.ray(x_px, y_px)
        range_m = float(np.linalg.norm(point))
        noise = SensorConfig(
            bearing_noise_rad=self.pixel_noise_px / self.intrinsics.fx_px,
            range_noise_fraction=self.size_noise_px / apparent_px,
        )
        return LocatedTarget(point, spherical_covariance(point, noise), range_m)

    def project(self, point_m: np.ndarray) -> tuple[float, float] | None:
        """Pixel where a turret-frame point appears (distortion ignored), or None."""

        relative = np.asarray(point_m, dtype=float) - self.position
        depth = float(relative @ self.forward)
        if depth <= 1e-6:
            return None
        intrinsics = self.intrinsics
        x_px = intrinsics.fx_px * float(relative @ self.right) / depth + intrinsics.cx_px
        y_px = -intrinsics.fy_px * float(relative @ self.up) / depth + intrinsics.cy_px
        return x_px, y_px

    def project_beam(
        self, pan_rad: float, tilt_rad: float, range_m: float
    ) -> tuple[float, float] | None:
        """Pixel where the beam reaches ``range_m`` from the turret."""

        return self.project(range_m * aim_direction(pan_rad, tilt_rad))


@dataclass(frozen=True, slots=True)
class AxisMapping:
    """Joint angle about home <-> ST3215 encoder steps, clamped to the envelope."""

    servo_id: int
    home_steps: int
    min_steps: int
    max_steps: int
    sign: int = 1
    """+1 if increasing steps moves pan right / tilt up; verify on the hardware."""

    def __post_init__(self) -> None:
        if not 1 <= self.servo_id <= 253:
            raise ValueError("servo id must be 1-253")
        if not 0 <= self.min_steps < self.home_steps < self.max_steps < STEPS_PER_REVOLUTION:
            raise ValueError("need 0 <= min_steps < home_steps < max_steps < 4096")
        if self.sign not in (1, -1):
            raise ValueError("sign must be +1 or -1")

    def to_steps(self, angle_rad: float) -> int:
        if not math.isfinite(angle_rad):
            raise ValueError("joint command must be finite")
        raw = self.home_steps + self.sign * angle_rad * STEPS_PER_REVOLUTION / (2.0 * math.pi)
        return int(min(max(round(raw), self.min_steps), self.max_steps))

    def to_rad(self, steps: int) -> float:
        return self.sign * (steps - self.home_steps) * 2.0 * math.pi / STEPS_PER_REVOLUTION

    @property
    def limits_rad(self) -> tuple[float, float]:
        ends = sorted((self.to_rad(self.min_steps), self.to_rad(self.max_steps)))
        return ends[0], ends[1]

    def at_limit(self, steps: int, margin_steps: int = 3) -> bool:
        return steps <= self.min_steps + margin_steps or steps >= self.max_steps - margin_steps

    def speed_steps_s(self, rate_rad_s: float) -> int:
        return round(rate_rad_s * STEPS_PER_REVOLUTION / (2.0 * math.pi))


def load_axis_mappings(
    servo_roles_path: Path, *, pan_sign: int, tilt_sign: int
) -> tuple[AxisMapping, AxisMapping]:
    """Pan and tilt mappings from hardware/bench/servo_roles.json."""

    roles = json.loads(servo_roles_path.read_text(encoding="utf-8"))
    pan = AxisMapping(
        int(roles["pan_id"]),
        int(roles["pan_home_position"]),
        int(roles["mechanically_checked_pan_min"]),
        int(roles["mechanically_checked_pan_max"]),
        pan_sign,
    )
    tilt = AxisMapping(
        int(roles["tilt_id"]),
        int(roles["tilt_home_position"]),
        int(roles["mechanically_checked_tilt_min"]),
        int(roles["mechanically_checked_tilt_max"]),
        tilt_sign,
    )
    if pan.servo_id == tilt.servo_id:
        raise ValueError("pan and tilt servo ids must differ")
    return pan, tilt


def project_travel_outline(geometry, limits, range_m, samples=12):
    """Approximate angular travel boundary on a sphere at the target's estimated range."""
    if not math.isfinite(range_m) or range_m <= 0 or samples < 2:
        return []
    (left, right), (bottom, top) = limits
    corners = [(left, bottom), (right, bottom), (right, top), (left, top)]
    pixels = []
    for index, start in enumerate(corners):
        end = corners[(index + 1) % 4]
        for fraction in np.linspace(0, 1, samples, endpoint=False):
            pan, tilt = (a + fraction * (b - a) for a, b in zip(start, end))
            pixel = geometry.project_beam(pan, tilt, range_m)
            if pixel is None or not all(math.isfinite(v) and abs(v) < 1e6 for v in pixel):
                return []
            pixels.append(pixel)
    return pixels
