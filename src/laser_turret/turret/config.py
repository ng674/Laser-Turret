"""Configuration for the live turret (config/live_turret.toml)."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from ..yolo_world import AssociationSettings, DetectorSettings
from .fire_gate import FireGateSettings
from .targets import DEFAULT_DIAMETERS_M

TRACKERS = ("ppo", "pid")
FIRINGS = ("ppo", "rule")


@dataclass(frozen=True, slots=True)
class CameraSettings:
    index: int = 0
    device_name: str = "HD Pro Webcam C920"
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    intrinsics: str = ""
    """Path to a measured calibration JSON; empty uses ``horizontal_fov_deg``."""
    horizontal_fov_deg: float = 70.4
    capture_latency_s: float = 0.03
    """Assumed delay between exposure and the frame reaching the program."""

    def __post_init__(self) -> None:
        if self.index < 0 or self.width < 1 or self.height < 1:
            raise ValueError("camera index/dimensions are invalid")
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("camera fps must be positive and finite")
        if not math.isfinite(self.capture_latency_s) or self.capture_latency_s < 0:
            raise ValueError("capture latency must be nonnegative and finite")
        if not math.isfinite(self.horizontal_fov_deg) or not 0 < self.horizontal_fov_deg < 180:
            raise ValueError("camera FOV must be finite and between 0 and 180 degrees")


@dataclass(frozen=True, slots=True)
class GeometrySettings:
    camera_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    camera_yaw_deg: float = 0.0
    camera_pitch_deg: float = 0.0
    camera_roll_deg: float = 0.0
    measured: bool = False

    def __post_init__(self) -> None:
        if len(self.camera_offset_m) != 3 or not all(
            math.isfinite(v)
            for v in (
                *self.camera_offset_m,
                self.camera_yaw_deg,
                self.camera_pitch_deg,
                self.camera_roll_deg,
            )
        ):
            raise ValueError("camera extrinsics must contain finite coordinates and angles")


@dataclass(frozen=True, slots=True)
class DetectionSettings:
    detector: DetectorSettings = field(default_factory=DetectorSettings)
    association: AssociationSettings = field(default_factory=AssociationSettings)
    target_min_confidence: float = 0.25
    """Score needed to start a new track."""
    veto_min_confidence: float = 0.15
    """Score at which a person/face detection blocks pulses (kept low on purpose)."""
    use_face_cascade: bool = True
    """Also veto OpenCV Haar-cascade faces (cheap second opinion)."""


@dataclass(frozen=True, slots=True)
class ControlSettings:
    policy_dir: str = "models/skeet_ppo"
    tracker: str = "ppo"
    firing: str = "ppo"
    idle_pan_deg: float = 0.0
    idle_tilt_deg: float = 0.0
    """Where the turret rests between tosses (point it at the thrower's release area)."""
    min_loop_hz: float = 15.0
    """Below this loop rate the turret holds: the agents were trained at 30 Hz."""

    def __post_init__(self) -> None:
        if self.tracker not in TRACKERS or self.firing not in FIRINGS:
            raise ValueError(f"tracker must be one of {TRACKERS} and firing one of {FIRINGS}")
        if (
            not all(
                math.isfinite(v) for v in (self.idle_pan_deg, self.idle_tilt_deg, self.min_loop_hz)
            )
            or self.min_loop_hz <= 0
        ):
            raise ValueError("control settings must be finite; minimum loop rate must be positive")


@dataclass(frozen=True, slots=True)
class ServoSettings:
    roles: str = "hardware/bench/servo_roles.json"
    baudrate: int = 1_000_000
    pan_sign: int = 1
    tilt_sign: int = 1
    signs_verified: bool = False
    """Set true after ``--mode aim-check`` shows +pan moves right and +tilt moves up."""
    speed_steps_s: int = 0
    """0: use the training rate limit (50 deg/s, about 569 steps/s)."""
    acceleration: int = 50
    voltage_max_v: float = 12.6
    """Reported-voltage cutoff; the supplied local hardware profile explicitly uses 12.7."""
    command_timeout_s: float = 0.30
    soft_pan_limit_deg: float = 10.0
    soft_tilt_limit_deg: float = 5.0

    def __post_init__(self) -> None:
        if self.pan_sign not in (-1, 1) or self.tilt_sign not in (-1, 1):
            raise ValueError("servo signs must be +1 or -1")
        if self.baudrate != 1_000_000 or not 1 <= self.acceleration <= 50:
            raise ValueError("use the checked 1 Mbps bus and finite acceleration 1..50")
        if not 0 <= self.speed_steps_s <= 750:
            raise ValueError("servo speed setting must be 0..750 steps/s")
        values = (
            self.voltage_max_v,
            self.command_timeout_s,
            self.soft_pan_limit_deg,
            self.soft_tilt_limit_deg,
        )
        if not all(math.isfinite(v) for v in values):
            raise ValueError("servo limits must be finite")
        if not 10 <= self.voltage_max_v <= 12.7 or not 0 < self.command_timeout_s <= 0.30:
            raise ValueError("voltage/lease exceeds the explicitly supported hardware profile")
        if not 0 < self.soft_pan_limit_deg <= 40 or not 0 < self.soft_tilt_limit_deg <= 25:
            raise ValueError("soft travel must remain inside the checked envelope")


@dataclass(frozen=True, slots=True)
class LightSettings:
    pulse_ms: int = 50
    boresight_verified: bool = False
    """Set only after observed beam/reticle alignment across the intended test area."""
    arm_timeout_s: float = 10.0
    max_pulses_per_arm: int = 1

    def __post_init__(self) -> None:
        if type(self.pulse_ms) is not int or not 1 <= self.pulse_ms <= 100:
            raise ValueError("light pulse must be an integer 1..100 ms")
        if not math.isfinite(self.arm_timeout_s) or not 0 < self.arm_timeout_s <= 30:
            raise ValueError("manual arm window must be finite and at most 30 s")
        if type(self.max_pulses_per_arm) is not int or not 1 <= self.max_pulses_per_arm <= 10:
            raise ValueError("manual arm pulse budget must be 1..10")
        if type(self.boresight_verified) is not bool:
            raise ValueError("boresight_verified must be a boolean")


@dataclass(frozen=True, slots=True)
class LiveTurretConfig:
    camera: CameraSettings = field(default_factory=CameraSettings)
    geometry: GeometrySettings = field(default_factory=GeometrySettings)
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    default_targets: str = "apple"
    diameters_m: tuple[tuple[str, float], ...] = tuple(sorted(DEFAULT_DIAMETERS_M.items()))
    control: ControlSettings = field(default_factory=ControlSettings)
    servos: ServoSettings = field(default_factory=ServoSettings)
    light: LightSettings = field(default_factory=LightSettings)
    gate: FireGateSettings = field(default_factory=FireGateSettings)
    output_root: str = "runs/live_turret"

    @property
    def diameter_table(self) -> dict[str, float]:
        return dict(self.diameters_m)

    @property
    def idle_aim_rad(self) -> tuple[float, float]:
        return math.radians(self.control.idle_pan_deg), math.radians(self.control.idle_tilt_deg)


def _table(data: dict[str, Any], name: str) -> dict[str, Any]:
    value = data.get(name, {})
    if not isinstance(value, dict):
        raise TypeError(f"[{name}] must be a table")
    return value


def _build(cls: type, table: dict[str, Any], name: str) -> Any:
    known = {item.name for item in fields(cls)}
    unknown = set(table) - known
    if unknown:
        raise ValueError(f"unknown keys in [{name}]: {sorted(unknown)}")
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in table.items()})


def load_live_config(path: Path) -> LiveTurretConfig:
    with path.open("rb") as stream:
        data = tomllib.load(stream)

    def finite_tree(value: Any) -> None:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("configuration contains a nonfinite number")
        if isinstance(value, dict):
            for child in value.values():
                finite_tree(child)
        elif isinstance(value, list):
            for child in value:
                finite_tree(child)

    finite_tree(data)
    sections = {
        "camera",
        "geometry",
        "detection",
        "targets",
        "control",
        "servos",
        "light",
        "gate",
        "logging",
    }
    unknown = set(data) - sections
    if unknown:
        raise ValueError(f"unknown sections in {path}: {sorted(unknown)}")
    detection = dict(_table(data, "detection"))
    detector_keys = {item.name for item in fields(DetectorSettings)}
    association_keys = {item.name for item in fields(AssociationSettings)}
    detector = {k: detection.pop(k) for k in list(detection) if k in detector_keys}
    association = {k: detection.pop(k) for k in list(detection) if k in association_keys}
    targets = dict(_table(data, "targets"))
    diameters = targets.pop("diameters_m", {})
    default_targets = targets.pop("default", "apple")
    if targets:
        raise ValueError(f"unknown keys in [targets]: {sorted(targets)}")
    if not isinstance(diameters, dict):
        raise TypeError("[targets.diameters_m] must be a table")
    table = dict(DEFAULT_DIAMETERS_M)
    table.update({str(k): float(v) for k, v in diameters.items()})
    logging = dict(_table(data, "logging"))
    output_root = logging.pop("output_root", "runs/live_turret")
    if logging:
        raise ValueError(f"unknown keys in [logging]: {sorted(logging)}")
    return LiveTurretConfig(
        camera=_build(CameraSettings, _table(data, "camera"), "camera"),
        geometry=_build(GeometrySettings, _table(data, "geometry"), "geometry"),
        detection=DetectionSettings(
            detector=DetectorSettings(**detector),
            association=AssociationSettings(**association),
            **_build_kwargs(DetectionSettings, detection, "detection"),
        ),
        default_targets=str(default_targets),
        diameters_m=tuple(sorted(table.items())),
        control=_build(ControlSettings, _table(data, "control"), "control"),
        servos=_build(ServoSettings, _table(data, "servos"), "servos"),
        light=_build(LightSettings, _table(data, "light"), "light"),
        gate=_build(FireGateSettings, _table(data, "gate"), "gate"),
        output_root=str(output_root),
    )


def _build_kwargs(cls: type, table: dict[str, Any], name: str) -> dict[str, Any]:
    known = {item.name for item in fields(cls)} - {"detector", "association"}
    unknown = set(table) - known
    if unknown:
        raise ValueError(f"unknown keys in [{name}]: {sorted(unknown)}")
    return table
