"""Configuration for the live turret (config/live_turret.toml)."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from ..yolo_world import AssociationSettings, DetectorSettings
from .fire_gate import FireGateSettings
from .policies import FIRINGS, TRACKERS
from .targets import DEFAULT_DIAMETERS_M


@dataclass(frozen=True, slots=True)
class CameraSettings:
    index: int = 0
    width: int = 1280
    height: int = 720
    fps: float = 30.0
    intrinsics: str = ""
    """Path to a measured calibration JSON; empty uses ``horizontal_fov_deg``."""
    horizontal_fov_deg: float = 70.4
    capture_latency_s: float = 0.03
    """Assumed delay between exposure and the frame reaching the program."""


@dataclass(frozen=True, slots=True)
class GeometrySettings:
    camera_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    camera_yaw_deg: float = 0.0
    camera_pitch_deg: float = 0.0
    measured: bool = False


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


@dataclass(frozen=True, slots=True)
class LightSettings:
    pulse_ms: int = 50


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
