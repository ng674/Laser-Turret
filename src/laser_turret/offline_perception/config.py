"""Versioned configuration for the offline YOLO-World / CSRT comparison."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from laser_turret.yolo_world import AssociationSettings, DetectorSettings

CONFIG_SCHEMA = "laser_turret.offline_perception.config/v1"

DEFAULT_ALLOWED_LABELS = (
    # Live-tracker approved labels.
    "bottle",
    "plush_toy",
    "sign",
    "mask_prop",
    "calibration_target",
    # Selection allow-list from config/default.toml.
    "ball",
    "marker",
    "cup",
    "toy",
    # Thrown-object targets for the turret experiment.
    "apple",
)


@dataclass(frozen=True, slots=True)
class CsrtSettings:
    tracking_scale: float = 0.5
    minimum_visible_fraction: float = 0.90

    def __post_init__(self) -> None:
        if not 0.0 < self.tracking_scale <= 1.0:
            raise ValueError("csrt.tracking_scale must be in (0, 1]")
        if not 0.0 <= self.minimum_visible_fraction <= 1.0:
            raise ValueError("csrt.minimum_visible_fraction must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class YoloWorldSettings:
    detector: DetectorSettings = field(default_factory=DetectorSettings)
    association: AssociationSettings = field(default_factory=AssociationSettings)
    prompt_aliases: tuple[tuple[str, str], ...] = (
        ("plush_toy", "plush toy"),
        ("calibration_target", "checkerboard"),
    )
    """Session label -> text prompt. Other labels use the label with ``_`` as spaces."""

    def prompt_text(self, label: str) -> str:
        return dict(self.prompt_aliases).get(label, label.replace("_", " "))

    @classmethod
    def from_table(cls, table: dict[str, Any]) -> YoloWorldSettings:
        detector_keys = {item.name for item in fields(DetectorSettings)}
        association_keys = {item.name for item in fields(AssociationSettings)}
        unknown = set(table) - detector_keys - association_keys - {"prompt_aliases"}
        if unknown:
            raise ValueError(f"unknown keys in [yolo_world]: {sorted(unknown)}")
        aliases = table.get("prompt_aliases", dict(cls().prompt_aliases))
        if not isinstance(aliases, dict) or not all(
            isinstance(key, str) and isinstance(value, str) and value.strip()
            for key, value in aliases.items()
        ):
            raise TypeError("[yolo_world].prompt_aliases must map labels to non-empty text")
        return cls(
            detector=DetectorSettings(**{k: v for k, v in table.items() if k in detector_keys}),
            association=AssociationSettings(
                **{k: v for k, v in table.items() if k in association_keys}
            ),
            prompt_aliases=tuple(sorted(aliases.items())),
        )


@dataclass(frozen=True, slots=True)
class EvaluationSettings:
    iou_success_threshold: float = 0.5
    boundary_tolerance_fraction: float = 0.008
    exclude_prompt_frame: bool = True

    def __post_init__(self) -> None:
        if not 0.0 < self.iou_success_threshold <= 1.0:
            raise ValueError("evaluation.iou_success_threshold must be in (0, 1]")
        if not 0.0 < self.boundary_tolerance_fraction < 1.0:
            raise ValueError("evaluation.boundary_tolerance_fraction must be in (0, 1)")


@dataclass(frozen=True, slots=True)
class OfflineExperimentConfig:
    seed: int = 530
    output_root: Path = Path("runs/offline_perception")
    max_frames_per_session: int | None = None
    verify_hashes: bool = True
    allowed_labels: tuple[str, ...] = DEFAULT_ALLOWED_LABELS
    csrt: CsrtSettings = field(default_factory=CsrtSettings)
    yolo_world: YoloWorldSettings = field(default_factory=YoloWorldSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)
    source_path: Path | None = None

    def __post_init__(self) -> None:
        if self.max_frames_per_session is not None and self.max_frames_per_session < 1:
            raise ValueError("max_frames_per_session must be positive when set")
        if not self.allowed_labels:
            raise ValueError("at least one allowed label is required")

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["output_root"] = str(self.output_root)
        data["source_path"] = str(self.source_path) if self.source_path is not None else None
        data["allowed_labels"] = list(self.allowed_labels)
        data["yolo_world"]["prompt_aliases"] = dict(self.yolo_world.prompt_aliases)
        data["schema"] = CONFIG_SCHEMA
        return data


def _section(data: dict[str, Any], name: str, allowed: set[str]) -> dict[str, Any]:
    section = data.get(name, {})
    if not isinstance(section, dict):
        raise TypeError(f"[{name}] must be a table")
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"unknown keys in [{name}]: {sorted(unknown)}")
    return section


def load_config(path: Path) -> OfflineExperimentConfig:
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    unknown_sections = set(data) - {"experiment", "labels", "csrt", "yolo_world", "evaluation"}
    if unknown_sections:
        raise ValueError(f"unknown sections in {path}: {sorted(unknown_sections)}")
    experiment = _section(
        data,
        "experiment",
        {"schema", "seed", "output_root", "max_frames_per_session", "verify_hashes"},
    )
    if experiment.get("schema", CONFIG_SCHEMA) != CONFIG_SCHEMA:
        raise ValueError(f"unsupported offline config schema: {experiment.get('schema')!r}")
    labels = _section(data, "labels", {"allowed"})
    csrt = _section(data, "csrt", set(CsrtSettings.__dataclass_fields__))
    yolo_world = data.get("yolo_world", {})
    if not isinstance(yolo_world, dict):
        raise TypeError("[yolo_world] must be a table")
    evaluation = _section(data, "evaluation", set(EvaluationSettings.__dataclass_fields__))
    max_frames = int(experiment.get("max_frames_per_session", 0))
    return OfflineExperimentConfig(
        seed=int(experiment.get("seed", 530)),
        output_root=Path(experiment.get("output_root", "runs/offline_perception")),
        max_frames_per_session=max_frames if max_frames > 0 else None,
        verify_hashes=bool(experiment.get("verify_hashes", True)),
        allowed_labels=tuple(labels.get("allowed", DEFAULT_ALLOWED_LABELS)),
        csrt=CsrtSettings(**csrt),
        yolo_world=YoloWorldSettings.from_table(yolo_world),
        evaluation=EvaluationSettings(**evaluation),
        source_path=path,
    )
