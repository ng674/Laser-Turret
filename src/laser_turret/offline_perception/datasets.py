"""Recorded-session manifests for the offline perception study.

A manifest lists recordings, the prompt box each backend starts from, independent
ground-truth annotations, provenance, a consent note, and a whole-session split.
Raw video stays outside Git; manifests store relative paths and SHA-256 hashes.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from laser_turret.evaluation.tracking_metrics import load_ground_truth
from laser_turret.tracking.single_target import BoundingBox

MANIFEST_SCHEMA = "laser_turret.offline_perception.manifest/v1"
SPLITS = ("train", "validation", "test")

_PERSON_TERMS = frozenset(
    {
        "person",
        "persons",
        "people",
        "human",
        "humans",
        "face",
        "faces",
        "head",
        "man",
        "men",
        "woman",
        "women",
        "child",
        "children",
        "kid",
        "kids",
        "baby",
        "pedestrian",
        "selfie",
        "portrait",
    }
)


def check_object_label(label: str, allowed_labels: Collection[str]) -> str:
    """Return the normalized label, or raise for people/faces or unapproved labels.

    The person/face check runs first and is independent of the allow-list, so adding
    such a label to configuration cannot make it eligible.
    """

    normalized = label.strip().lower().replace("-", "_").replace(" ", "_")
    if not normalized:
        raise ValueError("object label must not be empty")
    if set(normalized.split("_")) & _PERSON_TERMS:
        raise ValueError(f"label {label!r} refers to people or faces, which are never targets")
    allowed = {item.strip().lower() for item in allowed_labels}
    if normalized not in allowed:
        raise ValueError(
            f"label {label!r} is not an approved benign-object label: {sorted(allowed)}"
        )
    return normalized


@dataclass(frozen=True, slots=True)
class PromptRegion:
    frame_index: int
    bbox: BoundingBox

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise ValueError("prompt frame_index must be non-negative")


@dataclass(frozen=True, slots=True)
class GroundTruthFrame:
    frame_index: int
    bbox: BoundingBox
    mask_path: Path | None = None


@dataclass(frozen=True, slots=True)
class RecordingSession:
    session_id: str
    video_path: Path
    label: str
    split: str
    prompt: PromptRegion
    provenance: str
    consent: str
    ground_truth_path: Path | None = None
    video_sha256: str | None = None
    ground_truth_sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.session_id or "/" in self.session_id or "\\" in self.session_id:
            raise ValueError("session_id must be a non-empty name without path separators")
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {self.split!r}")
        if not self.provenance.strip():
            raise ValueError(f"session {self.session_id}: provenance is required")
        if not self.consent.strip():
            raise ValueError(f"session {self.session_id}: a consent/privacy note is required")


@dataclass(frozen=True, slots=True)
class RecordingManifest:
    dataset_id: str
    path: Path
    sessions: tuple[RecordingSession, ...]

    def select(self, split: str | None = None) -> tuple[RecordingSession, ...]:
        if split is None:
            return self.sessions
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        return tuple(session for session in self.sessions if session.split == split)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bbox(data: Mapping[str, Any]) -> BoundingBox:
    return BoundingBox(
        float(data["x"]), float(data["y"]), float(data["width"]), float(data["height"])
    )


def _resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (base / path)


def _session_from_entry(
    entry: Mapping[str, Any], base: Path, allowed_labels: Collection[str]
) -> RecordingSession:
    required = {"session_id", "video", "label", "split", "prompt", "provenance", "consent"}
    missing = required - set(entry)
    if missing:
        raise ValueError(f"manifest session is missing {sorted(missing)}")
    prompt = entry["prompt"]
    ground_truth = entry.get("ground_truth")
    return RecordingSession(
        session_id=str(entry["session_id"]),
        video_path=_resolve(base, str(entry["video"])),
        label=check_object_label(str(entry["label"]), allowed_labels),
        split=str(entry["split"]),
        prompt=PromptRegion(int(prompt["frame_index"]), _bbox(prompt["bbox"])),
        provenance=str(entry["provenance"]),
        consent=str(entry["consent"]),
        ground_truth_path=_resolve(base, str(ground_truth)) if ground_truth else None,
        video_sha256=entry.get("video_sha256"),
        ground_truth_sha256=entry.get("ground_truth_sha256"),
    )


def load_manifest(path: Path, allowed_labels: Collection[str]) -> RecordingManifest:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{path} is not an offline perception manifest")
    dataset_id = str(data.get("dataset_id", "")).strip()
    if not dataset_id:
        raise ValueError(f"{path}: dataset_id is required")
    base = path.parent
    sessions = tuple(
        _session_from_entry(entry, base, allowed_labels) for entry in data.get("sessions", [])
    )
    identifiers = [session.session_id for session in sessions]
    duplicates = sorted({item for item in identifiers if identifiers.count(item) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate session ids {duplicates}")
    return RecordingManifest(dataset_id, path, sessions)


def _relative(path: Path, base: Path) -> str:
    try:
        return Path(os.path.relpath(path.resolve(), base.resolve())).as_posix()
    except ValueError:
        # Different drives on Windows have no relative path.
        return path.resolve().as_posix()


def session_to_entry(session: RecordingSession, base: Path) -> dict[str, object]:
    bbox = session.prompt.bbox
    return {
        "session_id": session.session_id,
        "video": _relative(session.video_path, base),
        "video_sha256": session.video_sha256,
        "label": session.label,
        "split": session.split,
        "prompt": {
            "frame_index": session.prompt.frame_index,
            "bbox": {"x": bbox.x, "y": bbox.y, "width": bbox.width, "height": bbox.height},
        },
        "ground_truth": (
            _relative(session.ground_truth_path, base)
            if session.ground_truth_path is not None
            else None
        ),
        "ground_truth_sha256": session.ground_truth_sha256,
        "provenance": session.provenance,
        "consent": session.consent,
    }


def write_manifest(path: Path, dataset_id: str, sessions: Sequence[RecordingSession]) -> None:
    payload = {
        "schema": MANIFEST_SCHEMA,
        "dataset_id": dataset_id,
        "sessions": [session_to_entry(session, path.parent) for session in sessions],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def session_from_live_recording(
    session_dir: Path,
    *,
    split: str,
    provenance: str,
    consent: str,
    allowed_labels: Collection[str],
    session_id: str | None = None,
) -> RecordingSession:
    """Build a manifest entry from a ``runs/live_tracking/<session>`` directory.

    The prompt is the session's single ``target_selected`` box, which is the same
    manual initialization the live CSRT tracker received. Sessions with more than one
    selection are refused because their ground truth could refer to either object.
    """

    metadata = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    if metadata.get("people_and_faces_allowed") is not False:
        raise ValueError(f"{session_dir}: session.json must record people_and_faces_allowed=false")
    label = check_object_label(str(metadata.get("label", "")), allowed_labels)

    selections: list[dict[str, Any]] = []
    with (session_dir / "tracks.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                event = json.loads(line)
                if event.get("event") == "target_selected":
                    selections.append(event)
    if len(selections) != 1:
        raise ValueError(
            f"{session_dir}: expected exactly one target_selected event, found {len(selections)}"
        )
    selection = selections[0]
    if selection.get("bbox") is None:
        raise ValueError(f"{session_dir}: target_selected event has no bbox")

    video_path = session_dir / "capture.mp4"
    if not video_path.is_file():
        raise FileNotFoundError(f"recording not found: {video_path}")
    ground_truth_path = session_dir / "ground_truth.jsonl"
    has_ground_truth = ground_truth_path.is_file()
    return RecordingSession(
        session_id=session_id or session_dir.name,
        video_path=video_path,
        label=label,
        split=split,
        prompt=PromptRegion(int(selection["frame_id"]), _bbox(selection["bbox"])),
        provenance=provenance,
        consent=consent,
        ground_truth_path=ground_truth_path if has_ground_truth else None,
        video_sha256=sha256_file(video_path),
        ground_truth_sha256=sha256_file(ground_truth_path) if has_ground_truth else None,
    )


def load_annotations(path: Path) -> dict[int, GroundTruthFrame]:
    """Load ``ground_truth.jsonl`` written by ``laser-turret-annotate-track``.

    An optional ``mask`` field names a binary mask image relative to the annotation
    file; it enables mask IoU and boundary F-score.
    """

    annotations: dict[int, GroundTruthFrame] = {}
    for frame_index, record in load_ground_truth(path).items():
        mask = record.get("mask")
        annotations[frame_index] = GroundTruthFrame(
            frame_index=frame_index,
            bbox=_bbox(record["bbox"]),
            mask_path=_resolve(path.parent, str(mask)) if mask else None,
        )
    return annotations


def verify_session_hashes(session: RecordingSession) -> None:
    checks = [(session.video_path, session.video_sha256)]
    if session.ground_truth_path is not None:
        checks.append((session.ground_truth_path, session.ground_truth_sha256))
    for path, expected in checks:
        if expected is not None and sha256_file(path) != expected:
            raise ValueError(f"{path} no longer matches the SHA-256 recorded in the manifest")
