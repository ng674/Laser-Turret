import json
import tempfile
import unittest
from pathlib import Path

from laser_turret.offline_perception.config import DEFAULT_ALLOWED_LABELS
from laser_turret.offline_perception.datasets import (
    MANIFEST_SCHEMA,
    PromptRegion,
    RecordingSession,
    check_object_label,
    load_annotations,
    load_manifest,
    session_from_live_recording,
    sha256_file,
    verify_session_hashes,
    write_manifest,
)
from laser_turret.tracking.single_target import BoundingBox

CONSENT = "Benign inanimate objects only; no people or faces are target data."


def _write_live_session(
    root: Path, *, selections: int = 1, people_allowed: object = False
) -> Path:
    session = root / "2026-12-20T10-00-00-0500_c920_live"
    session.mkdir()
    metadata = {"label": "bottle", "frame_size": [1280, 720]}
    if people_allowed is not None:
        metadata["people_and_faces_allowed"] = people_allowed
    (session / "session.json").write_text(json.dumps(metadata), encoding="utf-8")
    events = []
    for index in range(selections):
        events.append(
            {
                "event": "target_selected",
                "frame_id": 4 + index,
                "timestamp_s": 0.1,
                "bbox": {"x": 100.0, "y": 50.0, "width": 40.0, "height": 80.0},
            }
        )
    events.append({"event": "target_sample", "frame_id": 5, "timestamp_s": 0.13})
    (session / "tracks.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    (session / "capture.mp4").write_bytes(b"not really a video")
    (session / "ground_truth.jsonl").write_text(
        json.dumps(
            {
                "event": "ground_truth",
                "frame_id": 30,
                "timestamp_s": 1.0,
                "label": "bottle",
                "bbox": {"x": 110.0, "y": 60.0, "width": 40.0, "height": 80.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return session


def _session(root: Path, **overrides: object) -> RecordingSession:
    video = root / "clip.mp4"
    video.write_bytes(b"video bytes")
    values: dict[str, object] = {
        "session_id": "session-a",
        "video_path": video,
        "label": "bottle",
        "split": "test",
        "prompt": PromptRegion(0, BoundingBox(1.0, 2.0, 3.0, 4.0)),
        "provenance": "C920 recording by the project team",
        "consent": CONSENT,
        "video_sha256": sha256_file(video),
    }
    values.update(overrides)
    return RecordingSession(**values)  # type: ignore[arg-type]


class ObjectLabelTests(unittest.TestCase):
    def test_accepts_and_normalizes_approved_labels(self) -> None:
        self.assertEqual(check_object_label("bottle", DEFAULT_ALLOWED_LABELS), "bottle")
        self.assertEqual(check_object_label("Plush Toy", DEFAULT_ALLOWED_LABELS), "plush_toy")

    def test_people_and_faces_are_rejected_even_when_allow_listed(self) -> None:
        for label in ("person", "Face", "human-head", "child_toy", "selfie"):
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "people or faces"):
                check_object_label(label, [*DEFAULT_ALLOWED_LABELS, label.lower()])

    def test_rejects_labels_outside_the_allow_list(self) -> None:
        with self.assertRaisesRegex(ValueError, "not an approved"):
            check_object_label("drone", DEFAULT_ALLOWED_LABELS)


class ManifestTests(unittest.TestCase):
    def test_round_trip_uses_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = _session(root)
            manifest_path = root / "data" / "manifest.json"
            write_manifest(manifest_path, "benign-v1", [session])

            stored = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["schema"], MANIFEST_SCHEMA)
            self.assertEqual(stored["sessions"][0]["video"], "../clip.mp4")

            manifest = load_manifest(manifest_path, DEFAULT_ALLOWED_LABELS)
            self.assertEqual(manifest.dataset_id, "benign-v1")
            loaded = manifest.sessions[0]
            self.assertEqual(loaded.video_path.resolve(), session.video_path.resolve())
            self.assertEqual(loaded.prompt, session.prompt)
            self.assertEqual(manifest.select("test"), manifest.sessions)
            self.assertEqual(manifest.select("train"), ())

    def test_rejects_invalid_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = {
                "session_id": "session-a",
                "video": "clip.mp4",
                "label": "bottle",
                "split": "test",
                "prompt": {
                    "frame_index": 0,
                    "bbox": {"x": 1, "y": 2, "width": 3, "height": 4},
                },
                "provenance": "team recording",
                "consent": CONSENT,
            }
            cases = {
                "duplicate session ids": [entry, entry],
                "consent": [{**entry, "consent": " "}],
                "split must be": [{**entry, "split": "holdout"}],
                "people or faces": [{**entry, "label": "person"}],
                "missing": [{key: value for key, value in entry.items() if key != "prompt"}],
            }
            for message, sessions in cases.items():
                path = root / "manifest.json"
                path.write_text(
                    json.dumps(
                        {"schema": MANIFEST_SCHEMA, "dataset_id": "d", "sessions": sessions}
                    ),
                    encoding="utf-8",
                )
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    load_manifest(path, DEFAULT_ALLOWED_LABELS)

            path.write_text(json.dumps({"schema": "other", "sessions": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not an offline perception manifest"):
                load_manifest(path, DEFAULT_ALLOWED_LABELS)

    def test_hash_verification_detects_changed_recordings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session = _session(Path(directory))
            verify_session_hashes(session)
            session.video_path.write_bytes(b"edited video bytes")
            with self.assertRaisesRegex(ValueError, "no longer matches"):
                verify_session_hashes(session)


class LiveSessionImportTests(unittest.TestCase):
    def test_builds_entry_from_the_single_manual_selection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            session_dir = _write_live_session(Path(directory))
            session = session_from_live_recording(
                session_dir,
                split="validation",
                provenance="team recording",
                consent=CONSENT,
                allowed_labels=DEFAULT_ALLOWED_LABELS,
            )
            self.assertEqual(session.session_id, session_dir.name)
            self.assertEqual(session.label, "bottle")
            self.assertEqual(session.prompt.frame_index, 4)
            self.assertEqual(session.prompt.bbox, BoundingBox(100.0, 50.0, 40.0, 80.0))
            self.assertEqual(session.ground_truth_path, session_dir / "ground_truth.jsonl")
            self.assertEqual(session.video_sha256, sha256_file(session_dir / "capture.mp4"))
            self.assertIsNotNone(session.ground_truth_sha256)

    def test_refuses_ambiguous_or_unconfirmed_sessions(self) -> None:
        for kwargs, message in (
            ({"selections": 2}, "exactly one target_selected"),
            ({"selections": 0}, "exactly one target_selected"),
            ({"people_allowed": True}, "people_and_faces_allowed=false"),
            ({"people_allowed": None}, "people_and_faces_allowed=false"),
        ):
            with tempfile.TemporaryDirectory() as directory:
                session_dir = _write_live_session(Path(directory), **kwargs)
                with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                    session_from_live_recording(
                        session_dir,
                        split="test",
                        provenance="team recording",
                        consent=CONSENT,
                        allowed_labels=DEFAULT_ALLOWED_LABELS,
                    )

    def test_loads_annotations_with_optional_mask_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ground_truth.jsonl"
            records = [
                {
                    "event": "ground_truth",
                    "frame_id": 7,
                    "bbox": {"x": 1, "y": 2, "width": 3, "height": 4},
                    "mask": "masks/000007.png",
                },
                {
                    "event": "ground_truth",
                    "frame_id": 9,
                    "bbox": {"x": 1, "y": 2, "width": 3, "height": 4},
                },
            ]
            path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
            annotations = load_annotations(path)
            self.assertEqual(annotations[7].mask_path, Path(directory) / "masks/000007.png")
            self.assertIsNone(annotations[9].mask_path)
            self.assertEqual(annotations[9].bbox, BoundingBox(1.0, 2.0, 3.0, 4.0))


if __name__ == "__main__":
    unittest.main()
