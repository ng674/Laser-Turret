import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

from laser_turret.offline_perception import cli
from laser_turret.offline_perception.backend import BackendFrameResult
from laser_turret.offline_perception.config import (
    DEFAULT_ALLOWED_LABELS,
    OfflineExperimentConfig,
    load_config,
)
from laser_turret.offline_perception.datasets import (
    PromptRegion,
    RecordingSession,
    load_manifest,
    sha256_file,
    write_manifest,
)
from laser_turret.offline_perception.records import ProcessingStatus, read_predictions
from laser_turret.offline_perception.runner import run_experiment
from laser_turret.offline_perception.video import RecordedFrame
from laser_turret.tracking.single_target import BoundingBox

REPOSITORY = Path(__file__).resolve().parents[1]
BOX = BoundingBox(10.0, 10.0, 20.0, 20.0)
ENVIRONMENT = {"python": "test", "platform": "test", "git": {"commit": "abc", "dirty": False}}


class ScriptedBackend:
    """Tracks perfectly except on frames listed in ``miss``."""

    name = "scripted"
    produces_masks = False

    def __init__(self, miss=(), fail_at=None) -> None:
        self.miss = set(miss)
        self.fail_at = fail_at
        self.prompts = []
        self.labels = []

    @property
    def model_revision(self) -> str:
        return "scripted-1"

    def describe(self):
        return {"backend": self.name, "model_revision": self.model_revision}

    def peak_memory_bytes(self):
        return None

    def track(self, frames, prompt, label=None):
        self.labels.append(label)
        for frame in frames:
            self.prompts.append(prompt)
            if frame.frame_index == self.fail_at:
                yield BackendFrameResult(
                    frame.frame_index, ProcessingStatus.FAILURE, 0.001, error="Boom: bad frame"
                )
                return
            if frame.frame_index in self.miss:
                yield BackendFrameResult(frame.frame_index, ProcessingStatus.MISSING, 0.001)
            else:
                yield BackendFrameResult(
                    frame.frame_index, ProcessingStatus.SUCCESS, 0.002, bbox=BOX, instance_id=1
                )


class MaskBackend(ScriptedBackend):
    name = "masked"
    produces_masks = True

    def track(self, frames, prompt, label=None):
        for frame in frames:
            mask = np.zeros((64, 64), dtype=bool)
            mask[10:30, 10:30] = True
            yield BackendFrameResult(
                frame.frame_index,
                ProcessingStatus.SUCCESS,
                0.002,
                bbox=BOX,
                mask=mask,
                instance_id=1,
                confidence=0.9,
            )


def fake_frames(total: int = 30):
    def source(path, start_index, max_frames):
        stop = total if max_frames is None else min(total, start_index + max_frames)
        for index in range(start_index, stop):
            yield RecordedFrame(index, index / 30.0, None)

    return source


class OfflineRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        video = self.root / "clip.mp4"
        video.write_bytes(b"video bytes")
        truth = self.root / "ground_truth.jsonl"
        truth.write_text(
            "".join(
                json.dumps(
                    {
                        "event": "ground_truth",
                        "frame_id": frame,
                        "bbox": {"x": 10, "y": 10, "width": 20, "height": 20},
                        **({"mask": f"gt_masks/{frame}.png"} if frame == 12 else {}),
                    }
                )
                + "\n"
                for frame in (2, 5, 8, 12, 25)
            ),
            encoding="utf-8",
        )
        session = RecordingSession(
            session_id="session-a",
            video_path=video,
            label="bottle",
            split="test",
            prompt=PromptRegion(5, BOX),
            provenance="team recording",
            consent="Benign objects only; no people or faces are target data.",
            ground_truth_path=truth,
            video_sha256=sha256_file(video),
            ground_truth_sha256=sha256_file(truth),
        )
        self.manifest_path = self.root / "manifest.json"
        write_manifest(self.manifest_path, "benign-test", [session])
        self.manifest = load_manifest(self.manifest_path, DEFAULT_ALLOWED_LABELS)
        self.config = OfflineExperimentConfig()

    def tearDown(self) -> None:
        self._directory.cleanup()

    def _run(self, backends, **overrides):
        values = {
            "manifest": self.manifest,
            "config": self.config,
            "backends": backends,
            "output_dir": self.root / "run",
            "frame_source": fake_frames(),
            "environment": ENVIRONMENT,
        }
        values.update(overrides)
        return run_experiment(**values)

    def test_writes_records_evaluation_and_report(self) -> None:
        backend = ScriptedBackend(miss={8})
        result = self._run({"scripted": backend})
        output = result.output_dir

        run = json.loads((output / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["mode"], "OFFLINE_RECORDED_VIDEO")
        self.assertEqual(run["actuation"], "none")
        self.assertEqual(run["backends"]["scripted"]["model_revision"], "scripted-1")
        self.assertEqual(run["manifest_sha256"], sha256_file(self.manifest_path))

        predictions = read_predictions(output / "scripted" / "session-a" / "predictions.jsonl")
        self.assertEqual([p.frame_index for p in predictions], list(range(5, 30)))
        self.assertAlmostEqual(predictions[3].source_timestamp_s, 8 / 30.0)
        self.assertEqual(predictions[3].status, ProcessingStatus.MISSING)
        self.assertEqual(predictions[0].annotation_ref, "ground_truth.jsonl#frame_id=5")
        self.assertIsNone(predictions[1].annotation_ref)
        self.assertEqual(backend.prompts[0], BOX)
        self.assertEqual(backend.labels, ["bottle"])  # session label reaches the backend

        evaluation = result.evaluations[0]
        self.assertEqual(evaluation.excluded_before_prompt, 1)
        self.assertEqual(evaluation.excluded_prompt_frame, 1)
        self.assertEqual([s.frame_index for s in evaluation.frames], [8, 12, 25])
        self.assertAlmostEqual(result.summaries[0].annotation_coverage or 0.0, 2 / 3)

        stored = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["summaries"][0]["evaluated_frames"], 3)
        report = (output / "report.md").read_text(encoding="utf-8")
        self.assertIn("not aiming, control, or hardware", report)
        self.assertIn("| scripted | 1 | 3 | 0.667 |", report)
        self.assertIn("session-a frame 8: IoU 0.000 (no prediction)", report)

    def test_frame_limit_excludes_annotations_past_the_window(self) -> None:
        config = replace(self.config, max_frames_per_session=10)
        result = self._run({"scripted": ScriptedBackend()}, config=config)
        evaluation = result.evaluations[0]
        self.assertEqual(evaluation.records, 10)
        self.assertEqual(evaluation.excluded_after_window, 1)
        self.assertEqual([s.frame_index for s in evaluation.frames], [8, 12])

    def test_backend_failure_is_recorded_and_remaining_annotations_count_as_misses(self) -> None:
        result = self._run({"scripted": ScriptedBackend(fail_at=10)})
        evaluation = result.evaluations[0]
        self.assertEqual(evaluation.status_counts["failure"], 1)
        self.assertEqual([s.has_prediction for s in evaluation.frames], [True, False, False])

    @unittest.skipIf(np is None, "NumPy is not installed")
    def test_masks_are_written_referenced_and_scored(self) -> None:
        stored = {}

        def writer(path, mask):
            stored[path] = mask

        truth_mask = np.zeros((64, 64), dtype=bool)
        truth_mask[10:30, 10:30] = True
        stored[self.root / "gt_masks" / "12.png"] = truth_mask
        result = self._run(
            {"masked": MaskBackend()},
            mask_writer=writer,
            mask_reader=lambda path: stored[path],
        )
        predictions = read_predictions(result.output_dir / "masked" / "session-a" / "predictions.jsonl")
        self.assertEqual(predictions[0].mask_ref, "masks/000005.png")
        self.assertEqual(predictions[0].mask_area_px, 400)
        self.assertIn(result.output_dir / "masked" / "session-a" / "masks" / "000005.png", stored)
        summary = result.summaries[0]
        self.assertEqual(summary.mask_frames, 1)
        self.assertEqual(summary.mask_iou.median, 1.0)
        self.assertEqual(summary.boundary_f.median, 1.0)

    def test_missing_prompt_frame_fails_the_run_visibly(self) -> None:
        with self.assertRaisesRegex(ValueError, "ends before prompt frame"):
            self._run({"scripted": ScriptedBackend()}, frame_source=fake_frames(total=3))
        run = json.loads((self.root / "run" / "run.json").read_text(encoding="utf-8"))
        self.assertEqual(run["status"], "failed")
        self.assertIn("ends before prompt frame", run["error"])

    def test_changed_recording_is_refused_before_any_backend_runs(self) -> None:
        self.manifest.sessions[0].video_path.write_bytes(b"different bytes")
        backend = ScriptedBackend()
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            self._run({"scripted": backend})
        self.assertEqual(backend.prompts, [])

    def test_refuses_to_reuse_an_output_directory(self) -> None:
        (self.root / "run").mkdir()
        with self.assertRaises(FileExistsError):
            self._run({"scripted": ScriptedBackend()})


class OfflineConfigAndCliTests(unittest.TestCase):
    def test_repository_config_loads(self) -> None:
        config = load_config(REPOSITORY / "config" / "yolo_world_offline.toml")
        self.assertEqual(config.yolo_world.detector.model, "yolov8s-worldv2.pt")
        self.assertEqual(config.yolo_world.detector.device, "auto")
        self.assertEqual(config.yolo_world.prompt_text("plush_toy"), "plush toy")
        self.assertEqual(config.yolo_world.prompt_text("apple"), "apple")
        self.assertIn("apple", config.allowed_labels)
        self.assertEqual(config.csrt.tracking_scale, 0.5)
        self.assertIsNone(config.max_frames_per_session)
        self.assertEqual(config.output_root, Path("runs/offline_perception"))
        self.assertTrue(config.evaluation.exclude_prompt_frame)
        self.assertIn("bottle", config.allowed_labels)

    def test_config_rejects_unknown_keys(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.toml"
            for text in ("[yolo_world]\nlive_camera = 0\n", "[sam3]\nmodel_id = 'x'\n"):
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "unknown"):
                    load_config(path)
            path.write_text("[yolo_world]\ndevice = 'tpu'\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "device"):
                load_config(path)

    def test_add_session_creates_a_manifest_from_a_live_recording(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = root / "live-session"
            session.mkdir()
            (session / "session.json").write_text(
                json.dumps({"label": "cup", "people_and_faces_allowed": False}), encoding="utf-8"
            )
            (session / "tracks.jsonl").write_text(
                json.dumps(
                    {
                        "event": "target_selected",
                        "frame_id": 3,
                        "bbox": {"x": 1, "y": 2, "width": 3, "height": 4},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (session / "capture.mp4").write_bytes(b"video")
            manifest = root / "manifest.json"
            arguments = [
                "add-session",
                str(session),
                "--manifest",
                str(manifest),
                "--split",
                "test",
                "--provenance",
                "team recording",
                "--consent",
                "Benign objects only.",
                "--config",
                str(REPOSITORY / "config" / "yolo_world_offline.toml"),
            ]
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                with self.assertRaises(SystemExit):
                    cli.main(arguments)  # a new manifest needs --dataset-id
                self.assertEqual(cli.main([*arguments, "--dataset-id", "benign-v1"]), 0)
                with self.assertRaises(SystemExit):
                    cli.main(arguments)  # the same session cannot be added twice
            self.assertIn("added live-session (cup, test, prompt frame 3", printed.getvalue())
            loaded = load_manifest(manifest, DEFAULT_ALLOWED_LABELS)
            self.assertEqual(len(loaded.sessions), 1)
            self.assertEqual(loaded.sessions[0].prompt.frame_index, 3)

    def test_run_command_only_offers_known_backends(self) -> None:
        parser = cli.build_parser()
        self.assertEqual(
            parser.parse_args(["run", "--manifest", "m.json"]).backend, None
        )
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["run", "--manifest", "m.json", "--backend", "camera"])


if __name__ == "__main__":
    unittest.main()
