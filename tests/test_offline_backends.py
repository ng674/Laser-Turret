import unittest
from collections.abc import Iterator

try:
    import numpy as np
except ImportError:
    np = None

from laser_turret.offline_perception.config import CsrtSettings, YoloWorldSettings
from laser_turret.offline_perception.csrt_baseline import CsrtBaseline
from laser_turret.offline_perception.records import ProcessingStatus
from laser_turret.offline_perception.video import RecordedFrame
from laser_turret.tracking.single_target import BoundingBox
from laser_turret.yolo_world import (
    AssociationSettings,
    Detection,
    DetectorSettings,
    SingleObjectAssociator,
    box_from_xyxy,
    box_iou,
)

PROMPT = BoundingBox(100.0, 50.0, 40.0, 80.0)


class FakeImage:
    def __init__(self, height: int, width: int) -> None:
        self.shape = (height, width, 3)


class FakeCv2:
    INTER_AREA = 3
    __version__ = "4.99.0"

    def resize(self, image, size, *, fx, fy, interpolation):
        return FakeImage(round(image.shape[0] * fy), round(image.shape[1] * fx))


class ScriptedTracker:
    def __init__(self, updates) -> None:
        self.updates = list(updates)
        self.init_calls = []
        self.update_calls = 0

    def init(self, image, bbox) -> None:
        self.init_calls.append((image.shape, bbox))

    def update(self, image):
        self.update_calls += 1
        update = self.updates.pop(0)
        if isinstance(update, Exception):
            raise update
        return update


def _frames(count: int, start: int = 10, height: int = 720, width: int = 1280):
    return [
        RecordedFrame(start + offset, (start + offset) / 30, FakeImage(height, width))
        for offset in range(count)
    ]


class CsrtBaselineTests(unittest.TestCase):
    def _baseline(self, tracker: ScriptedTracker, **settings) -> CsrtBaseline:
        return CsrtBaseline(
            CsrtSettings(**settings), cv2=FakeCv2(), tracker_factory=lambda cv2: tracker
        )

    def test_initializes_at_working_scale_and_reports_full_resolution_boxes(self) -> None:
        tracker = ScriptedTracker([(True, (55.0, 25.0, 20.0, 40.0))])
        results = list(self._baseline(tracker).track(_frames(2), PROMPT))
        self.assertEqual(tracker.init_calls, [((360, 640, 3), (50, 25, 20, 40))])
        self.assertEqual([r.frame_index for r in results], [10, 11])
        self.assertEqual(results[0].status, ProcessingStatus.SUCCESS)
        self.assertEqual(results[0].bbox, PROMPT)
        self.assertEqual(results[1].bbox, BoundingBox(110.0, 50.0, 40.0, 80.0))
        self.assertEqual(results[1].instance_id, 1)
        self.assertIsNone(results[1].mask)

    def test_loss_is_final_without_reacquisition(self) -> None:
        tracker = ScriptedTracker(
            [(True, (630.0, 25.0, 20.0, 40.0)), (True, (55.0, 25.0, 20.0, 40.0))]
        )
        results = list(self._baseline(tracker).track(_frames(4), PROMPT))
        self.assertEqual(
            [r.status for r in results],
            [
                ProcessingStatus.SUCCESS,
                ProcessingStatus.MISSING,
                ProcessingStatus.MISSING,
                ProcessingStatus.MISSING,
            ],
        )
        self.assertEqual(tracker.update_calls, 1)
        self.assertIsNotNone(results[1].processing_duration_s)
        self.assertIsNone(results[2].processing_duration_s)

    def test_tracker_failure_reports_and_ends_the_session(self) -> None:
        tracker = ScriptedTracker([RuntimeError("tracker exploded\nstack detail")])
        results = list(self._baseline(tracker).track(_frames(3), PROMPT))
        self.assertEqual(len(results), 2)
        self.assertEqual(results[1].status, ProcessingStatus.FAILURE)
        self.assertEqual(results[1].error, "RuntimeError: tracker exploded")

    def test_no_frames_produce_no_results(self) -> None:
        self.assertEqual(list(self._baseline(ScriptedTracker([])).track([], PROMPT)), [])

    def test_describe_states_box_output_and_no_reacquisition(self) -> None:
        description = self._baseline(ScriptedTracker([])).describe()
        self.assertEqual(description["reacquisition"], "disabled")
        self.assertEqual(description["model_revision"], "opencv-csrt-4.99.0")


class FakeDetector:
    """Scripted detection engine: one list of detections per ``detect`` call."""

    def __init__(self, outputs, *, fail_at: int | None = None) -> None:
        self.outputs = list(outputs)
        self.fail_at = fail_at
        self.calls = 0
        self.classes = None

    @property
    def model_revision(self) -> str:
        return "yolov8s-worldv2.pt@sha256:fake"

    def describe(self):
        return {"model_revision": self.model_revision, "device": "mps"}

    def set_classes(self, classes):
        self.classes = list(classes)

    def detect(self, image_bgr):
        if self.fail_at is not None and self.calls == self.fail_at:
            raise MemoryError("MPS backend out of memory")
        self.calls += 1
        return self.outputs.pop(0)

    def peak_memory_bytes(self):
        return None


def _apple(x: float, y: float, score: float = 0.8, label: str = "apple") -> Detection:
    return Detection(BoundingBox(x, y, 10.0, 10.0), score, label)


def _detector_frames(count: int, start: int = 10):
    return [RecordedFrame(start + offset, (start + offset) / 30, object()) for offset in range(count)]


class YoloWorldBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        from laser_turret.offline_perception.yolo_world_backend import YoloWorldBackend

        self.YoloWorldBackend = YoloWorldBackend
        self.prompt = BoundingBox(20.0, 20.0, 10.0, 10.0)

    def _backend(self, engine, **association):
        settings = YoloWorldSettings(association=AssociationSettings(**association))
        return self.YoloWorldBackend(settings, engine=engine)

    def test_follows_the_prompted_object_and_ignores_other_classes(self) -> None:
        engine = FakeDetector(
            [
                [_apple(21, 20, 0.9)],
                [_apple(25, 22, 0.8), _apple(25, 22, 0.99, label="ball")],
                [],
                [_apple(33, 26, 0.7), _apple(80, 80, 0.95)],
            ]
        )
        backend = self._backend(engine)
        results = list(backend.track(_detector_frames(4), self.prompt, "apple"))
        self.assertEqual(engine.classes, ["apple"])
        self.assertEqual(
            [r.status for r in results],
            [
                ProcessingStatus.SUCCESS,
                ProcessingStatus.SUCCESS,
                ProcessingStatus.MISSING,
                ProcessingStatus.SUCCESS,
            ],
        )
        self.assertEqual(results[0].bbox, self.prompt)  # the shared prompt input
        self.assertEqual(results[0].confidence, 0.9)
        self.assertEqual(results[1].bbox, BoundingBox(25.0, 22.0, 10.0, 10.0))
        self.assertEqual(results[1].confidence, 0.8)
        self.assertEqual(results[3].bbox, BoundingBox(33.0, 26.0, 10.0, 10.0))
        self.assertEqual(results[3].instance_id, 1)
        self.assertFalse(backend.produces_masks)
        self.assertEqual(backend.describe()["reacquisition"], "disabled")

    def test_label_aliases_become_the_text_prompt(self) -> None:
        engine = FakeDetector([[]])
        list(self._backend(engine).track(_detector_frames(1), self.prompt, "plush_toy"))
        self.assertEqual(engine.classes, ["plush toy"])
        engine = FakeDetector([[]])
        list(self._backend(engine).track(_detector_frames(1), self.prompt, "tennis_ball"))
        self.assertEqual(engine.classes, ["tennis ball"])
        with self.assertRaises(ValueError):
            list(self._backend(FakeDetector([[]])).track(_detector_frames(1), self.prompt))

    def test_track_is_lost_after_the_miss_limit_without_reacquisition(self) -> None:
        engine = FakeDetector([[_apple(20, 20)], [], [], [_apple(20, 20)]])
        results = list(
            self._backend(engine, max_missed_frames=1).track(_detector_frames(5), self.prompt, "apple")
        )
        self.assertEqual(
            [r.status for r in results],
            [ProcessingStatus.SUCCESS] + [ProcessingStatus.MISSING] * 4,
        )
        self.assertEqual(engine.calls, 3)  # no detection runs once the track is lost
        self.assertIsNone(results[-1].processing_duration_s)

    def test_engine_error_becomes_a_failure_at_that_frame(self) -> None:
        engine = FakeDetector([[_apple(20, 20)], [_apple(20, 20)]], fail_at=1)
        results = list(self._backend(engine).track(_detector_frames(3), self.prompt, "apple"))
        self.assertEqual([r.frame_index for r in results], [10, 11])
        self.assertEqual(results[1].status, ProcessingStatus.FAILURE)
        self.assertEqual(results[1].error, "MemoryError: MPS backend out of memory")

    def test_decoding_errors_propagate_without_duplicate_records(self) -> None:
        engine = FakeDetector([[_apple(20, 20)], [_apple(20, 20)]])
        frames = _detector_frames(1)

        def broken_source() -> Iterator[RecordedFrame]:
            yield frames[0]
            raise OSError("corrupt packet")

        results = self._backend(engine).track(broken_source(), self.prompt, "apple")
        self.assertEqual(next(results).frame_index, 10)
        with self.assertRaisesRegex(OSError, "corrupt packet"):
            next(results)
        self.assertEqual(list(results), [])


class AssociationTests(unittest.TestCase):
    def test_prediction_follows_constant_velocity_through_a_miss(self) -> None:
        associator = SingleObjectAssociator(AssociationSettings(min_iou=0.3, gate_diagonals=0.6))
        associator.start(BoundingBox(0.0, 0.0, 10.0, 10.0))
        self.assertIsNotNone(associator.update([_apple(8, 0)]))  # velocity (8, 0) px/frame
        self.assertIsNone(associator.update([]))
        predicted = associator.predicted_box()
        self.assertEqual((predicted.x, predicted.y), (24.0, 0.0))
        # Far from the last box but right where constant velocity says it should be.
        self.assertEqual(associator.update([_apple(24, 1)]).box.x, 24.0)

    def test_low_scores_and_distant_boxes_are_rejected(self) -> None:
        associator = SingleObjectAssociator(
            AssociationSettings(accept_confidence=0.5, max_missed_frames=0)
        )
        associator.start(BoundingBox(0.0, 0.0, 10.0, 10.0))
        self.assertIsNone(associator.update([_apple(0, 0, score=0.4)]))
        self.assertTrue(associator.lost)
        self.assertIsNone(associator.update([_apple(0, 0, score=0.9)]))
        fresh = SingleObjectAssociator()
        fresh.start(BoundingBox(0.0, 0.0, 10.0, 10.0))
        self.assertIsNone(fresh.update([_apple(200, 200)]))

    def test_box_helpers(self) -> None:
        self.assertIsNone(box_from_xyxy(5, 5, 5, 9))
        self.assertIsNone(box_from_xyxy(0, 0, float("nan"), 3))
        self.assertEqual(box_from_xyxy(1, 2, 4, 8), BoundingBox(1.0, 2.0, 3.0, 6.0))
        first = BoundingBox(0.0, 0.0, 10.0, 10.0)
        self.assertAlmostEqual(box_iou(first, BoundingBox(5.0, 0.0, 10.0, 10.0)), 50 / 150)
        self.assertEqual(box_iou(first, BoundingBox(20.0, 20.0, 5.0, 5.0)), 0.0)

    def test_settings_validation(self) -> None:
        with self.assertRaises(ValueError):
            DetectorSettings(device="tpu")
        with self.assertRaises(ValueError):
            DetectorSettings(image_size=100)
        with self.assertRaises(ValueError):
            AssociationSettings(gate_diagonals=0.0)
        self.assertEqual(DetectorSettings(device="cuda:1").device, "cuda:1")


class FakeTorch:
    """Just enough of the torch module surface for device selection."""

    __version__ = "2.99"

    def __init__(self, *, cuda: bool, mps: bool) -> None:
        self.cuda = type("Cuda", (), {"is_available": staticmethod(lambda: cuda)})()
        mps_backend = type("Mps", (), {"is_available": staticmethod(lambda: mps)})()
        self.backends = type("Backends", (), {"mps": mps_backend})()


class DeviceSelectionTests(unittest.TestCase):
    def test_auto_prefers_cuda_then_apple_mps_then_cpu(self) -> None:
        from laser_turret.accelerator import resolve_device

        self.assertEqual(resolve_device("auto", torch=FakeTorch(cuda=True, mps=True)), "cuda:0")
        self.assertEqual(resolve_device("auto", torch=FakeTorch(cuda=False, mps=True)), "mps")
        self.assertEqual(resolve_device("auto", torch=FakeTorch(cuda=False, mps=False)), "cpu")

    def test_explicit_devices_must_exist(self) -> None:
        from laser_turret.accelerator import describe_device, resolve_device

        m1 = FakeTorch(cuda=False, mps=True)
        self.assertEqual(resolve_device("mps", torch=m1), "mps")
        self.assertEqual(resolve_device("cpu", torch=m1), "cpu")
        with self.assertRaises(RuntimeError):
            resolve_device("cuda", torch=m1)
        with self.assertRaises(RuntimeError):
            resolve_device("mps", torch=FakeTorch(cuda=True, mps=False))
        with self.assertRaises(ValueError):
            resolve_device("metal", torch=m1)
        self.assertEqual(describe_device("mps", torch=m1)["accelerator"], "Apple Metal Performance Shaders")

    def test_mps_fallback_is_enabled_without_overriding_a_user_choice(self) -> None:
        import os
        from unittest import mock

        from laser_turret.accelerator import enable_mps_fallback

        with mock.patch.dict(os.environ, {}, clear=True):
            enable_mps_fallback()
            self.assertEqual(os.environ["PYTORCH_ENABLE_MPS_FALLBACK"], "1")
        with mock.patch.dict(os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}, clear=True):
            enable_mps_fallback()
            self.assertEqual(os.environ["PYTORCH_ENABLE_MPS_FALLBACK"], "0")


if __name__ == "__main__":
    unittest.main()
