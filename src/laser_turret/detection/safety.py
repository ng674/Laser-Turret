from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class SceneSafetyObservation:
    face_boxes: tuple[tuple[int, int, int, int], ...]
    motion_fraction: float
    maximum_motion_fraction: float

    @property
    def automatic_reacquisition_allowed(self) -> bool:
        return not self.face_boxes and self.motion_fraction <= self.maximum_motion_fraction


class PersonFaceSafetyGate:
    """Block automatic search for faces or while the scene is changing."""

    def __init__(
        self,
        cv2: Any,
        *,
        maximum_motion_fraction: float = 0.02,
        face_detection_interval: int = 5,
    ) -> None:
        if not 0.0 <= maximum_motion_fraction <= 1.0:
            raise ValueError("maximum_motion_fraction must be in [0, 1]")
        if face_detection_interval < 1:
            raise ValueError("face_detection_interval must be positive")
        self.cv2 = cv2
        self.maximum_motion_fraction = maximum_motion_fraction
        self.face_detection_interval = face_detection_interval
        self._inspection_count = 0
        self._last_face_boxes: tuple[tuple[int, int, int, int], ...] = ()
        self._previous_motion_frame: Any | None = None
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._face_detector = cv2.CascadeClassifier(str(cascade_path))
        if self._face_detector.empty():
            raise RuntimeError(f"could not load face safety cascade: {cascade_path}")
        eye_cascade_path = Path(cv2.data.haarcascades) / "haarcascade_eye_tree_eyeglasses.xml"
        self._eye_detector = cv2.CascadeClassifier(str(eye_cascade_path))
        if self._eye_detector.empty():
            raise RuntimeError(f"could not load eye safety cascade: {eye_cascade_path}")

    def inspect(self, frame: Any) -> SceneSafetyObservation:
        self._inspection_count += 1
        grayscale = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY)
        if self._inspection_count == 1 or self._inspection_count % self.face_detection_interval == 0:
            face_grayscale = self.cv2.equalizeHist(grayscale)
            detected = self._face_detector.detectMultiScale(
                face_grayscale,
                scaleFactor=1.1,
                minNeighbors=5,
                # The tracker runs at 640x360. Smaller detections repeatedly mistake
                # product labels and floor texture for faces.
                minSize=(60, 60),
            )
            face_boxes_list: list[tuple[int, int, int, int]] = []
            for box in detected:
                x, y, width, height = (int(value) for value in box)
                upper_face = face_grayscale[y : y + round(height * 0.65), x : x + width]
                eyes = self._eye_detector.detectMultiScale(
                    upper_face,
                    scaleFactor=1.1,
                    minNeighbors=4,
                    minSize=(12, 12),
                )
                if len(eyes) > 0:
                    face_boxes_list.append((x, y, width, height))
            self._last_face_boxes = tuple(face_boxes_list)
        face_boxes = self._last_face_boxes

        motion_frame = self.cv2.GaussianBlur(grayscale, (5, 5), 0)
        motion_fraction = 0.0
        if self._previous_motion_frame is not None:
            difference = self.cv2.absdiff(self._previous_motion_frame, motion_frame)
            _, changed = self.cv2.threshold(difference, 20, 255, self.cv2.THRESH_BINARY)
            changed = self.cv2.dilate(changed, None, iterations=1)
            motion_fraction = self.cv2.countNonZero(changed) / changed.size
        self._previous_motion_frame = motion_frame
        return SceneSafetyObservation(
            face_boxes=face_boxes,
            motion_fraction=motion_fraction,
            maximum_motion_fraction=self.maximum_motion_fraction,
        )
