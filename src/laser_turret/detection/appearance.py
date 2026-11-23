from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, hypot, log
from typing import Any


@dataclass(frozen=True, slots=True)
class AppearanceCandidate:
    bbox: tuple[int, int, int, int]
    score: float
    template_score: float
    histogram_score: float
    confirmations: int
    source: str


@dataclass(frozen=True, slots=True)
class AppearanceMatch:
    score: float
    template_score: float
    histogram_score: float
    aspect_score: float


@dataclass(frozen=True, slots=True)
class _AppearanceReference:
    grayscale: Any
    histogram: Any

    @property
    def aspect_ratio(self) -> float:
        height, width = self.grayscale.shape[:2]
        return width / height


class AppearanceReacquirer:
    """Conservative whole-frame target search after a single-object tracker loses lock."""

    def __init__(
        self,
        cv2: Any,
        frame: Any,
        bbox: Sequence[int | float],
        *,
        score_threshold: float = 0.88,
        foreground_score_threshold: float = 0.70,
        required_confirmations: int = 15,
        template_scales: Sequence[float] = (0.85, 1.0, 1.15),
        maximum_references: int = 3,
        background_learning_frames: int = 10,
        template_search_interval: int = 3,
    ) -> None:
        if not 0.0 <= score_threshold <= 1.0:
            raise ValueError("score_threshold must be in [0, 1]")
        if not 0.0 <= foreground_score_threshold <= 1.0:
            raise ValueError("foreground_score_threshold must be in [0, 1]")
        if required_confirmations < 1:
            raise ValueError("required_confirmations must be positive")
        if not template_scales or any(scale <= 0.0 for scale in template_scales):
            raise ValueError("template scales must be positive")
        if background_learning_frames < 1:
            raise ValueError("background_learning_frames must be positive")
        if template_search_interval < 1:
            raise ValueError("template_search_interval must be positive")
        self.cv2 = cv2
        self.score_threshold = score_threshold
        self.foreground_score_threshold = foreground_score_threshold
        self.required_confirmations = required_confirmations
        self.template_scales = tuple(template_scales)
        self._references: deque[_AppearanceReference] = deque(maxlen=maximum_references)
        self.background_learning_frames = background_learning_frames
        self.template_search_interval = template_search_interval
        self._search_calls = 0
        self._background_gray: Any | None = None
        self._background_samples = 0
        self._background_learning_armed = False
        self._pending_center: tuple[float, float] | None = None
        self._pending_confirmations = 0
        self.last_candidate: AppearanceCandidate | None = None
        self.update_reference(frame, bbox)

    def start_loss(self) -> None:
        self.reset_pending()
        self._background_gray = None
        self._background_samples = 0
        self._background_learning_armed = True

    def note_scene_change(self) -> None:
        """Arm empty-scene learning after the first substantial loss-period motion."""
        if self._background_samples >= self.background_learning_frames:
            return
        self._background_gray = None
        self._background_samples = 0
        self._background_learning_armed = True

    @staticmethod
    def _clipped_bbox(frame: Any, bbox: Sequence[int | float]) -> tuple[int, int, int, int]:
        frame_height, frame_width = frame.shape[:2]
        x, y, width, height = (round(float(value)) for value in bbox)
        x = max(0, min(x, frame_width - 1))
        y = max(0, min(y, frame_height - 1))
        width = max(0, min(width, frame_width - x))
        height = max(0, min(height, frame_height - y))
        return x, y, width, height

    def _histogram(self, image: Any) -> Any:
        hsv = self.cv2.cvtColor(image, self.cv2.COLOR_BGR2HSV)
        histogram = self.cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        return self.cv2.normalize(histogram, histogram, alpha=1.0, norm_type=self.cv2.NORM_L1)

    def update_reference(self, frame: Any, bbox: Sequence[int | float]) -> bool:
        x, y, width, height = self._clipped_bbox(frame, bbox)
        if width < 12 or height < 12:
            return False
        region = frame[y : y + height, x : x + width]
        grayscale = self.cv2.cvtColor(region, self.cv2.COLOR_BGR2GRAY)
        self._references.append(
            _AppearanceReference(grayscale=grayscale.copy(), histogram=self._histogram(region))
        )
        return True

    def reset_pending(self) -> None:
        self._pending_center = None
        self._pending_confirmations = 0
        self.last_candidate = None

    def score_bbox(self, frame: Any, bbox: Sequence[int | float]) -> AppearanceMatch | None:
        x, y, width, height = self._clipped_bbox(frame, bbox)
        if width < 12 or height < 12 or not self._references:
            return None
        region = frame[y : y + height, x : x + width]
        region_gray = self.cv2.cvtColor(region, self.cv2.COLOR_BGR2GRAY)
        region_histogram = self._histogram(region)
        region_aspect = width / height
        matches: list[AppearanceMatch] = []
        for reference in self._references:
            resized_reference = self.cv2.resize(
                reference.grayscale,
                (width, height),
                interpolation=(
                    self.cv2.INTER_AREA
                    if reference.grayscale.shape[0] > height
                    else self.cv2.INTER_LINEAR
                ),
            )
            raw_template_score = float(
                self.cv2.matchTemplate(
                    region_gray,
                    resized_reference,
                    self.cv2.TM_CCOEFF_NORMED,
                )[0, 0]
            )
            template_score = max(0.0, min(1.0, raw_template_score))
            histogram_correlation = self.cv2.compareHist(
                reference.histogram,
                region_histogram,
                self.cv2.HISTCMP_CORREL,
            )
            histogram_score = max(0.0, min(1.0, (histogram_correlation + 1.0) / 2.0))
            aspect_score = exp(-abs(log(max(region_aspect, 1e-6) / reference.aspect_ratio)))
            matches.append(
                AppearanceMatch(
                    score=0.5 * template_score + 0.3 * histogram_score + 0.2 * aspect_score,
                    template_score=template_score,
                    histogram_score=histogram_score,
                    aspect_score=aspect_score,
                )
            )
        return max(matches, key=lambda match: match.score)

    def _learn_background(self, frame_gray: Any) -> bool:
        if self._background_samples == 0:
            self._background_gray = frame_gray.copy()
        elif self._background_samples < self.background_learning_frames:
            self._background_gray = self.cv2.addWeighted(
                self._background_gray, 0.8, frame_gray, 0.2, 0.0
            )
        self._background_samples += 1
        return self._background_samples >= self.background_learning_frames

    def _foreground_candidates(self, frame: Any, frame_gray: Any) -> list[AppearanceCandidate]:
        if self._background_gray is None or not self._references:
            return []
        difference = self.cv2.absdiff(self._background_gray, frame_gray)
        _, foreground = self.cv2.threshold(difference, 25, 255, self.cv2.THRESH_BINARY)
        noise_kernel = self.cv2.getStructuringElement(self.cv2.MORPH_ELLIPSE, (5, 5))
        foreground = self.cv2.morphologyEx(foreground, self.cv2.MORPH_OPEN, noise_kernel)
        foreground = self.cv2.morphologyEx(foreground, self.cv2.MORPH_CLOSE, noise_kernel)
        foreground = self.cv2.dilate(foreground, None, iterations=1)
        contours, _ = self.cv2.findContours(
            foreground, self.cv2.RETR_EXTERNAL, self.cv2.CHAIN_APPROX_SIMPLE
        )
        frame_area = frame.shape[0] * frame.shape[1]
        frame_height, frame_width = frame.shape[:2]
        reference_aspects = [reference.aspect_ratio for reference in self._references]
        reference_height = max(reference.grayscale.shape[0] for reference in self._references)
        boxes: list[tuple[int, int, int, int]] = []
        for contour in contours:
            area = self.cv2.contourArea(contour)
            if area < frame_area * 0.0005 or area > frame_area * 0.5:
                continue
            boxes.append(tuple(int(value) for value in self.cv2.boundingRect(contour)))

        # Transparent objects often differ from the empty scene only at their cap,
        # label, and base. Merge vertically aligned pieces without joining a hand
        # entering from a frame edge to the target below it.
        merged = True
        while merged:
            merged = False
            for first_index, first in enumerate(boxes):
                x1, y1, width1, height1 = first
                for second_index in range(first_index + 1, len(boxes)):
                    x2, y2, width2, height2 = boxes[second_index]
                    overlap = max(0, min(x1 + width1, x2 + width2) - max(x1, x2))
                    overlap_fraction = overlap / max(1, min(width1, width2))
                    vertical_gap = max(y1 - (y2 + height2), y2 - (y1 + height1), 0)
                    if overlap_fraction < 0.3 or vertical_gap > reference_height * 0.55:
                        continue
                    left = min(x1, x2)
                    top = min(y1, y2)
                    right = max(x1 + width1, x2 + width2)
                    bottom = max(y1 + height1, y2 + height2)
                    boxes[first_index] = (left, top, right - left, bottom - top)
                    boxes.pop(second_index)
                    merged = True
                    break
                if merged:
                    break

        candidates: list[AppearanceCandidate] = []
        for x, y, width, height in boxes:
            bbox_area = width * height
            if bbox_area < frame_area * 0.002 or bbox_area > frame_area * 0.5:
                continue
            if width < 8 or height < 8:
                continue
            if x <= 1 or y <= 1 or x + width >= frame_width - 1 or y + height >= frame_height - 1:
                continue
            aspect = width / height
            aspect_score = max(
                exp(-abs(log(max(aspect, 1e-6) / reference_aspect)))
                for reference_aspect in reference_aspects
            )
            region = frame[y : y + height, x : x + width]
            histogram = self._histogram(region)
            histogram_score = max(
                max(
                    0.0,
                    min(
                        1.0,
                        (
                            self.cv2.compareHist(
                                reference.histogram,
                                histogram,
                                self.cv2.HISTCMP_CORREL,
                            )
                            + 1.0
                        )
                        / 2.0,
                    ),
                )
                for reference in self._references
            )
            score = 0.7 * aspect_score + 0.3 * histogram_score
            candidates.append(
                AppearanceCandidate(
                    bbox=(x, y, width, height),
                    score=score,
                    template_score=aspect_score,
                    histogram_score=histogram_score,
                    confirmations=0,
                    source="foreground_shape_histogram",
                )
            )
        return candidates

    def search(self, frame: Any) -> AppearanceCandidate | None:
        self._search_calls += 1
        frame_gray = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2GRAY)
        if not self._background_learning_armed:
            self.reset_pending()
            return None
        if self._background_samples < self.background_learning_frames:
            self._learn_background(frame_gray)
            self.reset_pending()
            return None
        frame_height, frame_width = frame_gray.shape[:2]
        candidates = self._foreground_candidates(frame, frame_gray)

        strong_foreground = any(
            candidate.score >= self.foreground_score_threshold for candidate in candidates
        )
        run_template_search = (
            not strong_foreground and self._search_calls % self.template_search_interval == 0
        )
        if run_template_search:
            for reference in self._references:
                reference_height, reference_width = reference.grayscale.shape[:2]
                for scale in self.template_scales:
                    width = max(8, round(reference_width * scale))
                    height = max(8, round(reference_height * scale))
                    if width >= frame_width or height >= frame_height:
                        continue
                    template = self.cv2.resize(
                        reference.grayscale,
                        (width, height),
                        interpolation=(
                            self.cv2.INTER_AREA if scale < 1.0 else self.cv2.INTER_LINEAR
                        ),
                    )
                    result = self.cv2.matchTemplate(
                        frame_gray, template, self.cv2.TM_CCOEFF_NORMED
                    )
                    _, template_score, _, location = self.cv2.minMaxLoc(result)
                    x, y = location
                    region = frame[y : y + height, x : x + width]
                    histogram_correlation = self.cv2.compareHist(
                        reference.histogram,
                        self._histogram(region),
                        self.cv2.HISTCMP_CORREL,
                    )
                    histogram_score = max(
                        0.0, min(1.0, (histogram_correlation + 1.0) / 2.0)
                    )
                    normalized_template_score = max(0.0, min(1.0, float(template_score)))
                    score = 0.8 * normalized_template_score + 0.2 * histogram_score
                    candidate = AppearanceCandidate(
                        bbox=(x, y, width, height),
                        score=score,
                        template_score=normalized_template_score,
                        histogram_score=histogram_score,
                        confirmations=0,
                        source="multiscale_template_histogram",
                    )
                    candidates.append(candidate)

        if not candidates and not run_template_search:
            self.last_candidate = None
            return None

        best = max(candidates, key=lambda candidate: candidate.score, default=None)

        required_score = (
            self.foreground_score_threshold
            if best is not None and best.source == "foreground_shape_histogram"
            else self.score_threshold
        )
        if best is None or best.score < required_score:
            self.reset_pending()
            return None

        x, y, width, height = best.bbox
        center = (x + width / 2.0, y + height / 2.0)
        consistency_radius = 0.6 * max(width, height)
        if (
            self._pending_center is not None
            and hypot(center[0] - self._pending_center[0], center[1] - self._pending_center[1])
            <= consistency_radius
        ):
            self._pending_confirmations += 1
        else:
            self._pending_confirmations = 1
        self._pending_center = center
        confirmed = AppearanceCandidate(
            bbox=best.bbox,
            score=best.score,
            template_score=best.template_score,
            histogram_score=best.histogram_score,
            confirmations=self._pending_confirmations,
            source=best.source,
        )
        self.last_candidate = confirmed
        if self._pending_confirmations < self.required_confirmations:
            return None
        self.reset_pending()
        return confirmed
