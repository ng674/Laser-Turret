"""Final authority over light pulses on the live turret.

The firing agent (or rule) only proposes a pulse. A pulse is sent when every
check below passes; otherwise the reasons are logged and shown on screen.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ..tracking.single_target import BoundingBox


@dataclass(frozen=True, slots=True)
class FireGateSettings:
    min_interval_s: float = 0.3
    """Seconds between pulses (the Pico itself enforces 0.1 s after a pulse)."""
    max_pulses_per_track: int = 1
    """One pulse per toss, as in training."""
    max_pulses_per_session: int = 100
    veto_margin_px: float = 60.0
    """Refuse when the beam's image point is this close to a person or face box."""
    box_margin_px: float = 4.0
    """The beam's image point must fall inside the target box grown by this much."""

    def __post_init__(self) -> None:
        if not all(
            math.isfinite(v) for v in (self.min_interval_s, self.veto_margin_px, self.box_margin_px)
        ):
            raise ValueError("pulse gate settings must be finite")
        if self.min_interval_s < 0.2:
            raise ValueError("min_interval_s must be at least 0.2 s")
        if (
            type(self.max_pulses_per_track) is not int
            or type(self.max_pulses_per_session) is not int
            or self.max_pulses_per_track < 1
            or self.max_pulses_per_session < 1
        ):
            raise ValueError("pulse limits must be positive")
        if self.veto_margin_px < 0.0 or self.box_margin_px < 0.0:
            raise ValueError("margins must be non-negative")


def _distance_to_box(point: tuple[float, float], box: BoundingBox) -> float:
    x, y = point
    dx = max(box.x - x, 0.0, x - (box.x + box.width))
    dy = max(box.y - y, 0.0, y - (box.y + box.height))
    return (dx * dx + dy * dy) ** 0.5


class FireGate:
    def __init__(self, settings: FireGateSettings | None = None) -> None:
        self.settings = settings or FireGateSettings()
        self.session_pulses = 0
        self.last_pulse_s: float | None = None

    def reasons(
        self,
        *,
        now_s: float,
        operator_enabled: bool,
        light_armed: bool,
        track_fresh: bool,
        track_lost: bool,
        acquiring: bool,
        servos_active: bool,
        at_limit: bool,
        beam_px: tuple[float, float] | None,
        target_box: BoundingBox | None,
        veto_boxes: Sequence[BoundingBox],
        track_pulses: int,
    ) -> list[str]:
        """Empty when a pulse is allowed; otherwise why not."""

        settings = self.settings
        reasons = []
        boxes = [*veto_boxes] + ([] if target_box is None else [target_box])
        if (
            not math.isfinite(now_s)
            or any(
                not all(math.isfinite(v) for v in (box.x, box.y, box.width, box.height))
                or box.width <= 0
                or box.height <= 0
                for box in boxes
            )
            or (beam_px is not None and not all(math.isfinite(v) for v in beam_px))
        ):
            return ["invalid pulse geometry or timestamp"]
        if not operator_enabled:
            reasons.append("fire not enabled by operator")
        if not light_armed:
            reasons.append("light not armed")
        if not track_fresh or track_lost:
            reasons.append("target track stale or lost")
        if acquiring:
            reasons.append("track still acquiring")
        if not servos_active:
            reasons.append("servos not active")
        if at_limit:
            reasons.append("joint at travel limit")
        if track_pulses >= settings.max_pulses_per_track:
            reasons.append("already pulsed this target")
        if self.session_pulses >= settings.max_pulses_per_session:
            reasons.append("session pulse limit reached")
        if self.last_pulse_s is not None and now_s - self.last_pulse_s < settings.min_interval_s:
            reasons.append("too soon after the last pulse")
        if beam_px is None or target_box is None:
            reasons.append("beam point or target box unknown")
        else:
            box = target_box
            margin = settings.box_margin_px
            inside = (
                box.x - margin <= beam_px[0] <= box.x + box.width + margin
                and box.y - margin <= beam_px[1] <= box.y + box.height + margin
            )
            if not inside:
                reasons.append("beam not on the target box")
            if any(
                _distance_to_box(beam_px, veto) <= settings.veto_margin_px for veto in veto_boxes
            ):
                reasons.append("person or face near the beam")
        return reasons

    def record_pulse(self, now_s: float) -> None:
        self.session_pulses += 1
        self.last_pulse_s = now_s
