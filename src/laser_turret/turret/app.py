"""Experimental PPO/PID tracking with supervised motor and bounded optical modes.

Vision mode is the default and opens no serial ports. Learned firing decisions
stay dry except in explicitly selected fire mode. Physical output requires a
measured calibration, verified alignment, explicit CLI opt-in and the f key.
Motors require verified signs and the operator's m key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..integration.vision_sim import CameraIntrinsics
from ..simulation.plant import TwoAxisPlant
from ..tracking.single_target import BoundingBox
from ..yolo_world import Detection, SingleObjectAssociator
from .config import LiveTurretConfig, load_live_config
from .fire_gate import FireGate
from .geometry import CameraGeometry, CameraMount, load_axis_mappings
from .light import LightFault
from .policies import LiveFiring, LiveTracker, PolicyBundle, load_policy_bundle
from .servo_bus import JointState
from .targets import VETO_CLASSES, TargetClass, detector_classes, format_targets, parse_targets
from .track import AimFeatures, LiveTargetTrack

MODES = ("vision", "aim-check", "motors", "fire")
DEFAULT_CONFIG = Path("config/live_turret.toml")


# ----- hardware-facing interfaces (real or simulated) ---------------------------
class Camera(Protocol):
    def read(self) -> Any | None: ...

    def close(self) -> None: ...


class Detector(Protocol):
    def set_classes(self, classes: Sequence[str]) -> None: ...

    def detect(self, image_bgr: Any) -> list[Detection]: ...


class Joints(Protocol):
    limits: tuple[tuple[float, float], tuple[float, float]]

    def read(self) -> JointState: ...

    def command(self, pan_rad: float, tilt_rad: float) -> None: ...

    def close(self) -> None: ...


class Light(Protocol):
    armed: bool

    def arm(self) -> None: ...

    def heartbeat(self) -> None: ...

    def pulse(self) -> None: ...

    def off(self) -> None: ...


class SimulatedJoints:
    """Vision mode: the simulator's plant stands in for the servos."""

    def __init__(self, bundle: PolicyBundle, limits, clock: Callable[[], float]) -> None:
        episode = bundle.experiment.episode
        (pan_min, pan_max), (tilt_min, tilt_max) = limits
        self.limits = limits
        self.clock = clock
        self.plant = TwoAxisPlant(
            pan_min_rad=pan_min,
            pan_max_rad=pan_max,
            tilt_min_rad=tilt_min,
            tilt_max_rad=tilt_max,
            max_rate_rad_s=episode.max_rate_rad_s,
            max_accel_rad_s2=episode.max_accel_rad_s2,
            actuator_lag_s=episode.actuator_lag_s,
            tracking_time_s=episode.tracking_time_s,
        )
        self._last = clock()
        self._target = (0.0, 0.0)

    def read(self) -> JointState:
        from ..control.pid import ControlMode, JointCommand

        now = self.clock()
        dt = min(max(now - self._last, 0.0), 0.1)
        self._last = now
        if dt > 0.0:
            command = JointCommand(
                0, self.plant.time_s, self.plant.time_s + 1.0, ControlMode.ACTIVE, *self._target
            )
            self.plant.step(command, dt)
        plant = self.plant
        return JointState(
            now,
            plant.pan_rad,
            plant.tilt_rad,
            0,
            0,
            plant.pan_rad <= plant.pan_min_rad + 1e-3 or plant.pan_rad >= plant.pan_max_rad - 1e-3,
            plant.tilt_rad <= plant.tilt_min_rad + 1e-3
            or plant.tilt_rad >= plant.tilt_max_rad - 1e-3,
        )

    def command(self, pan_rad: float, tilt_rad: float) -> None:
        self._target = (pan_rad, tilt_rad)

    def close(self) -> None:
        return None


class ServoJoints:
    def __init__(self, servos: Any) -> None:
        self.servos = servos
        self.limits = (servos.pan.limits_rad, servos.tilt.limits_rad)

    def read(self) -> JointState:
        return self.servos.read()

    def command(self, pan_rad: float, tilt_rad: float) -> None:
        self.servos.command(pan_rad, tilt_rad)

    def close(self) -> None:
        self.servos.disable()


class NoLight:
    """Vision and motors modes: there is no light source to drive."""

    armed = False

    def arm(self) -> None:
        raise LightFault("this mode has no light source")

    def heartbeat(self) -> None:
        return None

    def pulse(self) -> None:
        raise LightFault("this mode has no light source")

    def off(self) -> None:
        return None


# ----- runtime ---------------------------------------------------------------------
@dataclass
class StepRecord:
    frame_id: int
    time_s: float
    loop_hz: float | None
    detections: int
    vetoes: int
    track: str | None
    aim_error_deg: float | None
    command: tuple[float, float] | None
    held: str | None
    wants_pulse: bool
    gate_reasons: list[str]
    pulsed: bool
    would_pulse: bool


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


class TurretRuntime:
    def __init__(
        self,
        *,
        config: LiveTurretConfig,
        mode: str,
        targets: Sequence[TargetClass],
        camera: Camera,
        detector: Detector,
        joints: Joints,
        light: Light,
        bundle: PolicyBundle,
        geometry: CameraGeometry,
        tracker_kind: str,
        firing_kind: str,
        log: Callable[[dict[str, Any]], None] = lambda record: None,
        clock: Callable[[], float] = time.monotonic,
        face_boxes: Callable[[Any], list[BoundingBox]] | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.config = config
        self.mode = mode
        self.camera = camera
        self.detector = detector
        self.joints = joints
        self.light = light
        self.bundle = bundle
        self.geometry = geometry
        self.log = log
        self.clock = clock
        self.face_boxes = face_boxes
        self.tracker = LiveTracker(tracker_kind, bundle, joints.limits)
        self.firing = LiveFiring(firing_kind, bundle)
        self.gate = FireGate(config.gate)
        self.associator = SingleObjectAssociator(config.detection.association)
        self.track: LiveTargetTrack | None = None
        self.track_box: BoundingBox | None = None
        self.track_count = 0
        self.fire_enabled = False
        self._arm_deadline_s: float | None = None
        self._arm_pulses = 0
        self._pending_disarm_s: float | None = None
        self.manual_hold = False
        self.typing: str | None = None
        self.message = ""
        self.running = True
        self.camera_failures = 0
        self._previous_joints: JointState | None = None
        self._joint_rate = (0.0, 0.0)
        self._last_step_s: float | None = None
        self._previous_frame_id: int | None = None
        self._valid_track_frames = 0
        self._loop_hz: float | None = None
        self.last_image: Any | None = None
        self.last_detections: list[Detection] = []
        self.last_vetoes: list[BoundingBox] = []
        self.last_features: AimFeatures | None = None
        self.last_beam_px: tuple[float, float] | None = None
        self.last_record: StepRecord | None = None
        self.targets: tuple[TargetClass, ...] = ()
        self.set_targets(targets)

    # ----- operator controls -------------------------------------------------------
    def set_targets(self, targets: Sequence[TargetClass]) -> None:
        self.targets = tuple(targets)
        self.detector.set_classes(detector_classes(self.targets))
        self._end_track("targets changed")
        self.message = f"tracking: {format_targets(self.targets)}"
        self.log({"event": "targets", "targets": format_targets(self.targets)})

    def disarm_light(self, reason: str) -> None:
        active = self.fire_enabled or self.light.armed or self._pending_disarm_s is not None
        self.fire_enabled = False
        self._arm_deadline_s = None
        self._pending_disarm_s = None
        if active:
            self.light.off()
            self.log({"event": "light_disarmed", "reason": reason})

    def toggle_fire(self) -> None:
        if self.mode != "fire":
            self.message = "Dry mode: Pico disconnected"
            return
        if self.fire_enabled or self.light.armed:
            self.disarm_light("operator disarm")
            self.message = "Laser DISARMED"
            return
        record = self.last_record
        now = self.clock()
        if (
            record is None
            or record.held is not None
            or self.last_vetoes
            or self.typing is not None
            or self.manual_hold
            or not self.joints.enabled
            or self.track is None
            or self.track.stale(now)
            or not 0 <= now - record.time_s <= 0.150
        ):
            self.message = "Cannot arm: need fresh, unobstructed tracking with motors enabled"
            return
        blocking = [
            reason
            for reason in record.gate_reasons
            if reason not in ("fire not enabled by operator", "light not armed")
        ]
        if blocking:
            self.message = "Cannot arm: " + blocking[0]
            return
        self._read_joints()  # independently supervised feedback must still be current
        self.light.arm()  # ARM starts at GP0 LOW; it never emits a pulse
        self.fire_enabled = True
        self._arm_pulses = 0
        self._arm_deadline_s = self.clock() + self.config.light.arm_timeout_s
        self.log(
            {
                "event": "light_armed",
                "expires_s": self._arm_deadline_s,
                "pulse_budget": self.config.light.max_pulses_per_arm,
            }
        )
        self.message = "Laser ARMED: learned decision may request a bounded pulse"

    def handle_key(self, key: int) -> None:
        """Keys from the OpenCV window (``-1`` means none)."""

        if key < 0:
            return
        key &= 0xFF
        if self.typing is not None:
            if key in (13, 10):
                try:
                    self.set_targets(
                        parse_targets(self.typing, diameters=self.config.diameter_table)
                    )
                except ValueError as error:
                    self.message = str(error)
                self.typing = None
            elif key == 27:
                self.typing, self.message = None, "target entry cancelled"
            elif key in (8, 127):
                self.typing = self.typing[:-1]
            elif 32 <= key <= 126 and len(self.typing) < 120:
                self.typing += chr(key)
            return
        if key in (ord("q"), 27):
            self.disarm_light("operator quit")
            self.running = False
        elif key == ord("f"):
            self.toggle_fire()
        elif key == ord("t"):
            self.disarm_light("target entry")
            self.manual_hold = True
            self.typing = ""
            self.message = "type objects to track, Enter to apply, Esc to cancel"
        elif key == ord("h"):
            self.disarm_light("operator hold/release")
            self.manual_hold = not self.manual_hold
            self.message = "HOLD" if self.manual_hold else "hold released"
        elif key == ord("m") and self.mode in ("motors", "fire"):
            self.joints.enable()
            self.message = "Motor enable requested; laser remains DISARMED"

    # ----- one frame -------------------------------------------------------------------
    def _end_track(self, reason: str) -> None:
        self.disarm_light(reason)
        if self.track is not None:
            self.log(
                {
                    "event": "track_end",
                    "target": self.track.target.prompt,
                    "reason": reason,
                    "pulses": self.track.pulses,
                }
            )
        self.track = None
        self.track_box = None
        self.last_features = None
        self.firing.reset()

    def _target_for(self, label: str) -> TargetClass | None:
        return next((target for target in self.targets if target.prompt == label), None)

    def _update_track(
        self, detections: list[Detection], capture_s: float, received_s: float
    ) -> None:
        self._matched_this_frame = False
        if self.track is not None:
            label = self.track.target.prompt
            match = self.associator.update([d for d in detections if d.label == label])
            if match is not None:
                self._matched_this_frame = True
                located = self.geometry.locate(match.box, self.track.target.diameter_m)
                self.track.observe(located.point_m, located.covariance, capture_s, received_s)
                self.track_box = match.box
            else:
                self.track.observe(None, None, capture_s, received_s)
            if self.track.lost or self.associator.lost:
                self._end_track("lost")
        if self.track is None:
            minimum = self.config.detection.target_min_confidence
            candidates = [
                d
                for d in detections
                if self._target_for(d.label) is not None and d.score >= minimum
            ]
            if candidates:
                best = max(candidates, key=lambda d: d.score)
                target = self._target_for(best.label)
                assert target is not None
                located = self.geometry.locate(best.box, target.diameter_m)
                experiment = self.bundle.experiment
                self.track = LiveTargetTrack(
                    target,
                    experiment.episode.world,
                    experiment.episode,
                    point_m=located.point_m,
                    covariance=located.covariance,
                    capture_time_s=capture_s,
                    received_s=received_s,
                )
                self._matched_this_frame = True
                self.associator.start(best.box)
                self.track_box = best.box
                self.track_count += 1
                self.tracker.reset()
                self.firing.reset()
                self.log(
                    {
                        "event": "track_start",
                        "target": target.prompt,
                        "score": best.score,
                        "range_m": located.range_m,
                    }
                )

    def _read_joints(self) -> JointState:
        state = self.joints.read()
        previous = self._previous_joints
        if previous is not None and state.time_s > previous.time_s:
            dt = state.time_s - previous.time_s
            rate = (
                (state.pan_rad - previous.pan_rad) / dt,
                (state.tilt_rad - previous.tilt_rad) / dt,
            )
            self._joint_rate = tuple(
                0.5 * old + 0.5 * new for old, new in zip(self._joint_rate, rate)
            )
        self._previous_joints = state
        return state

    def step(self) -> StepRecord | None:
        try:
            return self._step()
        except BaseException:
            self.disarm_light("runtime fault")
            raise

    def _step(self) -> StepRecord | None:
        now = self.clock()
        if self._pending_disarm_s is not None and now >= self._pending_disarm_s:
            self.disarm_light("manual arm pulse budget exhausted")
        if self.fire_enabled and self._arm_deadline_s is not None and now >= self._arm_deadline_s:
            self.disarm_light("manual arm window expired")
        packet = self.camera.read()
        if packet is None:
            self.disarm_light("camera unavailable")
            self._valid_track_frames = 0
            if getattr(self.camera, "exhausted", False):
                self.running = False
            self.camera_failures += 1
            joints = self._read_joints()
            if hasattr(self.joints, "hold"):
                self.joints.hold()
            else:
                self.joints.command(joints.pan_rad, joints.tilt_rad)
            if self.camera_failures > 30:
                raise RuntimeError("camera stopped delivering frames")
            return None
        self.camera_failures = 0
        if self._previous_frame_id is not None and packet.frame_id <= self._previous_frame_id:
            raise ValueError("camera frame ids did not advance")
        self._previous_frame_id = packet.frame_id
        self.last_image = packet.image
        received_s = packet.received_monotonic_s
        capture_s = received_s - self.config.camera.capture_latency_s
        detections = self.detector.detect(packet.image)
        # Freshness and joint feedback must be evaluated AFTER potentially slow inference.
        now = self.clock()
        joints = self._read_joints()
        if (
            not math.isfinite(received_s)
            or received_s > now
            or (self._last_step_s is not None and now <= self._last_step_s)
        ):
            raise ValueError("invalid camera/decision timestamp")
        if self._last_step_s is not None:
            rate = 1.0 / (now - self._last_step_s)
            self._loop_hz = rate if self._loop_hz is None else 0.8 * self._loop_hz + 0.2 * rate
        self._last_step_s = now
        veto_floor = self.config.detection.veto_min_confidence
        vetoes = [d.box for d in detections if d.label in VETO_CLASSES and d.score >= veto_floor]
        if self.face_boxes is not None:
            vetoes += self.face_boxes(packet.image)
        targets = [d for d in detections if self._target_for(d.label) is not None]
        self.last_detections, self.last_vetoes = targets, vetoes
        self._update_track(targets, capture_s, received_s)
        self._valid_track_frames = self._valid_track_frames + 1 if self._matched_this_frame else 0

        held: str | None = None
        command: tuple[float, float] | None = None
        features: AimFeatures | None = None
        (pan_min, pan_max), (tilt_min, tilt_max) = self.joints.limits
        if self.manual_hold:
            held = "operator hold"
        elif self.mode in ("motors", "fire") and not self.joints.enabled:
            held = "motors disabled; press m to enable"
        elif self._loop_hz is not None and self._loop_hz < self.config.control.min_loop_hz:
            held = f"loop {self._loop_hz:.0f} Hz below {self.config.control.min_loop_hz:.0f} Hz"
        if self.track is not None:
            features = self.track.features(now, joints.pan_rad, joints.tilt_rad)
            if held is None and features.acquiring:
                held = "acquiring"
            elif held is None and self._valid_track_frames < 3:
                held = "confirming recovered target"
            elif held is None and (
                self.track.stale(now) or self.track.lost or not self._matched_this_frame
            ):
                held = "stale or lost track"
            if held is None:
                target = self.tracker.target(
                    self.track, features, joints.pan_rad, joints.tilt_rad, self._joint_rate, now
                )
                command = (
                    _clamp(target[0], pan_min, pan_max),
                    _clamp(target[1], tilt_min, tilt_max),
                )
        elif held is None:
            held = "no visible target; holding position and searching"
        if command is None:
            command_out = (joints.pan_rad, joints.tilt_rad)  # HOLD: stay where we are
        else:
            command_out = command
        if held is not None and hasattr(self.joints, "hold"):
            self.joints.hold()
        elif hasattr(self.joints, "command_observed"):
            self.joints.command_observed(*command_out, capture_s)
        else:
            self.joints.command(*command_out)
        self.last_features = features

        # The policy only proposes; physical output has independent operator/gate checks.
        fresh = (
            self.track is not None
            and self._matched_this_frame
            and self._valid_track_frames >= 3
            and not self.track.stale(self.clock())
        )
        if self.mode == "fire" and (held is not None or not fresh or vetoes):
            self.disarm_light("tracking held/lost or person/face visible")
        if self.fire_enabled:
            if self._arm_deadline_s is None or self.clock() >= self._arm_deadline_s:
                self.disarm_light("manual arm window expired")
            else:
                self.light.heartbeat()  # never serviced in a background thread
        now = self.clock()  # include Pico round-trip in observation freshness
        wants = False
        reasons: list[str] = []
        pulsed = would_pulse = False
        beam_px = None
        if self.track is not None and features is not None:
            wants = self.firing.wants_to_fire(self.track, features)
            if self.mode == "fire":
                # A policy call can stall too. Recheck independent feedback and
                # real time AFTER it before granting a physical pulse.
                joints = self._read_joints()
            now = self.clock()
            if self.fire_enabled and (self._arm_deadline_s is None or now >= self._arm_deadline_s):
                self.disarm_light("manual arm window expired during policy evaluation")
            range_m = float(np.linalg.norm(features.aim_point_m))
            beam_px = self.geometry.project_beam(joints.pan_rad, joints.tilt_rad, range_m)
            dry = self.mode != "fire"
            reasons = self.gate.reasons(
                now_s=now,
                operator_enabled=self.fire_enabled or dry,
                light_armed=self.light.armed or dry,
                track_fresh=fresh and not self.track.stale(now),
                track_lost=self.track.lost,
                acquiring=features.acquiring,
                servos_active=held is None,
                at_limit=(
                    joints.pan_at_limit
                    or joints.tilt_at_limit
                    or any(
                        min(abs(value - lo), abs(hi - value)) < math.radians(0.2)
                        for value, (lo, hi) in zip(
                            (joints.pan_rad, joints.tilt_rad), self.joints.limits
                        )
                    )
                ),
                beam_px=beam_px,
                target_box=self.track_box,
                veto_boxes=vetoes,
                track_pulses=self.track.pulses,
            )
            if self.mode == "fire" and vetoes:
                reasons.append("person or face visible in physical firing mode")
            if self.mode == "fire" and self.fire_enabled and self.track.stale(now):
                self.disarm_light("observation expired during Pico heartbeat")
                reasons.append("light disarmed after observation expired")
            if wants and not reasons:
                if dry:
                    would_pulse = True
                else:
                    self.light.pulse()
                    pulsed = True
                    self._arm_pulses += 1
                    if self._arm_pulses >= self.config.light.max_pulses_per_arm:
                        # Let this bounded pulse finish; do not truncate it with immediate OFF.
                        # No more heartbeats/pulses are sent, even if capture now stalls.
                        self.fire_enabled = False
                        self._pending_disarm_s = self.clock() + self.config.light.pulse_ms / 1000
                        self.message = "Pulse budget used; press f again after OFF to re-arm"
                self.gate.record_pulse(now)
                self.track.pulses += 1
                self.log(
                    {
                        "event": "pulse" if pulsed else "would_pulse",
                        "frame_id": packet.frame_id,
                        "target": self.track.target.prompt,
                        "aim_error_deg": features.aim_error_norm_deg,
                        "angular_radius_deg": features.angular_radius_deg,
                    }
                )
        self.last_beam_px = beam_px
        record = StepRecord(
            frame_id=packet.frame_id,
            time_s=now,
            loop_hz=self._loop_hz,
            detections=len(targets),
            vetoes=len(vetoes),
            track=None if self.track is None else self.track.target.prompt,
            aim_error_deg=None if features is None else features.aim_error_norm_deg,
            command=command,
            held=held,
            wants_pulse=wants,
            gate_reasons=reasons,
            pulsed=pulsed,
            would_pulse=would_pulse,
        )
        self.last_record = record
        self.log(
            {
                "event": "step",
                **record.__dict__,
                "joint_angles_deg": [math.degrees(joints.pan_rad), math.degrees(joints.tilt_rad)],
                "desired_angles_deg": None
                if features is None
                else [math.degrees(features.aim_pan_rad), math.degrees(features.aim_tilt_rad)],
                "target_outside_travel": features is not None
                and not (
                    pan_min <= features.aim_pan_rad <= pan_max
                    and tilt_min <= features.aim_tilt_rad <= tilt_max
                ),
                "target_box_px": None
                if self.track_box is None
                else [
                    self.track_box.x,
                    self.track_box.y,
                    self.track_box.width,
                    self.track_box.height,
                ],
                "estimated_range_m": None
                if features is None
                else float(np.linalg.norm(features.aim_point_m)),
            }
        )
        return record

    def shutdown(self) -> None:
        """Light off first, then servos."""

        self.light.off()
        self.joints.close()
        self.camera.close()


# ----- drawing -------------------------------------------------------------------------
def draw_overlay(cv2: Any, image: Any, runtime: TurretRuntime) -> Any:
    canvas = image.copy()
    for detection in runtime.last_detections:
        box = detection.box
        cv2.rectangle(
            canvas,
            (int(box.x), int(box.y)),
            (int(box.x + box.width), int(box.y + box.height)),
            (0, 180, 0),
            1,
        )
    for box in runtime.last_vetoes:
        cv2.rectangle(
            canvas,
            (int(box.x), int(box.y)),
            (int(box.x + box.width), int(box.y + box.height)),
            (0, 0, 255),
            2,
        )
        cv2.putText(
            canvas,
            "NO-FIRE ZONE",
            (int(box.x), max(int(box.y) - 6, 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            1,
        )
    if runtime.track_box is not None:
        box = runtime.track_box
        cv2.rectangle(
            canvas,
            (int(box.x), int(box.y)),
            (int(box.x + box.width), int(box.y + box.height)),
            (0, 255, 0),
            2,
        )
    if runtime.last_beam_px is not None:
        x, y = (round(v) for v in runtime.last_beam_px)
        cv2.drawMarker(canvas, (x, y), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
    if runtime.mode in ("motors", "fire"):
        from .geometry import project_travel_outline

        distance = (
            0.46
            if runtime.last_features is None
            else float(np.linalg.norm(runtime.last_features.aim_point_m))
        )
        outline = project_travel_outline(runtime.geometry, runtime.joints.limits, distance)
        if outline:
            cv2.polylines(canvas, [np.rint(outline).astype(np.int32)], True, (255, 200, 0), 2)
    record = runtime.last_record
    rate = "" if record is None or record.loop_hz is None else f"{record.loop_hz:.0f} Hz"
    lines = [
        f"mode {runtime.mode}  targets: {format_targets(runtime.targets)}",
        f"Agent experiment | laser {'ARMED' if runtime.fire_enabled else 'DISARMED'} | {rate}"
        if runtime.mode == "fire"
        else f"Agent experiment | optical hardware disconnected | {rate}",
    ]
    if runtime.mode in ("motors", "fire"):
        lines.append("CYAN outline: estimated reachable area at target depth")
        features = runtime.last_features
        if features is not None and not all(
            low <= angle <= high
            for angle, (low, high) in zip(
                (features.aim_pan_rad, features.aim_tilt_rad), runtime.joints.limits
            )
        ):
            lines.append("OUTSIDE TEST TRAVEL: move target inside cyan outline")
    if not runtime.config.geometry.measured:
        lines.append("PROVISIONAL GEOMETRY: preview estimates, not calibrated physical aiming")
    if record is not None:
        if record.aim_error_deg is not None:
            lines.append(f"aim error {record.aim_error_deg:.2f} deg  {record.held or 'tracking'}")
        if record.pulsed or record.would_pulse:
            lines.append("PULSE" if record.pulsed else "would pulse (dry run)")
        elif record.wants_pulse and record.gate_reasons:
            lines.append("blocked: " + record.gate_reasons[0])
    if runtime.typing is not None:
        lines.append(f"track> {runtime.typing}_")
    if runtime.message:
        lines.append(runtime.message)
    lines.append("keys: t=targets (holds)  m=motors  f=arm/disarm (fire mode)  h=hold  q=quit")
    for row, text in enumerate(lines):
        cv2.putText(
            canvas, text, (10, 24 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )
    return canvas


# ----- setup helpers -----------------------------------------------------------------
def prompt_for_targets(
    default: str, diameters: dict[str, float], ask: Callable[[str], str] = input
) -> tuple[TargetClass, ...]:
    while True:
        text = (
            ask(
                "What should the turret track? Type one or more objects separated by commas "
                f"(optional diameter in metres, e.g. 'tennis ball:0.067') [{default}]: "
            ).strip()
            or default
        )
        try:
            return parse_targets(text, diameters=diameters)
        except ValueError as error:
            print(f"  {error}")


def build_intrinsics(config: LiveTurretConfig) -> CameraIntrinsics:
    camera = config.camera
    if camera.intrinsics:
        intrinsics = CameraIntrinsics.from_json(Path(camera.intrinsics), require_measured=False)
        if (intrinsics.width_px, intrinsics.height_px) != (camera.width, camera.height):
            raise ValueError("camera intrinsics were calibrated at a different resolution")
        return intrinsics
    return CameraIntrinsics.from_horizontal_fov(
        camera.width, camera.height, camera.horizontal_fov_deg
    )


def build_geometry(config: LiveTurretConfig) -> CameraGeometry:
    geometry = config.geometry
    return CameraGeometry(
        build_intrinsics(config),
        CameraMount(
            tuple(float(v) for v in geometry.camera_offset_m),
            math.radians(geometry.camera_yaw_deg),
            math.radians(geometry.camera_pitch_deg),
            math.radians(geometry.camera_roll_deg),
        ),
    )


def open_camera(config: LiveTurretConfig, source_video: Path | None = None) -> Camera:
    camera = config.camera
    if source_video is not None or (sys.platform == "darwin" and camera.device_name):
        from ..detection.named_source import LatestFrameSource

        return LatestFrameSource(
            width=camera.width,
            height=camera.height,
            fps=camera.fps,
            video=source_video,
            camera_name=camera.device_name if source_video is None else None,
        )
    if sys.platform == "darwin":
        from ..detection.frame_source import OpenCVCameraSource

        return OpenCVCameraSource(
            camera.index, width=camera.width, height=camera.height, frames_per_second=camera.fps
        )
    import cv2

    from ..detection.frame_source import FramePacket

    class GenericCamera:
        def __init__(self) -> None:
            self.capture = cv2.VideoCapture(camera.index)
            if not self.capture.isOpened():
                raise RuntimeError(f"could not open camera index {camera.index}")
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(camera.width))
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(camera.height))
            self.capture.set(cv2.CAP_PROP_FPS, camera.fps)
            self.started = time.monotonic()
            self.frame_id = 0

        def read(self) -> Any | None:
            ok, image = self.capture.read()
            received = time.monotonic()
            if not ok or image is None:
                return None
            self.frame_id += 1
            return FramePacket(self.frame_id - 1, received - self.started, received, image)

        def close(self) -> None:
            self.capture.release()

    return GenericCamera()


def face_cascade(config: LiveTurretConfig) -> Callable[[Any], list[BoundingBox]] | None:
    if not config.detection.use_face_cascade:
        return None
    import cv2

    from ..detection.safety import PersonFaceSafetyGate

    gate = PersonFaceSafetyGate(cv2, face_detection_interval=1)

    def boxes(image: Any) -> list[BoundingBox]:
        return [
            BoundingBox(float(x), float(y), float(w), float(h))
            for x, y, w, h in gate.inspect(image).face_boxes
        ]

    return boxes


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_aim_check(
    servos: Any,
    idle: tuple[float, float],
    pause_s: float = 1.5,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Small moves so the operator can confirm sign conventions (light never on)."""

    step = math.radians(5.0)
    sequence = [
        ("idle aim", idle),
        ("+5 deg PAN: the turret should turn to ITS RIGHT", (idle[0] + step, idle[1])),
        ("back to idle", idle),
        ("+5 deg TILT: the turret should point UP", (idle[0], idle[1] + step)),
        ("back to idle", idle),
    ]
    for label, (pan, tilt) in sequence:
        print(f"  {label}")
        servos.command(pan, tilt)
        sleep(pause_s)
        state = servos.read()
        print(
            f"    reads pan {math.degrees(state.pan_rad):+.1f} deg, tilt "
            f"{math.degrees(state.tilt_rad):+.1f} deg"
        )
    print(
        "If either axis moved the wrong way, flip pan_sign/tilt_sign in the config. "
        "When both are right, set signs_verified = true."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laser-turret-agent", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=MODES, default="vision")
    parser.add_argument("--targets", help='objects to track, e.g. "apple, tennis ball:0.067"')
    parser.add_argument("--policy-dir", type=Path, help="trained run (default from the config)")
    parser.add_argument("--tracker", choices=("ppo", "pid"), help="default from the config: ppo")
    parser.add_argument("--firing", choices=("ppo", "rule"), help="default from the config: ppo")
    parser.add_argument("--servo-port", help="bus servo adapter, e.g. /dev/cu.usbmodem5B901515461")
    parser.add_argument(
        "--pico-port", help="explicit Pico port, required only with --mode fire --enable-light"
    )
    parser.add_argument(
        "--enable-light",
        action="store_true",
        help="explicit physical-output opt-in for fire mode; still starts disarmed",
    )
    parser.add_argument("--camera", type=int, help="camera index (default from the config)")
    parser.add_argument("--source-video", type=Path, help="paced recorded input; vision mode only")
    parser.add_argument("--no-window", action="store_true", help="no preview window (vision only)")
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--list-ports", action="store_true", help="list USB serial ports and exit")
    return parser


def validate_hardware_ready(config: LiveTurretConfig, mode: str) -> None:
    """Fail before opening a device; provisional geometry is preview-only."""
    if mode in ("motors", "fire"):
        if not config.geometry.measured or not config.servos.signs_verified:
            raise ValueError("motor tracking requires measured extrinsics and verified servo signs")
        if not config.camera.intrinsics:
            raise ValueError("motor tracking requires an accepted measured intrinsics file")
        intrinsics = CameraIntrinsics.from_json(
            Path(config.camera.intrinsics), require_measured=True
        )
        if (intrinsics.width_px, intrinsics.height_px) != (
            config.camera.width,
            config.camera.height,
        ):
            raise ValueError("calibration resolution does not match actual requested capture")
        if mode == "fire" and not config.light.boresight_verified:
            raise ValueError("physical firing requires verified laser-to-reticle alignment")
        if mode == "fire" and not config.detection.use_face_cascade:
            raise ValueError("physical firing requires the face veto detector")


def main(argv: Sequence[str] | None = None) -> int:
    from contextlib import ExitStack
    from dataclasses import replace

    from .serial_port import SerialPort, list_candidate_ports

    args = build_parser().parse_args(argv)
    if args.list_ports:
        ports = list_candidate_ports()
        print("\n".join(ports) if ports else "no USB serial ports found")
        return 0
    if args.mode == "fire":
        if not args.enable_light or not args.pico_port:
            raise SystemExit("fire mode requires both --enable-light and an explicit --pico-port")
        if args.pico_port == args.servo_port:
            raise SystemExit("Pico and servo adapter must use different serial ports")
    elif args.enable_light or args.pico_port:
        raise SystemExit("optical options are only valid with explicitly selected --mode fire")
    config = load_live_config(args.config)
    if args.camera is not None:
        config = replace(config, camera=replace(config.camera, index=args.camera, device_name=""))
    mode = args.mode
    if args.source_video and mode != "vision":
        raise SystemExit("recorded replay cannot drive physical hardware")
    if mode != "vision" and not args.servo_port:
        raise SystemExit(f"--mode {mode} needs an explicit --servo-port")
    if mode != "vision" and args.no_window:
        raise SystemExit("physical modes require the operator window")
    validate_hardware_ready(config, mode)
    pan_axis, tilt_axis = load_axis_mappings(
        Path(config.servos.roles),
        pan_sign=config.servos.pan_sign,
        tilt_sign=config.servos.tilt_sign,
    )

    if mode == "aim-check":
        from .servo_bus import ServoBus, TurretServos

        # Explicit, small manual direction check. No detector or light source.
        with ExitStack() as resources:
            port = SerialPort(args.servo_port, config.servos.baudrate)
            resources.callback(port.close)
            servos = TurretServos(
                ServoBus(port),
                pan_axis,
                tilt_axis,
                speed_steps_s=100,
                acceleration=5,
                voltage_max_v=config.servos.voltage_max_v,
            )
            print(json.dumps({"servo_preflight": servos.preflight()}))
            resources.callback(servos.disable)
            servos.enable()
            run_aim_check(servos, (0.0, 0.0))
        return 0

    # All slow/possibly failing setup happens BEFORE any real motor port opens.
    import torch

    torch.set_num_threads(1)
    targets = (
        parse_targets(args.targets, diameters=config.diameter_table)
        if args.targets
        else prompt_for_targets(config.default_targets, config.diameter_table)
    )
    bundle = load_policy_bundle(args.policy_dir or Path(config.control.policy_dir))
    geometry = build_geometry(config)
    if not config.geometry.measured:
        print("PREVIEW ONLY: camera geometry/range assumptions are provisional.")
    from ..yolo_world import UltralyticsYoloWorld

    print("loading YOLO-World (no hardware opened) ...", flush=True)
    detector = UltralyticsYoloWorld(config.detection.detector)
    detector.set_classes(detector_classes(targets))
    print(f"detector on {detector.device}")
    speed = config.servos.speed_steps_s or pan_axis.speed_steps_s(
        bundle.experiment.episode.max_rate_rad_s
    )
    stamp = datetime.now().astimezone().strftime("%Y-%m-%dT%H-%M-%S-%f")
    output = Path(config.output_root) / f"{stamp}_{mode}"
    output.mkdir(parents=True, exist_ok=False)
    (output / "session.json").write_text(
        json.dumps(
            {
                "mode": mode,
                "targets": format_targets(targets),
                "policy_dir": str(bundle.directory),
                "tracker_sha256": _sha256(bundle.directory / "tracker.pt"),
                "firing_sha256": _sha256(bundle.directory / "firing.pt"),
                "tracker": args.tracker or config.control.tracker,
                "firing": args.firing or config.control.firing,
                "detector": detector.describe(),
                "geometry_measured": config.geometry.measured,
                "signs_verified": config.servos.signs_verified,
                "servo_speed_steps_s": speed,
                "physical_optical_output": "Pico starts OFF/disarmed"
                if mode == "fire"
                else "disconnected",
                "light": config.light.__dict__
                if hasattr(config.light, "__dict__")
                else {
                    "pulse_ms": config.light.pulse_ms,
                    "boresight_verified": config.light.boresight_verified,
                    "arm_timeout_s": config.light.arm_timeout_s,
                    "max_pulses_per_arm": config.light.max_pulses_per_arm,
                },
                "voltage_max_v": config.servos.voltage_max_v,
            },
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    cv2 = None
    with ExitStack() as resources:
        events = resources.enter_context((output / "events.jsonl").open("a", encoding="utf-8"))

        def log(record: dict[str, Any]) -> None:
            events.write(json.dumps(record, default=str, allow_nan=False) + "\n")
            events.flush()

        camera = open_camera(config, args.source_video)
        resources.callback(camera.close)
        faces = face_cascade(config)
        from .motion import SupervisedJoints, soft_limits

        joints = (
            SupervisedJoints(args.servo_port, config.servos, pan_axis, tilt_axis, speed, log=log)
            if mode in ("motors", "fire")
            else SimulatedJoints(
                bundle, soft_limits(pan_axis, tilt_axis, config.servos), time.monotonic
            )
        )
        resources.callback(joints.close)
        light: Light = NoLight()
        if mode == "fire":
            from .light import PicoLight

            pico_port = SerialPort(args.pico_port, 115200)
            resources.callback(pico_port.close)
            light = PicoLight(pico_port, pulse_ms=config.light.pulse_ms)
            resources.callback(light.off)  # registered before firmware handshake
            log({"event": "pico_connected_off", "status": light.connect()})
        runtime = TurretRuntime(
            config=config,
            mode=mode,
            targets=targets,
            camera=camera,
            detector=detector,
            joints=joints,
            light=light,
            bundle=bundle,
            geometry=geometry,
            tracker_kind=args.tracker or config.control.tracker,
            firing_kind=args.firing or config.control.firing,
            log=log,
            face_boxes=faces,
        )
        if not args.no_window:
            import cv2
        print("t = targets (holds), m = motors, f = arm/disarm in fire mode, h = hold, q = quit")
        frames = 0
        try:
            while runtime.running:
                runtime.step()
                frames += 1
                if cv2 is not None and runtime.last_image is not None:
                    cv2.imshow(
                        "laser turret - agent experiment",
                        draw_overlay(cv2, runtime.last_image, runtime),
                    )
                    runtime.handle_key(cv2.waitKey(1))
                if args.max_frames is not None and frames >= args.max_frames:
                    break
        except Exception as error:  # noqa: BLE001 -- ExitStack shuts down motors on every failure
            print(f"STOPPED: {error}")
            log({"event": "fault", "error": str(error)})
            return 2
        finally:
            runtime.light.off()
            if cv2 is not None:
                cv2.destroyAllWindows()
    print(f"log: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
