"""Policy-to-gate-to-Pico integration using real firmware logic; never real ports."""

from __future__ import annotations

import math
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import test_agent_integration as fixtures
from test_turret_hardware import FirmwareTransport

from laser_turret.integration.vision_sim import CameraIntrinsics
from laser_turret.tracking.single_target import BoundingBox
from laser_turret.turret.app import main, validate_hardware_ready
from laser_turret.turret.config import CameraSettings, GeometrySettings, LightSettings
from laser_turret.turret.fire_gate import FireGate, FireGateSettings
from laser_turret.turret.light import LightFault, PicoLight
from laser_turret.turret.servo_bus import ServoFault
from laser_turret.yolo_world import Detection


class LearnedLightIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.AgentIntegrationTests.setUpClass()

    def rig(self):
        # Reuse actual saved tracker/geometry features; deterministic positive fire
        # proposals isolate delivery/gating from the learned policy's hit rate.
        runtime, detector, clock = fixtures.AgentIntegrationTests().runtime()
        wire = FirmwareTransport()
        light = PicoLight(wire, pulse_ms=50, clock=clock)
        light.connect()
        runtime.mode = "fire"
        runtime.config = replace(runtime.config, light=LightSettings(boresight_verified=True))
        runtime.light = light
        runtime.joints.enabled = True
        runtime.geometry.project_beam = lambda *_: (650.0, 290.0)
        runtime.firing.wants_to_fire = lambda *_: True
        for _ in range(12):
            runtime.step()
        self.assertIsNone(runtime.last_record.held)
        self.assertEqual(wire.pin.history.count(1), 0)
        return runtime, detector, clock, wire

    def test_cli_requires_explicit_mode_opt_in_distinct_ports_and_calibration(self):
        with patch("laser_turret.turret.serial_port.SerialPort") as port:
            for args in (
                ["--mode", "fire", "--pico-port", "PICO"],
                ["--mode", "fire", "--enable-light"],
                ["--mode", "motors", "--enable-light"],
                ["--mode", "fire", "--enable-light", "--pico-port", "SAME", "--servo-port", "SAME"],
            ):
                with self.assertRaises(SystemExit):
                    main(args)
            with self.assertRaises(ValueError):
                main(
                    [
                        "--mode",
                        "fire",
                        "--enable-light",
                        "--pico-port",
                        "PICO",
                        "--servo-port",
                        "BUS",
                    ]
                )
            port.assert_not_called()

    def test_firing_additionally_requires_boresight_and_face_checks(self):
        runtime, _, _, _ = self.rig()
        config = replace(
            runtime.config,
            camera=CameraSettings(intrinsics="MOCK_ONLY"),
            geometry=GeometrySettings(measured=True),
            servos=replace(runtime.config.servos, signs_verified=True),
            light=LightSettings(),
        )
        intrinsics = CameraIntrinsics.from_horizontal_fov(1280, 720, 70.4)
        with patch("laser_turret.turret.app.CameraIntrinsics.from_json", return_value=intrinsics):
            with self.assertRaisesRegex(ValueError, "alignment"):
                validate_hardware_ready(config, "fire")
            config = replace(config, light=LightSettings(boresight_verified=True))
            validate_hardware_ready(config, "fire")
            with self.assertRaisesRegex(ValueError, "face veto"):
                validate_hardware_ready(
                    replace(config, detection=replace(config.detection, use_face_cascade=False)),
                    "fire",
                )

    def test_cli_connects_real_light_adapter_off_and_cleans_up_on_setup_failure(self):
        runtime, _, _, wire = self.rig()
        wire.sent.clear()
        wire.close = Mock()
        camera, joints, detector = Mock(), Mock(), Mock(device="cpu")
        with tempfile.TemporaryDirectory() as folder:
            config = replace(runtime.config, output_root=folder)
            with (
                patch("laser_turret.turret.app.load_live_config", return_value=config),
                patch("laser_turret.turret.app.validate_hardware_ready"),
                patch("laser_turret.turret.app.load_policy_bundle", return_value=runtime.bundle),
                patch("laser_turret.yolo_world.UltralyticsYoloWorld", return_value=detector),
                patch("laser_turret.turret.app.face_cascade", return_value=None),
                patch("laser_turret.turret.app.open_camera", return_value=camera),
                patch("laser_turret.turret.motion.SupervisedJoints", return_value=joints),
                patch("laser_turret.turret.serial_port.SerialPort", return_value=wire) as port,
                patch(
                    "laser_turret.turret.app.TurretRuntime",
                    side_effect=RuntimeError("setup failed"),
                ),
                self.assertRaisesRegex(RuntimeError, "setup failed"),
            ):
                main(
                    [
                        "--mode",
                        "fire",
                        "--enable-light",
                        "--pico-port",
                        "PICO",
                        "--servo-port",
                        "BUS",
                        "--targets",
                        "apple",
                    ]
                )
        port.assert_called_once_with("PICO", 115200)
        self.assertNotIn("ARM", wire.sent)
        self.assertFalse(any(line.startswith("PULSE") for line in wire.sent))
        self.assertEqual(wire.sent[-1], "OFF")
        self.assertEqual(wire.pin.level, 0)
        wire.close.assert_called_once()
        joints.close.assert_called_once()
        camera.close.assert_called_once()

    def test_motor_feedback_fault_disarms_optical_output(self):
        runtime, _, _, wire = self.rig()
        runtime.handle_key(ord("f"))
        with (
            patch.object(runtime.joints, "read", side_effect=ServoFault("motor fault")),
            self.assertRaises(ServoFault),
        ):
            runtime.step()
        self.assertFalse(wire.controller.armed)
        self.assertEqual(wire.pin.level, 0)

    def test_starts_off_even_when_policy_continuously_requests_pulses(self):
        runtime, _, _, wire = self.rig()
        for _ in range(20):
            self.assertFalse(runtime.step().pulsed)
        self.assertNotIn("ARM", wire.sent)
        self.assertFalse(any(line.startswith("PULSE") for line in wire.sent))

    def test_manual_arm_delivers_exactly_one_firmware_bounded_pulse(self):
        runtime, _, clock, wire = self.rig()
        runtime.handle_key(ord("f"))
        self.assertTrue(runtime.fire_enabled)
        self.assertEqual(wire.pin.level, 0)  # ARM does not emit
        record = runtime.step()
        self.assertTrue(record.pulsed)
        self.assertFalse(record.would_pulse)
        self.assertEqual(wire.sent.count("PULSE 50"), 1)
        self.assertEqual(wire.pin.level, 1)  # not truncated by immediate OFF
        self.assertFalse(runtime.fire_enabled)
        wire.advance(50)
        self.assertEqual(wire.pin.level, 0)
        clock.advance(0.050)
        for _ in range(12):
            runtime.step()
        self.assertEqual(wire.sent.count("PULSE 50"), 1)
        self.assertFalse(runtime.light.armed)
        self.assertEqual(runtime.track.pulses, 1)
        self.assertEqual(runtime.gate.session_pulses, 1)

    def test_hold_target_entry_quit_and_operator_disarm_turn_output_off(self):
        for key in ("h", "t", "q", "f"):
            with self.subTest(key=key):
                runtime, _, _, wire = self.rig()
                runtime.handle_key(ord("f"))
                runtime.handle_key(ord(key))
                self.assertFalse(runtime.fire_enabled)
                self.assertFalse(wire.controller.armed)
                self.assertEqual(wire.pin.level, 0)

    def test_one_missed_detection_disarms_and_recovery_does_not_rearm(self):
        runtime, detector, _, wire = self.rig()
        runtime.handle_key(ord("f"))
        detector.missing = True
        runtime.step()
        self.assertFalse(wire.controller.armed)
        detector.missing = False
        for _ in range(15):
            runtime.step()
        self.assertFalse(any(line.startswith("PULSE") for line in wire.sent))
        self.assertEqual(wire.sent.count("ARM"), 1)

    def test_slow_inference_disarms_before_a_pulse(self):
        runtime, detector, clock, wire = self.rig()
        detect = detector.detect

        def slow(image):
            clock.advance(0.2)
            return detect(image)

        detector.detect = slow
        runtime.handle_key(ord("f"))
        self.assertFalse(runtime.step().pulsed)
        self.assertFalse(wire.controller.armed)
        self.assertEqual(wire.pin.level, 0)

    def test_any_visible_person_blocks_physical_output_even_far_from_beam(self):
        runtime, detector, _, wire = self.rig()
        detect = detector.detect
        detector.detect = lambda image: [
            *detect(image),
            Detection(BoundingBox(10, 10, 40, 80), 0.95, "person"),
        ]
        runtime.handle_key(ord("f"))
        self.assertFalse(runtime.step().pulsed)
        self.assertFalse(wire.controller.armed)
        self.assertIn(
            "person or face visible in physical firing mode", runtime.last_record.gate_reasons
        )

    def test_camera_gap_and_detector_fault_disarm(self):
        for failure in ("gap", "exception"):
            with self.subTest(failure=failure):
                runtime, detector, _, wire = self.rig()
                runtime.handle_key(ord("f"))
                if failure == "gap":
                    runtime.camera.read = lambda: None
                    self.assertIsNone(runtime.step())
                else:
                    detector.detect = lambda image: (_ for _ in ()).throw(
                        ValueError("detector failed")
                    )
                    with self.assertRaises(ValueError):
                        runtime.step()
                self.assertFalse(wire.controller.armed)
                self.assertEqual(wire.pin.level, 0)

    def test_arm_window_and_firmware_heartbeat_timeout_do_not_rearm(self):
        runtime, _, clock, wire = self.rig()
        runtime.handle_key(ord("f"))
        clock.advance(runtime.config.light.arm_timeout_s + 0.01)
        runtime.step()
        self.assertFalse(wire.controller.armed)
        self.assertEqual(wire.pin.history.count(1), 0)
        runtime, _, _, wire = self.rig()
        runtime.handle_key(ord("f"))
        wire.advance(251)
        with self.assertRaises(LightFault):
            runtime.step()
        self.assertFalse(runtime.fire_enabled)
        self.assertEqual(wire.pin.level, 0)

    def test_observation_expiring_during_heartbeat_cannot_pulse(self):
        runtime, _, clock, wire = self.rig()
        heartbeat = runtime.light.heartbeat

        def delayed_heartbeat():
            heartbeat()
            clock.advance(0.2)

        runtime.light.heartbeat = delayed_heartbeat
        runtime.handle_key(ord("f"))
        self.assertFalse(runtime.step().pulsed)
        self.assertFalse(wire.controller.armed)
        self.assertEqual(wire.pin.history.count(1), 0)

    def test_firing_policy_stall_is_checked_before_physical_pulse(self):
        runtime, _, clock, wire = self.rig()

        def delayed_policy(*_):
            clock.advance(0.2)
            return True

        runtime.firing.wants_to_fire = delayed_policy
        runtime.handle_key(ord("f"))
        self.assertFalse(runtime.step().pulsed)
        self.assertFalse(wire.controller.armed)
        self.assertEqual(wire.pin.history.count(1), 0)

    def test_pulse_ack_failure_sends_off_and_does_not_count_success(self):
        runtime, _, _, wire = self.rig()
        exchange = runtime.light._exchange

        def missing_ack(command):
            reply = exchange(command)
            if command.startswith("PULSE"):
                raise TimeoutError("lost pulse acknowledgement")
            return reply

        runtime.light._exchange = missing_ack
        runtime.handle_key(ord("f"))
        with self.assertRaises(TimeoutError):
            runtime.step()
        self.assertEqual(wire.pin.level, 0)
        self.assertFalse(wire.controller.armed)
        self.assertEqual(runtime.light.pulses, 0)
        self.assertEqual(runtime.gate.session_pulses, 0)

    def test_invalid_pulse_and_gate_parameters_fail_closed(self):
        for kwargs in (
            {"pulse_ms": 101},
            {"pulse_ms": 1.5},
            {"arm_timeout_s": math.nan},
            {"max_pulses_per_arm": 0},
        ):
            with self.assertRaises(ValueError):
                LightSettings(**kwargs)
        with self.assertRaises(ValueError):
            FireGateSettings(veto_margin_px=math.nan)
        reasons = FireGate().reasons(
            now_s=1,
            operator_enabled=True,
            light_armed=True,
            track_fresh=True,
            track_lost=False,
            acquiring=False,
            servos_active=True,
            at_limit=False,
            beam_px=(650, 290),
            target_box=BoundingBox(630, 270, 40, 40),
            veto_boxes=[BoundingBox(math.nan, 0, 10, 10)],
            track_pulses=0,
        )
        self.assertTrue(reasons)
