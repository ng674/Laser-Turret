"""Supervised apple demo: baseline, PPO shadow, or learned WAIT/FIRE start decisions."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from laser_turret.calibration.capture import initial_calibration_frame
from laser_turret.simulation.skeet import bearing_of
from laser_turret.turret.app import build_geometry, open_camera
from laser_turret.turret.config import load_live_config
from laser_turret.turret.geometry import load_axis_mappings, project_travel_outline
from laser_turret.turret.light import PicoLight
from laser_turret.turret.motion import SupervisedJoints
from laser_turret.turret.serial_port import SerialPort
from laser_turret.yolo_world import UltralyticsYoloWorld


def full_box_visible(box, width, height, margin=3):
    return (
        all(math.isfinite(v) for v in (box.x, box.y, box.width, box.height))
        and box.width > 0
        and box.height > 0
        and box.x >= margin
        and box.y >= margin
        and box.x + box.width <= width - margin
        and box.y + box.height <= height - margin
    )


DEFAULT_ALIGNMENT_ERROR_RAD = math.radians(0.75)


def eligible(
    angles,
    limits,
    age_s,
    joint_error_rad,
    settled_s,
    minimum_settled_s=0.08,
    max_error_rad=DEFAULT_ALIGNMENT_ERROR_RAD,
):
    values = (*angles, age_s, joint_error_rad, settled_s, minimum_settled_s, max_error_rad)
    return (
        all(math.isfinite(v) for v in values)
        and all(low <= a <= high for a, (low, high) in zip(angles, limits, strict=True))
        and 0 <= age_s <= 0.150
        and 0 < max_error_rad <= math.radians(1.5)
        and minimum_settled_s >= 0
        and 0 <= joint_error_rad <= max_error_rad
        and settled_s >= minimum_settled_s
    )


class AimStability:
    """Require a bounded angular cluster over a short window, allowing hand tremor."""

    def __init__(self, window_s=0.35):
        self.window_s = window_s
        self.samples = deque(maxlen=40)

    def clear(self):
        self.samples.clear()

    def observe(self, goal, now, excursion_rad):
        if (
            not all(math.isfinite(v) for v in (*goal, now, excursion_rad))
            or excursion_rad <= 0
            or (self.samples and now <= self.samples[-1][0])
        ):
            self.clear()
            return False
        self.samples.append((now, *goal))
        while self.samples and now - self.samples[0][0] > self.window_s:
            self.samples.popleft()
        if len(self.samples) < 6 or now - self.samples[0][0] < self.window_s * 0.8:
            return False
        return all(
            max(row[i] for row in self.samples) - min(row[i] for row in self.samples)
            <= excursion_rad
            for i in (1, 2)
        )

    def centre(self):
        if not self.samples:
            raise ValueError("no valid aim samples")
        return tuple(float(np.mean([row[i] for row in self.samples])) for i in (1, 2))


def apple_alignment_allowance(point_m):
    distance = float(np.linalg.norm(point_m))
    if not math.isfinite(distance) or distance <= 0:
        return 0.0
    # Keep allowance inside the central half of a 75 mm apple, reserving
    # 0.25 degrees for the observed local calibration residual.
    radius = math.asin(min(1.0, 0.0375 / distance))
    return max(0.0, min(math.radians(1.5), 0.5 * radius - math.radians(0.25)))


def within_test_window(began, sequence_started, now, sequence_s, session_s=0):
    if not all(math.isfinite(v) for v in (began, now, sequence_s)):
        return False
    if session_s:
        return math.isfinite(session_s) and 0 <= now - began < session_s
    if sequence_started is None:
        return 0 <= now - began < 15
    return math.isfinite(sequence_started) and 0 <= now - sequence_started < sequence_s


def moved_since_shot(goal, last_goal):
    return last_goal is None or (
        all(math.isfinite(v) for v in (*goal, *last_goal))
        and max(abs(a - b) for a, b in zip(goal, last_goal)) >= math.radians(3)
    )


def save_shot_frames(output, count, frames):
    for index, frame in enumerate(frames):
        if not cv2.imwrite(str(output / f"shot_{count:02d}_frame_{index:03d}.png"), frame):
            raise RuntimeError("recording frame could not be saved")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--servo-port", required=True)
    parser.add_argument("--pico-port", required=True)
    parser.add_argument("--sequence-seconds", type=int, choices=(0, 5), default=0)
    parser.add_argument("--continuous-seconds", type=int, choices=(0, 2, 3, 5), default=0)
    parser.add_argument("--repeat-session", action="store_true")
    parser.add_argument("--session-seconds", type=int, choices=range(30, 3601), default=300)
    parser.add_argument(
        "--ppo-shadow", action="store_true", help="show PPO advice; never ARM or illuminate"
    )
    parser.add_argument(
        "--wait-fire-model",
        type=Path,
        help="accepted supervised WAIT/FIRE model; original aiming unchanged",
    )
    parser.add_argument("--max-illuminations", type=int, choices=range(1, 1001), default=10)
    parser.add_argument(
        "--config", type=Path, default=Path("runs/hardware_checks/live_turret_slow_follow.toml")
    )
    args = parser.parse_args()
    if args.ppo_shadow and args.wait_fire_model:
        raise ValueError("choose either PPO shadow or the supervised firing model")
    if args.sequence_seconds and args.continuous_seconds:
        raise ValueError("choose flashes or continuous manual output, not both")
    if args.repeat_session and not args.continuous_seconds:
        raise ValueError("repeat session requires a continuous duration of 2, 3 or 5 seconds")
    if args.servo_port == args.pico_port:
        raise ValueError("distinct explicit ports required")
    config = load_live_config(args.config)
    geometry = build_geometry(config)
    pan, tilt = load_axis_mappings(
        Path(config.servos.roles),
        pan_sign=config.servos.pan_sign,
        tilt_sign=config.servos.tilt_sign,
    )
    report = {
        "mode": "explicit supervised apple aim, then continuous manual output"
        if args.continuous_seconds
        else "explicit supervised handheld apple aim and bounded pulses",
        "learned_firing": bool(args.wait_fire_model),
        "config_path": str(args.config),
        "ppo_shadow": args.ppo_shadow,
        "shadow_eligible_events": 0,
        "sequence_s": args.sequence_seconds,
        "pulse_count": 0,
        "pulse_ms": None if args.continuous_seconds else 100,
        "continuous_on_ms": args.continuous_seconds * 1000,
        "repeat_session": args.repeat_session,
        "session_seconds": args.session_seconds,
        "max_illuminations": args.max_illuminations,
        "firings": [],
        "aligned_interval_s": 0.35 if args.repeat_session else 0.08,
        "maximum_wait_s": 15,
        "detected_frames": 0,
        "reachable_frames": 0,
        "pulsed": False,
        "person_veto": False,
        "operator_requested_handheld_test": True,
    }
    output = Path("runs/hardware_checks/manual_apple_aim")
    if args.continuous_seconds:
        output = output.with_name("manual_apple_continuous_" + str(time.time_ns()))
    if args.sequence_seconds:
        output = output.with_name("manual_apple_sequence_" + str(time.time_ns()))
    if args.wait_fire_model:
        output = output.with_name("learned_apple_demo_" + str(time.time_ns()))
    if args.ppo_shadow:
        output = output.with_name("ppo_firing_shadow_" + str(time.time_ns()))
    output.mkdir(exist_ok=True)
    try:
        with ExitStack() as resources:
            writer = ThreadPoolExecutor(max_workers=1)
            resources.callback(writer.shutdown)
            pending_writes = []
            learned_model = None
            if args.wait_fire_model:
                from laser_turret.turret.learned_wait_fire import WaitFireModel, feature_vector

                learned_model = WaitFireModel.load(args.wait_fire_model)
                report["wait_fire_model_sha256"] = learned_model.sha256
                report["learning_method"] = "supervised imitation; CART classifier, not PPO"
            advisor = None
            if args.ppo_shadow:
                from laser_turret.turret.firing_advisor import PPOFiringAdvisor

                advisor = PPOFiringAdvisor(Path("models/skeet_ppo"))
                report["firing_policy_sha256"] = advisor.policy_sha256
                report["uncertainty_source"] = (
                    "geometric measurement covariance, not simulator Kalman prediction"
                )
            advice_log = resources.enter_context((output / "firing_advice.jsonl").open("w"))
            port = SerialPort(args.pico_port, 115200)
            resources.callback(port.close)
            light = PicoLight(port, pulse_ms=100)
            firmware = light.connect()
            if args.continuous_seconds and firmware.get("max_manual_on_ms") != 5000:
                raise RuntimeError("Pico needs the separately tested manual-on firmware update")
            resources.callback(light.off)
            detector = UltralyticsYoloWorld(config.detection.detector)
            detector.set_classes(["apple"])  # people/face are never aim targets
            camera = open_camera(config)
            resources.callback(camera.close)
            # Finish GUI/accelerator startup while motor torque is still disabled.
            window = "Supervised apple aim -> bounded flashes | q=stop"
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, 960, 540)
            cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            resources.callback(cv2.destroyAllWindows)
            for _ in range(4):
                preview = initial_calibration_frame(camera).image
                detector.detect(preview)
                cv2.imshow(window, preview)
                cv2.waitKey(1)
            joints = SupervisedJoints(args.servo_port, config.servos, pan, tilt, 400)
            resources.callback(joints.close)
            # Shut light off before closing/disabling motors on every exit.
            resources.callback(light.off)
            joints.enable()
            began = time.monotonic()
            while not joints.enabled:
                joints.read()
                if time.monotonic() - began > 1:
                    raise RuntimeError("motor enable unconfirmed")
                time.sleep(0.01)
            settled_at = None
            sequence_started = None
            last_shot_goal = None
            waiting_for_move = False
            stability = AimStability()
            session_s = args.session_seconds if args.repeat_session else 0
            while (
                within_test_window(
                    began, sequence_started, time.monotonic(), args.sequence_seconds, session_s
                )
                and report["pulse_count"] + report["shadow_eligible_events"]
                < args.max_illuminations
            ):
                state = joints.read()
                packet = initial_calibration_frame(camera, timeout_s=0.1)
                detections = [
                    d
                    for d in detector.detect(packet.image)
                    if d.label == "apple" and d.score >= 0.25
                ]
                state = joints.read()
                now = time.monotonic()
                age = now - packet.received_monotonic_s
                image = packet.image.copy()
                status = "Show apple inside cyan outline; laser OFF"
                outline = project_travel_outline(geometry, joints.limits, 0.46)
                if outline:
                    cv2.polylines(
                        image, [np.rint(outline).astype(np.int32)], True, (255, 200, 0), 2
                    )
                complete = len(detections) == 1 and full_box_visible(
                    detections[0].box, packet.image.shape[1], packet.image.shape[0]
                )
                if len(detections) == 1 and not complete:
                    status = "Keep WHOLE apple visible; clipped size gives wrong range; laser OFF"
                if complete and 0 <= age <= 0.150:
                    report["detected_frames"] += 1
                    detection = detections[0]
                    located = geometry.locate(detection.box, 0.075)
                    goal = bearing_of(located.point_m)
                    inside = all(low <= a <= high for a, (low, high) in zip(goal, joints.limits))
                    if inside and waiting_for_move:
                        if moved_since_shot(goal, last_shot_goal):
                            waiting_for_move = False
                            settled_at = None
                            stability.clear()
                            if advisor is not None:
                                advisor.reset()
                        else:
                            joints.hold()
                            cv2.putText(
                                image,
                                "Laser OFF - move apple to a NEW position | q=quit",
                                (8, 22),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (255, 255, 255),
                                2,
                            )
                            cv2.imshow(window, image)
                            if cv2.waitKey(1) in (ord("q"), 27):
                                report["stop"] = "operator"
                                break
                            continue
                    if inside:
                        report["reachable_frames"] += 1
                        tolerance = apple_alignment_allowance(located.point_m)
                        stable_cluster = stability.observe(goal, now, tolerance)
                        aim_goal = (
                            stability.centre() if args.repeat_session and stable_cluster else goal
                        )
                        joints.command_observed(*aim_goal, packet.received_monotonic_s)
                        error = max(
                            abs(a - b) for a, b in zip(goal, (state.pan_rad, state.tilt_rad))
                        )
                        if error <= tolerance:
                            settled_at = now if settled_at is None else settled_at
                        else:
                            settled_at = None
                        settled = 0 if settled_at is None else now - settled_at
                        status = (
                            f"Aiming | error {math.degrees(error):.2f} deg | hold object steady"
                        )
                        fire_ready = (not args.repeat_session or stable_cluster) and eligible(
                            goal,
                            joints.limits,
                            time.monotonic() - packet.received_monotonic_s,
                            error,
                            settled,
                            minimum_settled_s=report["aligned_interval_s"],
                            max_error_rad=tolerance,
                        )
                        learned_requests_fire = True
                        if learned_model is not None:
                            model_features = feature_vector(
                                stability.samples,
                                goal,
                                error,
                                settled,
                                tolerance,
                                detection.score,
                                math.sqrt(max(0.0, float(np.trace(located.covariance)))),
                            )
                            learned_decision = learned_model.decide(model_features)
                            learned_requests_fire = learned_decision.action == "FIRE"
                            status = f"Learned model: {learned_decision.action} | aiming {'READY' if fire_ready else 'WAIT'}"
                            cv2.putText(
                                image,
                                status,
                                (8, packet.image.shape[0] - 12),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 255, 255),
                                2,
                            )
                            advice_log.write(
                                json.dumps(
                                    {
                                        "time_s": now,
                                        "action": learned_decision.action,
                                        "leaf_fire_fraction": learned_decision.leaf_fire_fraction,
                                        "features": None
                                        if model_features is None
                                        else model_features.tolist(),
                                        "baseline_ready": fire_ready,
                                        "combined_ready": fire_ready and learned_requests_fire,
                                    }
                                )
                                + "\n"
                            )
                            advice_log.flush()
                        if advisor is not None:
                            advice = advisor.observe(
                                (goal[0] - state.pan_rad, goal[1] - state.tilt_rad),
                                detection.score,
                                now,
                                math.sqrt(max(0.0, float(np.trace(located.covariance)))),
                            )
                            allowed = fire_ready and advice.action == "FIRE"
                            status = f"PPO: {advice.action} ({advice.probability_fire:.0%}) | laser OFF: SHADOW"
                            cv2.putText(
                                image,
                                status,
                                (8, packet.image.shape[0] - 30),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 255, 255),
                                2,
                            )
                            cv2.putText(
                                image,
                                f"Independent stability gate: {'READY' if fire_ready else 'BLOCKED'}",
                                (8, packet.image.shape[0] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 255, 255),
                                2,
                            )
                            advice_log.write(
                                json.dumps(
                                    {
                                        "time_s": now,
                                        "action": advice.action,
                                        "probability_fire": advice.probability_fire,
                                        "observation": advice.observation,
                                        "stability_gate_ready": fire_ready,
                                        "would_illuminate": allowed,
                                        "optical_command_sent": False,
                                    }
                                )
                                + "\n"
                            )
                            advice_log.flush()
                            if allowed and args.repeat_session:
                                report["shadow_eligible_events"] += 1
                                waiting_for_move = True
                                last_shot_goal = stability.centre()
                                stability.clear()
                                settled_at = None
                                advisor.reset()
                                print("PPO FIRE + gate READY (shadow only, laser OFF)", flush=True)
                        if advisor is None and fire_ready and learned_requests_fire:
                            joints.hold()
                            cv2.imwrite(str(output / "before.png"), packet.image)
                            if args.continuous_seconds:
                                light._require(
                                    "ARM_MANUAL",
                                    light._exchange("ARM_MANUAL"),
                                    gp0=0,
                                    armed=True,
                                    manual_session=True,
                                )
                                light.armed = True
                            else:
                                light.arm()
                            light.heartbeat()
                            if time.monotonic() - packet.received_monotonic_s > 0.150:
                                raise RuntimeError("observation stale before pulse")
                            if not within_test_window(
                                began,
                                sequence_started,
                                time.monotonic(),
                                args.sequence_seconds,
                                session_s,
                            ):
                                light.off()
                                break
                            if args.continuous_seconds:
                                light._require(
                                    f"MANUAL_ON {args.continuous_seconds * 1000}",
                                    light._exchange(f"MANUAL_ON {args.continuous_seconds * 1000}"),
                                    gp0=1,
                                    armed=True,
                                    manual_session=True,
                                )
                            else:
                                light.pulse()
                            if sequence_started is None:
                                sequence_started = time.monotonic()
                            report["pulse_count"] += 1
                            report.update(
                                pulsed=True,
                                joint_error_deg=math.degrees(error),
                                goal_deg=[math.degrees(v) for v in goal],
                                apple_box_px=[
                                    detection.box.x,
                                    detection.box.y,
                                    detection.box.width,
                                    detection.box.height,
                                ],
                            )
                            frames = []
                            capture_start = time.monotonic()
                            last_heartbeat = capture_start
                            duration = args.continuous_seconds or 0.45
                            while time.monotonic() - capture_start < duration:
                                current = joints.read()
                                joints.hold()
                                observed = initial_calibration_frame(camera, timeout_s=0.1)
                                frame = observed.image
                                if args.continuous_seconds:
                                    visible = [
                                        d
                                        for d in detector.detect(frame)
                                        if d.label == "apple" and d.score >= 0.25
                                    ]
                                    now = time.monotonic()
                                    problem = None
                                    if (
                                        len(visible) != 1
                                        or not 0 <= now - observed.received_monotonic_s <= 0.150
                                    ):
                                        problem = "target lost or camera stale"
                                    elif not full_box_visible(
                                        visible[0].box, frame.shape[1], frame.shape[0]
                                    ):
                                        problem = "apple clipped at image edge"
                                    else:
                                        live_location = geometry.locate(visible[0].box, 0.075)
                                        aim = bearing_of(live_location.point_m)
                                        aim_error = max(
                                            abs(a - b)
                                            for a, b in zip(
                                                aim, (current.pan_rad, current.tilt_rad)
                                            )
                                        )
                                        if aim_error > apple_alignment_allowance(
                                            live_location.point_m
                                        ):
                                            problem = "apple moved out of alignment"
                                    if problem:
                                        light.off()
                                        if args.repeat_session:
                                            report["last_interruption"] = problem
                                            break
                                        raise RuntimeError(
                                            "continuous manual test ended: " + problem
                                        )
                                    if (
                                        now - last_heartbeat >= 0.08
                                        and now - capture_start < duration - 0.1
                                    ):
                                        light.heartbeat()
                                        last_heartbeat = now
                                frames.append(frame.copy())
                                cv2.putText(
                                    frame,
                                    "LASER ON - hold steady | q=quit",
                                    (8, 22),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.5,
                                    (0, 0, 255),
                                    2,
                                )
                                cv2.imshow(window, frame)
                                if cv2.waitKey(1) in (ord("q"), 27):
                                    report["stop"] = "operator"
                                    break
                            light.off()
                            report["final_pico"] = light._exchange("STATUS")
                            report["firings"].append(
                                {
                                    "number": report["pulse_count"],
                                    "goal_deg": report["goal_deg"],
                                    "alignment_tolerance_deg": math.degrees(tolerance),
                                    "observed_interval_s": time.monotonic() - capture_start,
                                    "interrupted": report.pop("last_interruption", None),
                                }
                            )
                            for completed in pending_writes:
                                if completed.done():
                                    completed.result()
                            pending_writes = [task for task in pending_writes if not task.done()]
                            if len(pending_writes) >= 2:
                                raise RuntimeError("recording writer is falling behind")
                            pending_writes.append(
                                writer.submit(
                                    save_shot_frames, output, report["pulse_count"], frames
                                )
                            )
                            print("ILLUMINATION COMPLETE; OUTPUT OFF", flush=True)
                            if report.get("stop") == "operator":
                                break
                            if args.repeat_session:
                                waiting_for_move = True
                                last_shot_goal = stability.centre()
                                stability.clear()
                            elif not args.sequence_seconds:
                                break
                            settled_at = None
                    else:
                        joints.hold()
                        settled_at = None
                        stability.clear()
                        if advisor is not None:
                            advisor.reset()
                        status = "Apple OUTSIDE cyan test travel; laser OFF"
                    box = detection.box
                    cv2.rectangle(
                        image,
                        (int(box.x), int(box.y)),
                        (int(box.x + box.width), int(box.y + box.height)),
                        (0, 255, 0),
                        2,
                    )
                else:
                    joints.hold()
                    settled_at = None
                    stability.clear()
                    if advisor is not None:
                        advisor.reset()
                report["last_status"] = status
                cv2.putText(
                    image, status, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2
                )
                cv2.imshow(window, image)
                if cv2.waitKey(1) in (ord("q"), 27):
                    report["stop"] = "operator"
                    break
            if args.repeat_session:
                limit_hit = (
                    report["pulse_count"] + report["shadow_eligible_events"]
                    >= args.max_illuminations
                )
                report.setdefault(
                    "stop",
                    "illumination attempt limit reached"
                    if limit_hit
                    else "session time limit reached",
                )
            report["sequence_elapsed_s"] = (
                None if sequence_started is None else time.monotonic() - sequence_started
            )
            if args.ppo_shadow:
                report["physical_optical_output"] = "OFF throughout; no ARM/PULSE/MANUAL_ON"
            if not report["pulsed"] and not args.ppo_shadow:
                report.setdefault("stop", "no stable reachable apple within 15 seconds")
            light.off()
            report["final_pico"] = light._exchange("STATUS")
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
