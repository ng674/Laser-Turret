"""Small-range screen-following demo, using the project's existing webcam tracker.

No laser/Pico access. Default is preview only. Physical motion requires
--enable-motion AND selecting an object in the preview. This is not calibrated
optical aiming. Target loss holds position; stale camera input stops the worker.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
STALE = 0.30
PERIOD = 0.02
STEPS = 4096 / 360
SPEED_LIMITS = (70, 50)  # degrees/s; within previously checked bench reference speeds
SERVO_ACCELERATION = 30  # finite ramp, below the previously checked ramp of 50
SELECTION_PAUSE = 30.0
SESSION_SECONDS = 300
MIN_VISIBLE_FRACTION = .40
SMOOTHING_SECONDS = .025
# User-requested reported-voltage allowance; not a supply regulator or a change
# to manufacturer ratings/servo EEPROM protections. Keep an explicit warning.
MAX_REPORTED_VOLTAGE = 12.7
MANUFACTURER_LISTING_MAX_VOLTAGE = 12.6


def screen_goal(x, y, width, height, homes, signs=(1, 1)):
    values = (x, y, width, height, *homes, *signs)
    if not all(math.isfinite(v) for v in values) or width <= 1 or height <= 1:
        raise ValueError('Invalid image coordinate or dimensions')
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError('Target is outside image')
    if any(s not in (-1, 1) for s in signs):
        raise ValueError('Axis signs must be +1 or -1')
    normalized = (2 * x / (width - 1) - 1, 1 - 2 * y / (height - 1))
    return [h + round(s * n * deg * STEPS)
            for h, s, n, deg in zip(homes, signs, normalized, (10, 5))]


def smooth_step(current, target, dt):
    if not math.isfinite(dt) or not 0 < dt <= .06:
        raise RuntimeError('Control loop missed its deadline')
    alpha = 1 - math.exp(-dt / SMOOTHING_SECONDS)
    return [p + max(-speed * STEPS * dt, min(speed * STEPS * dt, alpha * (g - p)))
            for p, g, speed in zip(current, target, SPEED_LIMITS)]


def observed_goal(sample, width, height, homes, signs=(1, 1)):
    """Use the current measured box, not the additional slow Kalman estimate.

    Partly visible boxes can have their inferred centre outside the image; in
    that case follow to the image edge while enough of the box remains visible.
    This does not predict an invisible object's position.
    """
    box = sample.bbox
    if box is None:
        raise ValueError('No visible object box')
    values = (box.x, box.y, box.width, box.height, sample.measured_x, sample.measured_y)
    if any(v is None or not math.isfinite(v) for v in values) or box.width <= 0 or box.height <= 0:
        raise ValueError('Invalid measured object box')
    visible_width = max(0, min(box.x + box.width, width) - max(box.x, 0))
    visible_height = max(0, min(box.y + box.height, height) - max(box.y, 0))
    if visible_width * visible_height / (box.width * box.height) < MIN_VISIBLE_FRACTION:
        raise ValueError('Too little of the object remains visible')
    x = max(0, min(width - 1, sample.measured_x))
    y = max(0, min(height - 1, sample.measured_y))
    return screen_goal(x, y, width, height, homes, signs)


def check_health(sid, feedback, bounds, temperature):
    """Report each guard failure using the explicitly selected software cutoff."""
    problems = []
    lo, hi = bounds
    if not lo <= feedback['position'] <= hi:
        problems.append(f"position {feedback['position']} outside {lo}..{hi}")
    if not 10 <= feedback['voltage'] <= MAX_REPORTED_VOLTAGE:
        problems.append(f"reported voltage {feedback['voltage']:.1f} V outside "
                        f'10.0..{MAX_REPORTED_VOLTAGE:.1f} V')
    if feedback['status'] != 0:
        problems.append(f"status fault {feedback['status']}")
    if not temperature < 50:
        problems.append(f'validated temperature {temperature} C reaches 50 C cutoff')
    if problems:
        raise RuntimeError(f"Servo {sid}: " + '; '.join(problems))


def valid_message(message, now, last_frame, *, require_fresh=True):
    if not isinstance(message, dict) or message.get('kind') not in ('target', 'hold', 'pause'):
        raise RuntimeError('Stop requested or invalid tracking message')
    captured = message.get('captured', float('nan'))
    max_age = SELECTION_PAUSE if message['kind'] == 'pause' else STALE
    if (not math.isfinite(captured) or now < captured
            or (require_fresh and now - captured >= max_age)):
        raise RuntimeError('Camera sample is stale')
    frame = message.get('frame', -1)
    if (not isinstance(frame, int) or frame < last_frame
            or (frame == last_frame and message['kind'] != 'pause')):
        raise RuntimeError('Camera frames are not advancing')
    return frame


def latest_target(connection, message, last_frame):
    """Discard superseded targets, checking freshness on the target actually used.

    Startup ownership/health checks can outlast the camera timeout. Old queued
    frames must not cause a false fault when a fresh newer frame is available.
    Stop messages and out-of-order frames still latch a stop, even in a backlog.
    """
    for _ in range(256):
        if not connection.poll():
            break
        candidate = connection.recv()
        last_frame = valid_message(candidate, time.monotonic(), last_frame,
                                   require_fresh=False)
        message = candidate
    else:
        raise RuntimeError('Excessive camera-message backlog')
    valid_message(message, time.monotonic(), last_frame - 1)
    return message, last_frame


class SelectionGate:
    """Require manual initial selection; hold through loss and confirm recovery.

    A manual ROI callback uses the old frozen image, so only a following fresh
    tracking samples can start motion. Automatic recovery only resumes a session
    already armed by manual selection; hardware faults remain separately latched.
    """
    def __init__(self):
        self.selected = False
        self.submitted = False
        self.confirmations = 0

    def action(self, sample):
        manual_selection = (sample.state == 'initialized' or
                            (sample.state == 'reacquired'
                             and sample.processing_latency_ms is None))
        if manual_selection:
            self.selected = True
            self.confirmations = 0
            return 'wait'
        if sample.state == 'tracking' and sample.misses == 0 and self.selected:
            self.confirmations += 1
            if self.confirmations >= 3:
                self.submitted = True
                return 'target'
            return 'hold' if self.submitted else 'wait'
        self.confirmations = 0
        if self.submitted:
            return 'hold'
        if sample.state != 'reacquired':
            self.selected = False
        return 'wait'


def enable_checked(bus, sid):
    """A lost write ACK is recoverable only with explicit torque-state readback."""
    try:
        bus.write(sid, 40, [1])
        return False
    except TimeoutError:
        if bus.read(sid, 40) != 1:
            raise
        return True


def worker(connection, log_path):
    """Own all serial access. GUI/capture blocking cannot refresh this watchdog."""
    from servo_health import validated_temperature
    from servo_tracking_demo import PORT, Bus, u16

    config = json.loads((HERE / 'servo_roles.json').read_text())
    ids = [config['pan_id'], config['tilt_id']]
    homes = [config['pan_home_position'], config['tilt_home_position']]
    bounds = [(config[f'mechanically_checked_{axis}_min'],
               config[f'mechanically_checked_{axis}_max']) for axis in ('pan', 'tilt')]
    demo_bounds = [(h - round(d * STEPS), h + round(d * STEPS))
                   for h, d in zip(homes, (10, 5))]
    bus = None
    enabled = False
    lock = None
    with open(log_path, 'w', buffering=1) as log:
        def record(event, **fields):
            log.write(json.dumps(dict(time=time.monotonic(), event=event, **fields)) + '\n')
        try:
            # Waiting for manual selection is unarmed: no serial port or torque.
            # Keep the preview available until selection, quit, or parent disconnect.
            message = connection.recv()
            last_frame = valid_message(message, time.monotonic(), -1)
            if message['kind'] != 'target':
                raise RuntimeError('Initial arming requires a confirmed target')
            lock = open('/private/tmp/laser-turret-live-servo.lock', 'w')  # noqa: SIM115 -- closed in finally
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            owner = subprocess.run(['lsof', '-t', PORT], capture_output=True, text=True, check=False)
            if owner.stdout.strip() or owner.returncode not in (0, 1):
                raise RuntimeError('Servo serial port is busy or ownership check failed')
            bus = Bus()
            # Refuse to take over an already enabled mechanism.
            if any(bus.read(sid, 40) != 0 for sid in ids):
                raise RuntimeError('Servos already enabled; another controller may own them')
            positions = []
            for sid, home, checked in zip(ids, homes, bounds):
                feedback = bus.feedback(sid)
                positions.append(feedback['position'])
                if not (bus.read(sid, 33) == 0 and bus.read(sid, 30) == 1
                        and bus.read(sid, 18) & 4):
                    raise RuntimeError('Unexpected servo mode/resolution')
                if not (bus.read(sid, 9, 2) <= checked[0]
                        and bus.read(sid, 11, 2) >= checked[1]):
                    raise RuntimeError('Configured servo limits exclude checked range')
                demo_range = demo_bounds[len(positions) - 1]
                if not demo_range[0] <= feedback['position'] <= demo_range[1]:
                    raise RuntimeError('Mechanism must start inside the small demo range')
                record('preflight', id=sid, **feedback)
                check_health(sid, feedback, checked,
                             validated_temperature(bus, sid, feedback['temperature']))
                if feedback['voltage'] > MANUFACTURER_LISTING_MAX_VOLTAGE:
                    connection.send({'status': 'voltage_warning', 'id': sid,
                                     'voltage': feedback['voltage']})
                    record('voltage_warning', id=sid, voltage=feedback['voltage'])
            # Drain preflight backlog to newest frame; never arm on the old ROI frame.
            message, last_frame = latest_target(connection, message, last_frame)
            for sid, position, speed in zip(ids, positions, SPEED_LIMITS):
                bus.write(sid, 41, [SERVO_ACCELERATION, *u16(position), 0, 0,
                                    *u16(round(speed * STEPS))])
            enabled = True  # ensure partial enable is also cleaned up
            for sid in ids:
                if enable_checked(bus, sid):
                    record('enable_ack_missing_readback_confirmed', id=sid)
            # A timeout/readback may have consumed the normal camera deadline.
            # Current-position goals are staged; require fresh input before moving.
            message, last_frame = latest_target(connection, message, last_frame)
            record('enabled', positions=positions)
            connection.send({'status': 'enabled'})
            current = list(map(float, positions))
            started = previous = time.monotonic()
            next_health = started
            holding = False
            while True:
                now = time.monotonic()
                if now - started >= SESSION_SECONDS:
                    raise RuntimeError('Five-minute session complete; restart to run again')
                message, last_frame = latest_target(connection, message, last_frame)
                hold_requested = message['kind'] in ('hold', 'pause')
                entered_hold = hold_requested and not holding
                if entered_hold:
                    current = []
                    for sid, checked in zip(ids, bounds):
                        f = bus.feedback(sid)
                        check_health(sid, f, checked,
                                     validated_temperature(bus, sid, f['temperature']))
                        current.append(float(f['position']))
                    holding = True
                    record('holding', frame=last_frame, positions=current)
                    connection.send({'status': 'holding'})
                elif not hold_requested and holding:
                    holding = False
                    record('resumed', frame=last_frame)
                    connection.send({'status': 'tracking'})
                now = time.monotonic()
                # First step is one period; subsequent steps use measured elapsed time.
                dt = PERIOD if previous == started else now - previous
                if not holding:
                    target = message['goal']
                    if len(target) != 2 or any(not math.isfinite(p) or not lo <= p <= hi
                                              for p, (lo, hi) in zip(target, demo_bounds)):
                        raise RuntimeError('Requested goal outside small demo limits')
                    current = smooth_step(current, target, dt)
                previous = now
                if not holding or entered_hold:
                    bus.sync_write(41, {
                        sid: [SERVO_ACCELERATION, *u16(round(p)), 0, 0,
                              *u16(round(speed * STEPS))]
                        for sid, p, speed in zip(ids, current, SPEED_LIMITS)})
                if now >= next_health:
                    for sid, (lo, hi) in zip(ids, bounds):
                        f = bus.feedback(sid)
                        record('feedback', id=sid, **f)
                        check_health(sid, f, (lo, hi),
                                     validated_temperature(bus, sid, f['temperature']))
                        if f['voltage'] > MANUFACTURER_LISTING_MAX_VOLTAGE:
                            connection.send({'status': 'voltage_warning', 'id': sid,
                                             'voltage': f['voltage']})
                            record('voltage_warning', id=sid, voltage=f['voltage'])
                    next_health = now + .2
                if not holding or entered_hold:
                    record('command', frame=last_frame, goals=[round(p) for p in current],
                           mode='hold' if holding else 'tracking',
                           source_goal=message.get('goal'),
                           frame_age_ms=(time.monotonic() - message['captured']) * 1000)
                remaining = PERIOD - (time.monotonic() - now)
                if remaining > 0:
                    time.sleep(remaining)
        except BaseException as error:  # noqa: BLE001 -- hardware cleanup includes Ctrl-C
            record('stopped', reason=str(error))
            print(f'SERVO DEMO STOPPED: {error}', flush=True)
            try:
                connection.send({'status': 'stopped', 'reason': str(error)})
            except (BrokenPipeError, EOFError, OSError):
                pass
        finally:
            if bus is not None:
                if enabled:
                    for sid in ids:
                        try:
                            bus.write(sid, 40, [0])
                            record('torque_off', id=sid)
                            bus.write(sid, 41, [5])
                        except Exception as error:  # noqa: BLE001 -- attempt both torque-off commands
                            record('torque_off_failed', id=sid, reason=str(error))
                bus.close()
            if lock is not None:
                lock.close()
            connection.close()


def main():
    sys.path.insert(0, str(PROJECT / 'src'))
    from laser_turret.detection import live_tracker
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--enable-motion', action='store_true')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--pan-sign', type=int, choices=(-1, 1), default=1)
    parser.add_argument('--tilt-sign', type=int, choices=(-1, 1), default=1)
    args = parser.parse_args()
    config = json.loads((HERE / 'servo_roles.json').read_text())
    homes = [config['pan_home_position'], config['tilt_home_position']]
    args_camera = live_tracker.build_parser().parse_args([
        '--camera', str(args.camera), '--tracking-scale', '.5',
        '--min-visible-fraction', str(MIN_VISIBLE_FRACTION),
        '--label', 'calibration_target', '--output', str(HERE / 'runs/live_camera_servos')])
    args_camera.mode_banner = ('MOTION: 70/50 deg/s; +/-10/5 deg; 5 min; Q stops'
                               if args.enable_motion else 'PREVIEW ONLY - motors disabled')
    packet_latest = None
    original_source = live_tracker.OpenCVCameraSource

    class CheckedSource(original_source):
        def read(self):
            nonlocal packet_latest
            packet_latest = super().read()
            # AVFoundation can return empty frames while the C920 wakes up.
            if self.frames_read == 0 and packet_latest is None:
                deadline = time.monotonic() + 3
                while packet_latest is None and time.monotonic() < deadline:
                    time.sleep(.05)
                    packet_latest = super().read()
            if packet_latest is not None and packet_latest.image.shape[:2] != (720, 1280):
                raise RuntimeError('Camera must actually deliver 1280 x 720')
            if packet_latest is not None and self.frames_read == 1:
                print(f'Camera {args.camera} ready: 1280x720. '
                      'S = select object; Enter confirms; Q = stop.',
                      flush=True)
            return packet_latest

    live_tracker.OpenCVCameraSource = CheckedSource
    live_tracker.WINDOW_NAME = 'Live camera to servos - laser disconnected'
    original_draw_text = live_tracker._draw_text
    import cv2
    original_select_roi = cv2.selectROI

    def draw_status(cv2, image, text, row, color):
        if row == 0 and text.startswith(('STOPPED', 'WARNING')):
            color = (0, 0, 255)
        original_draw_text(cv2, image, text, row, color)

    live_tracker._draw_text = draw_status
    parent = child = process = None
    if args.enable_motion:
        parent, child = mp.get_context('spawn').Pipe()
        log_path = HERE / f'live_camera_servo_{time.strftime("%Y%m%d_%H%M%S")}.jsonl'
        process = mp.get_context('spawn').Process(target=worker, args=(child, str(log_path)))
        process.start()
        child.close()
        print(f'Servo log: {log_path}', flush=True)

    stopped = False
    selection_gate = SelectionGate()
    motion_banner = args_camera.mode_banner

    def select_roi(*roi_args, **roi_kwargs):
        if parent is not None and selection_gate.submitted and not stopped and packet_latest is not None:
            parent.send({'kind': 'pause', 'frame': packet_latest.frame_id,
                         'captured': packet_latest.received_monotonic_s})
        return original_select_roi(*roi_args, **roi_kwargs)

    cv2.selectROI = select_roi

    def sink(sample):
        nonlocal stopped
        if stopped:
            return
        if parent is not None:
            while parent.poll():
                try:
                    status = parent.recv()
                except (EOFError, OSError):
                    status = {'status': 'stopped', 'reason': 'Servo worker connection closed'}
                print(status, flush=True)
                if status['status'] == 'stopped':
                    stopped = True
                    args_camera.mode_banner = f"STOPPED: {status['reason']} | Q exits"
                    return
                if status['status'] == 'voltage_warning':
                    args_camera.mode_banner = (
                        f"WARNING: Servo {status['id']} reports {status['voltage']:.1f} V; "
                        f'listing max 12.6 V; software cutoff {MAX_REPORTED_VOLTAGE:.1f} V')
                elif status['status'] == 'holding':
                    args_camera.mode_banner = 'HOLD: target lost - searching; S reselects; Q stops'
                elif status['status'] == 'tracking':
                    args_camera.mode_banner = motion_banner
            if not process.is_alive():
                stopped = True
                args_camera.mode_banner = 'STOPPED: Servo worker exited | Q exits'
                return
        action = selection_gate.action(sample)
        if action == 'wait':
            if not selection_gate.selected:
                args_camera.mode_banner = 'UNARMED: target lost/not selected - S to reselect'
            else:
                args_camera.mode_banner = motion_banner
            return
        if packet_latest is None or sample.frame_id != packet_latest.frame_id:
            if parent is not None:
                parent.send({'kind': 'stop'})
            return
        if action == 'hold':
            args_camera.mode_banner = 'HOLD: searching/confirming target; S reselects; Q stops'
            if parent is not None:
                parent.send({'kind': 'hold', 'frame': sample.frame_id,
                             'captured': packet_latest.received_monotonic_s})
            return
        try:
            goal = observed_goal(sample, 1280, 720, homes, (args.pan_sign, args.tilt_sign))
        except ValueError:
            selection_gate.confirmations = 0
            args_camera.mode_banner = 'HOLD: invalid image position - waiting for valid track'
            if parent is not None:
                parent.send({'kind': 'hold', 'frame': sample.frame_id,
                             'captured': packet_latest.received_monotonic_s})
            return
        if parent is not None:
            parent.send({'kind': 'target', 'frame': sample.frame_id,
                         'captured': packet_latest.received_monotonic_s, 'goal': goal})

    try:
        return live_tracker.run(args_camera, sample_sink=sink)
    finally:
        live_tracker.OpenCVCameraSource = original_source
        live_tracker._draw_text = original_draw_text
        cv2.selectROI = original_select_roi
        if parent is not None:
            try:
                parent.send({'kind': 'stop'})
            except (BrokenPipeError, EOFError, OSError):
                pass
            parent.close()
            process.join(timeout=3)
            # Do not kill the worker during its torque-off cleanup.
            if process.is_alive():
                print('Worker cleanup still running; disconnect E2 wall power.', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
