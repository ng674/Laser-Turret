"""Operator-started small wire-clearance rectangle with live camera and bounded pulses.

Space starts one +/-10 pan, +/-5 tilt degree rectangle. Q stops. Laser pulses
remain limited to 100 ms, >=300 ms apart. This is not image-boundary calibration.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import live_camera_servos as bridge

HERE = Path(__file__).resolve().parent
NODES = ((0, 0), (-10, 5), (10, 5), (10, -5), (-10, -5), (-10, 5), (0, 0))
SEGMENT_SECONDS = 2.0
PATH_SECONDS = (len(NODES) - 1) * SEGMENT_SECONDS


def require_webcam(inventory):
    names = [str(device.get('_name', '')) for device in inventory.get('SPCameraDataType', [])]
    if not any('c920' in name.lower() for name in names):
        raise RuntimeError('Logitech C920 video device missing; refusing to open another camera')


def rectangle_goal(elapsed, homes):
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError('Invalid trajectory time')
    if elapsed >= PATH_SECONDS:
        return list(homes)
    segment = int(elapsed / SEGMENT_SECONDS)
    phase = (elapsed / SEGMENT_SECONDS) - segment
    ease = phase * phase * (3 - 2 * phase)
    return [home + round((a + ease * (b - a)) * bridge.STEPS)
            for home, a, b in zip(homes, NODES[segment], NODES[segment + 1])]


class BoundedFlashes:
    def __init__(self, console, clock=time.monotonic):
        self.console = console
        self.clock = clock
        self.last_pulse = float('-inf')
        self.count = 0
        self.events = []

    def command(self, text):
        self.console.write((text + '\n').encode())
        for _ in range(6):
            line = self.console.until(b'\n', timeout=2).decode(errors='replace').strip()
            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                continue
            if response.get('version') != 'pico-cutoff-1' or response.get('ok') is not True:
                raise RuntimeError('Pico rejected command or firmware identity changed')
            self.events.append({'time': self.clock(), 'command': text, 'response': response})
            return response
        raise RuntimeError('No valid Pico response')

    def off(self):
        state = self.command('OFF')
        if state.get('gp0') != 0 or state.get('armed') is not False:
            raise RuntimeError('Pico did not confirm OFF/disarmed')

    def tick(self):
        if self.clock() - self.last_pulse < .30:
            return False
        state = self.command('STATUS')
        if state.get('gp0') != 0 or state.get('max_pulse_ms') != 100 or state.get('heartbeat_ms') != 250:
            raise RuntimeError('Pulse OFF state or firmware limits not confirmed')
        state = self.command('ARM')
        if state.get('gp0') != 0 or state.get('armed') is not True:
            raise RuntimeError('Unexpected ARM state')
        self.command('HB')
        if self.command('PULSE 100').get('gp0') != 1:
            raise RuntimeError('Pulse was not accepted')
        self.last_pulse = self.clock()
        self.count += 1
        return True


def main():
    sys.path.insert(0, str(bridge.PROJECT / 'src'))
    sys.path.insert(0, str(HERE.parent / 'pico_control'))
    import cv2
    from laser_turret.detection.frame_source import OpenCVCameraSource
    from pico_usb import Console

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pico-port', default='/dev/cu.usbmodem101')
    parser.add_argument('--camera', type=int, default=0)
    args = parser.parse_args()
    pico_port = args.pico_port
    owner = subprocess.run(['lsof', '-n', pico_port], capture_output=True, text=True, check=False)
    if owner.stdout.strip() or owner.returncode not in (0, 1):
        raise RuntimeError('Pico port is busy or ownership check failed')
    config = json.loads((HERE / 'servo_roles.json').read_text())
    homes = [config['pan_home_position'], config['tilt_home_position']]
    stamp = time.strftime('%Y%m%d_%H%M%S')
    log_path = HERE / f'wire_clearance_servo_{stamp}.jsonl'
    report_path = HERE / f'wire_clearance_pico_{stamp}.json'
    console = Console(pico_port)
    flashes = BoundedFlashes(console)
    camera = parent = process = None
    result = 'Not started'
    title = 'Laser wire clearance - live camera - Space starts / Q stops'
    try:
        console.drain(.1)
        flashes.off()
        inventory = subprocess.run(['system_profiler', 'SPCameraDataType', '-json'],
                                   capture_output=True, text=True, check=True, timeout=20)
        require_webcam(json.loads(inventory.stdout))
        camera = OpenCVCameraSource(args.camera, width=1280, height=720, frames_per_second=30)
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        ctx = mp.get_context('spawn')
        parent, child = ctx.Pipe()
        process = ctx.Process(target=bridge.worker, args=(child, str(log_path)))
        process.start()
        child.close()
        requested = stopped = False
        started = None
        message = 'READY: aim at backstop; Space starts small rectangle; Q exits'
        warning = ''
        deadline = time.monotonic() + 4
        while True:
            packet = camera.read()
            if packet is None:
                if camera.frames_read == 0 and time.monotonic() < deadline:
                    time.sleep(.03)
                    continue
                raise RuntimeError('Camera stopped delivering frames')
            if packet.image.shape[:2] != (720, 1280):
                raise RuntimeError('Unexpected capture resolution')
            if camera.frames_read == 1:
                print(f'Camera {args.camera} ready; verify the Logitech view. '
                      'Space starts motion/flashes; Q stops.', flush=True)
            while not stopped and parent.poll():
                try:
                    status = parent.recv()
                except (EOFError, OSError):
                    status = {'status': 'stopped', 'reason': 'Motor worker disconnected'}
                print(status, flush=True)
                if status['status'] == 'stopped':
                    stopped = True
                    result = 'Stopped: ' + status['reason']
                    message = result
                    flashes.off()
                elif status['status'] == 'enabled':
                    started = time.monotonic()
                elif status['status'] == 'voltage_warning':
                    warning = f"Voltage warning: servo {status['id']} reports {status['voltage']:.1f} V"
            if not stopped and not process.is_alive():
                stopped = True
                flashes.off()
                message = result = 'Stopped: motor worker exited'
            if requested and not stopped:
                elapsed = 0 if started is None else time.monotonic() - started
                if elapsed >= PATH_SECONDS + 2:
                    flashes.off()
                    parent.send({'kind': 'stop'})
                    stopped = True
                    message = result = 'Small rectangle finished; stopping outputs; Q exits'
                else:
                    goal = rectangle_goal(elapsed, homes)
                    parent.send({'kind': 'target', 'frame': packet.frame_id,
                                 'captured': packet.received_monotonic_s, 'goal': goal})
                    if started is not None:
                        if time.monotonic() - packet.received_monotonic_s >= bridge.STALE:
                            raise RuntimeError('Camera frame stale before laser pulse')
                        if elapsed < PATH_SECONDS:
                            flashes.tick()
                        message = (f'SMALL RECTANGLE +/-10 pan / +/-5 tilt: {elapsed:.1f}s; '
                                   '100ms flashes; Q stops')
                    else:
                        message = 'Checking motors; laser OFF; Q stops'
            preview = packet.image.copy()
            cv2.putText(preview, message, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .60,
                        (0, 0, 255) if stopped else (0, 220, 255), 2)
            cv2.putText(preview, warning or 'Wire check only - not calibrated camera-boundary aiming',
                        (12, 56), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
            cv2.imshow(title, cv2.resize(preview, None, fx=.85, fy=.85))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                result = 'Operator quit' if result == 'Not started' else result
                break
            if key == ord(' ') and not requested and not stopped:
                requested = True
    finally:
        off_confirmed = False
        cleanup_error = None
        try:
            flashes.off()
            off_confirmed = True
        except Exception as error:  # noqa: BLE001 -- still stop motors and release camera
            cleanup_error = str(error)
        finally:
            console.close()
            if parent is not None:
                try:
                    parent.send({'kind': 'stop'})
                except (BrokenPipeError, EOFError, OSError):
                    pass
                parent.close()
                process.join(timeout=3)
                if process.is_alive():
                    print('Motor cleanup pending: disconnect E2 wall power.', flush=True)
            if camera is not None:
                camera.close()
            cv2.destroyAllWindows()
            report_path.write_text(json.dumps({'result': result, 'pulse_count': flashes.count,
                                              'final_pico_off_confirmed': off_confirmed,
                                              'pico_cleanup_error': cleanup_error,
                                              'pico_events': flashes.events,
                                              'servo_trace': str(log_path)}, indent=2))
            print('Pico OFF confirmed.' if off_confirmed else 'Pico OFF unconfirmed: turn E15 OFF.',
                  'Report:', report_path, flush=True)


if __name__ == '__main__':
    main()
