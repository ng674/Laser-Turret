"""Single attached ST servo bench check. Default is read-only; --jog moves ~10 degrees."""
import fcntl
import json
import os
from pathlib import Path
import select
import struct
import sys
import termios
import time
import tty

PORT = '/dev/cu.usbmodem5B901515461'
ID = int(next((arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--id=')), '1'))
TEST_SPEED = int(next((arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--test-speed=')), '100'))
TARGET_POSITION = next((int(arg.split('=', 1)[1]) for arg in sys.argv if arg.startswith('--target=')), None)
if TARGET_POSITION is not None and not 0 <= TARGET_POSITION <= 4095:
    raise ValueError('Target position must be between 0 and 4095')
if not 100 <= TEST_SPEED <= 750:
    raise ValueError('Bench test speed must be between 100 and 750 steps/second')
if not 1 <= ID <= 253:
    raise ValueError('Servo ID must be between 1 and 253')
if '--home' in sys.argv:
    if any(arg in sys.argv for arg in ('--center', '--jog', '--visible-test', '--assign-tilt')) or TARGET_POSITION is not None:
        raise ValueError('--home cannot be combined with another movement or ID assignment')
    config = json.loads(Path(__file__).with_name('servo_roles.json').read_text())
    if any(arg.startswith('--id=') for arg in sys.argv) and ID != config['pan_id']:
        raise ValueError('--home is only configured for the pan servo')
    ID = config['pan_id']
    TARGET_POSITION = config['pan_home_position']
    if not any(arg.startswith('--test-speed=') for arg in sys.argv):
        TEST_SPEED = config['pan_home_speed_steps_per_second']
    if not (1 <= ID <= 253 and 0 <= TARGET_POSITION <= 4095 and 100 <= TEST_SPEED <= 750):
        raise ValueError('Invalid saved pan home configuration')
fd = os.open(PORT, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
old = termios.tcgetattr(fd)

def request(instruction, parameters):
    body = bytes([ID, len(parameters) + 2, instruction, *parameters])
    packet = b'\xff\xff' + body + bytes([(~sum(body)) & 255])
    termios.tcflush(fd, termios.TCIFLUSH)
    if os.write(fd, packet) != len(packet):
        raise RuntimeError('Incomplete command transmission')
    data = b''
    deadline = time.monotonic() + 0.5
    while time.monotonic() < deadline:
        if select.select([fd], [], [], max(0, deadline - time.monotonic()))[0]:
            data += os.read(fd, 1024)
            for i in range(len(data) - 5):
                if data[i:i+3] != bytes([255, 255, ID]):
                    continue
                length = data[i+3]
                frame = data[i:i+length+4]
                if len(frame) == length+4 and sum(frame[2:]) & 255 == 255:
                    if frame[4]:
                        raise RuntimeError(f'Servo status error: {frame[4]}')
                    return frame[5:-1]
    raise TimeoutError(f'No valid response: {data.hex()}')

def read(address, size=1):
    reply = request(2, [address, size])
    if len(reply) != size:
        raise RuntimeError('Unexpected response length')
    return int.from_bytes(reply, 'little')

def write(address, data):
    request(3, [address, *data])

def u16(value):
    return list(value.to_bytes(2, 'little'))

try:
    tty.setraw(fd)
    attrs = termios.tcgetattr(fd)
    attrs[2] |= termios.CLOCAL | termios.CREAD
    attrs[4] = attrs[5] = termios.B9600
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    fcntl.ioctl(fd, 0x80045402, struct.pack('I', 1000000))
    state = dict(mode=read(33), position=read(56, 2), phase=read(18),
                 resolution=read(30), minimum=read(9, 2), maximum=read(11, 2),
                 torque=read(40), voltage=read(62)/10, temperature=read(63), status=read(65))
    print(json.dumps(state), flush=True)
    if '--assign-tilt' in sys.argv:
        if ID != 1 or read(5) != 1:
            raise RuntimeError('Expected one factory-ID-1 TILT servo')
        ID = 2
        try:
            request(1, [])
        except TimeoutError:
            pass
        else:
            raise RuntimeError('ID 2 already answers; assignment cancelled')
        finally:
            ID = 1
        write(55, [0])
        if read(55) != 0:
            raise RuntimeError('EPROM did not unlock')
        # The response may use either the old or the new ID, so verify by reading at ID 2.
        body = bytes([1, 4, 3, 5, 2])
        packet = b'\xff\xff' + body + bytes([(~sum(body)) & 255])
        if os.write(fd, packet) != len(packet):
            raise RuntimeError('Incomplete ID assignment transmission')
        time.sleep(0.1)
        ID = 2
        if read(5) != 2:
            raise RuntimeError('New servo ID could not be verified')
        write(55, [1])
        if read(55) != 1:
            raise RuntimeError('EPROM did not relock')
        request(1, [])
        ID = 1
        try:
            request(1, [])
        except TimeoutError:
            print('ID 2 responds, ID register = 2, EPROM relocked; ID 1 no longer responds.', flush=True)
        else:
            raise RuntimeError('Unexpected remaining ID 1 response')
        finally:
            ID = 2
        raise SystemExit(0)
    if '--jog' in sys.argv or '--center' in sys.argv or '--visible-test' in sys.argv or TARGET_POSITION is not None:
        p = state['position']
        if not (state['mode'] == 0 and state['resolution'] == 1 and
                state['status'] == 0 and 10 <= state['voltage'] <= 12.6 and
                state['temperature'] < 50 and 0 <= p <= 4095 and
                state['minimum'] < state['maximum']):
            raise RuntimeError('Unexpected servo settings; movement cancelled')
        step = 512 if '--visible-test' in sys.argv else 114
        target = 2048 if '--center' in sys.argv else (p+step if p+step <= state['maximum'] else p-step)
        if TARGET_POSITION is not None:
            target = TARGET_POSITION
        if not state['minimum'] <= target <= state['maximum']:
            raise RuntimeError('Insufficient room for test movement')
        if TEST_SPEED != 100 and not state['phase'] & 4:
            raise RuntimeError('Custom speed requires confirmed steps/second speed units')
        speed = TEST_SPEED if state['phase'] & 4 else 2
        # Stage the present position and slow speed before enabling torque.
        write(41, [5, *u16(p), 0, 0, *u16(speed)])
        write(40, [1])
        write(42, [*u16(target), 0, 0, *u16(speed)])
        time.sleep(min(45, abs(target-p)/TEST_SPEED + 1))
        actual = read(56, 2)
        moving = read(66)
        status = read(65)
        print(json.dumps(dict(start=p, target=target, actual=actual, moving=moving, status=status,
                              passed=abs(actual-target)<=12 and moving==0 and status==0)), flush=True)
finally:
    termios.tcsetattr(fd, termios.TCSANOW, old)
    os.close(fd)
