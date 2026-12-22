"""Small, bounded two-axis aiming demonstration. No laser control or live tracking."""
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
from servo_health import confirm_cool, resume_checked, validated_temperature

PORT = '/dev/cu.usbmodem5B901515461'
OFFSETS = [(0, 0), (15, 8), (-15, 8), (-15, -8), (15, -8), (0, 0)]
RECTANGLE = [(-40, 25), (40, 25), (40, -25), (-40, -25), (-40, 25), (0, 0)]
PAN_ARC = [(-20, 0), (20, 0), (0, 0)]
PAN_ARC_WIDE = [(-40, 0), (40, 0), (0, 0)]

def sync_packet(address, values):
    """Vendor SYNC WRITE: broadcast command, equal payload sizes, no reply."""
    if not values or any(not 1<=sid<=253 for sid in values):
        raise ValueError('Invalid synchronous-write IDs')
    sizes={len(data) for data in values.values()}
    if len(sizes)!=1 or not 1<=next(iter(sizes))<=64 or not 0<=address<=255:
        raise ValueError('Invalid synchronous-write layout')
    params=[address,next(iter(sizes))]
    for sid,data in values.items(): params.extend([sid,*data])
    if len(params)+2>255: raise ValueError('Synchronous packet too long')
    body=bytes([254,len(params)+2,131,*params])
    return b'\xff\xff'+body+bytes([(~sum(body))&255])

def decode_feedback(reply):
    if len(reply)!=15: raise RuntimeError('Incomplete feedback block')
    return dict(position=int.from_bytes(reply[0:2],'little'),
                speed_raw=int.from_bytes(reply[2:4],'little'),
                load_raw=int.from_bytes(reply[4:6],'little'),voltage=reply[6]/10,
                temperature=reply[7],status=reply[9],moving=reply[10],
                target=int.from_bytes(reply[11:13],'little'),
                current_raw=int.from_bytes(reply[13:15],'little'))

def trajectory(config, offsets=OFFSETS):
    homes = [config['pan_home_position'], config['tilt_home_position']]
    points = [[home + round(deg * 4096 / 360) for home, deg in zip(homes, offset)]
              for offset in offsets]
    if any(not 0 <= target <= 4095 for point in points for target in point):
        raise ValueError('Demonstration would cross encoder wraparound')
    return homes, points

class Bus:
    def __init__(self):
        self.fd = os.open(PORT, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        self.old = termios.tcgetattr(self.fd)
        try:
            tty.setraw(self.fd)
            attrs = termios.tcgetattr(self.fd)
            attrs[2] |= termios.CLOCAL | termios.CREAD
            attrs[4] = attrs[5] = termios.B9600
            termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
            fcntl.ioctl(self.fd, 0x80045402, struct.pack('I', 1000000))
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            termios.tcsetattr(self.fd, termios.TCSANOW, self.old)
        finally:
            os.close(self.fd)

    def request(self, sid, instruction, params):
        body = bytes([sid, len(params) + 2, instruction, *params])
        packet = b'\xff\xff' + body + bytes([(~sum(body)) & 255])
        termios.tcflush(self.fd, termios.TCIFLUSH)
        if os.write(self.fd, packet) != len(packet):
            raise RuntimeError('Incomplete transmission')
        data = b''
        deadline = time.monotonic() + .5
        while time.monotonic() < deadline:
            if select.select([self.fd], [], [], max(0, deadline-time.monotonic()))[0]:
                data += os.read(self.fd, 1024)
                for i in range(len(data)-5):
                    if data[i:i+3] != bytes([255, 255, sid]):
                        continue
                    frame = data[i:i+data[i+3]+4]
                    if len(frame) == data[i+3]+4 and sum(frame[2:]) & 255 == 255:
                        if frame[4]:
                            raise RuntimeError(f'Servo {sid} reported error {frame[4]}')
                        return frame[5:-1]
        raise TimeoutError(f'Servo {sid} did not respond')

    def read(self, sid, address, size=1):
        reply = self.request(sid, 2, [address, size])
        if len(reply) != size:
            raise RuntimeError('Unexpected response length')
        return int.from_bytes(reply, 'little')

    def write(self, sid, address, data):
        self.request(sid, 3, [address, *data])

    def sync_write(self,address,values):
        packet=sync_packet(address,values)
        if os.write(self.fd,packet)!=len(packet):
            raise RuntimeError('Incomplete synchronous transmission')

    def feedback(self,sid):
        began=time.monotonic()
        result=decode_feedback(self.request(sid,2,[56,15]))
        result['sample_time']=(began+time.monotonic())/2
        return result

def u16(value):
    return list(value.to_bytes(2, 'little'))

def main():
    config = json.loads(Path(__file__).with_name('servo_roles.json').read_text())
    ids = [config['pan_id'], config['tilt_id']]
    if len(set(ids)) != 2 or any(not 1 <= sid <= 253 for sid in ids):
        raise ValueError('Invalid axis IDs')
    rectangle = '--rectangle' in sys.argv
    pan_arc_wide = '--pan-arc-wide' in sys.argv
    pan_arc = '--pan-arc' in sys.argv or pan_arc_wide
    if rectangle and pan_arc:
        raise ValueError('Choose one demonstration profile')
    offsets = PAN_ARC_WIDE if pan_arc_wide else PAN_ARC if pan_arc else RECTANGLE if rectangle else OFFSETS
    homes, points = trajectory(config, offsets)
    speeds = [400,400] if pan_arc else [750,400]
    margins = [round(deg*4096/360) for deg in ([45,30] if rectangle else [45,12] if pan_arc_wide else [25,12] if pan_arc else [20,12])]
    recoveries = 0
    bus = Bus()
    def validate_temperature(temperatures, targets=None):
        nonlocal recoveries
        if all(t < 50 for t in temperatures):
            return False
        # Bounded recovery: repeated anomalies cannot restart motion indefinitely.
        if recoveries >= 3:
            raise RuntimeError('Repeated temperature anomalies; inspection required')
        recoveries += 1
        print(json.dumps(dict(temperature_pause=temperatures,attempt=recoveries)),flush=True)
        samples = confirm_cool(bus,ids,homes,margins)
        resume_checked(bus,ids,homes,margins,speeds,targets)
        print(json.dumps(dict(temperature_revalidated=samples,resumed=True)),flush=True)
        return True
    try:
        starts = []
        for sid, home in zip(ids, homes):
            p = bus.read(sid, 56, 2)
            state = dict(id=sid, position=p, voltage=bus.read(sid, 62)/10,
                         temperature=validated_temperature(bus,sid), status=bus.read(sid, 65))
            print(json.dumps(dict(preflight=state)), flush=True)
            if not (bus.read(sid, 33) == 0 and bus.read(sid, 30) == 1 and
                    bus.read(sid, 18) & 4 and state['status'] == 0 and
                    10 <= state['voltage'] <= 12.6 and state['temperature'] < 50 and
                    (abs(p-home) <= 35 or (rectangle and abs(p-points[0][ids.index(sid)]) <= 12))):
                raise RuntimeError(f'Servo {sid} is not ready near home or the rectangle starting corner')
            lo, hi = bus.read(sid, 9, 2), bus.read(sid, 11, 2)
            axis = ids.index(sid)
            if not lo < hi or any(not lo <= pt[axis] <= hi for pt in points):
                raise RuntimeError('Demonstration exceeds servo configured limits')
            starts.append(p)
        # Stage both current positions before enabling either servo.
        for sid, p, speed in zip(ids, starts, speeds):
            bus.write(sid, 41, [5, *u16(p), 0, 0, *u16(speed)])
        for sid in ids:
            bus.write(sid, 40, [1])
        for offset, targets in zip(offsets, points):
            for sid in ids:
                if not (10 <= bus.read(sid, 62)/10 <= 12.6 and bus.read(sid, 65) == 0):
                    raise RuntimeError('Servo voltage or status check failed')
            validate_temperature([validated_temperature(bus,sid) for sid in ids])
            # Adjacent addressed commands start the two axes within milliseconds.
            for sid, target, speed in zip(ids, targets, speeds):
                bus.write(sid, 42, [*u16(target), 0, 0, *u16(speed)])
            deadline = time.monotonic() + 5
            hard_deadline = time.monotonic() + 10
            while True:
                actual = [bus.read(sid, 56, 2) for sid in ids]
                moving = [bus.read(sid, 66) for sid in ids]
                temperatures = []
                for axis, sid in enumerate(ids):
                    margin = margins[axis]
                    status = bus.read(sid, 65)
                    temperature = validated_temperature(bus,sid,report=lambda item: print(json.dumps(item),flush=True))
                    temperatures.append(temperature)
                    if (abs(actual[axis]-homes[axis]) > margin or status != 0):
                        detail = dict(id=sid, position=actual[axis], home=homes[axis],
                                      allowed_offset_steps=margin, status=status,
                                      temperature=temperature, targets=targets, moving=moving)
                        print(json.dumps(dict(aborted=detail)), flush=True)
                        raise RuntimeError('Movement envelope or servo status check failed: ' + json.dumps(detail))
                if time.monotonic() >= hard_deadline:
                    raise RuntimeError('Movement exceeded absolute time limit')
                if validate_temperature(temperatures,targets):
                    deadline = min(hard_deadline,time.monotonic()+5)
                    continue
                if all(abs(a-t) <= 12 and m == 0 for a, t, m in zip(actual, targets, moving)):
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError('Movement did not settle; demonstration stopped')
                time.sleep(.05)
            print(json.dumps(dict(offset_degrees=offset, targets=targets, actual=actual, passed=True)), flush=True)
        print('Demonstration complete; both axes returned to saved home targets.', flush=True)
    except BaseException:
        for sid in ids:
            try:
                bus.write(sid, 40, [0])
            except Exception:
                pass
        raise
    finally:
        bus.close()

if __name__ == '__main__':
    main()
