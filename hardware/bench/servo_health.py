"""Pause and validate anomalous temperature feedback without raising cutoffs."""
import time

def validated_temperature(bus, sid, initial=None, report=None):
    """Confirm a suspect sample in a short burst; retain the 50 C cutoff.

    A >=70 C sample is returned immediately as hot. Otherwise a five-sample
    median rejects isolated ADC/telemetry spikes; persistent >=50 C remains hot.
    Hardware status faults are checked independently by the caller.
    """
    first=bus.read(sid,63) if initial is None else initial
    if first<50 or first>=70:
        return first
    samples=[first]+[bus.read(sid,63) for _ in range(4)]
    value=max(samples) if max(samples)>=70 else sorted(samples)[2]
    if report is not None:
        report(dict(id=sid,temperature_samples=samples,validated=value))
    return value

def confirm_cool(bus, ids, homes, margins, *, sleep=time.sleep):
    # Stop first. A failed recheck never reaches a torque-enable command.
    for sid in ids:
        bus.write(sid, 40, [0])
    consecutive = 0
    readings = []
    for _ in range(25):
        temperatures = []
        for sid, home, margin in zip(ids, homes, margins):
            if bus.read(sid, 65) != 0:
                raise RuntimeError('Servo fault during temperature validation')
            if abs(bus.read(sid, 56, 2)-home) > margin:
                raise RuntimeError('Position left envelope during temperature validation')
            temperatures.append(bus.read(sid, 63))
        readings.append(temperatures)
        # Hysteresis: require five consecutive readings below 48 C, not merely <50.
        consecutive = consecutive+1 if all(t < 48 for t in temperatures) else 0
        if consecutive >= 5:
            return readings
        sleep(.02)
    raise RuntimeError('Temperature did not stabilize below 48 C; torque remains disabled')

def resume_checked(bus, ids, homes, margins, speeds, targets=None):
    positions = []
    for sid, home, margin in zip(ids, homes, margins):
        p = bus.read(sid, 56, 2)
        if not (abs(p-home) <= margin and bus.read(sid,65) == 0 and
                bus.read(sid,63) < 48 and 10 <= bus.read(sid,62)/10 <= 12.6 and
                bus.read(sid,33) == 0 and bus.read(sid,30) == 1 and bus.read(sid,18)&4):
            raise RuntimeError('Servo not healthy for resuming; torque remains disabled')
        positions.append(p)
    for sid, p, speed in zip(ids,positions,speeds):
        bus.write(sid,41,[5,*p.to_bytes(2,'little'),0,0,*speed.to_bytes(2,'little')])
    for sid in ids:
        bus.write(sid,40,[1])
    if targets is not None:
        for sid, target, speed in zip(ids,targets,speeds):
            bus.write(sid,42,[*target.to_bytes(2,'little'),0,0,*speed.to_bytes(2,'little')])
