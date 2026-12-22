"""Log one previously checked tilt edge; retain the original stopping thresholds."""
import json
from pathlib import Path
import time
from servo_tracking_demo import Bus, u16

def main():
    config = json.loads(Path(__file__).with_name('servo_roles.json').read_text())
    ids = [config['pan_id'], config['tilt_id']]
    homes = [config['pan_home_position'], config['tilt_home_position']]
    bus = Bus()
    log = Path(__file__).with_name('rectangle_edge_trace.jsonl').open('w')
    def sample(target):
        result = dict(time=time.monotonic(), target=target, axes=[])
        for sid, home, degrees in zip(ids, homes, [45, 30]):
            position = bus.read(sid, 56, 2)
            status = bus.read(sid, 65)
            temperature = bus.read(sid, 63)
            result['axes'].append(dict(id=sid, position=position, status=status,
                temperature=temperature, voltage=bus.read(sid,62)/10,
                moving=bus.read(sid,66), speed_raw=bus.read(sid,58,2),
                load_raw=bus.read(sid,60,2), current_raw=bus.read(sid,69,2),
                outside_envelope=abs(position-home)>round(degrees*4096/360)))
        log.write(json.dumps(result)+'\n'); log.flush()
        for s in result['axes']:
            if s['outside_envelope'] or s['status'] or s['temperature']>=50:
                raise RuntimeError('Captured stop condition: '+json.dumps(result))
        return result['axes']
    try:
        state=sample(None)
        if not (abs(state[0]['position']-1414)<=12 and 1428<=state[1]['position']<=1996):
            raise RuntimeError('Not at the expected diagnostic starting pose')
        for sid, s, speed in zip(ids,state,[750,400]):
            if not (10<=s['voltage']<=12.6 and bus.read(sid,33)==0 and
                    bus.read(sid,30)==1 and bus.read(sid,18)&4):
                raise RuntimeError('Diagnostic preflight failed')
            if not bus.read(sid,9,2) <= s['position'] <= bus.read(sid,11,2):
                raise RuntimeError('Position outside configured servo bounds')
            bus.write(sid,41,[5,*u16(s['position']),0,0,*u16(speed)])
        for sid in ids:
            bus.write(sid,40,[1])
        for target in [1428,1996,homes[1]]:
            for sid in ids:
                if not 10<=bus.read(sid,62)/10<=12.6:
                    raise RuntimeError('Pre-move voltage guard failed')
            if not bus.read(ids[1],9,2)<=target<=bus.read(ids[1],11,2):
                raise RuntimeError('Target outside configured servo bounds')
            bus.write(ids[1],42,[*u16(target),0,0,*u16(400)])
            deadline=time.monotonic()+5
            while True:
                state=sample(target)
                if abs(state[1]['position']-target)<=12 and state[1]['moving']==0:
                    break
                if time.monotonic()>=deadline:
                    raise RuntimeError('Diagnostic movement did not settle')
                time.sleep(.02)
            print(json.dumps(dict(target=target,actual=state[1]['position'],passed=True)),flush=True)
        print('Focused edge check completed; tilt at home, pan unchanged. Trace saved.',flush=True)
    finally:
        for sid in ids:
            try:
                bus.write(sid,40,[0])
            except Exception:
                pass
        log.close()
        bus.close()

if __name__=='__main__':
    main()
