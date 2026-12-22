"""Boundry Test 1, smooth variant: rounded inside corners and a home return."""
import json
import math
import argparse
from datetime import datetime,timezone
from pathlib import Path
import statistics
import time
from boundary_path import plan,at_time,closest_time
from servo_tracking_demo import Bus,u16
from servo_health import confirm_cool,resume_checked,validated_temperature
from motion_curve import Curve,scenario,dynamics
from motion_model import TimingModel
from motion_governor import govern,commanded_point
from feedback_clock import FeedbackClock

def run(pace=1.0,*,hz=20,synchronized=False,compact_feedback=False,
        absolute_clock=False,interpolation='linear',acceleration=10,lookahead=.15,
        center_pan=0,center_tilt=0,scale=1,multiplier=1,profile='rectangle',label='manual',
        pan_lookahead=None,tilt_lookahead=None,adaptive_preview=False):
    if hz not in (20,50,100) or acceleration not in (10,20,30,50) or not 0<=lookahead<=.3:
        raise ValueError('Unapproved timing/ramp parameters')
    if not -20<=center_pan<=20 or not -10<=center_tilt<=10:
        raise ValueError('Unapproved test center')
    previews=[lookahead if v is None else v for v in [pan_lookahead,tilt_lookahead]]
    if not all(0<=v<=.3 for v in previews): raise ValueError('Unapproved per-axis preview')
    cfg=json.loads(Path(__file__).with_name('servo_roles.json').read_text())
    ids=[cfg['pan_id'],cfg['tilt_id']]
    if len(set(ids))!=2 or any(not 1<=sid<=253 for sid in ids): raise ValueError('Invalid axis IDs')
    homes=[cfg['pan_home_position'],cfg['tilt_home_position']]
    timing_model=None
    if adaptive_preview:
        data=json.loads(Path(__file__).with_name('motion_model.json').read_text())
        timing_model=TimingModel(data,ids,homes)
    bounds=[(cfg['mechanically_checked_pan_min'],cfg['mechanically_checked_pan_max']),
            (cfg['mechanically_checked_tilt_min'],cfg['mechanically_checked_tilt_max'])]
    margins=[round(d*4096/360) for d in [45,30]]
    points,times=scenario(profile,pace,scale,(center_pan,center_tilt),multiplier)
    speeds=[round(750*pace*multiplier),round(400*pace*multiplier)]
    curve,governor=govern(points,times,interpolation,timing_model,acceleration,previews,hz,speeds)
    times=curve.times
    reference_dynamics=governor['reference_dynamics']
    period=1/hz
    settings=dict(label=label,hz=hz,synchronized=synchronized,compact_feedback=compact_feedback,
        absolute_clock=absolute_clock,interpolation=interpolation,acceleration=acceleration,
        atomic_motion_register=41,atomic_motion_bytes=7,feedback_pacing=True,
        lookahead=lookahead,axis_lookahead=previews,adaptive_preview=adaptive_preview,
        timing_model=timing_model.data if timing_model else None,
        reference_dynamics=reference_dynamics,
        command_governor=governor,
        center=[center_pan,center_tilt],scale=scale,multiplier=multiplier,profile=profile)
    def encode(offset):
        result=[h+round(d*4096/360) for h,d in zip(homes,offset)]
        if any(not lo<=p<=hi for p,(lo,hi) in zip(result,bounds)):
            raise RuntimeError('Path target outside checked bounds')
        return result
    for p in points: encode(p)
    run_dir=Path(__file__).with_name('test_runs')
    run_dir.mkdir(exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    trace_path=run_dir/('boundry_test_1_'+stamp+'.jsonl')
    summary_path=trace_path.with_suffix('.json')
    bus=Bus()
    recoveries=0
    streaming=False
    trace=trace_path.open('w')
    run_started=time.monotonic()
    samples=0
    reference_errors=[[],[]]
    goal_errors=[[],[]]
    intervals=[]
    temperature_bursts=0
    passed=False
    error=None
    final_feedback=None
    trace_seconds=None
    feedback_clock=None
    feedback_times=[0,0]
    missed_deadlines=0
    def record(event,**fields):
        trace.write(json.dumps(dict(event=event,run_seconds=time.monotonic()-run_started,**fields))+'\n')
        trace.flush()
    record('configuration',name='Boundry Test 1',variant='smooth',pace=pace,
           homes=homes,bounds=bounds,speed_caps=speeds,corner_radius_degrees=4,
           update_hz=hz,planned_tracing_seconds=times[-1],controller=settings)
    print(json.dumps(dict(command_governor=governor)),flush=True)
    def temperature_report(item):
        nonlocal temperature_bursts
        temperature_bursts+=1
        print(json.dumps(item),flush=True)
        record('temperature_samples',**item)
    def command(target):
        active_acceleration=acceleration if streaming else 5
        if synchronized:
            bus.sync_write(41,{sid:[active_acceleration,*u16(p),0,0,*u16(speed)] for sid,p,speed in zip(ids,target,speeds)})
            return
        for sid,p,speed in zip(ids,target,speeds):
            bus.write(sid,41,[active_acceleration,*u16(p),0,0,*u16(speed)])
    def monitor(target):
        nonlocal recoveries
        feedback=[]
        actual=[]
        for axis,sid in enumerate(ids):
            if compact_feedback:
                item=bus.feedback(sid)
                feedback.append(item); feedback_times[axis]=item['sample_time']
                actual.append(item['position'])
            else:
                sampled_at=time.monotonic()
                actual.append(bus.read(sid,56,2))
                feedback_times[axis]=(sampled_at+time.monotonic())/2
        temperatures=[]
        for axis,(sid,p,h,margin) in enumerate(zip(ids,actual,homes,margins)):
            status=feedback[axis]['status'] if compact_feedback else bus.read(sid,65)
            if abs(p-h)>margin or status!=0:
                raise RuntimeError(f'Servo {sid} left envelope or reported status {status}')
            initial=feedback[axis]['temperature'] if compact_feedback else None
            temperatures.append(validated_temperature(bus,sid,initial=initial,report=temperature_report))
        record('health',positions=actual,temperatures=temperatures,feedback=feedback)
        if any(t>=50 for t in temperatures):
            if recoveries>=3: raise RuntimeError('Repeated temperature anomalies')
            recoveries+=1
            print(json.dumps(dict(temperature_pause=temperatures)),flush=True)
            record('temperature_pause',temperatures=temperatures)
            samples=confirm_cool(bus,ids,homes,margins)
            resume_checked(bus,ids,homes,margins,speeds,None if streaming else target)
            if streaming:
                for sid in ids: bus.write(sid,41,[acceleration])
            print(json.dumps(dict(temperature_revalidated=samples)),flush=True)
            record('temperature_resume',readings=samples)
            return [bus.read(sid,56,2) for sid in ids],True
        return actual,False
    def settle(target,label):
        command(target)
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            actual,_=monitor(target)
            moving=[bus.read(sid,66) for sid in ids]
            if all(abs(a-t)<=12 and m==0 for a,t,m in zip(actual,target,moving)):
                print(json.dumps(dict(stage=label,target=target,actual=actual,passed=True)),flush=True)
                record('stage',label=label,target=target,actual=actual)
                return actual
            time.sleep(.05)
        raise RuntimeError('Move did not settle')
    try:
        starts=[]
        for axis,(sid,h) in enumerate(zip(ids,homes)):
            p=bus.read(sid,56,2)
            state=dict(id=sid,position=p,voltage=bus.read(sid,62)/10,
                       temperature=validated_temperature(bus,sid),status=bus.read(sid,65))
            print(json.dumps(dict(preflight=state)),flush=True)
            lo,hi=bus.read(sid,9,2),bus.read(sid,11,2)
            if not (abs(p-h)<=35 and state['status']==0 and state['temperature']<50 and
                    10<=state['voltage']<=12.6 and bus.read(sid,33)==0 and
                    bus.read(sid,30)==1 and bus.read(sid,18)&4 and lo<hi and
                    all(lo<=encode(point)[axis]<=hi for point in points)):
                raise RuntimeError('Axis not healthy near saved home or path exceeds servo limits')
            starts.append(p)
        for sid,p,speed in zip(ids,starts,speeds):
            bus.write(sid,41,[5,*u16(p),0,0,*u16(speed)])
        for sid in ids: bus.write(sid,40,[1])
        settle(encode(points[0]),'start of rounded rectangle')
        # Faster finite servo ramp for streamed targets; the reference path itself
        # remains limited to 20 degrees/s^2 with reduced speeds. Point moves use 5.
        for sid in ids: bus.write(sid,41,[acceleration])
        streaming=True
        print(json.dumps(dict(stage='continuous tracing',planned_seconds=round(times[-1],2),
                              corner_radius_degrees=4*scale,update_hz=hz,pace=pace,controller=settings)),flush=True)
        began=time.monotonic()
        last_tick=began
        elapsed=0.0
        rate=1.0
        lag_since=None
        next_tick=began
        commanded_acc=max(governor['command_dynamics']['peak_acceleration_degrees_per_second_squared'])
        reference_speed=max(reference_dynamics['peak_velocity_degrees_per_second'])
        braking_rate=(acceleration*8.7-commanded_acc)/(2*max(1,reference_speed))
        feedback_clock=FeedbackClock([bus.read(sid,56,2) for sid in ids],began,braking_rate)
        while True:
            now=time.monotonic()
            dt=now-last_tick
            last_tick=now
            elapsed=min(times[-1],elapsed+dt*rate)
            desired,live_previews=commanded_point(curve,timing_model,acceleration,previews,elapsed,rate)
            target=encode(desired)
            command(target)
            actual,recovered=monitor(target)
            reference=[encode(curve.at(elapsed+max(0,feedback_times[a]-now)*rate))[a] for a in [0,1]]
            record('sample',elapsed=elapsed,target=target,reference=reference,actual=actual,recovered=recovered,previews=live_previews,path_rate=rate)
            samples+=1
            if not recovered:
                for axis in [0,1]:
                    reference_errors[axis].append((actual[axis]-reference[axis])*360/4096)
                    goal_errors[axis].append((actual[axis]-target[axis])*360/4096)
            if dt>.001: intervals.append(dt*1000)
            if recovered:
                joint_angles=[(a-h)*360/4096 for a,h in zip(actual,homes)]
                elapsed=closest_time(points,times,joint_angles,elapsed)
                rate=0.0
                last_tick=time.monotonic()
                next_tick=last_tick
                feedback_clock.reset(actual,last_tick)
                lag_since=None
                continue
            rate=feedback_clock.update(actual,reference,target,time.monotonic(),dt)
            if any(abs(a-t)>round(12*4096/360) for a,t in zip(actual,target)):
                lag_since=lag_since or now
                if now-lag_since>.5:
                    raise RuntimeError('Axis not following the planned path: '+json.dumps(dict(target=target,actual=actual,elapsed=elapsed)))
            else: lag_since=None
            if elapsed>=times[-1]: break
            if time.monotonic()-began>times[-1]+15: raise RuntimeError('Tracing time limit exceeded')
            if absolute_clock:
                next_tick+=period
                late=time.monotonic()-next_tick
                if late>period:
                    skipped=math.ceil(late/period)
                    missed_deadlines+=skipped
                    next_tick+=skipped*period
                time.sleep(max(0,next_tick-time.monotonic()))
            else:
                time.sleep(max(0,period-(time.monotonic()-now)))
        trace_seconds=time.monotonic()-began
        settle(encode(points[-1]),'rounded rectangle complete')
        streaming=False
        for sid in ids: bus.write(sid,41,[5])
        final_feedback=settle(homes,'returned home')
        passed=True
        print('Boundry Test 1 smooth variant completed successfully.',flush=True)
    except BaseException as exc:
        error=str(exc)
        record('aborted',error=error)
        for sid in ids:
            try: bus.write(sid,40,[0])
            except Exception: pass
        raise
    finally:
        for sid in ids:
            try: bus.write(sid,41,[5])
            except Exception: pass
        trace.close()
        bus.close()
        ordered=sorted(intervals)
        summary=dict(name='Boundry Test 1',variant='smooth',pace=pace,passed=passed,controller=settings,
            error=error,homes=homes,final_feedback=final_feedback,
            planned_tracing_seconds=round(times[-1],3),total_seconds=round(time.monotonic()-run_started,3),
            time_dilation=governor['time_dilation'],
            actual_tracing_seconds=round(trace_seconds,3) if trace_seconds is not None else None,
            feedback_slow_samples=feedback_clock.slow_samples if feedback_clock else 0,
            minimum_path_rate=feedback_clock.minimum_rate if feedback_clock else None,
            trace_samples=samples,temperature_pauses=recoveries,temperature_bursts=temperature_bursts,
            missed_deadlines=missed_deadlines,metric_reference='feedback_timestamp_adjusted',
            reference_rms_degrees=[round(math.sqrt(sum(e*e for e in es)/len(es)),3) if es else None for es in reference_errors],
            reference_max_degrees=[round(max(map(abs,es)),3) if es else None for es in reference_errors],
            goal_max_degrees=[round(max(map(abs,es)),3) if es else None for es in goal_errors],
            interval_median_ms=round(statistics.median(intervals),3) if intervals else None,
            interval_p95_ms=round(ordered[min(len(ordered)-1,int(.95*len(ordered)))],3) if ordered else None,
            trace_file=str(trace_path))
        summary_path.write_text(json.dumps(summary,indent=2)+'\n')
        (run_dir/'latest_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(dict(run_summary=summary)),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pace',type=float,default=1.0,help='Timing scale, 0.25 to 1.0; 0.5 is half pace')
    parser.add_argument('--hz',type=int,default=20)
    parser.add_argument('--synchronized',action='store_true')
    parser.add_argument('--compact-feedback',action='store_true')
    parser.add_argument('--absolute-clock',action='store_true')
    parser.add_argument('--interpolation',choices=['linear','cubic'],default='linear')
    parser.add_argument('--acceleration',type=int,default=10)
    parser.add_argument('--lookahead',type=float,default=.15)
    parser.add_argument('--pan-lookahead',type=float)
    parser.add_argument('--tilt-lookahead',type=float)
    parser.add_argument('--adaptive-preview',action='store_true')
    parser.add_argument('--center-pan',type=float,default=0)
    parser.add_argument('--center-tilt',type=float,default=0)
    parser.add_argument('--scale',type=float,default=1)
    parser.add_argument('--multiplier',type=float,default=1)
    parser.add_argument('--profile',choices=['rectangle','pan_sine','tilt_sine','figure8'],default='rectangle')
    parser.add_argument('--label',default='manual')
    run(**vars(parser.parse_args()))
