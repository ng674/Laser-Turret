"""Fit effective delay + speed-dependent stopping distance from physical logs."""
import json
from pathlib import Path
from motion_curve import Curve,scenario

def fit(folder):
    runs=[]
    for p in folder.glob('boundry_test_1_*.json'):
        s=json.loads(p.read_text())
        if s.get('controller',{}).get('label') in ('cubic50','ramp20') and s['passed']:
            runs.append(s)
    if len(runs)!=2: raise ValueError('Expected exactly one successful cubic50 and ramp20 training run')
    estimates=[]
    for axis in [0,1]:
        samples=[]
        for s in runs:
            c=s['controller']
            pts,ts=scenario(c['profile'],s['pace'],c['scale'],c['center'],c['multiplier'])
            curve=Curve(pts,ts,c['interpolation'])
            for row in Path(s['trace_file']).read_text().splitlines():
                r=json.loads(row)
                if r.get('event')!='sample' or r['recovered']: continue
                t=r['elapsed']; h=.003; a,b=curve.at(t-h),curve.at(t+h)
                velocities=[(y-x)/(2*h) for x,y in zip(a,b)]
                acceleration=(b[axis]-2*curve.at(t)[axis]+a[axis])/(h*h)
                # Fit only mostly steady, single-axis portions; hold out curves/other poses.
                if abs(velocities[axis])<5 or abs(velocities[1-axis])>.5 or abs(acceleration)>5: continue
                v=velocities[axis]
                samples.append((v,v*abs(v)/c['acceleration'],(r['target'][axis]-r['actual'][axis])*360/4096))
        aa=sum(x*x for x,z,y in samples); ab=sum(x*z for x,z,y in samples); bb=sum(z*z for x,z,y in samples)
        ay=sum(x*y for x,z,y in samples); by=sum(z*y for x,z,y in samples)
        determinant=aa*bb-ab*ab
        if determinant<=0 or len(samples)<50: raise ValueError('Insufficient independent training data')
        alpha=(ay*bb-by*ab)/determinant; beta=(by*aa-ay*ab)/determinant
        if not 0<=alpha<=.15 or not 0<=beta<=.12: raise ValueError('Implausible timing fit')
        rms=(sum((y-alpha*x-beta*z)**2 for x,z,y in samples)/len(samples))**.5
        estimates.append(dict(latency_seconds=alpha,braking_coefficient=beta,samples=len(samples),fit_rms_degrees=rms))
    cfg=json.loads(folder.parent.joinpath('servo_roles.json').read_text())
    return dict(pan_id=cfg['pan_id'],tilt_id=cfg['tilt_id'],homes=[cfg['pan_home_position'],cfg['tilt_home_position']],
                axes=estimates,min_preview=.02,max_preview=.25,
                training_traces=[s['trace_file'] for s in runs],training_labels=['cubic50','ramp20'])

if __name__=='__main__':
    root=Path(__file__).parent
    result=fit(root/'test_runs')
    (root/'motion_model.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
