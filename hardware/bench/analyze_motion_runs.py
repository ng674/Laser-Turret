"""Summarize recorded physical runs; estimate directional delay from encoder data."""
import json
import math
from pathlib import Path

def analyze(summary):
    rows=[json.loads(s) for s in Path(summary['trace_file']).read_text().splitlines()]
    rows=[r for r in rows if r.get('event')=='sample' and not r['recovered']]
    axes=[]
    for axis in [0,1]:
        samples=[]
        for a,b,c in zip(rows,rows[1:],rows[2:]):
            dt=c['elapsed']-a['elapsed']
            if dt<=0 or dt>.2: continue
            velocity=(c['reference'][axis]-a['reference'][axis])*360/4096/dt
            if abs(velocity)<3: continue
            error=(b['reference'][axis]-b['actual'][axis])*360/4096
            samples.append((velocity,error))
        denominator=sum(v*v for v,e in samples)
        delay=sum(v*e for v,e in samples)/denominator if denominator else None
        direction={}
        for name,sign in [('increasing',1),('decreasing',-1)]:
            errors=[e for v,e in samples if v*sign>0]
            direction[name+'_rms']=round(math.sqrt(sum(e*e for e in errors)/len(errors)),3) if errors else None
        axes.append(dict(fitted_residual_delay_ms=round(delay*1000,2) if delay is not None else None,**direction))
    return dict(label=summary.get('controller',{}).get('label','legacy'),passed=summary['passed'],
                pace=summary['pace'],controller=summary.get('controller'),
                rms=summary['reference_rms_degrees'],maximum=summary['reference_max_degrees'],
                interval_ms=summary['interval_median_ms'],p95_ms=summary['interval_p95_ms'],
                pauses=summary['temperature_pauses'],details=axes,trace=summary['trace_file'])

def main():
    results=[]
    folder=Path(__file__).with_name('test_runs')
    for path in sorted(folder.glob('boundry_test_1_*.json')):
        summary=json.loads(path.read_text())
        if summary.get('metric_reference')=='feedback_timestamp_adjusted': results.append(analyze(summary))
    (folder/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
    for result in results: print(json.dumps(result))

if __name__=='__main__':main()
