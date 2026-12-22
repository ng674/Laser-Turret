"""Bounded, empirical timing compensation; not an optical/ML tracking model."""
import math

class TimingModel:
    def __init__(self,data,ids,homes):
        if [data['pan_id'],data['tilt_id']]!=ids or data['homes']!=homes:
            raise ValueError('Timing model does not match the current axis/home setup')
        self.data=data
        if len(data['axes'])!=2 or not .02<=data['min_preview']<=data['max_preview']<=.25:
            raise ValueError('Invalid timing-model limits')
        for axis in data['axes']:
            if not 0<=axis['latency_seconds']<=.15 or not 0<=axis['braking_coefficient']<=.12:
                raise ValueError('Invalid timing-model coefficient')

    def previews(self,velocities,acceleration):
        if acceleration not in (10,20,30,50) or len(velocities)!=2 or any(not math.isfinite(v) for v in velocities):
            raise ValueError('Invalid timing-model input')
        return [max(self.data['min_preview'],min(self.data['max_preview'],
                    axis['latency_seconds']+axis['braking_coefficient']*abs(v)/acceleration))
                for axis,v in zip(self.data['axes'],velocities)]
