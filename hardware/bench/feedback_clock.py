"""Adjust path pacing to measured following capacity; never relax fault limits."""
import math

class FeedbackClock:
    def __init__(self,positions,now,braking_rate=2):
        self.rate=1.0
        self.positions=list(positions)
        self.motion_times=[now]*len(positions)
        self.large_error_since=None
        self.braking_rate=max(.5,min(4,braking_rate))
        self.slow_samples=0
        self.minimum_rate=1.0

    def reset(self,positions,now):
        self.rate=0.0
        self.positions=list(positions)
        self.motion_times=[now]*len(positions)
        self.large_error_since=None

    def update(self,actual,reference,target,now,dt):
        if dt<0 or not math.isfinite(dt): raise ValueError('Invalid controller time step')
        errors=[abs(a-r)*360/4096 for a,r in zip(actual,reference)]
        largest=max(errors)
        if largest>6:
            self.large_error_since=now if self.large_error_since is None else self.large_error_since
            if now-self.large_error_since>.25:
                raise RuntimeError('Reference following error remains above six degrees')
        else: self.large_error_since=None
        for axis,(a,t) in enumerate(zip(actual,target)):
            if abs(a-self.positions[axis])>=3:
                self.positions[axis]=a;self.motion_times[axis]=now
            if abs(a-t)*360/4096>1.5 and now-self.motion_times[axis]>.75:
                raise RuntimeError(f'Axis {axis} is not making progress toward its target')
        desired=max(0,min(1,(3-largest)/2)) if largest>1 else 1.0
        if desired<self.rate:
            self.rate=max(desired,self.rate-self.braking_rate*dt)
        else:
            self.rate=min(desired,self.rate+.5*dt)
        if self.rate<.99:self.slow_samples+=1
        self.minimum_rate=min(self.minimum_rate,self.rate)
        return self.rate
