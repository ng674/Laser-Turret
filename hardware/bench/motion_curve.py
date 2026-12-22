"""Shape-preserving C1 interpolation, following the documented PCHIP slopes.

https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html
No optional numerical library is required. End slopes are zero for safe starts/stops.
"""
from bisect import bisect_right
import math
from boundary_path import plan,at_time

class Curve:
    def __init__(self,points,times,kind='linear'):
        if kind not in ('linear','cubic'): raise ValueError('Unknown interpolation')
        if len(points)!=len(times) or len(times)<2 or any(a>=b for a,b in zip(times,times[1:])):
            raise ValueError('Invalid curve timing')
        self.points,self.times,self.kind=points,times,kind
        self.slopes=[]
        h=[b-a for a,b in zip(times,times[1:])]
        for axis in [0,1]:
            delta=[(b[axis]-a[axis])/dt for a,b,dt in zip(points,points[1:],h)]
            slopes=[0.0]*len(points)
            for i in range(1,len(points)-1):
                a,b=delta[i-1:i+1]
                if a*b>0:
                    w1=2*h[i]+h[i-1]; w2=h[i]+2*h[i-1]
                    slopes[i]=(w1+w2)/(w1/a+w2/b)
            self.slopes.append(slopes)

    def at(self,t):
        if self.kind=='linear': return at_time(self.points,self.times,t)
        if t<=self.times[0]: return self.points[0]
        if t>=self.times[-1]: return self.points[-1]
        i=bisect_right(self.times,t)-1
        h=self.times[i+1]-self.times[i]; u=(t-self.times[i])/h
        return tuple((2*u**3-3*u*u+1)*self.points[i][a]+(u**3-2*u*u+u)*h*self.slopes[a][i]
                     +(-2*u**3+3*u*u)*self.points[i+1][a]+(u**3-u*u)*h*self.slopes[a][i+1]
                     for a in [0,1])

def scenario(profile,pace,scale,center,multiplier):
    if profile not in ('rectangle','pan_sine','tilt_sine','figure8'):
        raise ValueError('Unknown test profile')
    if not .25<=pace<=1 or not .4<=scale<=1 or not 1<=multiplier<=2.25:
        raise ValueError('Unapproved pace, scale or speed multiplier')
    if profile=='rectangle':
        points,times,_=plan(pace)
        times=[t*scale/multiplier for t in times]
    else:
        # Minimum-jerk phase clock has zero velocity/acceleration at each end.
        points=[]; times=[]
        for i in range(801):
            u=i/800; phase=2*math.pi*(10*u**3-15*u**4+6*u**5)
            points.append((30*math.sin(phase) if profile=='pan_sine' else
                           25*math.sin(phase) if profile=='figure8' else 0,
                           18*math.sin(phase) if profile=='tilt_sine' else
                           12*math.sin(2*phase) if profile=='figure8' else 0))
            period=10 if profile=='figure8' else 8
            times.append(period*u*scale/(pace*multiplier))
        points[0]=points[-1]=(0,0)
    points=[tuple(center[a]+scale*p[a] for a in [0,1]) for p in points]
    return points,times

def dynamics(curve):
    """Numerical preflight of reference velocity/acceleration, not motor feedback."""
    count=math.ceil(curve.times[-1]/.005)
    dt=curve.times[-1]/count
    values=[curve.at(i*dt) for i in range(count+1)]
    peaks_v=[0,0]; peaks_a=[0,0]
    for axis in [0,1]:
        velocities=[(b[axis]-a[axis])/dt for a,b in zip(values,values[1:])]
        peaks_v[axis]=max(map(abs,velocities))
        peaks_a[axis]=max(abs(b-a)/dt for a,b in zip(velocities,velocities[1:]))
    return dict(peak_velocity_degrees_per_second=peaks_v,peak_acceleration_degrees_per_second_squared=peaks_a)
