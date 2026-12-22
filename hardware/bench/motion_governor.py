"""Retiming based on final compensated commands, not only the reference curve."""
import math
from motion_curve import Curve,dynamics

def commanded_point(curve,model,acceleration,previews,elapsed,rate=1.0):
    live=previews
    if model is not None:
        before,after=curve.at(elapsed-.002),curve.at(elapsed+.002)
        velocities=[(b-a)/.004*rate for a,b in zip(before,after)]
        live=model.previews(velocities,acceleration)
    return tuple(curve.at(elapsed+live[a]*rate)[a] for a in [0,1]),live

def command_dynamics(curve,model,acceleration,previews,hz):
    """Conservative phase-swept finite differences at the actual command cadence.

    Values are continuous planned joint angles before encoder rounding. Quantized
    1-step differences are not interpreted as physical acceleration.
    """
    dt=1/hz
    peak_v=[0.0,0.0];peak_a=[0.0,0.0]
    for phase in range(8):
        values=[commanded_point(curve,model,acceleration,previews,
                               i*dt+phase*dt/8)[0]
                for i in range(math.ceil(curve.times[-1]/dt)+2)]
        for axis in [0,1]:
            velocity=[(b[axis]-a[axis])/dt for a,b in zip(values,values[1:])]
            peak_v[axis]=max(peak_v[axis],max(map(abs,velocity)))
            peak_a[axis]=max(peak_a[axis],max(abs(b-a)/dt for a,b in zip(velocity,velocity[1:])))
    return dict(peak_velocity_degrees_per_second=peak_v,
                peak_acceleration_degrees_per_second_squared=peak_a)

def govern(points,times,kind,model,acceleration,previews,hz,speeds):
    if hz not in (20,50,100) or acceleration not in (10,20,30,50):
        raise ValueError('Unsupported motion governor setup')
    # Leave headroom for feedback timing and restart transients.
    velocity_limits=[speed*360/4096*.85 for speed in speeds]
    acceleration_limit=acceleration*8.7*.8
    dilation=1.0
    original_duration=times[-1]
    for attempt in range(10):
        scaled=[t*dilation for t in times]
        curve=Curve(points,scaled,kind)
        ref=dynamics(curve)
        command=command_dynamics(curve,model,acceleration,previews,hz)
        velocity_ratio=max(v/limit for v,limit in zip(command['peak_velocity_degrees_per_second'],velocity_limits))
        acceleration_ratio=math.sqrt(max(command['peak_acceleration_degrees_per_second_squared'])/acceleration_limit)
        # Reference must remain feasible as well; cubic provides finite acceleration.
        velocity_ratio=max(velocity_ratio,max(v/limit for v,limit in zip(ref['peak_velocity_degrees_per_second'],velocity_limits)))
        if kind=='cubic':
            acceleration_ratio=max(acceleration_ratio,math.sqrt(max(ref['peak_acceleration_degrees_per_second_squared'])/acceleration_limit))
        ratio=max(velocity_ratio,acceleration_ratio)
        if ratio<=1.000001:
            return curve,dict(time_dilation=dilation,requested_seconds=original_duration,
                              governed_seconds=scaled[-1],iterations=attempt+1,
                              command_dynamics=command,reference_dynamics=ref,
                              velocity_limits=velocity_limits,acceleration_limit=acceleration_limit)
        dilation*=ratio*1.04
        if dilation>2:
            raise ValueError('Requested compensated motion needs more than 2x retiming; select a slower test')
    raise ValueError('Compensated motion did not converge to feasible timing')
