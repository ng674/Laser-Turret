"""Pure planning for the rounded, joint-space Boundry Test 1 rectangle."""
from bisect import bisect_right
import math

def plan(pace=1.0):
    if not .25<=pace<=1.0:
        raise ValueError('Pace must be between 0.25 and 1.0')
    radius=4.0
    points=[(-40+radius,25.0)]
    caps=[35.0]
    corner_speed=math.sqrt(30*radius)
    def line(end,limit):
        start=points[-1]
        count=math.ceil(math.dist(start,end)/.5)
        for i in range(1,count+1):
            f=i/count
            points.append(tuple(a+(b-a)*f for a,b in zip(start,end)))
            caps.append(limit)
    def arc(center,start,end):
        caps[-1]=min(caps[-1],corner_speed)
        for i in range(1,33):
            angle=math.radians(start+(end-start)*i/32)
            points.append((center[0]+radius*math.cos(angle),center[1]+radius*math.sin(angle)))
            caps.append(corner_speed)
    line((36,25),35)
    arc((36,21),90,0)
    line((40,-21),25)
    arc((36,-21),0,-90)
    line((-36,-25),35)
    arc((-36,-21),-90,-180)
    line((-40,21),25)
    arc((-36,21),180,90)
    points[-1]=points[0]
    distances=[math.dist(a,b) for a,b in zip(points,points[1:])]
    speeds=caps[:]
    speeds[0]=0
    for i,d in enumerate(distances,1):
        speeds[i]=min(speeds[i],math.sqrt(speeds[i-1]**2+2*20*d))
    speeds[-1]=0
    for i in range(len(points)-2,-1,-1):
        speeds[i]=min(speeds[i],math.sqrt(speeds[i+1]**2+2*20*distances[i]))
    times=[0.0]
    for i,d in enumerate(distances):
        times.append(times[-1]+2*d/(speeds[i]+speeds[i+1]))
    return points,[t/pace for t in times],[v*pace for v in speeds]

def at_time(points,times,t):
    if t<=0: return points[0]
    if t>=times[-1]: return points[-1]
    i=bisect_right(times,t)-1
    f=(t-times[i])/(times[i+1]-times[i])
    return tuple(a+(b-a)*f for a,b in zip(points[i],points[i+1]))

def closest_time(points,times,position,latest):
    """Recover path progress from measured joint angles, never jumping ahead."""
    best=(float('inf'),0.0)
    for i,(a,b) in enumerate(zip(points,points[1:])):
        if times[i]>latest: break
        delta=tuple(y-x for x,y in zip(a,b))
        length2=sum(x*x for x in delta)
        maximum=min(1,max(0,(latest-times[i])/(times[i+1]-times[i])))
        f=max(0,min(maximum,sum((p-x)*d for p,x,d in zip(position,a,delta))/length2))
        projected=tuple(x+f*d for x,d in zip(a,delta))
        distance=math.dist(projected,position)
        t=times[i]+f*(times[i+1]-times[i])
        candidate=(distance,-t)
        if candidate<best: best=candidate
    return -best[1]
