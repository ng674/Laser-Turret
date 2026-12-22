# Person B workspace

Bounded simulation controllers live here. Outputs stay in simulation until the
roadmap's hardware gates are explicitly complete. This package does not read
camera pixels, command a servo driver, or enable an optical source.

`BoundedPID` starts in `DISABLED`. A fresh, valid bearing can be followed only
after `set_mode(ACTIVE)`. An invalid, non-finite, or stale bearing (older than
150 ms) produces `HOLD` and clears the integrators. Angles are radians.
Positive pan is to the right and positive tilt is up.

Degree aims convert at this boundary and nowhere else:

```python
from laser_turret.control import BoundedPID, ControlMode, bearing_from_degrees
from laser_turret.simulation import TwoAxisPlant

plant = TwoAxisPlant(seed=530)
controller = BoundedPID()
controller.set_mode(ControlMode.ACTIVE)
dt = 0.01
for step in range(300):
    now = step * dt
    bearing = bearing_from_degrees(timestamp_s=now, pan_deg=20.0, tilt_deg=4.0)
    command = controller.update(bearing, plant.pan_rad, plant.tilt_rad, now)
    plant.step(command, dt)
```

The default joint bounds match the provisional constants on `TwoAxisPlant`.
They are unmeasured stand-ins, not limits of a delivered servo. Run the
controller tests with `make test`.

## Tabular Q-learning

`TabularQAgent` is an educational controller for the same fake plant. It is not
a replacement for `BoundedPID`. The table's state is quantized pointing error
only: 9 bins per axis, clamped at the outer edges. Joint rate is hidden, so two
different speeds inside one bin look identical. That partial observability is a
limit of this model.

Actions are a 5 by 5 grid of position steps added to the measured joint. Steps
that would command past the provisional soft limits are masked. The command is
still a `JointCommand`. `DISABLED` is the default. An invalid, non-finite, or
stale bearing (older than 150 ms) returns `HOLD` and does not change the table.

The reward penalizes an increase in absolute pan/tilt error, a nonzero step,
and a joint that is already at a limit. A missing next bearing replaces that
cost with a fixed lost-target penalty. Bin widths, step sizes, and weights are
provisional, like the plant limits.

Training decays epsilon linearly. Evaluation is greedy over actions the table
has already updated. Compare a trained greedy policy with PID on the same
bearings and plant seed:

```python
from laser_turret.control import compare_with_pid, make_bearings

bearings = make_bearings(80, 0.05, pan_rad=0.25, tilt_rad=0.05)
pid_metrics, q_metrics = compare_with_pid(bearings, seed=530)
```

PID remains the controller of record. Keep it unless a later held-out run shows
the learned policy is better and still inside every safety constraint.
