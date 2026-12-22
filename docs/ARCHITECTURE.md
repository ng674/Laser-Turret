# System architecture

## Final supervised apple demonstration

```text
fixed C920 -> YOLO-World apple detection -> calibrated position / bearing
                                                |
                                    bounded motor worker -> USB adapter -> pan/tilt
                                                ^                            |
                                                +------- joint feedback -----+

bearing history + alignment -> learned WAIT/FIRE tree
                                      |
                          independent readiness checks
                                      |
                         explicitly armed Pico -> Pololu -> low-power module
                                      |
                           heartbeat / deadline / OFF
```

The desktop computer runs detection, geometry, stability features, and tree
inference. The motor worker is an independent process with its own command lease.
The Pico is a separate microcontroller that owns output timing; it does not run
the detector or learned tree. E15 is a separate physical supply cutoff.

This path is implemented in `scripts/manual_apple_aim.py` and selected by
`scripts/Learned Apple Demo.command`. It uses direct YOLO detections plus a short
angular history, not the full Kalman/PPO simulation path. A model FIRE is a
proposal; current alignment, target freshness, history, travel, telemetry,
explicit session permission, and Pico limits remain independent requirements.
During illumination, motors hold and the host continues checking the target.

## Broader tracking and simulation paths

```text
recorded/live frames -> detector -> association/filtering -> confirmed tracks
                                          |
                                  calibration / target selection
                                          |
                              PID / Q-learning / PPO experiment
                                          |
                        analytical plant / MuJoCo / gated hardware adapter
```

The broad runtime and the presentation script share reusable geometry and device
adapters but are different entry points. The generic live runtime supports
vision, aim-check, motors, and explicitly enabled fire modes. Its default profile
is not the accepted physical-demo profile and must not be qualified by copying
acceptance flags. Recorded replay opens no physical ports. The saved PPO
comparison is simulation evidence, not physical policy-transfer evidence.

## Module boundaries

- Detection and tracking provide observations; they do not directly command motors.
- Geometry converts pixels/size into explicit turret-frame points and bearings.
- Policy code returns decisions; independent gates retain device authority.
- The motor worker validates sequences, timestamps, expiry, bounds and telemetry.
- The Pico retains normally-OFF output, heartbeat loss, deadlines, and explicit OFF.
- Logging records decisions, measured feedback, configuration, and fault outcomes.

## Coordinates and time

Image coordinates use a top-left origin, +x right and +y down. OpenCV camera
coordinates use +x right, +y down and +z forward. Turret-base coordinates use
+x forward at saved home, +y right and +z up. Joint commands are radians internally,
with 4096 encoder steps per revolution and saved zero/sign mappings. Session
ordering uses monotonic seconds; wall-clock time labels run metadata. Consult
[INTERFACES.md](INTERFACES.md) for the shared contracts.

## Evidence

The [report](report/CS520_Final_Report.pdf), [current hardware state](../hardware/CURRENT_STATE.md),
and [learned model notes](LEARNED_WAIT_FIRE.md) describe the demonstrated scope.
Raw runs are ignored; selected numeric records and report frames are versioned.
