# Live tracking recovery and speed update — December 21, 2026

`live_camera_servos.py` now uses the earlier bench-checked reference-speed limits
of 70 degrees/s pan and 50 degrees/s tilt rather than the initial 20 degrees/s
restriction. These finite limits are applied to both streamed setpoints and
native servo speed fields. Smoothing time constant is 60 ms, with finite native
acceleration register 30 (the bench used finite ramps up to 50); register 5 is
restored on cleanup. The physical response under camera tracking at these new
settings has not yet been validated. It is not unlimited-speed operation.

The small commanded range remains +/-10 degrees pan and +/-5 degrees tilt about
the saved homes. This is screen following, not calibrated optical pointing.
The user-requested software voltage allowance remains 12.7 V, with warning above
the product listing's 12.6 V maximum and hard stop above 12.7 V. No electrical
fix or independently measured voltage has been established.

## Loss and recovery

- Initial arming requires manual object selection and three consecutive valid
  tracking frames. Frozen ROI selection callbacks cannot command movement.
- Target loss during an armed session sends fresh HOLD messages. The worker
  reads both actual positions and stages those positions once to stop following
  the old goal. It keeps monitoring servo health and camera freshness.
- After the existing appearance tracker confirms reacquisition, three valid
  tracking frames are required before movement resumes from the held position.
  The existing person/face and scene-motion checks were retained. Reacquisition
  is not guaranteed for changed appearance, occlusion or rapid motion; manual S
  reselection remains available. The algorithm cannot see or aim at an object
  outside the image.
- S reselection explicitly pauses movement at measured position. A 30-second
  deadline allows the modal selection window without treating its deliberate
  capture pause as a 300 ms camera fault. Fresh frames are required afterward.
- Normal tracking/HOLD requires fresh frames within 300 ms. A camera freeze,
  serial failure, voltage/temperature/status/travel fault or explicit quit still
  stops the worker and attempts both torque-OFF commands. The red reason remains
  in the preview; hardware faults do not automatically re-arm.
- The finite session duration is now five minutes, including HOLD time.
- Startup accepts measured positions inside the small demo envelope; it does not
  require a faulted session to have automatically returned home.
- A missing torque-enable write acknowledgement is accepted only if an explicit
  torque-state readback confirms the write took effect. Otherwise the fault
  stops startup. Fresh camera input is revalidated after enabling, before any
  moving goal is sent. This does not prove the earlier timeout's root cause.

## Verification

19 bridge tests passed, included in 56 passing local bench tests. Covered:
startup selection/reselection, loss/re-entry and three-frame recovery, measured
position HOLD, modal pause, stale camera input while tracking/holding, finite
pause expiry, overvoltage while holding, exact voltage boundaries, speed bounds,
goal bounds, lost write ACK/readback and both torque-OFF cleanup attempts.

The main software `make check` also passed: 80 project, 37 existing bench and
9 Pico tests (these overlap the local bench suite; do not sum as unique tests).
Ruff passed for the changed bridge and tests. Six recorded tracking sessions
were replayed through the revised selection gate. The last failed session's
392 good tracking samples now lead to 370 HOLD samples after target loss,
instead of permanent session termination. The recordings did not independently
validate visual reacquisition after re-entry; virtual-bus scenarios exercise
that transition.

These checks do not establish error-free future hardware operation, correct
physical axis signs, actual target-speed matching or calibrated aiming. All
changes remain local to the original hardware workspace, not integrated into
the separate main checkout.
