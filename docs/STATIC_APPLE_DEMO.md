> **Historical baseline/fallback.** These instructions describe the original rule-based launcher and its machine-local profile. The current presentation uses the learned launcher and versioned calibration described in [LEARNED_WAIT_FIRE.md](LEARNED_WAIT_FIRE.md). Retain this file as baseline history, not current acceptance status.

# Repeating static apple demo

Launch `scripts/Static Apple Demo.command` from Finder, or run it in Terminal.
It uses the connected named C920, pan ID 2, tilt ID 1 and the saved local optical
alignment profile. The explicit launcher enables the motors and the supervised
manual illumination path. E1's slide switch remains OFF; E15 supplies laser power
when ON. Use the established matte-wall backdrop and keep the entire apple in view.

The same camera/motor/Pico session stays open: aim at one apple, wait for about
0.35 seconds of stable-enough aligned observations, illuminate for up to two seconds, then
turn OFF and wait for a new position. Move the apple a few centimetres sideways
or vertically, then pause. A change of at least three degrees in estimated bearing
releases the next cycle; an unmoved apple cannot continuously re-trigger.
Only one apple at a time is supported, using its recorded approximate 75 mm size.
Other objects need their own detection label and physical size.

Q or Escape in the preview ends the session, including during illumination.
Moving out of alignment, a clipped/lost target or stale camera input ends the
current illumination immediately. The repeat session can recover from those
perception conditions after a new position; motor/temperature/voltage/lease faults
end the session and require a deliberate restart. A session ends after five
minutes or ten illumination attempts. Recording writes are asynchronous and
bounded so they cannot hold the motor command loop while saving frames.

The source remains capped at two seconds by the device timer, with a separate
250 ms heartbeat requirement, and goes OFF/disarmed on exit. This is supervised
geometric aiming and demo sequencing, not PPO learned firing. The prior five-second
stationary hit is physically observed. The revised repeat/two-second flow passes
host software checks but awaits its first physical multi-position demo run.
Logs and frames are saved under `runs/hardware_checks/manual_apple_continuous_*`.
The launcher uses the current explicit USB paths and machine-local calibration;
recheck paths after reconnecting devices. This is not a portable calibrated bundle.


Handheld stability uses the angular spread over a rolling 0.35-second window,
not a requirement for frame-to-frame stillness. The aim tolerance is capped at
1.5 degrees and shrinks with the estimated apple size/range, retaining a margin
inside its central angular radius. The same tolerance applies during illumination;
large motion, clipping, loss and stale input still turn it off. Stable clusters
use their average bearing for motor aim to avoid chasing small hand tremors.
Relocating the object by three degrees permits the next cycle, keeping ordinary
tremor from repeatedly rearming at the same position. New software checks include
alternating small tremor, a sustained sweep, malformed readings, and the exact
two-second device deadline. This revision still needs physical verification.
