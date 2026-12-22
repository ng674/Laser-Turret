# Boundry Test 1

User-assigned name, December 2, 2026. Preserve this spelling for reference.

## Current tuned version and measured results

Use `boundary_test_1_tuned.py` for future normal runs. It loads the saved **fast** preset from `controller_tuning.json`. `--preset=precision` uses the original comparison speed; `--preset=fastest_checked` selects the fastest completed trial. The original exact-corner test remains available below.

| Preset / comparison | Peak reference pan / tilt speed | Pan RMS / peak reference error | Tilt RMS / peak reference error |
| --- | --- | --- | --- |
| Old controller baseline | 28 / 20 degrees/s | 0.829 / 2.197 degrees | 0.396 / 0.967 degrees |
| Tuned precision repeat | 28 / 20 degrees/s | 0.371 / 0.615 degrees | 0.325 / 0.615 degrees |
| Tuned fast (default) | 52.5 / 37.5 degrees/s | 0.364 / 0.615 degrees | 0.277 / 0.527 degrees |
| Fastest checked trial | 70 / 50 degrees/s | 0.360 / 0.615 degrees | 0.312 / 0.527 degrees |

These are measured encoder deviations from the timed reference, not optical accuracy or a guarantee of audible/visible smoothness. Reference peaks are the planned motion speeds. During the fastest trial, quantized speed feedback peaked near 75/57 degrees/s, consistent with reaching that speed region; it is not a precision velocity calibration.

The study completed **18 physical runs**, including shifted left/lower and right/upper rectangles, smooth pan reversals at an elevated tilt, two-axis figure-eights, staged speed increases, and a repeatability run. It recorded **10,690 tracing samples**. All runs completed and returned home. There were **10 protective temperature recheck pauses across the study**, so the system is not claimed to be interruption-free. Replay found no positions outside the checked encoder bounds plus the 12-step settling tolerance. The fastest 70/50-degree/s trial and final repeat had no protective pauses.

Changes supported by the data:

- Vendor-documented synchronous writes command both axes together.
- Compact feedback reduces serial exchanges per update.
- Absolute scheduling holds the selected 50 Hz cadence near 20 ms; the old baseline averaged roughly 59 ms between commands. A 100 Hz comparison did not materially improve encoder error, so 50 Hz remains the efficient default.
- Shape-preserving cubic interpolation provides continuous reference velocity and avoids point-to-point velocity steps without leaving the checked position bounds.
- A fitted model compensates each axis's roughly 50 ms effective delay and speed-dependent stopping distance. It was fitted using only steady portions of two runs, then tested on other positions, curves and speeds. `motion_model.json` stores coefficients, training traces, axis IDs and homes; a changed setup is rejected rather than silently reusing calibration.
- Reference speed/acceleration headroom, following error, servo status, temperatures, communication/time limits and home return remain checked. The servo's finite acceleration ramp is restored to 5 on exit. No EEPROM, PID gains, factory dead zones, or firmware protection thresholds were changed.

Twenty-eight offline tests passed, including virtual-bus simulations and fault-stop cases. The final hardware read showed both axes stopped near home, status 0, temperatures 37 C and acceleration registers restored to 5. Factory positive/negative dead zones read 1/1 on both axes and were left unchanged.

`test_runs/study_summary.json` contains all experiment settings and results; `test_runs/comparison.json` includes directional error/delay estimates. The camera/laser alignment, actual moving-ball tracking, loaded ML timing, and clearance after adding laser wiring still require separate validation. The physical/electrical cause of the temperature-feedback spikes remains unresolved; software validation does not prove the spikes harmless. The highest successful speed trial is not the servo's maximum or a guarantee of future reliability.

Technical references: [Waveshare synchronous-write protocol](https://docs.waveshare.com/Servo_Communication_Protocol), [Waveshare memory map](https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation), [shape-preserving interpolation algorithm](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html).

### Later incremental speed trial

After the user reported the 70/50-degree/s demonstration very steady, an explicitly requested 12.5% increase (`speed225_trial`, multiplier 2.25, finite ramp 50) completed and returned home. Reference peaks were 78.76/56.26 degrees/s; RMS errors were 0.367/0.325 degrees and maxima 0.615/0.527 degrees. No protective pauses or missed deadlines occurred. Total time was 9.42 seconds. All 28 offline tests and numerical reference-dynamics/headroom checks passed before the trial. The saved fastest_checked preset remains at multiplier 2.0 pending further repeatability/user-observation validation; the later trial is recorded separately, not silently promoted to a default. Original 18-run study statistics above remain historical.

### Short stress study: stop reached during coupled reversals

The user then requested a build stress test. Two further rectangular runs at approximately 79/56-degree/s reference peaks completed; one had a protective temperature pause. A faster coupled figure-eight at multiplier 1.75 (planned peaks approximately 52/49 degrees/s) completed with a protective pause and peak pan reference deviation 1.76 degrees. Because recovery slows the path clock, that completion does not certify interruption-free motion at every planned peak.

The next figure-eight (multiplier 2, planned peaks about 59/57 degrees/s, finite ramp 50) FAILED tilt following error about 2.2 seconds into tracing. Tilt reference deviation reached about 17.8 degrees; the guard stopped both motors. No faster stages were run. Read-only follow-up showed status 0 on both axes, temperatures 37/36 C, torque off and acceleration registers restored to 5. Positions were pan 2021 and tilt 1743, not home. Do not automatically return or repeat motion before checking the user's observation of catching/wobble.

The trace shows actual tilt within roughly 0.8 degrees of the servo's internal ramp target while that internal target was far behind the streamed final command. Low reported load and normal status support a trajectory-generation limitation, without ruling out mechanical interference. An offline, phase-swept 50 Hz finite-difference estimate found compensated tilt command acceleration near 590 degrees/s^2 on the failed case (versus nominal ramp 435), compared with roughly 385 on the lower-speed case. The existing dynamics preflight checks the reference curve, not the final timing-compensated command curve. This is a known software gap to address before further aggressive coupled reversals; do not solve it by raising the following-error threshold. Existing rectangle presets are not evidence for unlimited coupled-motion speeds.

`test_runs/stress_summary.json` records all four stress cases and the disabled final state. These were short motion tests, not durability/structural qualification. Encoder success alone does not establish that the printed base or mounting hardware stayed steady; the user's physical observation is required.

Homes: pan ID 2 target 1869; tilt ID 1 target 1712. Checked rectangle: pan +/-40 degrees (1414..2324), tilt +/-25 degrees (1428..1996). Keep the laser disconnected. Recheck clearance if routing, mounting, payload or home offsets change. This is a mechanical test; optical camera-to-laser coverage has not been calibrated.

## Original exact-corner baseline

`servo_tracking_demo.py --rectangle`: visits the four exact corners, settles at each, closes the rectangle, and returns home. This version completed successfully after the temperature recheck repair.

## Smooth tracing variant

`boundary_test_1.py`: starts near both homes, moves to the perimeter, traces a rounded rectangle continuously, then returns home. Four-degree-radius corner arcs stay inside the checked rectangle; they do not reach the extreme corner points. Straight-edge speed planning peaks at 35 degrees/second horizontally and 25 vertically, slows through curves without stopping, and limits tangential acceleration to 20 degrees/second squared. Commands stream at 20 Hz with 0.15-second lookahead. Existing servo caps (pan 750, tilt 400 steps/second), status/envelope/lag/time limits and pause/recheck temperature handling remain active. The servo acceleration register is 10 while streaming (finite ramp), returning to 5 for point moves and on exit. This avoids imposing the original slow point-move ramp on every frequent retarget while the host trajectory supplies gradual acceleration. The first faster-profile trial stopped on following error; diagnostic trace output was added and the reference speeds reduced rather than relaxing the following-error guard.

The smooth variant demonstrates motion quality; keep the exact-corner baseline for full corner-clearance checks. Actual smoothness must be observed on the build. Saved configuration is in `servo_roles.json`.

## Successful smooth-variant validation

The revised smooth variant completed the rounded perimeter and returned to both homes on December 2, 2026. Planned perimeter duration was approximately 12.95 seconds, plus positioning, return, and any protective pauses. Final feedback was pan 1867 / tilt 1715 against home targets 1869 / 1712. Twelve offline tests passed. The live run included one confirmed noisy-temperature pause/recheck/resume; thus a completely interruption-free run is not claimed. There are no intentional stops at each rounded corner, but protection pauses take priority over continuous appearance.

Suspect >=50 C readings are checked with a short five-sample burst; the median must remain below 50 C to reject an isolated spike. Any >=70 C sample is treated as hot immediately; hardware status faults remain immediate. Confirmed heat still torque-disables both axes and requires five consecutive raw readings below 48 C and healthy status/voltage/position before resuming. Resumed streaming restarts its path clock from measured progress and gradually ramps time progression, preventing recovery from leaving the planned path ahead of the motors. The 50 C cutoff, three-recovery cap, envelope, following-error and time limits remain in force.

The earlier `boundary_test_1_trace.jsonl` records the initial tuning runs. New runs preserve timestamped traces and matching JSON summaries in `test_runs/`; `test_runs/latest_summary.json` identifies the newest result. The user should assess visible smoothness; this test does not establish live object-tracking performance or optical alignment.

## Pace trials and comparison workflow

Run `boundary_test_1.py --pace=0.5` for half pace; allowed pace is 0.25 through 1.0. Timing scales inversely with pace, planned velocities scale with pace, and planned acceleration scales with pace squared. Servo speed caps scale down too; geometry, following-error thresholds and fault protections stay unchanged. Pace is an experimental control, not a tracking-performance rating.

User feedback before the pace trials: the servo-native pan-only sweeps, including +/-40 degrees with tilt held level, looked smoother than the streamed rectangle. That points to command/profile handling as a contributor; it does not rule out mechanics.

First half-pace run completed successfully and returned home: approximately 25.89 seconds planned perimeter, 29.64 seconds total, 479 trace samples, no protective pauses, and one isolated temperature burst validated as noise. Encoder reference RMS error was pan 0.289 / tilt 0.275 degrees; maxima were 0.615 / 0.439 degrees. Command interval median was 54.609 ms and 95th percentile 56.249 ms. User feedback: some clicking, particularly during counterclockwise pan. Clicking source is unconfirmed; speed comparison and encoder feedback alone cannot establish whether it is harmless gear noise. These are encoder/reference measurements, not optical accuracy or an objective guarantee of perceived smoothness.

At the user's request, the next trial increased pace only to 0.6. It completed and returned home in 25.29 seconds total (21.58 seconds planned perimeter), with 401 trace samples, zero protective pauses, pan/tilt reference RMS errors 0.376/0.284 degrees and maxima 0.967/0.439 degrees. Median/P95 command intervals were 54.610/55.401 ms. Encoder reference error increased modestly with speed while all checks passed. Audible/visible assessment of this run remains pending; no mechanical diagnosis is inferred from successful completion.

The next requested faster trial used pace 0.8 and passed/home-returned in 19.57 seconds total (16.18 seconds planned perimeter), with 301 samples and zero protective pauses. Pan/tilt reference RMS errors were 0.799/0.371 degrees, maxima 2.021/0.879 degrees. Median/P95 command intervals were 54.579/56.008 ms. There is measurable speed-dependent reference deviation, especially on pan, even though no fault/stall occurred; do not call the movement lag-free. One isolated temperature burst was filtered as noise. Pace fractions describe this software test profile, not fractions of the servo's maximum speed or a guarantee of ball tracking. Any further speed increase should consider the growing pan deviation and user observations; preserve the following-error guard.

Fourteen offline tests passed, including half-pace geometry preservation and reduced acceleration. For subsequent trials, first record the user's observation, then increase pace in small steps (for example 0.5 to 0.6) while keeping other tuning fixed. Compare reference errors, command timing, temperature pauses, successful home return, and visible motion. Preserve every run log, stop on faults, and tune one variable at a time. No run guarantees future error-free behavior.


## Figure-eight controller patch — completed, returned HOME

The final-command governor now checks the compensated commands, including their acceleration, before opening the serial bus. It stretches infeasible timing without changing path geometry. Retiming alone did not resolve the first validation stop. Motion writes now send acceleration, position, and speed together in synchronized register-41 seven-byte packets. Feedback pacing can slow path progression when the measured position falls behind; existing hard following-error and other fault protections remain enabled.

Two subsequent physical figure-eight runs passed and returned home. The final regression requested the previous five-second profile; preflight retimed it to 6.771 seconds and measured tracing took 6.782 seconds. Pan/tilt reference peaks were approximately 43.5/41.8 degrees per second. Encoder/reference RMS errors were 0.299/0.273 degrees and maxima 0.703/0.527 degrees. There were no temperature pauses, missed command deadlines, or feedback-driven slowdowns. One temperature burst was checked by the existing validation logic. These results do not validate the original five-second timing or establish optical accuracy. The packet change is a plausible contributor, not a proven firmware diagnosis.

All 37 offline regression tests passed. The saved figure8_checked preset uses the validated request and automatic preflight retiming. Latest run: test_runs/boundry_test_1_20261202T220812916714Z.json. Final feedback was pan 1863 / tilt 1709, near saved home commands 1869 / 1712. Both axes stopped at home; RAM acceleration was restored to 5 on exit. This latest state supersedes the prior stress-stop NOT HOME note.
