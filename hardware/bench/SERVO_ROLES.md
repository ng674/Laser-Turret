# Current servo assignments

Updated December 2, 2026 at the user's request during assembly.

- Pan (mounted beneath the deck): bus ID 2, the currently connected servo.
- Tilt: bus ID 1, the other servo.

This supersedes the earlier pan=1 / tilt=2 bench labels. No servo EEPROM IDs were changed and no movement was commanded for this reassignment.

`servo_roles.json` records this mapping. For ordinary bench commands, pass `--id=2` for pan and `--id=1` for tilt. Do not run the old `--assign-tilt` commissioning operation for this mapping.

## Custom pan home

The user approved the revised visual forward alignment in IMG_3201.HEIC on December 2, 2026. Saved pan command target: **1869** (last reported position 1864, within the servo's settling tolerance), superseding the original 1852 target. The user subsequently approved tilt command target **1712** (last reported position 1709) as tilt home. These are assembly alignments, not completed optical calibration.

The bounded `servo_tracking_demo.py` demonstration uses these saved homes, pan ID 2 and tilt ID 1. Its preset offsets remain within pan +/-15 degrees and tilt +/-8 degrees, ending at both home targets. It is a scripted aiming demonstration, not camera-based tracking or a validation of the full cable envelope. Both servos must already be near home before it starts. It checks settings and status, waits for settling, and disables torque on a detected failure where communication remains available.

Return pan to this alignment using `servo_bench.py --home`. That option loads the saved pan ID and target, defaults to the user-preferred 750 steps/second with gradual acceleration, and retains the existing movement checks. It does not change the servo's internal midpoint or EEPROM ID.

The tracking application does not yet automatically return home after tests; it must explicitly integrate this configuration/return action. Recheck travel clearance after adding the tilt servo, laser holder, and cables, before repeating the longer pan moves.

## Cable-limited travel: calibration pending

The user's IMG_3198.MOV shows manual pan travel with the tilt cable connected and the adapter board being repositioned by hand. Cable slack depends on the adapter's final fixed position and routing; do not derive numeric servo limits from the video alone. Earlier pan speed tests preceded this complete moving cable arrangement and do not validate its range.

Fix the adapter and cable routing first, then record encoder positions at conservative left/right limits while the cable remains slack and clears moving parts. Leave a margin before tension or snagging; never use a taut cable as a mechanical stop. Tracking commands and return-home motion must remain within the resulting verified interval, without wraparound/full-turn shortcuts. Numeric cable limits and enforcement are not yet configured. Tilt travel and the laser wiring also require clearance checks before tracking.

Staged check with the adapter temporarily fixed: user confirmed cable slack through +60 degrees clockwise (target 2535), at tilt near 1829. User identified -30 degrees counterclockwise (target 1511) as the apparent cable limit; do not treat that boundary as an approved operating endpoint. Reserve a margin inside it and recheck across tilt positions and after laser wiring. +90/+120 degrees were speculated, not tested. Pan home remains 1852. No additional pan movement was commanded when assessing webcam coverage.

User clarification: the counterclockwise no-tug boundary is approximately -25 degrees (about encoder 1568), with -30 degrees the outer apparent boundary. Leave an additional operating margin inside the no-tug boundary. +60 degrees is merely the furthest commanded/confirmed clockwise test, NOT a discovered clockwise maximum. User reports substantially more clockwise travel, approximately +90 to +100 degrees; those endpoints still need staged verification with the fixed cable route. A provisional camera yaw of +15 degrees would place an approximately 70-degree horizontal image span around [-20, +50] degrees relative to current pan home, before accounting for camera/laser baseline, target distance, and actual image calibration. No movement or limit enforcement was performed for this clarification.

Latest routing supersedes those earlier cable observations: the user moved/fixed E7 and confirmed the counterclockwise boundary near target 1340 (then -45 degrees relative to old home 1852) and clockwise target 2307 (then +40 degrees). Limited tilt movements from approximately 1832 through 2060 were checked at pan target 1397; the smaller 1832-to-1946 tilt movement was checked at pan 2307. These are clearance observations, not complete corner validation. The new home 1869 does NOT shift these physical tested endpoints; preserve encoder endpoints when calculating limits. Full camera coverage and software limit enforcement remain pending.

## Completed mechanical rectangle check

After saving both revised homes, all four corners and all four connecting edges were tested in stages. The user confirmed smooth movement, holder clearance, and cable slack throughout: pan targets **1414 to 2324** (+/-40 degrees from 1869), tilt targets **1428 to 1996** (+/-25 degrees from 1712). This supersedes the earlier incomplete corner checks above for the current cable arrangement. The laser is not installed/powered and the camera is not calibrated; these checks do not establish full image coverage or future laser-wire clearance.

`servo_tracking_demo.py --rectangle` traces that rectangle then returns to both saved home targets. It uses pan 750 and tilt 400 steps/second, gradual acceleration, settling checks at each corner, and the existing voltage/status checks. It can start near home or at the first corner (-40 pan, +25 tilt). Checked endpoints are recorded in `servo_roles.json`; arbitrary bench commands and the future tracking application do not yet enforce them universally.

The first unattended continuous rectangle attempt reached all four corners but ABORTED during the final upward edge, before home return, on the combined envelope/status/temperature guard. That version did not log the individual triggering value; root cause is unresolved. The fault handler disabled both torques. Read-only follow-up: pan 1417, tilt 1543, both status 0, temperatures 38 C, voltages 12.6/12.5 V. Fault logging was improved without weakening any checks. Do not describe that attempt as a successful continuous rectangle or assume full-speed continuous operation has been validated.

Focused diagnosis reproduced a stop on the same upward tilt edge and identified its trigger: a single tilt temperature sample of **52 C**, above the script's conservative **50 C** cutoff. `rectangle_edge_trace.jsonl` contains 81 samples per servo. All sampled status bytes were 0 and positions stayed in the envelope. Tilt's temperature near the end was 37, 48, 37, 52 C at roughly 32 ms spacing; read-only follow-up returned 37 C. This strongly suggests transient temperature-feedback noise but does not establish its electrical/firmware cause, and the unlogged original trigger cannot be proven identical. Stationary read-only sampling gave 100 identical positions for each servo. No limits, temperature thresholds, or firmware protections were relaxed. The diagnostic disabled both torques on exit; last tilt position was 1872 and pan 1417. Neither is currently at home. A future handling change should stop and validate anomalous telemetry rather than silently discard it or raise the cutoff. Further full-envelope demos remain unvalidated until the feedback behavior is addressed.

## Temperature-check repair and successful continuous test

Implemented `servo_health.py` and integrated it into the coordinated demo. At a >=50 C runtime sample, both axes immediately lose torque. Recovery requires five consecutive readings below 48 C, normal fault status and in-envelope positions, then checked voltage/mode/phase and staging current positions before torque is re-enabled. Persistent heat, a status fault, bad voltage, position escape, communication failure, excess recovery attempts, or timeout fails closed. The 50 C cutoff and servo firmware protections were not raised or disabled. Recovery is limited to three events per run.

Five hardware-free tests passed: recorded noisy-temperature sequence recovery, persistent overheat rejection, hysteresis near the cutoff, servo fault rejection, and position escape rejection. The repaired continuous rectangle then completed all edges and returned to both saved homes: targets pan 1869 / tilt 1712, final feedback 1864 / 1715. All waypoints passed. No temperature-recovery event happened on this successful physical run; recovery behavior was verified in the offline tests, not claimed as exercised on hardware. This establishes one completed continuous mechanical test, not a guarantee against future faults or optical coverage validation.

The user named that exact-corner baseline **Boundry Test 1** and requested smoother continuous tracing. See `BOUNDRY_TEST_1.md`. Its rounded, inward-corner streaming variant is `boundary_test_1.py`; the revised variant completed and returned home, exercising one real protective temperature pause/recheck/resume. No intentional corner stops occur in its streaming perimeter. Temperature burst validation and recovery path-clock reset were added, with twelve offline tests passed. Physical fault/thermal protection may still interrupt motion; do not claim the latest run was interruption-free.

## Latest controller study and preferred runner

The user authorized an autonomous multi-position/multi-speed tuning study. Eighteen instrumented physical runs all completed/home-returned, and 28 offline checks (including virtual-bus safety tests) passed. Use **`boundary_test_1_tuned.py`** for the future normal Boundry Test 1; its default fast preset is synchronized 50 Hz, compact feedback, absolute scheduling, continuous-velocity cubic interpolation, finite ramp 20, and fitted per-axis speed-dependent timing compensation. The reference reaches approximately pan 52.5 / tilt 37.5 degrees/s. Precision and fastest_checked presets are also saved; the latter completed a pan 70 / tilt 50 degrees/s trial at finite ramp 50. Neither is a proven actuator maximum.

The original-speed repeat improved pan RMS error from 0.829 to 0.371 degrees and peak from 2.197 to 0.615 degrees. Highest-speed trial pan/tilt RMS errors were 0.360/0.312 degrees. Ten protective pauses occurred across the whole study; final repeat and highest-speed trial had none. No faults, limit violations or optical coverage guarantees are inferred beyond the recorded checks. Both axes ended at home (feedback pan 1867, tilt 1715), status 0 and temperatures 37 C, with acceleration registers 5. Dead zones and EEPROM/protection settings were not altered.

See `BOUNDRY_TEST_1.md`, `controller_tuning.json`, `motion_model.json`, and `test_runs/study_summary.json` for reproducibility and limitations. A saved-home/ID change invalidates the tuned preset/model until revalidated. Future real-target tests still need camera/laser calibration and live inference latency; encoder bench performance alone does not establish tossed-ball tracking.

## Latest state after stress test — NOT HOME

A later user-requested stress ladder completed two repeated 79/56-degree/s rectangle trials and a multiplier-1.75 figure-eight, then STOPPED on tilt following error during the multiplier-2 figure-eight. Both torques are disabled. Last read-only positions: pan ID 2 = **2021**, tilt ID 1 = **1743**; status 0 on both; temperatures 37/36 C; ramps restored to 5. No faster test or return-home move was sent after the stop. This supersedes the earlier home-state descriptions above.

See `test_runs/stress_summary.json` and the stress section of `BOUNDRY_TEST_1.md`. The command predictor can add acceleration beyond the reference-only preflight check, especially during fast coupled reversals. Preserve the following-error guard and get the user's observation of any catching/wobble before more movement. Rectangular-tracing success does not establish a single universal structural speed ceiling.


## Latest state after patched figure-eight — HOME

Two patched figure-eight runs completed and returned to saved homes (pan ID 2 command 1869; tilt ID 1 command 1712). Final feedback: pan 1863, tilt 1709, within settling tolerance. No fault or protective pause occurred in these runs. Both axes stopped at home and RAM acceleration was restored to 5. This supersedes the earlier stress-test NOT HOME state. See the latest figure-eight notes in BOUNDRY_TEST_1.md.
