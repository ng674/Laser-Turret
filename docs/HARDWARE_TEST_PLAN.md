> **Historical staged test plan.** Dated results below describe their collection time. Current accepted calibration, directions, learned-mode optical checks, and remaining limits are summarized in [hardware/CURRENT_STATE.md](../hardware/CURRENT_STATE.md) and [the final report](report/CS520_Final_Report.pdf).

# Connected build: staged acceptance tests

The baseline experiment was pushed to origin/nikil-dev at **34b6ae1** before
this extension. Main is unchanged. On December 22 the user explicitly requested
connecting learned firing to the existing low-power Class 1 laser. That request
supersedes the earlier simulation-only scope for this supervised experiment.
It does not qualify the assembled beam alignment or camera geometry automatically.

## Results already obtained

1. **No-motion hardware status:** both IDs respond, pan near home (1864 vs 1869),
   tilt near home (1715 vs 1712), status zero, stationary, torque disabled.
   Reported pan 12.7 V / 26 C and tilt 12.5 V / 27 C. The 12.7 V software allowance
   is retained; this does not independently measure or correct the supply.
2. **Pico startup:** pico-cutoff-1 handshake, 100 ms firmware cap and 250 ms
   heartbeat timeout verified; final output OFF/disarmed.
3. **Pico dry output, E15 OFF:** host issued ARM/HB/PULSE 50 with laser supply
   manually cut off as confirmed by the user. Firmware returned GP0 LOW after
   pulse completion. A new arm followed by 300 ms without heartbeat reported
   OFF/disarmed/heartbeat_timeout. GPIO readback only; no optical measurement.
4. **C920 capture:** named C920, 45 frames at 1280x720, about 8.93 received fps.
   An independent FFmpeg capture reported 10 fps before inference and a failed
   configuration/default fallback. Verified 640x360 / 30 fps NV12 capture works;
   the experimental profile now uses it. A subsequent 89-frame live vision check
   had a median loop rate of 31.5 Hz. No apple was detected during either ambient
   check; object presence was not confirmed, so this is not a detection benchmark.
5. **Software tests:** real saved PPO/recorded input from the original integration,
   protocol-emulated servos, and policy-to-real-firmware-logic pulse tests.
   See verification/learned_firing_checks.json for current counts/results.

Raw diagnostic logs stay under ignored runs/hardware_checks and runs/live_turret.
The subsequent operator-observed motion check completed nominal +/-10 degree
pan and +/-5 tilt sweeps plus a +/-8 pan / +/-4 tilt combined rectangle. User
confirmed directions and cable clearance; signs_verified is now true. It returned
home and both torque states were verified OFF. The first attempt stopped on a
73 C pan reading, followed by 20 normal 34-35 C samples; the deliberate repeat
passed without another fault. See verification/small_motion_checks.json. No
learned physical beam test has been performed yet.

## Next, in order

| Test | Setup | Pass condition |
| --- | --- | --- |
| Camera delivery and apple detection | E15 OFF; camera-only preview, `apple:0.067` is provisional until diameter is measured | Correct C920 view, sustained loop at least 15 Hz, stable box on apple, timestamps fresh; measure delivered FPS and losses |
| Small axis/sign check | E15 OFF; clear cable path and fixed base; `--mode aim-check` | Pan +5 degrees goes to turret's right, tilt +5 goes up; each returns to saved home, no tugging, rubbing, faults or overheating |
| Combined cable check | E15 OFF; first ±10 degrees pan / ±5 tilt, then only verified limits | Smooth combined motion, wire slack at every corner and on return; do not infer new-route clearance from old tests |
| Camera geometry | Camera fixed in final position; intrinsic checkerboard plus measured camera offset/orientation | Accepted resolution-matched intrinsic JSON, measured extrinsics and verified signs; do not mark guessed values measured |
| Live tracking | Calibrated motors mode, laser disconnected; apple stationary then slowly moved then tossed | Correct direction, bounded follow error and latency, no limit violations; immediate HOLD on loss, stable recovery |
| Controller comparison | Same target trajectories and logged settings for PID/PPO | Compare latency, tracking error, misses and smoothness; PPO need not be better than PID |
| Stop/loss checks | E15 OFF; active laser-free motion | HOLD key, missed target, camera loss, motor fault and watchdog expiry stop/hold as designed; no implicit re-enable |
| Beam alignment | Stationary, appropriate nonreflective backstop, separate manual bounded pulse procedure | Observe that beam position matches calibrated reticle across intended area/range; record results before setting boresight_verified |
| Learned dry firing | E15 OFF; accepted fire mode, motors enabled, deliberate f key | Logged proposal/blocked reasons agree with target; one 50 ms command per arm at most; output returns LOW; no re-arm after target loss |
| First learned optical pulse | After previous checks, Class 1 module only, clear contained area, manual cutoff accessible | Deliberate f arm, one observed bounded pulse on approved object/backstop, no motion/cable problems; then disarm |

The operator observes mechanical clearance, alignment and the beam: software
telemetry alone cannot certify them. Keep the first optical tests stationary;
combine movement and firing only after those checks pass. The second policy
chooses timing, but operator enable and final gate remain authoritative.

## Current blockers

- Capture rate is resolved for the verified 640x360 mode; the user confirmed the
  camera-only green box follows the apple. Motor-coupled tracking remains unproven.
- Accepted 28-view C920 intrinsics (RMS 0.119 px, no quality failures) are now
  loaded by the profile. Measured camera-to-servo extrinsics and beam alignment
  remain missing. Physical tracking/fire modes remain gated on those facts.
- Live thrown-object performance, loss/stop recovery, adequate working envelope,
  and repeated fault-free rehearsals still need physical acceptance. An earlier
  transient 73 C reading remains unexplained; no thermal limit was raised.
- The plastic apple was described as tennis-ball-sized, not measured. Preview
  uses 0.067 m provisionally; range and parallax depend on actual dimensions.
