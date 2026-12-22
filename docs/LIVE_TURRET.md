> **Scope: generic experimental PPO/PID runtime.** The final class demonstration instead uses [Learned Apple Demo.command](../scripts/Learned%20Apple%20Demo.command), geometric aim, and a supervised WAIT/FIRE tree. Some status paragraphs below record earlier integration gates; use [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for current results. The generic default profile remains distinct from the locally validated demo profile.

# Experimental agent runtime

This is the `nikil-dev` PPO/PID experiment. The existing CSRT and manual bench
tools are preserved. Read [AGENT_INTEGRATION.md](AGENT_INTEGRATION.md) for the
requirement audit, measured software results and unresolved hardware gates.

## Environment

From the experimental checkout (not the main checkout):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[vision,sim,rl,yolo_world,dev]'
```

The YOLO extra includes a pinned text encoder. First explicit detector startup
downloads official YOLO/CLIP weights; complete this before hardware work.
macOS named capture and paced replay require the existing `ffmpeg` executable.
No system packages are installed by the runtime. Tested package versions are
in `requirements/agent-macos-tested.txt`.

## Live preview: no serial ports

```bash
.venv/bin/laser-turret-agent --mode vision --targets "tennis ball:0.067"
.venv/bin/laser-turret-agent --mode vision --targets "tennis ball:0.067" --tracker pid
```

The diameter after `:` is in metres and affects the estimated range. Enter an
actual measured value for physical work; arbitrary objects are not all spheres.
People/body parts/animals are rejected as prompts. Default camera geometry is
explicitly provisional, so reticles and simulated pulse proposals are estimates.
Vision and motors modes never open the Pico. Only the explicitly opted-in fire
mode can connect it; it still starts OFF/disarmed.

On macOS the camera is selected by its configured name, `HD Pro Webcam C920`.
If it is missing or ambiguous, startup fails instead of using FaceTime. `--camera N`
is an explicit operator override after verifying that index; indices change on
USB reconnect. A background reader keeps only the latest complete frame, with
receipt timestamps (not measured exposure times).

## Recorded replay: no serial ports

```bash
.venv/bin/laser-turret-agent --mode vision --source-video /path/to/recording.mp4 \
  --targets "tennis ball:0.067" --no-window --max-frames 300
```

Replay is paced to the video rate and drops superseded frames if processing is
slow. It cannot be combined with physical modes. Raw footage and logs remain
under ignored `runs/` directories.

## Physical motor experiment: gated and laser-disconnected

The profile now loads accepted 640x360 C920 intrinsics (28 views, RMS 0.119 px).
It still refuses physical agent tracking until camera-to-axis extrinsics are measured. Supply an
accepted measured intrinsics JSON at the correct resolution, measured camera
offset/orientation, and verified pan/tilt signs in a local config before enabling
motors. Never set the flags merely to bypass the checks. Validate the new wire
route independently; old full-range bench tests predated the extended laser lead.

```bash
.venv/bin/laser-turret-agent --list-ports
# Explicit, small direction check, only when physically ready; no light output:
.venv/bin/laser-turret-agent --mode aim-check --servo-port /dev/cu.YOUR_SERVO_PORT
# After accepted calibration and signs exist in your local config:
.venv/bin/laser-turret-agent --config /path/to/measured_local.toml --mode motors \
  --servo-port /dev/cu.YOUR_SERVO_PORT --targets "tennis ball:0.067"
```

Motor mode starts with torque disabled. `m` requests manual enable, `h` holds,
`t` changes target prompts, and `q` quits. Keep the laser physically disconnected
for initial learned-motion checks. An independent worker owns the bus, stages
current positions before enabling, and checks a 300 ms command lease plus
voltage/temperature/status/travel. Target loss holds current position. Real
faults stop the worker; they do not automatically re-arm.

## Operator-armed learned firing

The user explicitly requested this extension on December 22 after the original
integration was pushed as `34b6ae1`. That request expands the earlier repository
scope restriction. It does not change main or the normal vision/motor modes.

Physical fire mode requires all motor calibration gates plus observed laser-to-
reticle alignment (`light.boresight_verified = true`). Keep this false until
alignment has actually been checked; no acceptance values were invented here.
The supplied config remains deliberately unqualified for physical pointing.
Use only the existing VLM-650-01 LPO Class 1 module and the established E1/E15
switch path; this is not qualification of a different optical source.

After measured camera/sign/alignment acceptance and an appropriate beam backstop:

```bash
.venv/bin/laser-turret-agent --config /path/to/accepted_local.toml --mode fire \
  --servo-port /dev/cu.YOUR_SERVO_PORT --pico-port /dev/cu.YOUR_PICO_PORT \
  --enable-light --targets "apple:0.067"
```

Replace the provisional 0.067 m size with the apple's measured diameter. All
physical modes require the visible operator window; recorded input is refused.
The CLI flags connect the Pico and force OFF, but do not arm or emit. Press `m`
to enable the motor worker. Once current tracking is valid and clear, `f`
deliberately arms learned pulse delivery. Pressing `f` again immediately disarms.
The PPO chooses timing; the final gate checks fresh tracking, current joint
feedback, bounds, projected aim and veto detections before each pulse.

Initial limits are **50 ms**, **one pulse per arm**, **one per target track**,
and a **10 second arm window**. After the pulse budget is consumed, no further
heartbeats/pulses are sent. The firmware finishes the bounded pulse, then the
host disarms. No automatic re-arm occurs. A new `f` action is required, and a
track already pulsed stays ineligible. A visible person/face anywhere in the
frame blocks physical firing. Detection is an additional check, not a physical
interlock or proof the area is safe.

HOLD, target entry/change, one missed target observation, stale/slow input,
camera gaps, faults and arm expiry disarm. Target entry also holds motors; press
`h` after finishing to release HOLD. Inference and camera stalls cannot keep a
source on: the unchanged Pico firmware caps every pulse at 100 ms (this profile
uses 50 ms) and disarms when heartbeats stop for 250 ms. No background thread
keeps the light armed. E15 remains the separate manual power cutoff; E1's slide
must remain OFF for GPIO control.

The experiment defaults to conservative +/-10 degree pan and +/-5 degree tilt
soft limits, bounded by the saved hard encoder range. The local 12.7 V allowance
is explicitly recorded and does not resolve the unmeasured supply-voltage issue.

Use [HARDWARE_TEST_PLAN.md](HARDWARE_TEST_PLAN.md) for the required staged checks.
The user-confirmed E15-OFF dry check exercised the real Pico; no connected learned
beam test has been performed. The old 1280x720 request fell back to 10 fps. The experimental profile now uses
verified 640x360 / 30 fps NV12 capture; the full live vision loop measured about
31.5 Hz in a short check. Keep the 15 fps gate. This is capture/pipeline timing,
not a target-detection accuracy result. Intrinsic calibration must now be recorded
at 640x360; an old 1280x720 matrix will be rejected.

## What logs mean

`session.json` records policy hashes, detector/backend, calibration flags and
hardware settings. `events.jsonl` records observations, HOLD reasons, proposed
commands, independent worker feedback and simulated pulse proposals. A low loop
rate, stale observation, unavailable range or out-of-distribution target is not
proof that the physical system can track reliably. Compare against PID on the
same recorded sessions and report losses and latency, not only selected successes.
