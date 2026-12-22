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
The physical Pico is never opened by this runtime, in any supported mode.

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

The default profile intentionally refuses physical agent tracking. Supply an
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

The experiment defaults to conservative +/-10 degree pan and +/-5 degree tilt
soft limits, bounded by the saved hard encoder range. The local 12.7 V allowance
is explicitly recorded and does not resolve the unmeasured supply-voltage issue.

`--mode fire`, `--enable-light`, and `--pico-port` cannot activate the physical
source. The learned firing agent is used in simulation/dry overlays only. For
manual physical pulse tests, use the separate existing hardware bench procedure.

## What logs mean

`session.json` records policy hashes, detector/backend, calibration flags and
hardware settings. `events.jsonl` records observations, HOLD reasons, proposed
commands, independent worker feedback and simulated pulse proposals. A low loop
rate, stale observation, unavailable range or out-of-distribution target is not
proof that the physical system can track reliably. Compare against PID on the
same recorded sessions and report losses and latency, not only selected successes.
