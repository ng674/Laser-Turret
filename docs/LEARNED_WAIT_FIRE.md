# Ready-to-test learned WAIT/FIRE controller

Run `scripts/Learned Apple Demo.command` for the next supervised hardware test.
It uses the same fixed C920, geometric aim, motor smoothing, full checked travel,
hand-tremor allowance, fullscreen preview, two-second illumination and repeated
move/pause workflow as the best saved demo. Q stops. No firmware update or wiring
change is required. No hardware was operated during training or this validation.
The first learned-mode physical test is now recorded below.

Only the start decision changes: a trained shallow decision tree proposes WAIT
or FIRE from recent angular wobble, alignment, aligned dwell, history coverage,
sample count, detection confidence, angular speed and geometric uncertainty.
The tree learns splits from synthetic labelled examples. This is supervised
imitation learning, not PPO or reinforcement learning. Labels come from the best
working controller's stable-enough rule, not independent human annotations.
The fitted tree selected wobble and aligned dwell as its informative features.
It was trained to preserve the existing behavior, not claimed to outperform it.

A model WAIT blocks illumination. A model FIRE still needs every independent
baseline check. Target loss/clipping, large motion, stale camera input, travel,
voltage, temperature and motor-lease faults retain their prior behavior. The
Pico still enforces its duration and heartbeat limits. The model does not control
laser power directly or predict whether a real beam actually hit the object.
Its runtime log records the model hash, measured features and proposed decisions.

## Training and held-out simulation

Reproduce with `.venv/bin/python scripts/train_wait_fire.py`.
The generator simulates provisional bounded servo response, noisy observations,
delay, different distances, steady holding, tremor, relocation, continuous sweeps,
near-limit targets and occlusion. It is not a measured digital twin and does not
run real YOLO images. Whole episodes are split by disjoint seeds:

- Training: 240 episodes, seeds 530–769.
- Validation: 80 episodes, seeds 10530–10609; only these select the FIRE threshold.
- Held-out test: 300 episodes, seeds 30530–30829.

The model matched the baseline teacher on all 83,581 held-out decisions:
43,291 FIRE and 40,290 WAIT labels. Precision/recall and agreement were 100% on
this generated test; these values are NOT real-world hit rates. The model and
baseline both produced 512 estimated illumination attempts and 313 estimated full
two-second completions on identical provisional traces. There were no missed
baseline positions or added start delay in this test. The incomplete intervals
remain in the report; the model did not magically remove motion/loss cutoffs.

Acceptance requires >=99.5% precision, >=98% recall, <=0.1% false-FIRE rate,
no missed baseline positions, <=150 ms p95 extra delay and >=95% of baseline
estimated completions. The saved artifact passed. The model refuses loading an
unaccepted artifact. Invalid feature readings produce WAIT.

See `config/models/handheld_wait_fire.json` and
`docs/verification/handheld_wait_fire_evaluation.json` for the exact artifact,
feature order, learned splits, seeds, validation candidates and per-scenario data.
Shared feature extraction is used in simulation and the physical adapter.
Host integration checks verify that WAIT vetoes a ready baseline, FIRE cannot
bypass a blocked baseline, and FIRE plus a ready baseline requests exactly
MANUAL_ON 2000 followed by OFF using fake ports. All device, camera and optical
interfaces were mocked in those tests.

## Fallback

The original default launcher is unchanged. For the exact saved pre-experiment
script, use `scripts/Working Demo Checkpoint.command`. The pushed Git checkpoint
is `working-static-demo-20261222` / `3cb50c1`; machine-local calibration/runtime
files are also archived under `local_checkpoints/working-static-demo-20261222`.
The original experiment preserved main; the user subsequently synchronized
`main` and `nikil-dev` at `f061350`. Later physical checks are recorded below;
simulated imitation agreement alone cannot guarantee another hardware result.


## First physical learned-mode test — 2026-12-22

The user reported the handheld test was good. Logs identify the accepted learned
model hash and record three gated laser-on attempts, about 1.10, 1.25 and 1.48 s.
All ended early under the unchanged movement/perception cutoffs; this test does
not establish three full two-second intervals. The operator ended the session;
no hardware fault was logged, and final Pico status was OFF and disarmed.
See verification/learned_wait_fire_hardware_20261222.json. Raw images and logs
remain local. These observations do not establish tossed-object accuracy or
transfer of PPO to hardware.


Presentation launcher: the learned demo now permits 20 minutes and up to 1,000
illumination attempts, rather than stopping after ten. Each illumination remains
limited to two seconds with all existing cutoffs. Q is the normal presentation
stop. Other launchers retain their five-minute/ten-attempt defaults.

## Pointing repair — 2026-12-22

The learned launcher now explicitly loads versioned `config/camera/physical_demo.toml`,
replacing its dependence on an ignored local calibration file. The session extension
changed time/count limits only; the learned model and homes are unchanged.
A constant trim failed to generalize, so the new effective transform uses 18
flat-target spots at two depths (about 33 and 44 cm), with two held-out spots.
Fit RMS is 0.0724 degrees; held-out errors are 0.0354 and 0.0858 degrees.
Two subsequent apple positions passed repeated central-hit checks. A learned-mode
confirmation completed 2.019 seconds without interruption and the saved frame
shows the spot on the apple. Final Pico state was OFF/disarmed.
The box face was only approximately measured at 7 x 7 cm; these checks establish
local stationary-target performance, not accuracy at every distance or on a toss.
Numeric observations are saved in `verification/pointing_repair_20261222.json`.
The old checkpoint and generic vision-only defaults remain available.
