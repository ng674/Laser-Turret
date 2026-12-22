# Isolated learned firing experiment

The working two-second static demo is saved and pushed on nikil-dev at commit
3cb50c136394fb271edb18915907aea924d6c7fd, tag working-static-demo-20261222.
Its local runtime/calibration JSON, TOML and scripts are separately archived at
local_checkpoints/working-static-demo-20261222/local-runtime-state.tar.gz.
No firmware changes are needed for the firing-policy experiment.

Run `scripts/Working Demo Checkpoint.command` to run the exact checkpoint's demo
script without overwriting the experiment. The ordinary Static Apple Demo launcher
also retains its original default behavior. Main is unchanged.

Run `scripts/PPO Firing Shadow.command` for the experiment. It preserves geometric
aiming and shows the original PPO firing policy's WAIT/FIRE recommendation beside
the independent stability gate. Q quits. This mode commands Pico OFF, never ARM,
PULSE or MANUAL_ON, even when PPO proposes FIRE and all baseline gates are ready.
Use E15 OFF during this stage. Motors still move through the checked limits.

The adapter keeps the original six observation meanings and normalization: aim
error, error-rate magnitude, confidence, on-target dwell, track age and position
uncertainty. Its uncertainty estimate comes from geometric measurement covariance,
not the simulator's Kalman prediction; near-field handheld use remains a domain
change. Policy checksum is recorded. Per-frame decisions and gate results are
written to runs/hardware_checks/ppo_firing_shadow_*/firing_advice.jsonl.

A synthetic probe of the real saved checkpoint chose FIRE at 0.3 degree alignment
error even when the supplied error-change rate rose to 80 degrees/second. This
policy was trained for tosses and does not establish a learned requirement to wait
for handheld stability. Keep that limitation visible: a rule blocking unstable
PPO proposals does not mean PPO learned the rule. Adapted training and held-out
stability/movement evaluations are needed before making that claim or connecting
this experiment to physical output.

Host checks exercise the real model, input units/timebase, invalid observations,
and an end-to-end mocked main loop where PPO FIRE plus a ready gate still cannot
send any optical activation command. Existing baseline and firmware checks pass.
The baseline's physical demo remains separately usable while this experiment is
validated. The shadow experiment is not yet a learned laser-control demonstration.
