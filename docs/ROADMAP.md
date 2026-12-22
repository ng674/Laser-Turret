# Project status and next evaluations

## Completed for the final demonstration

- Built the printed fixed-camera, two-axis rig and configured servo IDs/homes.
- Verified movement directions and bounded cable/travel envelopes.
- Accepted C920 intrinsics at 640 × 360 and fitted an effective two-depth transform.
- Integrated pretrained apple detection, geometric aim, motor feedback, and Pico output.
- Trained the deterministic WAIT/FIRE imitation tree and tested 300 held-out episodes.
- Recorded local optical checks and a full two-second learned-mode confirmation.
- Retained separate PID/PPO simulation comparisons and physical motion studies.
- Published the [joint CS 520 report](report/CS520_Final_Report.pdf) and its source.

These milestones establish the supervised held-object task, not fast tossed-object
interception or accuracy throughout every camera-visible position.

## Highest-value next work

1. **Physical accuracy study:** independently measure target dimensions and spot
   positions over a position/depth grid; repeat trials and report uncertainty.
2. **Timing study:** measure capture-to-detection-to-motor latency and sustained
   loop rate rather than relying on nominal capture or single-frame timings.
3. **Hardware diagnostics:** independently instrument temperature and supply voltage,
   check cable routing, and characterize the unresolved telemetry anomalies.
4. **Real-data decision evaluation:** label activation opportunities independently,
   compare the tree with its teacher on held-object sequences, and measure early
   cutoff rates as well as starts.
5. **Simulation generalization:** broaden PPO initial conditions and domain
   randomization, repeat training with multiple seeds, and keep physical transfer
   claims separate until measured.
6. **Interlock verification:** add independent optical-state measurement and
   systematic fault-injection checks for the watchdog/reset path.

Default vision/simulation entry points remain the starting point for software
work. Preserve bounded travel, rate/acceleration, stale-input handling, motor
lease, thermal/voltage limits, and Pico heartbeat/deadline behavior.
