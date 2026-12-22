# Partial visibility and lag — December 21, 2026

Latest observed session: `2026-12-21T23-31-44-0500_c920_live`; corresponding
servo trace: `live_camera_servo_20261221_233142.jsonl`.

The tracker explicitly rejected frame 8360 with visible fraction 0.869, because
the inherited camera policy required 0.90. This caused HOLD; no hardware fault
was reported at that transition. The final stop was an explicit quit/stop.

The 419 successful tracking samples had median processing latency 16.86 ms and
95th percentile 19.94 ms, measured after capture returned (not camera exposure
or USB capture latency). Best temporal alignment of filtered versus measured
positions suggested approximately 0.45 s horizontal / 0.43 s vertical smoothing
delay on this recording. This is a replay estimate, not a precise end-to-end
hardware latency measurement. Sampled encoder deviation from the last command
had maxima 2.02 degrees pan / 0.615 degrees tilt; 5 Hz feedback is too sparse to
fully characterize motor lag.

Changes:

- The main camera tracker has configurable `--min-visible-fraction`, with the
  existing default 0.90 preserved. The physical bridge explicitly selects 0.40.
  Nonfinite boxes are rejected; appearance templates are updated only while
  at least 90% visible, preserving full-object references for later recovery.
- The bridge uses current measured box coordinates instead of the additional
  slow Kalman position estimate. Command smoothing changed from 60 ms to 25 ms.
  Speed/acceleration, travel, fault and stale-input guards remain in force.
- A sufficiently visible box whose inferred centre is outside the image follows
  to the image edge. Less than 40% visibility or invalid measurements produce
  HOLD. There is no aiming extrapolation for fully invisible objects.
- Commands now log source goals and frame age for subsequent delay diagnosis.

Validation:

- Real video was replayed through CSRT from the original manual selection for
  520 frames. It passed through eight partly off-screen frames rejected by the
  old 90% policy, then returned to fully visible tracking. No physical motors
  were used in this replay. Evidence: `partial_edge_video_replay.json`.
- Recorded-input command-reference simulation estimated approximately 0.50–0.52 s
  delay for the old filtered-input pipeline and 0.04 s for the new one. These
  estimates exclude physical servo dynamics and capture/exposure delay; they
  must not be advertised as measured new hardware response time. Evidence:
  `tracking_latency_replay.json`.
- 21 bridge tests (58 local bench tests total) passed. Main `make check` passed
  with 82 project, 37 bench and 9 Pico tests. Ruff and diff checks passed.

Main camera changes are uncommitted in `/Users/nikilgokul/Laser-Turret`; the bridge
and evidence remain in the original hardware workspace. No commits or pushes
were performed. Actual response, jitter and partial-object identity still need
observation in the next physical run. CSRT is not guaranteed to retain every
partly occluded or rapidly moving target.
