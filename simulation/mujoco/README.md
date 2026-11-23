# Simplified V8 turret in MuJoCo

`turret.xml` combines the partner branch's detailed CAD interpretation with the
bounded runtime adapter and controller-driven demo developed on `nikil-dev`. It
is for geometry, pointing, controller, and safety-state experiments—not a
validated dynamic model.

The model has exactly two actuated hinges. The C920 is fixed to the foundation,
matching the current V8 assembly rather than rotating with the head.

## Run

```bash
make check-sim
.venv/bin/python scripts/run_mujoco_demo.py
.venv/bin/python scripts/run_mujoco_demo.py \
  --video runs/simulation/mujoco_servo_sweep.mp4
.venv/bin/python scripts/run_vision_sim_demo.py
.venv/bin/python simulation/mujoco/render_turret.py
```

The MP4 option also needs the repository's `vision` extra. For an interactive
viewer on macOS:

```bash
mjpython scripts/run_mujoco_demo.py --viewer
```

`run_vision_sim_demo.py` is the camera/simulation integration acceptance demo.
It uses explicitly synthetic intrinsics and generated tracker samples, never the
live C920. Image-center motion drives `PinholeBearingAdapter`, `BoundedPID`, and
`MujocoPlant`; lost samples must enter `HOLD`.

After a measured C920 calibration exists, the live simulation command is:

```bash
.venv/bin/mjpython scripts/run_live_vision_sim.py \
  --calibration config/c920_intrinsics_1280x720.json \
  --label bottle
```

The command refuses synthetic calibration and resolution mismatches. It controls
only MuJoCo; it has no hardware or optical-source path.

## Frames and signs

- World frame is the OpenSCAD assembly frame converted from millimetres to
  metres: +Z up and the zero-pose aim direction along world -Y.
- The CAD pan hinge line is world Z at `(0, 0, 0.068)` m. The MuJoCo joint
  axis is **-Z**, so positive pan points toward camera image-right (world -X).
  This sign intentionally differs from a literal positive OpenSCAD rotation.
- The CAD tilt hinge line is pan-local X at `(-0.021, 0, 0.039)` m. The MuJoCo
  joint axis is **-X**, so positive tilt points upward as required by
  `docs/INTERFACES.md`. This sign intentionally differs from a literal positive
  OpenSCAD rotation around +X.
- `base_camera` is fixed at `(0.125, -0.039, 0.153)` m, looking along -Y with
  image-right = world -X and image-up = world +Z.

## CAD-derived geometry

OpenSCAD millimetres are converted to metres by multiplying by `0.001`.

| Body | OpenSCAD source | Simplification |
|---|---|---|
| Foundation, 230 x 100 x 8 mm, center X=60 mm | `shared_base()` | box; holes/slots omitted |
| Legs at X=+/-46 mm, 50 mm tall | `leg()` | two flanges and web per leg |
| Servo deck, 110 x 86 x 5 mm at Z=58 mm | `base()` | box |
| Servo, 45.22 x 24.72 x 32 mm | drawing and `servo_proxy()` | box |
| Horn d19.2 x 3.2 mm; spacer d19 x 6.8 mm | `horn_spacer()` | cylinders |
| Carrier plate 66 x 76 x 5 mm; wall 5 x 76 x 64 mm | `carrier()` | two boxes; gussets omitted |
| Tilt origin `[-31 + horn_gap, 0, 39]` mm | assembly transform | `[-0.021, 0, 0.039]` m |
| Head plates and saddle | `head()` | three boxes mapped by `(x,y,z)->(z,y,-x)` |
| Dummy payload d10.5 x 19 mm | assembly barrel proxy | inert cylinder; nothing emitted |
| Camera post, pad, 94 x 71 x 43.3 mm envelope | `camera_post()`, `camera_pad()` | boxes |

Electronics, print supports, fasteners, fit coupons, and print-batch layout are
excluded because they do not affect the two-axis kinematics.

## Provisional, unmeasured physics

- pan limits +/-90 degrees and tilt limits +/-45 degrees;
- nominal 1240 kg/m^3 printed density and 1500 kg/m^3 servo-proxy density;
- primitive-derived inertia and centers of mass;
- joint armature 0.001 kg m^2, damping 0.08 N m s/rad, and friction loss 0.01 N m;
- position gain 8, velocity gain 0.8, and +/-2 N m actuator force limits;
- 45-degree C920 vertical field of view;
- exact camera extrinsics and joint zero offsets;
- collisions between simplified turret bodies are disabled.

Replace these only after measuring the assembled hardware. The model contains no
hardware adapter and no optical-source activation.
