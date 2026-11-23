# Simulation workspace

The simulation track now has two interchangeable foundations:

- `src/laser_turret/simulation/plant.py`: dependency-free deterministic plant;
- `src/laser_turret/simulation/mujoco_plant.py`: articulated MuJoCo V8 model.

```text
simulation/
  mujoco/       articulated MJCF and documented assumptions
  assets/       optional simplified meshes (none required by the primitive model)
  fixtures/     deterministic bearing scripts
```

Run the full simulation checks with `make check-sim`. Run the headless servo sweep
with `.venv/bin/python scripts/run_mujoco_demo.py`. See `mujoco/README.md` for the
CAD mapping, provisional parameters, and interactive-viewer command.
