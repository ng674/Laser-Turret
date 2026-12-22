"""Live turret runtime: YOLO-World targets, trained PPO agents, ST3215 servos, and
the Pico light switch, behind a fire gate (docs/LIVE_TURRET.md).

Needs the ``rl`` and ``yolo_world`` extras. Hardware access uses POSIX serial
ports (macOS, including Apple Silicon, or Linux). Import submodules directly;
this package initializer stays dependency-free.
"""
