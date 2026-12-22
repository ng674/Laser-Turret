For our CS 520: Principles of AI final project, we built a robotic agent that detects an apple, aims toward it, and controls a low-power laser.

A mostly 3D-printed frame supports a fixed Logitech webcam and two servo motors. One servo rotates the laser assembly left and right; the other tilts it up and down.

YOLO-World, a pretrained object detector, continuously processes the camera feed. It identifies the apple and draws a bounding box around it. Camera calibration and the apple’s approximate size let us estimate its position and calculate aiming angles.

The computer sends angle commands through a USB servo adapter. The motors use internal feedback to reach those positions, while our software reads their positions, checks alignment, and smooths movement.

[Begin the handheld demonstration.]

My partner holds the apple here, then moves it elsewhere. The turret detects the new position and adjusts its aim within the same session.

A learned decision tree chooses WAIT or FIRE using recent wobble and alignment duration. We trained it through supervised imitation of our working controller and evaluated it on 300 separate simulated episodes.

When the model requests FIRE and alignment checks pass, a Raspberry Pi Pico operates an electronic power switch, illuminating the laser for up to two seconds. Larger movement or lost detection switches it off early.

We also explored PPO separately in simulation.

Our demonstration brings perception, calibrated motion, feedback, and learned firing decisions together in one physical agent. The result is repeatable handheld-object aiming with tolerance for small hand movements.
