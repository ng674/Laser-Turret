For our CS 520: Principles of AI final project, we built a camera-guided turret that detects an apple, aims at it, and activates a low-power laser.

Think of it as connecting the computer’s eyes to two robotic joints: one moves left and right, and the other moves up and down.

[Begin the handheld demonstration.]

Here, my partner is holding an apple. The system detects it and uses calibration to calculate the motor angles needed to aim.

A learned WAIT/FIRE classifier decides whether the apple is stable enough, allowing small hand tremors. When it requests FIRE and alignment checks pass, the laser activates for up to two seconds. Larger movement or lost detection switches it off early.

My partner now moves the apple. The turret adjusts and repeats in the same session.

The hardware combines a Logitech webcam, two feedback-enabled servos, a Raspberry Pi Pico, and a mostly 3D-printed structure.

We trained a small decision tree through supervised imitation, using simulated hand movements labelled by our working baseline controller. On 300 separate simulated test episodes, it matched the baseline’s firing decisions.

We also explored Q-learning and trained PPO agents for a separate simulation experiment. This physical demo uses the decision tree, not PPO.

The main challenge was translating camera observations into accurate physical aiming. This project connects visual perception, position estimation, a learned firing decision, and physical action.
