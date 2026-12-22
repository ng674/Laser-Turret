# CS 520: Principles of AI — project map

**Nikil Gokul and Andy Chen · Rutgers University · Fall 2026**

The [final report](report/CS520_Final_Report.pdf) focuses on the physical
WAIT/FIRE agent. Earlier CS 530 labels and lecture-by-lecture planning notes were
superseded by the final course identification; this table maps implemented work,
not a claim to have completed every topic in an earlier roadmap.

| Concept | Implementation | Evidence and scope |
| --- | --- | --- |
| Agent/environment formulation | Apple observations and short history; WAIT or FIRE proposals | Supervised move–hold–activate task; operator starts the session |
| Supervised learning | Shallow CART imitation tree, Gini splitting | 240 training, 80 validation, 300 held-out synthetic episodes |
| Generalization and evaluation | Episode-level splits, six scenario families, teacher comparison | 83,581 test decisions; teacher agreement is not physical hit accuracy |
| Perception | Pretrained YOLO-World with apple prompt | No custom apple-detector training or independently annotated accuracy benchmark |
| State/noise estimation | Angular history in final demo; Kalman filters in separate tracking/simulation paths | Avoid attributing full estimator behavior to the direct-detection demo |
| Decision constraints | Independent alignment/freshness/device checks outside the tree | A learned FIRE proposal cannot bypass a failed baseline gate |
| Reinforcement learning | Separate staged PPO tracking/firing experiment and educational Q-learning baseline | Fresh 300-toss simulation comparison; no claim of physical PPO transfer |
| Robotics integration | Calibration, feedback servos, Pico output timing | Local measured pointing checks and a full-duration learned-mode confirmation |

See [LEARNED_WAIT_FIRE.md](LEARNED_WAIT_FIRE.md), [SKEET_PPO.md](SKEET_PPO.md),
and [verification records](verification/) for the exact protocols and limitations.
