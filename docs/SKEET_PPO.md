# PPO tossed-object simulation

This is a two-agent simulation supplied by `abhi-dev`. Agent 1 selects bounded
pan/tilt adjustments from estimated error, joint/target motion, confidence and
elapsed time. Agent 2 chooses a simulated hold/pulse decision from alignment,
confidence and uncertainty. No module in this training path talks to hardware.

Training observations come from noisy, delayed simulated camera/range
measurements and a 3D position/velocity Kalman estimator. Rewards use the
simulator's true target state for scoring. Agent 1 is trained first and frozen
while Agent 2 trains. Configuration defaults are provisional, not measured
properties of the real rig. This is PPO; the educational tabular Q-agent is
retained separately in `control/q_learning.py`.

```bash
.venv/bin/laser-turret-skeet-ppo train --config config/skeet_ppo.toml --output runs/my_ppo
.venv/bin/laser-turret-skeet-ppo evaluate --run runs/my_ppo --episodes 300
# Fast software plumbing check; these short-run policies are not trained performers:
.venv/bin/laser-turret-skeet-ppo train --config config/agent_smoke.toml --output runs/my_smoke
```

Runs save the source config, effective configuration in `run.json`, source
revision, seeds, weights, timing, history and evaluation. Checkpoints use
`torch.load(..., weights_only=True)` and frozen deterministic evaluation. Exact
optimizer/RNG resume is not implemented; starting a new run is not resuming the
old optimizer. Keep generated runs out of Git. The reviewed small supplied
bundle is versioned under `models/skeet_ppo` with a checksum manifest.

Training, baseline-tuning and evaluation seeds are separate. Compare plain PID,
lead-compensated PID and PPO on identical held-out tosses. The second policy's
simulated hit rate is not a physical accuracy measurement and is not the same
as continuous tracking error. Do not choose an algorithm based on one metric.

Fresh evaluation at seed 30530 over 300 tosses gave median true tracking error
4.92 degrees for PID, 2.42 for lead-PID and 2.70 for PPO, with zero simulated
limit contacts. PPO did not beat lead-PID on this metric. Full results, including
the simulated decision-policy comparison, are in `verification/agent_evaluation.json`.

The original policies trained at a 3–4.5 m range with provisional dynamics and
close initial alignment. Nearby targets, edge starts, different sizes, lighting,
occlusion and real motor latency require additional evaluation. See
[AGENT_INTEGRATION.md](AGENT_INTEGRATION.md) for the requirements audit and
[LIVE_TURRET.md](LIVE_TURRET.md) for the isolated preview/motor experiment.
