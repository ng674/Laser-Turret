# Existing manual bench tools

Copied from the hardware chat on 2026-12-21, without changing the tested controller
behavior. These are manually invoked physical-device tools. They are NOT wired
to the detector, Q-learning agent, or default application runtime. The new software
chat must inspect them as evidence only and must not run their motion commands.

`servo_roles.json` is the current ID/home/range source; `controller_tuning.json`
contains saved presets and `motion_model.json` the empirical timing fit. The
rounded rectangle is called **Boundry Test 1** by the user. Historical markdown
and `evidence/` retain successes and failures rather than claiming every stress
test passed. Raw traces remain in the original local assembly-reference directory.

Run only the hardware-free regressions as part of software development:

```sh
make test-bench
```

Direct `servo_bench.py` and other non-test script invocations may open devices or
move the mechanism. Existing serial paths are machine-specific and must never be
reused just because a USB port name matches. See `../CURRENT_STATE.md`.
