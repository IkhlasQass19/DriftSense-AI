# 2027 roadmap

## DriftSense AI · January–February 2027

The existing replay, artifact verification and held-out FD001 results provide a solid baseline. The combined warning policy raises F1 from 0.682 to 0.755 while the false-alarm rate rises from 7.70% to 8.66%. The forest also trails the simple lifetime-minus-age baseline on internal RUL MAE. Focus this release on warning quality and comparability. [Existing evaluation](https://github.com/IkhlasQass19/DriftSense-AI/blob/main/reports/results.md)

- **January.** Run the existing artifact checks and end-to-end replay. Freeze the current benchmark for comparison. Add event-level scoring that groups consecutive alarms, reports first-warning lead time and false alerts per engine, and computes intervals by resampling engines. Define duplicate and out-of-order cycle handling and cover both with replay tests.
- **February.** Compare persistence and cooldown policies at a matched false-alert budget, with policy selection on calibration engines. Add a dashboard view and machine-readable export for replay events, policy version and threshold. Preserve both RUL baselines and report results on the held-out engines.
- **Release gate.** CI replays a small fixture and reproduces event counts. Publish the full held-out lead-time and false-alert comparison and a versioned sample export for ModelGuardian.

[Full 2027 portfolio calendar](https://github.com/IkhlasQass19/IkhlasQass19/blob/main/ROADMAP.md)

After the release, review issues, CI failures, and dependency updates monthly. Re-run the demo or benchmark smoke test each quarter.
