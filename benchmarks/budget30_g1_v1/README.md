# BONES-129K · Budget30

This track uses the last durable save within 1,800 seconds on one H100.
The [official recipes](../official_g1_v1/) have separate stopping rules.
Choose **BONES**, **Budget30** and **Calibration** in the
[offline explorer](../index.html) to inspect seed 0. The
[report](calibration.json) includes NablaMimic only. It does not support
a method recommendation. Seeds 1, 2 and 3 belong in a separate comparison.

## NablaMimic calibration

The [manifest](calibration/dataset_manifest.json) identifies the upstream
revision, motion order, adapter, simulator, checkpoint and ONNX policy.
The save at update 3,264 reached disk at 1,793.79 seconds. All 65 training
shards had been loaded by update 2,560. Loading a shard does not prove
that the policy has trained on each individual motion.

Each condition below covers all 129,514 motions in CPU MuJoCo. The two
error columns use different populations. The first uses the
[standard report](calibration/fixed_budget.csv). The second restricts
the comparison to the 124,739 motions completed in all three conditions.

| Condition | Failed | Report MPJPE, mm | Shared MPJPE, mm |
|---|---:|---:|---:|
| Nominal | 1,920 | 28.08 | 26.21 |
| 20 ms command delay | 3,094 | 30.64 | 28.53 |
| Randomized dynamics | 2,690 | 30.09 | 28.05 |

The [matched outcomes](calibration/conditions.json) show how the set
changed. Delay cost 1,900 nominal successes while recovering 726 nominal
failures. Randomized dynamics cost 1,506 successes and recovered 736.
The pinned controller latency P99 was 2.356 ms across 9,342 samples.
There is no [eligible frontier point](calibration/pareto.json).
The [speedrun table](calibration/speedrun.csv) preserves unresolved
earlier milestones. A partial replay or a development subset cannot
certify a full-library pass.

See [publishing results](../../docs/results.md) for the evidence and
rebuild procedure. The release excludes weights, clip names and
per-motion traces.
