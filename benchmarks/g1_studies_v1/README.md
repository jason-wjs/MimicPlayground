# G1 training studies

These experiments use the same ONNX export checks and 512-motion CPU MuJoCo development selection as the corresponding G1 dataset. Each report keeps its own recipe, seed and budget. The comparisons are exploratory and do not count toward the [full-library leaderboard](../official_g1_v1/).

## PartyMimic on Full-323K

[Seed 0 duration calibration](party-fp32-900-s0-cut600.json) compares two saves from one 900 s run on an H100 80 GB. The first complete save took 347 s, including compilation. The motion loader retained all 76 values in FP32. The GPU sampler recorded a high of 78,561 MiB at three-second intervals. Shorter peaks may be missed.

| Condition | Failures at 599.32 s | Failures at 880.17 s | Common successes | Earlier MPJPE, mm | Later MPJPE, mm |
|---|---:|---:|---:|---:|---:|
| Nominal | 7 | 1 | 505 | 13.98 | 13.00 |
| 20 ms delay | 6 | 3 | 506 | 14.42 | 13.14 |
| Randomized dynamics | 4 | 0 | 508 | 14.24 | 13.25 |

The two saves correspond to updates 2,000 and 4,271. The last log entry describes update 4,400, which is later than the evaluated policy. This distinction matters when comparing runs under a clock limit. Each error uses only motions completed at both checkpoints in that condition. A single seed cannot establish a repeatable gain.

To reproduce this comparison, use the [study runner](../../docs/execution.md) with PartyMimic, the full store, `--seed 0 --duration 900 --layout stream-fp32 --recipe study --sample-gpu 3`. Replay the last checkpoint at or before 600 seconds and the final eligible save. Regenerate the aggregate from the private run with the following command.

```bash
.venv/bin/mplay study "$RUN" --store "$FULL_STORE" --before 600 --out runs/duration.json
```
