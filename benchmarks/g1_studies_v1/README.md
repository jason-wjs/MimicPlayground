# G1 training studies

These experiments use the same ONNX export checks and 512-motion CPU MuJoCo development selection as the corresponding G1 dataset. Each report keeps its own recipe, seed and budget. The comparisons are exploratory and do not count toward the [full-library leaderboard](../official_g1_v1/).

## NablaMimic on BONES-129K

The [native six-hour study](nabla-native6h-s0-study.json) compares three
observer cutoffs with the last save from seed 0. The first saved policy
after all 65 shards had been loaded at least once was update 16,000 at
6,605.05 s. Loading a shard does not guarantee that every motion was
sampled. The median logged training rate was 2.54 updates per second.
Two-second GPU samples recorded a peak of 75,635 MiB and a mean
utilization of 96.52%.

| Observer cutoff | Nominal failures, cutoff → final | Lost / recovered | Common successes | Paired MPJPE in mm, cutoff → final |
|---|---:|---:|---:|---:|
| 30 min | 8 → 5 | 4 / 7 | 500 | 24.88 → 19.06 |
| 3 h | 4 → 5 | 4 / 3 | 504 | 20.31 → 19.36 |
| 6 h | 5 → 5 | 2 / 2 | 505 | 21.23 → 19.53 |

Equal counts at 6 h and the final save hide four motions that changed
outcome. Each row uses its own intersection. For positions measured on
one fixed set across all saves, use the [checkpoint histories](../g1_curves_v1/).
The last save arrived at 21,678.52 s and falls outside the observer's
six-hour budget. These results describe one exploratory training run.

```bash
.venv/bin/mplay study "$NATIVE" --store "$STORE" \
  --before 1800 10800 21600 --out runs/nabla-duration.json
```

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

### Joint velocity storage

The [seed 0 memory calibration](party-velocity-s0.json) changes the stored
precision of the 29 joint velocities. The other reference values stay in
FP32. The sampled device peak fell from 78,561 to 66,585 MiB. The loader's
peak allocations fell from 65,329.69 to 53,353.69 MiB. Both differences
are 11,976 MiB, or 11.70 GiB. Shorter peaks may fall between samples.

The comparison uses a common update and the last eligible save from each
900 s run. Each error uses the intersection of successful motions within
that row. Failures include all 512 development motions.

| Save | Condition | Shared | Failures FP32 / FP16 | MPJPE FP32 / FP16, mm |
|---|---|---:|---:|---:|
| Update 2,000 | Nominal | 503 | 7 / 6 | 13.880 / 14.290 |
| Update 2,000 | 20 ms delay | 504 | 6 / 6 | 14.142 / 14.451 |
| Update 2,000 | Randomized dynamics | 507 | 4 / 3 | 14.083 / 14.571 |
| Last save | Nominal | 510 | 1 / 2 | 13.286 / 14.185 |
| Last save | 20 ms delay | 507 | 3 / 3 | 13.230 / 13.981 |
| Last save | Randomized dynamics | 512 | 0 / 0 | 13.686 / 14.399 |

The two layouts reached update 2,000 after 599.32 and 795.52 s. The
last eligible saves were updates 4,271 and 2,800 respectively. The runs
had different compilation histories. Median logged update rates were
8.06 and 8.03 per second. The difference in total update counts cannot be
attributed to storage precision alone. A larger position error on this
calibration seed also needs replication. The ranked recipe retains FP32.

To reproduce the calibration, use the [paired study procedure](../../docs/execution.md)
with `--update 2000`. Compare seeds 1–3 separately at update 4,000 and at
the last save. Keep the elapsed time, update count and memory readings
from each run together.
