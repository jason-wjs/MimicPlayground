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
six-hour budget.

The [second run](nabla-native6h-s1-study.json) saved 216 checkpoints.
Seed 1 first loaded all 65 shards by update 16,000 and saved that policy
at 6,612.05 s. The median logged rate was 2.53 updates per second. The
two-second sampler recorded 96.54% mean utilization and a 75,635 MiB
device peak.

| Observer cutoff | Nominal failures, cutoff → final | Lost / recovered | Common successes | Paired MPJPE in mm, cutoff → final |
|---|---:|---:|---:|---:|
| 30 min | 10 → 3 | 1 / 8 | 501 | 23.86 → 20.02 |
| 3 h | 8 → 3 | 0 / 5 | 504 | 19.96 → 19.79 |
| 6 h | 1 → 3 | 2 / 0 | 509 | 19.36 → 20.40 |

The final seed 1 save at 21,681.69 s lost two nominal motions relative
to the last in-budget policy. With 20 ms delay it lost one motion and
recovered four. These exploratory runs use the native training schedule.
They remain separate from the official and Budget30 leaderboards.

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
with `--update 2000`.

### Does the memory saving persist across seeds?

We repeated the comparison with [three new training seeds](party-velocity-s123.json).
In each pair FP16 refers only to the stored joint velocities. All six
runs used one H100 and 900 seconds each. Both layouts loaded the same
323,439 training clips and used the same 512 development motions.

| Seed | Sampled peak MiB, FP32 / FP16 | Saved MiB | Median updates/s, FP32 / FP16 |
|---:|---:|---:|---:|
| 1 | 78,565 / 66,587 | 11,978 | 8.66 / 8.06 |
| 2 | 78,567 / 66,587 | 11,980 | 8.08 / 8.06 |
| 3 | 78,565 / 66,587 | 11,978 | 8.63 / 8.05 |

The loader allocated 11,976 MiB less at peak in all three pairs. The
three-second device sampler recorded a similar reduction of 11.70 GiB.
FP16 reached fewer saved updates within the same budget in each seed.
Initialization and compilation contribute to the observed difference.

| Seed | Update, FP32 / FP16 | Nominal failures, FP32 / FP16 | Shared | Paired MPJPE in mm, FP32 / FP16 |
|---:|---:|---:|---:|---:|
| 1 | 2,000 | 6 / 2 | 506 | 14.833 / 14.652 |
| 1 | 4,000 | 3 / 4 | 507 | 13.110 / 13.374 |
| 1 | 6,000 / 5,650 | 4 / 1 | 508 | 12.954 / 13.133 |
| 2 | 2,000 | 3 / 4 | 507 | 13.769 / 14.261 |
| 2 | 4,000 | 2 / 3 | 509 | 13.201 / 13.220 |
| 2 | 6,000 / 5,862 | 2 / 3 | 507 | 12.991 / 12.651 |
| 3 | 2,000 | 4 / 4 | 507 | 13.609 / 13.852 |
| 3 | 4,000 | 3 / 2 | 509 | 13.160 / 13.235 |
| 3 | 6,050 / 5,786 | 4 / 5 | 504 | 12.373 / 12.386 |

The first two rows per seed compare the same update numbers. The third
uses the last save inside the budget. At update 4,000 the FP16 mean
position error increased by 0.264, 0.019 and 0.075 mm on each pair's
shared successes. At the last save the direction differed by seed.
The memory reduction replicated. These samples do not establish
quality equivalence. The ranked recipe retains FP32.

Use `--update 2000 --update 4000` with all six training directories.
Open [Training studies](https://jason-wjs.github.io/MimicPlayground/explorer.html#studies) to inspect the paired
changes for command delay and randomized dynamics as well.
