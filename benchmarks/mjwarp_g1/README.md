# GPU replay against CPU v1

The [GPU runner](../../docs/running.md#experimental-mjwarp-replay)
evaluates the exported controller in MJWarp 4.1.0. CPU MuJoCo 3.7.0
remains the reference for v1. GPU results are diagnostic. A single
changed failure can reverse a claim of perfect coverage even when
aggregate errors are small.

## How does one cycle of delay affect tracking?

We replayed the last eligible saves from five Budget30 methods and
three seeds under nominal control, a fixed 20 ms delay, and randomized
dynamics. All 45 runs used the same 129,514 motions, ordered mode,
batch 4,096, dense Jacobians and MultiCCD off. The [per-seed data](budget30.csv)
identify each policy and replay by SHA-256.

| Method | Nominal failures, seeds 1 / 2 / 3 | Nominal MPJPE (mm) | Root XY (cm) | Delay Δ MPJPE (mm) | Delay Δ target rate | Delay Δ foot sliding |
|---|---:|---:|---:|---:|---:|---:|
| XMimic | 0 / 0 / 0 | 11.74 | 2.95 | +2.51 | +14.1% | +11.3% |
| MimicNow | 0 / 0 / 3 | 18.84 | 5.02 | +1.40 | +18.2% | +17.7% |
| PartyMimic | 217 / 104 / 164 | 11.12 | 13.19 | +0.22 | +11.1% | +9.7% |
| FlashMimic Sprint-88 | 255 / 418 / 512 | 10.44 | 7.52 | +4.52 | +101.4% | +89.7% |
| NablaMimic | 1,314 / 1,919 / 2,686 | 23.66 | 11.89 | +2.16 | +18.2% | +20.7% |

Failures, executed steps and progress use the full library. Accuracy
and control metrics use the same **118,272 successes across all 45
replays**, with 42,495,419 control steps per run. Foot sliding uses
117,829 motions with contact in every replay. Compute a mean per motion,
average the motions and take the median across seeds. For each delay
column, compute the change from nominal within each seed first.

FlashMimic tracked local poses most closely on this intersection.
With one cycle of delay, its target rate more than doubled in all
three seeds. It lost 491, 515 and 437 nominal successes while recovering
82, 113 and 109 failures. Net failure counts hide these changes.
Only XMimic finished all nominal motions in all three seeds.

## What changes with more training?

We replayed [111 distinct ONNX exports](curve.csv) on all 129,514
motions with ordered MJWarp, batch 4,096. Each entry is the median
of seeds 1–3. Failures cover the full library at **5, 10, 15, 20, 25
and 30 minutes**, in order. The last three columns evaluate the same
30-minute controllers on two different sets of successful motions.

| Method | Failures by training budget | MPJPE on A (mm) | MPJPE on B (mm) | Root XY on B (cm) |
|---|---|---:|---:|---:|
| XMimic | 0 / 0 / 0 / 0 / 0 / 0 | 12.46 | 11.46 | 2.92 |
| MimicNow | 387 / 36 / 0 / 1 / 1 / 0 | 21.39 | 18.61 | 5.03 |
| PartyMimic | 826 / 231 / 199 / 148 / 101 / 164 | 15.05 | 10.84 | 13.21 |
| FlashMimic | 4,364 / 3,214 / 1,639 / 787 / 397 / 418 | 13.88 | 10.20 | 7.53 |
| NablaMimic | 92,309 / 4,610 / 2,585 / 2,543 / 2,644 / 1,919 | 32.31 | 23.22 | 11.86 |

* **A** includes 17,288 motions completed by all 90 policies
  from five minutes onward. Each policy ran 4,984,194 steps
  on them. The CSV uses the prefix `common_`.
* **B** includes 115,407 motions completed by all 75 policies
  from ten minutes onward, with 41,216,656 steps each. The CSV
  uses `from_600s_`. Sliding requires contact in all replays, leaving
  16,864 motions in A and 115,083 in B.

The earliest checkpoints restrict A to 13.3% of the library. That
choice can reverse a trend. From 25 to 30 minutes FlashMimic seed 3
went from 13.81 to 13.88 mm on A and from 10.39 to 10.11 mm on B.
On the 123,020 motions completed by all 18 FlashMimic policies
from five minutes onward, error fell from 11.47 to 11.15 mm. Across
the full library this seed lost 234 successes and recovered 119.
Failures rose from 397 to 512.

We select the last save observed by each deadline. At 60 seconds,
XMimic had saved at 30.87, 31.57, 30.77 seconds. Its
[first CPU-certified passes](../budget30_g1_v1/) occurred at
61.11, 112.98, 87.70 seconds. The CSV leaves earlier
budgets out when a method had no eligible export.

We also matched 60 CPU Screen replays to the same 4,096 motions
inside the GPU runs. In 40 comparisons at least one outcome changed.
Across policy–motion pairs there were 119 failures only on GPU and
101 only on CPU. Packing differs between the two runs.


## First full-library check

One H100 80 GB replayed the same XMimic Official seed 1 ONNX on all
129,514 BONES motions in the nominal profile. The reference and all
three GPU runs completed 47,204,016 control steps with zero failures
and 100% progress. Mean CPU MPJPE was 15.49213 mm.

| MJWarp mode | Batch | MultiCCD | Wall (s) | Replay (s) | Peak MiB | Mean Δ (mm) | P95 abs. Δ (mm) | Spearman ρ |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Ordered | 4,096 | On | 374.91 | 350.41 | 10,191 | +0.00375 | 0.189 | 0.999866 |
| Strict | 2,048 | On | 1,943.84 | 1,919.60 | 11,663 | +0.00361 | 0.187 | 0.999867 |
| Ordered | 4,096 | Off | 374.38 | 348.41 | 5,981 | −0.00087 | 0.074 | 0.999943 |

Compare the first and third rows for the contact setting. The strict
row also uses a different batch size. Timings include startup, checking
the motion array, graph setup, replay, output and process exit.
Memory is sampled every three seconds. Error deltas are GPU minus CPU
on the same successful motions. The P95 uses absolute per-motion
differences. The [pilot CSV](pilot.csv) includes the policy and both
summary digests. Both early runs used the 4.1 default at `6a576b5`.
The runner now explicitly disables MultiCCD to follow the 3.7 model.

For throughput studies we check an absolute mean MPJPE difference
of at most 0.5 mm, an absolute coverage difference of at most 0.01
percentage points, and per-motion Spearman ρ of at least 0.99. The
nominal time targets on one H100 are 600 seconds for BONES and
1,800 seconds for Full-323K. Passing these checks does not establish
an identical set of failures or bitwise reproducibility.

### Handling a collision overflow

PartyMimic Official seed 3 exceeded MJWarp's default 24-edge EPA
buffer in the second batch. The run stopped and contributed no scores.
We increased the scratch space to 128 edges and replayed all 129,514
motions from the start under all three profiles. The new run completed
all 32 batches. The policy, batch size (4,096), ordered mode, contact
settings and failure rules stayed fixed. Ordered mode can vary across
runs, so this rerun checks completion with the larger buffer. It
cannot show how often the original setting would have overflowed.

## Full-323K on one H100

The Full-323K XMimic Official seed 1 policy failed 55 of 323,439
motions on CPU. Two ordered GPU replays used the same Full-323K
policy, starting states and batch size of 4,096. The BONES policy
above was trained separately.

| MultiCCD | Wall (s) | GPU failures | Lost | Recovered | Changed outcomes | P95 abs. Δ (mm) |
|---|---:|---:|---:|---:|---:|---:|
| On | 1,234.67 | 50 | 3 | 8 | 11 | 0.094 |
| Off | 1,253.17 | 54 | 6 | 7 | 13 | 0.041 |

Both nominal replays met the time target. With the matched contact
setting, the total failure count came within one motion of CPU, yet
**13 individual outcomes changed**. Ordered mode can vary on repeat.
These two runs alone cannot isolate the effect of the contact flag.

## Do the same motions fail?

The [subset comparison](subsets.csv) pairs five seed 1 policies on
Quick and Screen under nominal control and on Dev under all three
profiles. We used the Official XMimic, MimicNow, PartyMimic and
NablaMimic policies and the Budget30 FlashMimic Sprint-88 policy.
Compare each policy to itself across backends. The recipes have
different training budgets.

Ordered MJWarp used one batch per subset, with MultiCCD disabled.
Of 25 comparisons, 20 had identical failure sets. These five differed.

| Policy and subset | CPU failures | GPU failures | Lost | Recovered | Both failed at different steps |
|---|---:|---:|---:|---:|---:|
| NablaMimic Dev | 10 | 10 | 2 | 2 | 3 |
| NablaMimic Dev, 20 ms | 13 | 18 | 5 | 0 | 6 |
| NablaMimic Dev, DR | 15 | 14 | 1 | 2 | 4 |
| NablaMimic Screen | 54 | 56 | 8 | 6 | 18 |
| FlashMimic Dev, 20 ms | 5 | 4 | 0 | 1 | 1 |

Lost means a CPU success failed on GPU. Recovered means the reverse.
The first row passes all three aggregate checks despite four changed
outcomes. All 25 rank correlations exceed 0.995. FlashMimic Quick
exceeded the 0.5 mm mean error tolerance with a +0.5022 mm change
across 32 successful motions. On Screen its mean change was +0.0498 mm
over 4,084 shared successes, with the same 12 failures.

Each policy ran the three stages in one process. In the CSV, `stage_s`
covers the whole stage across profiles. `guard_s` and peak memory refer
to the whole process and repeat across its rows.

### Reusing the motion selection

In three separate processes we ran Quick with strict mode and batch
32. Each process loaded FlashMimic, XMimic, NablaMimic, MimicNow,
PartyMimic, then the same FlashMimic ONNX again. Within each profile
the two FlashMimic runs produced byte-identical motion records.

| Profile | First setup (s) | Later setups (s) | Total (s) | Matching SHA-256 prefix |
|---|---:|---:|---:|---|
| Nominal | 18.13 | 0.68–1.24 | 91.33 | `f7d921423111920b` |
| 20 ms | 15.85 | 0.62–1.06 | 71.91 | `23719ab3025868e2` |
| DR | 15.96 | 0.64–1.10 | 73.02 | `3206ba5f0801bc47` |

Total time includes all six policies and process startup. The nominal
test used the original 24-edge EPA buffer. The 20 ms and randomized
tests used 128. These checks cover isolation on Quick. They do not
establish repeatability across devices or full-library runs. The
throughput targets above use a separate cold process for each policy.

## Separating the engine version from the backend

### Closed-loop replay

We inserted a CPU MuJoCo 4.1.0 run between the CPU 3.7.0 and ordered
MJWarp 4.1.0 runs in all 25 subset comparisons. Both CPU runs used
the same batch size, NumPy 2.5.5 and ONNX Runtime 1.32.0. For the older
XMimic, MimicNow and PartyMimic records we first repeated CPU 3.7.0
with these versions. All per-motion measurements matched the archives.

Of **27 individual disagreements** between CPU 3.7 and GPU, 18 already
appeared on CPU 4.1. The remaining nine appeared between CPU 4.1 and
GPU. One additional NablaMimic Screen motion failed on CPU 3.7 and
GPU but passed on CPU 4.1. These counts describe where decisions
changed. The GPU comparison also changes precision, ONNX execution
provider, NumPy version and batch size.

For FlashMimic Quick, the mean over all 32 successes went from
14.4319 mm to 14.9316 mm on CPU and then to 14.9341 mm on GPU.
The 0.5 mm tolerance was crossed only at the last step, even though
most of the difference was already present on CPU.

In [subsets.csv](subsets.csv), `differ_at_version` and
`differ_after_version` partition the lost and recovered motions.
`reverted` counts agreements between the endpoints that differ in
the middle. Each P95 uses successes common to the two named runs.
`cpu41_all_mpjpe_mm` includes the executed prefix of any failure.

### Did the two environments draw the same disturbances?

Yes. We compared CPU `Episode` construction (NumPy 2.5.5) with
MJWarp's host-side `starts` (NumPy 2.6.0) for every motion in each
library. The per-joint gains, friction, starting velocities and all
randomized substep delays matched exactly. This includes 47,204,016
delay draws for BONES and 216,183,443 for Full-323K. Each draw used
the motion's global ID and the original reference length, including
steps after any early termination.

Initial position vectors differed in 8,141 and 20,365 motions
respectively. The largest absolute component difference was
2.23 × 10⁻¹⁶ or less. Casting both starting states to FP32 removed
all differences. This check ends before the first simulation step.

### Fixed actuator targets

We recorded the four 5 ms actuator targets in each of the first 64
control intervals for the 32 Quick motions. The controller was the
XMimic Official seed 1 ONNX, running closed loop on CPU MuJoCo 3.7.0.
Each profile has its own commands, initial states, gains and friction.
Replaying the fixed targets one motion at a time reproduced both CPU
versions' own interleaved trajectories exactly, including actuator forces
and contact counts.

The same XML selects different collision settings. MultiCCD is opt-in
in MuJoCo 3.7 and opt-out in 4.1. On the first nominal substep, the
two CPU versions reported 203 and 291 contacts across 32 motions with
their defaults. Sphere–plane counts were identical (153). Mesh–mesh
contacts rose from 22 to 76 and mesh–plane contacts from 28 to 62.
We kept the CPU 3.7 evaluator unchanged and disabled MultiCCD in 4.1.

| Comparison on fixed controls | Nominal | 20 ms delay | DR |
|---|---:|---:|---:|
| CPU 3.7 vs CPU 4.1, 4.1 defaults | 6 | 7 | 8 |
| CPU 3.7 vs CPU 4.1, MultiCCD off | 2 | 2 | 2 |
| CPU 4.1 vs strict MJWarp 4.1, MultiCCD off | 0 | 0 | 0 |
| CPU 4.1 vs ordered MJWarp 4.1, MultiCCD off | 0 | 0 | 0 |

Cells count motions that ever exceeded **1 mm root displacement or
0.1° RMS joint difference** over 256 substeps. These thresholds locate
divergence. They have no effect on closed-loop failure rules. The
remaining CPU version differences preclude claiming identical physics.

The [open-loop table](open_loop.csv) calls these comparisons
`cpu_version` and `warp_backend`. Each `repeat` row compares two GPU
executions after resetting the same batch. The strict repeats were
bitwise identical for position, velocity, contact counts and forces.
Ordered repeats varied. A blank first step means no crossing.
Contact disagreements count differing **counts** among 8,192
motion–substep pairs per condition. Rotation uses the shortest
quaternion arc. Joint, joint speed and force errors are RMS over
29 axes. Final means average all motions at substep 256. Maxima cover
all motions and substeps.
