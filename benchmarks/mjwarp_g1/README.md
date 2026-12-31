# GPU replay against CPU v1

Use the [MJWarp 4.1.0 runner](../../docs/running.md#experimental-mjwarp-replay)
to compare [checkpoints](#what-changes-with-more-training) and
[find failures for CPU replay](#can-a-gpu-shortlist-rule-out-999-coverage).
CPU MuJoCo 3.7.0 remains the v1 reference. A single disagreement
can [reverse a claim of perfect coverage](#how-can-zero-failures-on-gpu-hide-a-cpu-failure).

## Do both engines rank the methods the same way?

On this Budget30 cohort, **yes for all 11 metrics in each of the three
profiles**. We ranked the five methods by their seed medians, keeping
ties. We compared failures, progress and the nine quality measures in the
[90 replays](budget30.csv). Each engine used the last eligible ONNX from
each training run under nominal control, one cycle of delay (20 ms),
and randomized dynamics. Ordered MJWarp used batch 4,096, dense
Jacobians and MultiCCD off.

The first three columns of results show nominal **CPU / GPU** values.
The last three show the cost of delay on CPU. Compute each change
within a seed before taking the median.

| Method | Failures | Local MPJPE (mm) | Root XY (cm) | Delay Δ MPJPE (mm) | Delay Δ target rate | Delay Δ foot sliding |
|---|---:|---:|---:|---:|---:|---:|
| XMimic | 0 / 0 | 11.68 / 11.68 | 2.93 / 2.92 | +2.51 | +14.1% | +11.2% |
| MimicNow | 0 / 0 | 18.78 / 18.79 | 4.99 / 4.99 | +1.40 | +18.2% | +17.6% |
| PartyMimic | 168 / 164 | 11.06 / 11.07 | 13.05 / 13.05 | +0.22 | +11.1% | +9.7% |
| FlashMimic Sprint-88 | 431 / 418 | 10.35 / 10.36 | 7.45 / 7.45 | +4.52 | +101.3% | +89.8% |
| NablaMimic | 1,913 / 1,919 | 23.55 / 23.55 | 11.75 / 11.75 | +2.15 | +18.1% | +20.5% |

Failures, progress and executed steps cover all 129,514 motions.
Accuracy and control metrics average per-motion values on the
**117,593 motions all 90 replays completed**, with 42,065,860 steps
each. Sliding also requires contact in every replay (117,195 motions).
The CPU-only comparison has a larger common set of 118,262.

FlashMimic had the lowest local pose error on both engines. With
a 20 ms delay, its target rate more than doubled in all three CPU
runs. Seeds 1–3 lost 457, 514 and 449 nominal successes and recovered
74, 121 and 99 nominal failures. Only XMimic completed all nominal
motions with all three seeds on both engines.

## Can GPU replay certify BONES coverage?

Use MJWarp to find candidates for [fresh CPU tests](../../docs/queue.md#use-mjwarp-to-find-candidates-for-cpu-replay).
CPU remains the v1 judge. We allow up to 0.5 mm difference in mean
MPJPE and 0.01 percentage points in coverage, and require a
per-motion Spearman ρ of at least 0.99. A nominal run on one H100
should take at most 10 minutes for BONES or 30 for Full-323K,
including startup through exit.

**41 of 59 comparisons within tolerance changed at least one
outcome.** Across all 81 comparisons,
mean local MPJPE on shared successes differed by at most
0.0300 mm and the lowest Spearman correlation was
0.995311. Coverage accounted for every missed tolerance.

| Profile | Pairs | Within tolerance | Within tolerance but changed | Same failure set | Changed outcomes | Different failure steps |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 27 | 21 | 11 | 10 | 3,229 | 5,971 |
| 20 ms | 27 | 16 | 13 | 3 | 6,534 | 8,053 |
| DR | 27 | 22 | 17 | 5 | 5,298 | 7,646 |
| Total | 81 | 59 | 41 | 18 | 15,061 | 21,670 |

Each pair compares one CPU replay to ordered MJWarp on the same ONNX
and all 129,514 motions. We used three seeds for each of four Official
and five Budget30 methods. A changed outcome means one replay
completed the motion and the other failed. The last column counts
motions that failed on both at different steps. Both columns count
motion–policy–profile combinations, so a motion can appear repeatedly.

### Where would a pass decision change?

| Recipe | Method | Seed | Profile | Threshold | CPU failures | GPU failures |
|---|---|---:|---|---:|---:|---:|
| Budget30 | NablaMimic | 1 | Nominal | 99% | 1,292 | 1,314 |
| Official | PartyMimic | 1 | 20 ms | 99.9% | 130 | 128 |

The cutoffs are 1,295, 129, 12 and 0 failures for 99%, 99.9%, 99.99%
and 100%. We checked all four on each profile. Only nominal counts
toward v1 speed. The [paired results](parity.csv) give per-policy
digests, settings, timing and overlap for both libraries. The primary
sample uses the first complete run with matching contact settings.
Timings and scheduled steps cover every profile in that GPU process,
so count each GPU summary digest once. MultiCCD is off throughout.
The six `first_pass` rows for XMimic and MimicNow, the seven
`repeat` rows and the Full-323K `case` are separate from the
`primary` comparisons.

### Can a GPU shortlist rule out 99.9% coverage?

We checked all six PartyMimic policies after finding a threshold
disagreement. For each ONNX we [nominated](../../docs/queue.md#use-mjwarp-to-find-candidates-for-cpu-replay)
all motions that failed on GPU in any of the three profiles
(`--from-profile any --limit 384`). The six lists contained
209–378 motions each. We ran each list from scratch on CPU v1
under all three profiles, with one worker and batch 96.
Every selected outcome and failure step matched the full CPU replay.

Of 14 policy–profile pairs with at least 130 CPU failures, 2 had
enough failures on the matching GPU profile's list. Using the
union raised that to **10 of 14**, including 4 of 5 nominal cases.
Both counts use the [same CPU replays](witness.csv). For Official
seed 1 under nominal control, we found 100 failures among the GPU
nominal failures and 108 on the union. The full CPU replay found
131. Fewer than 130 witnesses leaves the decision open.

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

### How early does each engine report perfect coverage?

We checked [every save through the first CPU pass](first.csv) in
six Budget30 runs. Ordered MJWarp replayed all 129,514 motions
at each of 87 saves, reusing 15 results from the learning curves.
Both engines identified the same [first zero-failure save](parity.csv)
in all six runs.

| Method | First pass on both (s) | Saves checked | GPU failures one save earlier |
|---|---:|---:|---:|
| XMimic | 61.11 / 112.98 / 87.70 | 2 / 4 / 3 | 24 / 3 / 1 |
| MimicNow | 861.52 / 750.84 / 750.51 | 28 / 25 / 25 | 4 / 7 / 4 |

Triples follow seed order. Training times include startup and saving.
Earlier CPU checks could stop at a single failure. The
[CPU trace](../g1_dev_v1/bones129k.json)
and the CSV report lower bounds for these saves. `cpu_full` marks a
complete replay. A later save can regress. MimicNow seed 3 failed
on the same three motions on both engines at the 30-minute budget.

## Full-323K on one H100

Each of the nine Official policies took under 21 minutes to replay
on one H100. All nine nominal CPU–GPU pairs met the coverage,
mean error and rank correlation tolerances. For PartyMimic seed 3, failure counts
differed by 3 motions, yet **645 individual outcomes changed**.
Retesting only the GPU failures would miss 324 CPU failures.

| Tracker | CPU failures | GPU failures | GPU only | CPU only | GPU minutes |
|---|---:|---:|---:|---:|---:|
| XMimic | 55 / 75 / 64 | 54 / 74 / 66 | 6 / 4 / 7 | 7 / 5 / 5 | 20.9 / 20.6 / 20.6 |
| MimicNow | 90 / 150 / 117 | 88 / 156 / 118 | 28 / 38 / 21 | 30 / 32 / 20 | 17.5 / 17.9 / 17.7 |
| PartyMimic | 1,379 / 1,076 / 1,186 | 1,349 / 1,081 / 1,183 | 294 / 264 / 321 | 324 / 259 / 324 | 18.1 / 18.4 / 18.2 |

All counts and times follow seed order. The two “only” columns count
failures unique to that engine. Each policy trained on Full-323K
and replayed all 323,439 motions. The GPU measurements
include process startup through exit and use ordered mode, batch 4,096.
The matching CPU runs logged 9.3–20.9 hours of active replay with
4–8 workers and batch 96. CPU worker counts and machine load
varied. The [paired data](parity.csv) identify the same policy under
both engines.

The same nine policies each took 35.0–41.7 minutes to replay both
stress profiles in one process. **16 of 18** CPU–GPU pairs met the
tolerances. Two exceeded the 0.01 percentage point coverage limit.
With 20 ms delay, XMimic seed 2 failed 845 motions on CPU and
799 on GPU. With randomized dynamics, PartyMimic seed 3 failed
789 on CPU and 737 on GPU. Across the 27 comparisons, the largest
absolute difference in mean MPJPE was under 0.006 mm.

### Does the ranking carry over to Full-323K?

The three methods kept the same median ranking in **32 of 33**
comparisons using the same 11 metrics per profile as on BONES.
Only actuator saturation under randomized dynamics switched order.
XMimic and MimicNow measured 0.022363% and 0.022341% on CPU,
then 0.022425% and 0.022430% on GPU. Both gaps were below 0.00003
percentage points.

For [these 54 replays](full_official.csv), failures and progress
cover all 323,439 motions. The remaining measures use 316,542
shared successes (211,845,075 steps per policy and profile).
Foot sliding requires contact in every replay, leaving 315,530
motions. The CPU-only set contains 317,227 shared successes.

### How do the two recipes compare on Full-323K?

Budget30 reduced the median failure count for each method in all
three profiles. MimicNow had the fewest nominal failures. XMimic
had the lowest nominal pose error and root drift.

Each entry is the median of seeds 1–3 on ordered MJWarp. Save time
is elapsed training time at the selected checkpoint. The two recipes
were trained independently. The Official budget varies by method.

| Method | Recipe | Save (s) | Nominal failures | 20 ms failures | DR failures | Nominal MPJPE (mm) | Nominal drift (cm) |
|---|---|---:|---:|---:|---:|---:|---:|
| XMimic | Official | 86.2 | 66 | 697 | 234 | 13.36 | 6.46 |
| XMimic | Budget30 | 1790.9 | 26 | 55 | 53 | 11.13 | 4.00 |
| MimicNow | Official | 892.8 | 118 | 736 | 391 | 20.17 | 11.76 |
| MimicNow | Budget30 | 1792.7 | 13 | 341 | 140 | 19.08 | 8.50 |
| PartyMimic | Official | 1556.2 | 1,183 | 738 | 764 | 11.83 | 22.49 |
| PartyMimic | Budget30 | 1782.5 | 853 | 722 | 685 | 11.61 | 22.49 |

Failures count all 323,439 motions. Error metrics use the same
315,917 successes across the [54 replays](full.csv), with 211,516,415
steps each. Sliding requires contact in all replays (314,794 motions).
Lost and recovered count changes from Official to Budget30 on the
same seed and profile. Each replay pair used the same H100.
Delay and DR share a process, so count its wall time once.

PartyMimic seed 2 improved MPJPE but failed more motions in
**all three profiles**. Under nominal control, error fell from
11.82 to 11.57 mm. It lost 817 successes and recovered 633 failures,
raising the count from 1,081 to 1,265.

### How can zero failures on GPU hide a CPU failure?

XMimic Budget30 seed 3 completed all 323,439 motions in ordered
MJWarp in 20.64 minutes. CPU v1 failed once.
The per-motion rank correlation on shared successes was
0.999977. The [paired data](parity.csv) mark this check as `case`.
It is separate from the nine Official policies.

We replayed the original group of 96 motions, then ran the one
disagreement alone. CPU 3.7 reproduced every recorded metric in
the group and failed at step 87 in both tests. CPU 4.1 completed
all 167 steps in both. Both environments used NumPy 2.5.5,
ONNX Runtime 1.32.0, dense Jacobians and MultiCCD off.

We then recorded each CPU's actuator targets during the single-motion
run and replayed both sequences without policy feedback. Each engine
reproduced its own positions and contact counts exactly. Starting
positions and velocities matched. With either sequence, contact
counts first differed and RMS joint error exceeded 0.1° after
two 5 ms substeps. Root positions differed by over 1 mm after five.

| Fixed targets from | Replayed on CPU 3.7 | Replayed on CPU 4.1 |
|---|---|---|
| CPU 3.7 | Failed at 87 | Failed at 81 |
| CPU 4.1 | Failed at 118 | Completed all 167 |

Each failure crossed the 25 cm root-height threshold. This one
decision already changed between CPU versions. It does not isolate
a particular solver change or predict how often this happens.

## Does strict mode reproduce CPU outcomes?

Strict mode reproduced all 15 files exactly on the second run.
It disagreed with CPU on 1,529 of 1,942,710 motion–policy pairs.

We ran 15 Budget30 policies twice per mode on all BONES motions under
nominal control. Each comparison used the same physical H100, ONNX
and batch size (2,048). Strict took **4.47×** as long as ordered at the median.
NablaMimic seed 1 passed the 99% cutoff on CPU (1,292 failures).
Both strict runs missed it (1,298 failures each).

| Mode | Minutes | Identical files | Same failure set | Changes on repeat | Differences from CPU, first / repeat |
|---|---:|---:|---:|---:|---:|
| ordered | 7.29 | 0 / 15 | 6 / 15 | 283 | 1,504 / 1,505 |
| strict | 32.39 | 15 / 15 | 15 / 15 | 0 | 1,529 / 1,529 |

Time includes startup through exit. We averaged the two times per
policy before taking medians of times and ratios. File comparisons
require byte-for-byte agreement of per-motion records. The last
two columns count changes in success or failure. On the first runs,
only ordered disagreed with CPU on 124 pairs and only strict
on 149. Both disagreed with CPU on 1,380 pairs.

In addition to the 283 changes on repeat, ordered mode failed at
different steps on 671 pairs. At batch 2,048, each GPU run and its
repeat agreed on all four coverage thresholds. For FlashMimic
seed 3, both ordered runs reported 507 failures. Four motions
changed outcome between them.

[Matched replays](modes.csv) also include separate batch-4,096
repeats. PartyMimic Official seed 1 had 124–131 failures
under delay, crossing the 99.9% cutoff of 129. Each group of three
runs contributes three pairwise comparisons. These checks do not
change which run supplies the primary result.

With [ordered MJWarp](parity.csv) on one H100, the six first-pass
policies each took 5.25–6.45 minutes for nominal BONES replay. The
15 final Budget30 policies each took 14.94–17.93 minutes for all three
profiles together (median 16.18). These times include startup through
exit at batch 4,096.

## Contact settings and timing

The [pilot](pilot.csv) replayed XMimic Official seed 1 on all
129,514 BONES motions. All three GPU runs and CPU v1 completed
47,204,016 control steps with no failures. On one H100, ordered
mode at batch 4,096 took 374.91 s with MultiCCD on and 374.38 s
with it off. Disabling it to match CPU v1 reduced the 95th
percentile absolute MPJPE difference from 0.189 to 0.074 mm.
The strict pilot used batch 2,048, so its timing also reflects a
batch size change. Both initial runs used the MuJoCo 4.1 default at
`6a576b5`. Memory samples are three seconds apart.

PartyMimic Official seed 3 overflowed the default 24-edge EPA buffer
in the second batch. We discarded that attempt, increased the capacity
to 128 and replayed all three profiles from scratch. All 32 batches
finished. We kept the same policy, batch size, contacts and termination
rules. See `epa_horizon` in [parity.csv](parity.csv).

### Match the runner to a published replay

Use the `implementation` field of a GPU summary to identify the code
that actually ran. These are prefixes of the SHA-256 of `mjwarp.py`.
All three versions below used dense Jacobians and disabled MultiCCD.

| Revision | File SHA-256 | EPA edges | Where it appears |
|---|---|---:|---|
| [`60d92c5`](https://github.com/jason-wjs/MimicPlayground/commit/60d92c5828927e55fc8dbf68a1eca642d2ad3626) | `726f32aa76a9` | 24 | [Parity](parity.csv) rows with capacity 24, including all 15 Budget30 policies at 30 minutes on BONES |
| [`9bfa8be`](https://github.com/jason-wjs/MimicPlayground/commit/9bfa8be6cf123a35ca78ff0259592fe441855d39) | `cb4104326f3d` | 24 | Seven earlier saves of FlashMimic seed 2 in the [learning curves](curve.csv) |
| [`02d5764`](https://github.com/jason-wjs/MimicPlayground/commit/02d57646603259ea98e7dd5fad93bb20754cd61f) | `80bf728c0645` | 128 | Parity rows with capacity 128, the remaining 89 earlier curve points, all [first-pass histories](first.csv) and [mode comparisons](modes.csv) |

The first two versions used the library default and omitted `epa_horizon`
from the private summary. The 15 curve endpoints reuse their primary
Budget30 replays. A new run in ordered mode can change individual outcomes
even with identical inputs. For new studies use the current runner and
[check repeatability](../../docs/running.md#experimental-mjwarp-replay).

To inspect a historical version without switching branches, use the GPU
environment from the [replay guide](../../docs/running.md#experimental-mjwarp-replay).
Run these commands at the repository root in a clone containing the
experiment history.

```bash
REV=60d92c5
SNAP=$(mktemp -d)
git archive "$REV" src configs | tar -x -C "$SNAP"
sha256sum "$SNAP/src/mimicplayground/mjwarp.py"
PYTHONPATH="$SNAP/src" "$GPU" -m mimicplayground.mjwarp --help
```

## Do the same motions fail on smaller subsets?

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
