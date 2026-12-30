# Which motions defeat more than one tracker?

This follow-up compares the three Official learned-world-model trackers
on Full-323K. It uses their existing CPU MuJoCo replays. It was specified
after seeing the first two XMimic nominal results, the paired start
checks and the checkpoint screens. Complete MimicNow and PartyMimic
nominal results were still pending. The [within-method analysis](failure-timing.md)
keeps its original question and denominators.

## Primary question

For each of the 190,172 Motion Decode motions, count the formal seeds
that lost tracking before finishing the reference. Call a motion a
repeated failure for a method when at least **two of its three** policies
failed. Count the methods with a repeated failure on exactly that motion.

Use the last eligible Official save at seeds 1, 2 and 3 for XMimic,
MimicNow and PartyMimic. Use nominal control and the full planned
motion. Require all nine complete replays. Match by the same global
ID and the same reference schedule. Every motion contributes to one
of eight mutually exclusive counts, including no method and all three.

Report both the number of motions meeting the criterion for any method
and the fraction of those meeting it for all three. Report the counts
for single methods and pairs as well. A motion in the three-way count
does not appear in a pair-only count. Leave a fraction undefined if its
denominator is zero.

## Sensitivity checks

Repeat with at least one failure and all three seeds failing. Repeat
on BONES-SEED and 100STYLE. For the [fixed time windows](failure-timing.md#two-ways-to-compare-exposure),
include only references that originally reached the chosen horizon.
A fall at the last step of the window counts. The two-second window
connects this summary to the [start-height study](start-height.md).
There are no pose, speed or discovery exclusions in this comparison.

Verify the duration and failure intervals against the three published
within-method tables. Never combine single-method counts to infer how
many motions are shared. The original joint observations are necessary.

## Interpretation

This is a diagnostic of training-library coverage. Training times,
update counts and methods differ, and several clips can belong to one
recording. A shared failure is a candidate for inspection. It does not
establish that the reference is faulty, that the same mechanism caused
each failure or that the methods would behave similarly on hardware.
An exclusive failure at one threshold can still fail a different
tracker at fewer seeds. No policy selection or new ranking is implied.

## How accurately do the nine policies follow the same motions?

We specified this additional comparison after observing the three
nominal XMimic replays and before any complete Full-323K nominal
MimicNow or PartyMimic results. The shared-failure question above
retains its own threshold. For tracking error, require **every one of
the nine policies** to finish the same motion under nominal control.
This avoids an advantage from evaluating different policies on
different sets of successes.

The primary quantity is local MPJPE in millimeters. For each policy,
average over the shared completions in the complete library, weighting
each motion equally. Report the three means and their median for each
tracker alongside the three observed checkpoint times. Use the same
motion set for horizontal root error in centimeters. Also report the
three individual sources. Pool by motion count before taking a median
over seeds. Never average source medians.

As a sensitivity check, repeat the means on **all** motions, including
the observed prefix of each failed replay. Keep failure counts and the
size of the intersection visible. Choosing shared completions favors
easier motions. Including failures makes the observation length depend
on each policy. Neither view measures generalization. A nominal result
alone cannot qualify a policy for the three-condition Pareto frontier.

The shared count must equal the no-failure cell at the one-seed
threshold for the whole motion. The common set and its complement must
recover each policy's all-motion errors. Empty sets have no mean. Check
the aggregate against the full replay, and against the ranked results
when those policies also have complete three-condition reports.

## What happens to the original BONES motions after training on Full?

We specified this additional comparison after observing all BONES
Official final policies and the three nominal Full-323K XMimic replays,
before the first complete nominal Full-323K MimicNow or PartyMimic
result. Use the same nine policies described above. Pair each with the
last Official save of the same method and seed trained on BONES-129K.
NablaMimic has no matching three-seed Full-323K cohort.

Use nominal control on the identical 129,514-motion BONES block.
For each policy, average local MPJPE in millimeters across the motions
**all 18 policies** finished. The primary quantity for each method is
the mean of its three paired differences, Full training minus BONES
training. Give seeds equal weight and show each difference. A positive
change means higher error on the original library. Repeat for horizontal
root drift in centimeters. As a sensitivity check use all motions,
including the executed part of each failure.

For coverage, count lost motions, recovered motions and motions that
failed both times for each seed across **all 129,514**. A loss means
the policy trained on BONES finished the motion and its partner
trained on Full failed it. Check the individual totals against both
source reports. Shared errors alone can hide losses on difficult clips.

This addresses retention on the training library. The
[held-out study](../benchmarks/scaling_g1_v1/) measures transfer to new
recordings. Changing the library can also change save time, number of
updates and loader behavior. Neither comparison isolates dataset size
as the cause. The [six-policy comparison](full323k.md) uses a separate
intersection for each method and condition. Only complete three-condition
replays can enter that comparison or the ranked results.

## Results for the nine Official policies

The [joint counts and errors](../benchmarks/g1_failure_timing_v1/shared-official.json)
cover the complete nominal replays of seeds 1, 2 and 3. Throughout the
tables a triplet gives the individual seeds in that order. The results
describe tracking on the training set.

### Which trackers failed on the same motion?

On Motion Decode, **653 of 190,172** motions failed in at least
two seeds for one or more trackers. Of those motions, **2**
(0.31%) met the criterion for all three trackers.
Each motion appears in exactly one row. A pair excludes the third tracker.

| Trackers with at least two failures | Motions |
|---|---:|
| None | 189,519 |
| XMimic only | 25 |
| MimicNow only | 19 |
| PartyMimic only | 584 |
| XMimic + MimicNow | 5 |
| XMimic + PartyMimic | 3 |
| MimicNow + PartyMimic | 15 |
| All three | 2 |

Only **25** motions met the criterion for exactly two methods. A further
**626** met it for just one. Changing the threshold to a single seed
raised the three-way count to 27. Requiring all three seeds reduced it
to zero. Pooling every motion that failed once would give a different
picture of what recurs.

The [shared failure view](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/full323k/official/comparison/nominal/failed/sharedFailures)
lets you change the window and the minimum number of failing seeds
per method. The denominator for the last column includes every motion
on which at least one tracker meets the selected criterion.

| Source | Through | Min seeds | Eligible | Any tracker | All three | All / any |
|---|---|---:|---:|---:|---:|---:|
| Motion Decode | End | 1 | 190,172 | 1,902 | 27 | 1.42% |
| Motion Decode | End | 2 | 190,172 | 653 | 2 | 0.31% |
| Motion Decode | End | 3 | 190,172 | 175 | 0 | 0.00% |
| Motion Decode | 2 s | 2 | 190,165 | 41 | 0 | 0.00% |
| BONES-SEED | End | 1 | 129,514 | 881 | 0 | 0.00% |
| BONES-SEED | End | 2 | 129,514 | 250 | 0 | 0.00% |
| BONES-SEED | End | 3 | 129,514 | 60 | 0 | 0.00% |
| BONES-SEED | 2 s | 2 | 127,923 | 53 | 0 | 0.00% |
| 100STYLE | End | 1 | 3,753 | 12 | 0 | 0.00% |
| 100STYLE | End | 2 | 3,753 | 0 | 0 | — |
| 100STYLE | End | 3 | 3,753 | 0 | 0 | — |
| 100STYLE | 2 s | 2 | 3,753 | 0 | 0 | — |

### Pose and root errors on identical motions

All nine policies completed **320,644 of 323,439**
motions. The first table uses that set for both errors. Failures refer
to the entire library. Times give the elapsed training time at the
last eligible checkpoint.

| Method | Save times (s) | Failed | Local MPJPE (mm) | Median (mm) | Root XY (cm) | Median (cm) |
|---|---:|---:|---:|---:|---:|---:|
| XMimic | 81.62 / 87.40 / 86.23 | 55 / 75 / 64 | 13.50 / 13.66 / 13.59 | 13.59 | 6.73 / 6.82 / 6.71 | 6.73 |
| MimicNow | 892.79 / 892.76 / 892.83 | 90 / 150 / 117 | 20.43 / 20.48 / 19.81 | 20.43 | 12.23 / 12.94 / 12.19 | 12.23 |
| PartyMimic | 1,549.57 / 1,574.93 / 1,556.19 | 1,379 / 1,076 / 1,186 | 12.27 / 12.15 / 12.17 | 12.17 | 23.41 / 23.07 / 23.27 | 23.27 |

PartyMimic had the lowest median pose error and the largest median
horizontal root error. XMimic had the lowest root error and the fewest
failures in every seed. The two error orderings persisted on each
source and when the calculation included the failed replays.

The [accuracy comparison](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/full323k/official/comparison/nominal/failed/sharedErrors)
also includes the sensitivity check. Each error below is the median
of three seed means for the given source. Shared motions require all
nine completions. All motions include the observed prefixes of failures.

| Source | Method | Shared / all | Shared MPJPE (mm) | All MPJPE (mm) | Shared root (cm) | All root (cm) |
|---|---|---:|---:|---:|---:|---:|
| All | XMimic | 320,644 / 323,439 | 13.59 | 13.86 | 6.73 | 6.90 |
| Motion Decode | XMimic | 188,270 / 190,172 | 11.86 | 12.10 | 7.07 | 7.29 |
| BONES-SEED | XMimic | 128,633 / 129,514 | 15.97 | 16.24 | 6.05 | 6.14 |
| 100STYLE | XMimic | 3,741 / 3,753 | 16.66 | 16.67 | 14.51 | 14.55 |
| All | MimicNow | 320,644 / 323,439 | 20.43 | 20.73 | 12.23 | 12.51 |
| Motion Decode | MimicNow | 188,270 / 190,172 | 18.34 | 18.64 | 13.08 | 13.47 |
| BONES-SEED | MimicNow | 128,633 / 129,514 | 22.65 | 22.96 | 10.57 | 10.69 |
| 100STYLE | MimicNow | 3,741 / 3,753 | 23.12 | 23.15 | 28.64 | 28.63 |
| All | PartyMimic | 320,644 / 323,439 | 12.17 | 12.72 | 23.27 | 23.69 |
| Motion Decode | PartyMimic | 188,270 / 190,172 | 10.95 | 11.49 | 26.17 | 26.74 |
| BONES-SEED | PartyMimic | 128,633 / 129,514 | 13.92 | 14.44 | 18.55 | 18.74 |
| 100STYLE | PartyMimic | 3,741 / 3,753 | 13.18 | 13.21 | 39.64 | 39.71 |

### Changes on the BONES block

All 18 policies completed **128,455 of 129,514**
BONES motions. Each difference below subtracts the BONES-trained
policy's error from the Full-trained policy's error. A positive value
means higher error with Full training. The triplets use the shared
motions. Both mean columns give equal weight to each seed.

| Method | Δ MPJPE (mm) | Shared mean | All mean | Δ root (cm) | Shared mean | All mean |
|---|---:|---:|---:|---:|---:|---:|
| XMimic | +0.575 / +0.403 / +0.654 | +0.544 | +0.565 | +0.886 / +0.767 / +0.759 | +0.804 | +0.822 |
| MimicNow | +0.617 / +2.983 / +0.820 | +1.474 | +1.509 | +3.895 / +4.740 / +3.873 | +4.169 | +4.230 |
| PartyMimic | +1.146 / +1.505 / +1.316 | +1.323 | +1.461 | +3.001 / +3.350 / +3.097 | +3.149 | +3.121 |

Both errors rose in all nine matched seed pairs on the shared BONES
motions. Each method also lost more completions than it recovered
in every seed. Including failed replays kept the direction of all
six mean differences. This comparison cannot isolate the effect of
adding data from other changes in training.

[Coverage changes](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/full323k/official/comparison/nominal/failed/retention)
use every BONES motion. A loss is a success after BONES training and
a failure after Full training. A recovery is the opposite transition.

| Method | Lost | Recovered | Failed both times |
|---|---:|---:|---:|
| XMimic | 6 / 2 / 8 | 0 / 1 / 1 | 0 / 0 / 0 |
| MimicNow | 10 / 21 / 11 | 3 / 0 / 1 | 0 / 0 / 0 |
| PartyMimic | 364 / 277 / 311 | 82 / 182 / 98 | 49 / 85 / 73 |

## Reproduce the comparison

Build the [individual and within-method tables](failure-timing.md#reproduce-the-overlap-table)
first. Supply the same replay directories for each tracker in formal
seed order. A nominal-only directory is sufficient for a nominal-only
overlap table. If a table includes stress conditions use the matching
final directories to check it. The comparison across trackers always
uses nominal control.

```bash
.venv/bin/mplay shared-failures \
  "$XM1" "$XM2" "$XM3" "$MN1" "$MN2" "$MN3" "$PARTY1" "$PARTY2" "$PARTY3" \
  --store "$FULL_STORE" --overlaps "$XM_OVERLAP" "$MN_OVERLAP" "$PARTY_OVERLAP" \
  --paired-errors --out runs/shared-official.json
```

The command reads one replay at a time. It checks the motion source
and exact planned length for every ID before grouping durations.
The public file stores one row for each observed combination of
scheduled duration band, nine failure intervals and a motion count.
An interval of −1 means success. The nine entries follow the command
order. The file contains no motion IDs, trajectories or file paths.

With `--paired-errors`, the same pass through the replays also records
the nine means for each metric in that order. The `paired_errors`
object stores the complete library under `all`. Each source stores
`common` (all nine completed), `other` (at least one policy failed)
and `all`. An empty set is `null`. Omitting this flag preserves the
counts-only comparison.

Place the file next to the other tables in
`benchmarks/g1_failure_timing_v1/`. The [release check](results.md#verify-a-release-offline)
matches the ordered export hashes against the nine Official saves,
verifies all three within-method tables and checks the joint counts
against each of them in every duration band. Under **Dev results**,
choose Full-323K, Official, seeds 1–3 and nominal control. The default
view uses the whole Motion Decode reference and at least two failing
seeds per tracker. Change the source, minimum seeds or window to inspect
the sensitivity checks. Selecting a single seed hides this comparison.
In the accuracy table, choose **Individual seeds** to inspect the
averages contributing to each median. Its controls use whole motions
and are independent of the failure threshold and time window.

### Include the original BONES training runs

Use the same nine Full replays as above. Add both options below along
with `--paired-errors` to produce one combined report. Supply the path
to the Official BONES comparison JSON and each policy's private
three-condition `final` directory in the same order as its Full partner.

```bash
.venv/bin/mplay shared-failures \
  "$XM1" "$XM2" "$XM3" "$MN1" "$MN2" "$MN3" "$PARTY1" "$PARTY2" "$PARTY3" \
  --store "$FULL_STORE" --overlaps "$XM_OVERLAP" "$MN_OVERLAP" "$PARTY_OVERLAP" \
  --paired-errors --bones-report "$BONES_REPORT" \
  --bones-replays "$BX1" "$BX2" "$BX3" "$BM1" "$BM2" "$BM3" "$BP1" "$BP2" "$BP3" \
  --out runs/shared-with-bones.json
```

The reader checks the pinned BONES fixture and the source, ID and
planned duration of every motion before comparing outcomes. The
`retention.failures` rows contain two nine-bit failure masks and a
count. The first mask describes BONES training and the second Full
training. In both, bit zero is XMimic seed 1 and bit eight is
PartyMimic seed 3. Two zero masks select the common completions.

To verify the means, combine the common group with `bones_other` to
recover each BONES policy's all-motion scores. Combine it with
`full_only` to recover the means on the original nine-way Full
intersection for the BONES block. Weight each group by its count.
The release check verifies the Full failure patterns, each BONES
failure total and all available [per-seed pairs](full323k.md#did-the-larger-library-change-tracking-on-bones).
Reproducing each joint count still requires the private replays.

In the combined explorer, open **BONES after scaling** under the same
Full-323K Official nominal selection. Choose **Individual seeds** for
the nine pairs. Grouping by tracker gives the arithmetic mean across
the three seeds for errors and save time. Failure counts sum the three
replays, so a motion can contribute up to three times. The choice of
error sample never changes the failure counts.
