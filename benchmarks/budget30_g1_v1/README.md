# BONES-129K · Budget30

This track uses the last durable save within 1,800 seconds on one H100.
The [official recipes](../official_g1_v1/) have separate stopping rules.
Choose **BONES** and **Budget30** in the [explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html).
**Comparison** contains all four trackers at seeds 1–3.
**Calibration** shows [NablaMimic seed 0](calibration.json) separately.
Pair all three seeds before making a recommendation about a method.

## Fixed-budget results

Each row in the [comparison](comparison.json) covers all 129,514 motions
in each of three CPU MuJoCo conditions. MPJPE includes the executed part
of interrupted clips. See the [full table](comparison/fixed_budget.csv)
and [replay manifest](comparison/dataset_manifest.json). The
[snapshot inventory](comparison-replays.json) covers all 716 timed
saves from the twelve formal runs. See the [rebuild procedure](../../docs/execution.md#reproduce-a-published-cohort-from-the-private-snapshots).

| Method | Seed | Save, s | Nominal failures | 20 ms failures | Randomized failures | Nominal MPJPE, mm |
|---|---:|---:|---:|---:|---:|---:|
| XMimic | 1 | 1,793.75 | 0 | 18 | 7 | 12.81 |
| MimicNow | 1 | 1,793.84 | 0 | 14 | 3 | 20.12 |
| PartyMimic | 1 | 1,784.91 | 217 | 193 | 182 | 12.69 |
| NablaMimic | 1 | 1,770.91 | 1,292 | 2,632 | 2,333 | 26.08 |
| XMimic | 2 | 1,786.99 | 0 | 7 | 4 | 12.68 |
| MimicNow | 2 | 1,792.89 | 0 | 32 | 6 | 19.77 |
| PartyMimic | 2 | 1,782.23 | 108 | 106 | 112 | 12.55 |
| NablaMimic | 2 | 1,794.17 | 1,913 | 3,633 | 3,111 | 27.65 |
| XMimic | 3 | 1,797.21 | 0 | 22 | 7 | 12.85 |
| MimicNow | 3 | 1,792.52 | 3 | 14 | 5 | 19.62 |
| PartyMimic | 3 | 1,782.03 | 168 | 203 | 168 | 12.60 |
| NablaMimic | 3 | 1,768.98 | 2,647 | 4,702 | 3,938 | 26.64 |

XMimic seed 1 still completed the library at update 42,000. One motion failed
under both perturbations, leaving 129,490 motions that passed all three
conditions for this policy. On those motions, mean local error rose from
12.81 mm to 15.34 mm with delay and 16.03 mm with randomized dynamics.

In seed 1, MimicNow had four fewer failures in each stress test.
XMimic had lower local MPJPE in all three conditions.
Both policies completed the same 129,474 motions under all conditions.
On that intersection their mean delayed errors were 21.98 mm for MimicNow
and 15.34 mm for XMimic. The [matched table](comparison/conditions.json)
uses the intersection across every policy in the current report, which
can shrink as runs arrive.

XMimic also completed all nominal motions in seed 2. Against its
[official policy at the same seed](../g1_recipe_pairs_v1/#xmimic-on-bones-129k),
the Budget30 policy tracked 123,437 of the 129,513 shared nominal successes
more closely. It recovered 33 delayed failures and introduced four.
The first complete pass at 112.98 s preceded the last save by
1,674.00 s.

All three XMimic final policies completed every nominal motion.
Under a 20 ms delay, 33 distinct motions failed in at least one seed
and two failed in all three. With randomized dynamics those counts
were 12 and one. The [failure patterns](comparison/conditions.json)
count each motion once per condition. Seed 1 dominates seed 3 under
the [seven frontier criteria](../../docs/protocol.md#ranking-and-recommendation).

MimicNow seed 1 first completed every nominal motion at **861.52 s**.
The last save retained coverage and reduced mean MPJPE from 21.43 to
20.12 mm and horizontal root error from 7.17 to 5.66 cm. Of 129,514
motions, 81,174 had lower MPJPE and 48,340 had higher MPJPE at the
last save. This [paired change](comparison/conditions.json) describes
one training seed.

In seed 2, MimicNow completed all nominal motions under both recipes.
The [paired replays](../g1_recipe_pairs_v1/#mimicnow-on-bones-129k)
show that extending the budget reduced mean nominal error by 1.03 mm.
With delay, Budget30 recovered 26 motions and lost 32. In seed 3,
it recovered 36 and lost 11. That seed passed all 512 development
motions in all conditions but lost three nominal motions on the
full library. See the [three-seed analysis](../g1_recipe_pairs_v1/#mimicnow-across-three-seeds)
for motions that consistently benefit from the longer training budget.

PartyMimic had the lowest mean nominal error of these four final
policies in seed 1. It missed 217 motions. The [recipe comparison](../g1_recipe_pairs_v1/#partymimic-on-bones-129k)
shows that longer training improved the mean error on shared successes
even as the number of nominal failures increased.
In seed 2, the same budget extension improved both measures. It
recovered 218 nominal failures and introduced 59. Seed 3 recovered
118 and introduced 115. All three seeds tracked the shared nominal
successes more closely on average. Only 19.3% of the motions completed
by all six policies improved at every seed. See the
[per-motion breakdown](../g1_recipe_pairs_v1/#how-often-does-the-direction-of-change-repeat).

NablaMimic seed 1 completed 128,222 nominal motions, or 99.0024%.
The last save met the 99% target with three failures to spare. Earlier
coverage is unresolved. It cannot enter the zero-failure frontier.
Delay lost 1,830 nominal successes and recovered 490 nominal failures.
Randomization lost 1,525 and recovered 484.

NablaMimic seed 2 completed 127,601 nominal motions (98.5229%).
This final save missed the 99% target. Earlier saves could still
have reached it. Delay lost 2,353 nominal successes and recovered
633 failures. Randomization lost 1,830 and recovered 632.

NablaMimic seed 3 completed 126,867 nominal motions (97.9562%).
Delay lost 2,589 nominal successes and recovered 534 failures.
Randomization lost 1,928 and recovered 637. Across all three seeds
4,096 distinct motions failed at least once under nominal control.
Of these, 2,801 failed once, 834 twice and 461 at every seed.
All 65 shards were available during training. In the [shard-order
analysis](../../docs/nabla-access.md#budget30-results), early access
corresponded to 0.043–0.106 percentage points fewer nominal failures
on average across the two directions of each seed pair. The direction
of the difference reversed when the seeds exchanged roles.

The [same 576 motions](../../docs/nabla.md#results-on-earlier-saves)
ruled out 99.9% coverage at all 131 earlier NablaMimic saves. Each
save failed at least 349 of them, more than the 129 allowed. Together
with the three final policies this settles the 99.9%, 99.99% and
100% targets for all 134 Budget30 saves. The 99% target allows
1,295 failures and requires separate evidence.

### Common successes

All four seed 1 policies completed the same **125,113 motions** under
all three conditions. PartyMimic tracked the relative positions most
closely on this set. XMimic had the smallest horizontal root error.
Using the same motions makes the errors comparable, but excludes the
motions on which these policies differ in coverage.

| Method | Nominal local MPJPE, mm | Nominal root XY error, cm |
|---|---:|---:|
| XMimic | 12.44 | 3.17 |
| MimicNow | 19.75 | 5.47 |
| PartyMimic | 12.06 | 14.53 |
| NablaMimic | 24.83 | 12.97 |

Across the **12 final policies** in the [current report](comparison/conditions.json),
**118,824 motions** passed every policy under all three conditions.
These are the medians of three seed means on that fixed set. The
controller P99 column gives the median of the three pinned measurements.

| Method | Nominal local MPJPE, mm | Nominal root XY error, cm | Controller P99, ms |
|---|---:|---:|---:|
| XMimic | 11.75 | 2.96 | 4.446 |
| MimicNow | 18.84 | 5.04 | 2.383 |
| PartyMimic | 11.15 | 13.28 | 2.180 |
| NablaMimic | 23.73 | 11.97 | 2.191 |

PartyMimic had the lowest median pose error. XMimic had the lowest
median root error and was the only tracker to complete every nominal
motion at all three seeds. MimicNow had fewer delayed and randomized
failures than XMimic in seeds 1 and 3.

Both XMimic and MimicNow completed the library at an earlier save in
each seed. The [speedrun](comparison/speedrun.csv) records those first
passes. The [frontier](comparison/pareto.json) also needs timing and
stress tests for the same policy, so those nominal replays alone cannot
add an early policy to it.
The controller P99 uses trial A of the [two-core study](../cpu_replay_v1/#repeat-a-50-hz-controller-on-two-physical-cores)
for every policy. The manifest preserves both trials, even when the
second one is slower.

The [official-to-Budget30 comparison](../g1_recipe_pairs_v1/) counts
which successes were lost and recovered, and how often tracking error
increased even when the mean fell.

### Two methods at the same budget

The [MimicNow and XMimic pair](comparison/conditions.json) shares
129,511 nominal successes across both methods and all three seeds.
XMimic had lower local MPJPE and lower horizontal root error on 78,843
of them (60.9%) in every seed. Both errors favored MimicNow on 887.
Other motions include trade-offs, ties and changes of direction between
seeds. Small differences count. On the same sample, the median of the
three nominal mean errors was 12.81 mm and 3.30 cm for XMimic, compared
with 19.77 mm and 5.43 cm for MimicNow.

Under a 20 ms delay, 129,437 motions passed all six policies. Of the
other 77 motions, 44 failed at least once for MimicNow alone, 25 for
XMimic alone and eight for both. Use the
[method comparison](../../docs/results.md#compare-two-methods-on-six-final-policies)
to inspect the trade-offs under each condition.

### What did MimicNow gain after full coverage?

The first certified full pass took **750.84 s** at the median. In
seed 2 the previous save missed six motions. In seed 3 the last
save missed three even though the first pass had completed all
129,514. The [batch checks](../cpu_replay_v1/#did-each-early-exclusion-before-a-bones-pass-hold-up)
found a failure again at each earlier save originally excluded
on a subset.

| Seed | First pass, s | Extra training, s | Last failed | First → last MPJPE, mm | First → last root, cm | Lower MPJPE | Higher MPJPE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 861.52 | 932.32 | 0 | 21.43 → 20.12 | 7.17 → 5.66 | 81,171 | 48,340 |
| 2 | 750.84 | 1,042.05 | 0 | 22.65 → 19.77 | 7.76 → 5.42 | 106,365 | 23,146 |
| 3 | 750.51 | 1,042.01 | 3 | 20.88 → 19.62 | 8.20 → 5.43 | 80,493 | 49,018 |

The last-save failure column uses the full library. All errors
and direction counts use the **129,511 motions** completed by all
six policies. The per-seed comparison above for seed 1 includes
three additional motions that the last policy of seed 3 failed.

On this common set, mean local MPJPE fell from 21.65 to 19.83 mm
(8.4%). Horizontal root error fell from 7.71 to 5.51 cm (28.6%).
Local MPJPE fell in every seed on 45,089 motions and rose in every
seed on 5,348.

| Minimum change in each seed | Lower in all three | Higher in all three |
|---|---:|---:|
| 1 mm | 22,628 | 1,321 |
| 2 mm | 10,914 | 308 |
| 5 mm | 3,016 | 23 |

Use the [paired saves](../g1_curves_v1/nominal/mn-bones-covered.json)
or choose MimicNow in [Training gains](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/gains).
The first pass identifies a saved policy. These comparisons give no
coverage guarantee for every save between the two endpoints.
The [follow-up on the three lost motions](../../docs/after-coverage.md#what-happened-at-the-end-of-mimicnow-seed-3)
found one that recovered twice before failing at the last save.
All three passed at the same save numbers in the other two seeds.

### What did XMimic gain after full coverage?

Across three seeds, the median time of the first save that completed
every BONES motion was **87.70 seconds**. In seed 3 the save at 61.07
seconds missed just one motion, despite passing all 403 regression
clips. Its next save finished the full library. The [speedrun
table](comparison/speedrun.csv) keeps 99.99% and 100% separate.

| Seed | First 99.99% | First 100% | Update at 100% | Time since prior save |
|---|---:|---:|---:|---:|
| 1 | 61.11 s | 61.11 s | 1,200 | 30.24 s |
| 2 | 61.65 s | 112.98 s | 2,400 | 25.45 s |
| 3 | 61.07 s | 87.70 s | 1,800 | 26.63 s |

BONES permits 12 failures at 99.99%. The first save in each seed
had at least 16, 15 and 16 failures respectively. In seed 2,
the complete replay of update 1,200 found exactly one failure.
Update 1,800 had at least two. The [additional screening
round](../cpu_replay_v1/#can-a-larger-screen-rule-out-9999) ruled out
99.99% on both first saves that were still in contention. A first
passing time names a durable checkpoint. It cannot locate convergence
between saves.

The three last policies kept nominal coverage. Relative to the first
certified pass, mean local MPJPE fell by **17.0%, 17.2% and 16.4%**
in seeds 1, 2 and 3. Between 93.7% and 94.5% of motions improved in
each seed. All three distributions still have a positive 95th percentile
of the error change.

| Seed | First → last save, s | Local MPJPE, mm | Root XY, cm | New failures |
|---|---:|---:|---:|---:|
| 1 | 61.11 → 1,793.75 | 15.44 → 12.81 | 5.11 → 3.30 | 0 |
| 2 | 112.98 → 1,786.99 | 15.32 → 12.68 | 4.72 → 3.33 | 0 |
| 3 | 87.70 → 1,797.21 | 15.37 → 12.85 | 4.85 → 3.30 | 0 |

| Seed | Extra seconds | Motions with lower MPJPE | Higher MPJPE | Median change, mm | P95 change, mm |
|---|---:|---:|---:|---:|---:|
| 1 | 1,732.64 | 121,313 | 8,201 | −2.30 | +0.20 |
| 2 | 1,674.00 | 122,410 | 7,104 | −2.37 | +0.08 |
| 3 | 1,709.51 | 121,771 | 7,743 | −2.25 | +0.15 |

Did the same motions improve across seeds? Of the 129,514 motions,
**111,606 (86.17%)** had lower MPJPE at the last save in all three
seeds. Another 13,677 improved in two seeds and 3,322 in one.
The remaining **909 (0.70%)** had higher MPJPE in every seed.
There were no ties. These [matched counts](../g1_curves_v1/nominal/xm-bones-covered.json)
include even very small changes. They describe the direction of
change on this library, without a threshold for practical importance.

How large were these changes? At a 1 mm minimum, **81,285 motions**
improved in every seed and 302 regressed in all three. At 5 mm the
counts fall to 3,035 and 36. The thresholds overlap. A motion must
meet the selected minimum in **each** run before it counts.

| Minimum change per seed | Lower MPJPE in all three | Higher MPJPE in all three |
|---|---:|---:|
| Any difference | 111,606 | 909 |
| 1 mm | 81,285 | 302 |
| 2 mm | 42,671 | 149 |
| 5 mm | 3,035 | 36 |

In [Training gains](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/gains),
select a minimum change to compare the same six policies. The individual
seed views show all changes, including those below 1 mm.

Of the 36 motions with higher error by at least 5 mm, **23** also
met that threshold against the Official policy at every seed.
See the [nine-policy check](../../docs/after-coverage.md#which-changes-persisted-against-both-references)
for the overlap with root drift and the breakdown by starting height.

Each [paired result](comparison/conditions.json) uses the same 129,514
motions at two saves of one training run. Changes subtract the first
error from the last for each motion. These early policies have no
stress or latency measurements in this report. The [analysis
plan](../../docs/after-coverage.md) excludes incomplete certificates.
Open [Speedrun](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/speed)
at 100% to inspect each pair.

### What if all three runs stop at update 1,200?

The second timed save reached 99.99% in each run after **61.07–61.65
seconds**. Training to the last eligible save recovered two different
motions, one each in seeds 2 and 3, and lost none. All six policies
completed the same 129,512 other motions. On that set, the arithmetic
mean across seeds fell from **15.68 to 12.78 mm** for local MPJPE
(18.5%) and from **5.25 to 3.31 cm** for horizontal root error (37.0%).

| Seed | Failures at 1,200 → last | MPJPE, mm | Root XY, cm |
|---|---:|---:|---:|
| 1 | 0 → 0 | 15.44 → 12.81 | 5.11 → 3.30 |
| 2 | 1 → 0 | 15.84 → 12.68 | 5.30 → 3.33 |
| 3 | 1 → 0 | 15.77 → 12.85 | 5.35 → 3.30 |

This [fixed-update comparison](../g1_curves_v1/nominal/xm-bones-update1200.json)
uses the earliest update with a complete nominal replay at all three
seeds when we checked 99.99% coverage. It is retrospective. Choosing
the first perfect save instead changes two starting policies and the
set of shared completions. In [Training gains](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/gains),
select **Save 2 → Last save** to compare the common update.

### How often did both methods improve on the same motion?

From the first certified pass to the last save, local MPJPE fell
by at least 1 mm in every seed for both trackers on **16,280 of
87,631 motions** meeting this criterion for either tracker. Of the
129,511 motions completed by all twelve policies, 65,003 met it only
for XMimic and 6,348 only for MimicNow. At 5 mm, XMimic improved on
3,033 motions and MimicNow on 3,016. Just 565 were the same motions.
Of those, 458 began with the reference pelvis below 0.55 m. The
[grouped comparison](../../docs/gain-strata.md) accounts for the
large differences between starting heights and motion durations.

See [Gains across trackers](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/sharedGains)
for the matched errors and the [two-reference comparison](../../docs/after-coverage.md#how-sensitive-are-the-mimicnow-gains-to-the-earlier-policy)
for the sensitivity of the MimicNow results to the starting policy.

### Does XMimic qualify against MimicNow?

**Yes, under the BONES Budget30 protocol.** XMimic finished every nominal
motion in each seed and cleared every latency and regression check.
Its MPJPE fell by 34.5–36.3% and its foot slide by 16.0–17.9% in the
three same-seed comparisons. Both changes exceed the required improvement
in each seed. The table uses the two policies' shared successes within
each seed. For foot slide we further require contact in both replays.

| Seed | Both passed | Both with contact | MimicNow MPJPE mm | XMimic MPJPE mm | MimicNow slide cm/s | XMimic slide cm/s |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 129,514 | 128,733 | 20.12 | 12.81 | 1.891 | 1.559 |
| 2 | 129,514 | 128,638 | 19.77 | 12.68 | 1.839 | 1.545 |
| 3 | 129,511 | 128,759 | 19.62 | 12.85 | 1.905 | 1.564 |

XMimic also passed the training speed criterion in all three seeds.
It first completed all 129,514 motions **800.41, 637.86 and 662.81 s**
earlier. Each gap exceeded both 10% of the MimicNow time and the
larger save interval in the pair. The medians were 87.70 s for
XMimic and 750.84 s for MimicNow, a ratio of 8.56. These times
measure training through the saved policy, excluding CPU replay.

MimicNow had lower P99 on all three seeds and fewer failures under
each perturbation on seeds 1 and 3. XMimic's largest increase was
eight failures on 129,514 motions, within the protocol's 0.5 percentage
point margin. The reverse comparison fails the zero-failure requirement
because MimicNow missed three nominal motions on seed 3. This result
does not determine which controller is best for a tighter latency
or perturbation budget. Inspect [both directions](../../docs/results.md#check-a-recommendation-in-either-direction)
and the [timing measurements](../cpu_replay_v1/).

### Does XMimic qualify against PartyMimic?

**No.** On the motions completed by both policies at each seed,
XMimic's 95th percentile of local MPJPE was higher by 13.67%, 13.41%
and 14.67%. That was the only regression beyond the limits in each
seed. The [paired results](comparison/paired.json) retain the coverage
and stress improvements. See the [P95 breakdown](../../docs/pose-tail.md)
for the matched populations and values in millimeters.

Among the 129,124 motions completed by all six policies, only XMimic
exceeded the reference in at least two seeds on 3,123 motions. Of
these, 2,146 started below 0.75 m. See [repeated errors by height and duration](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/robust/poseTail)
or [read the counts](../../docs/pose-tail.md#results). This check
excludes falls and has no effect on the recommendation.

In a [sensitivity check](../../docs/pose-target.md#results), reducing
XMimic's local error by 5 mm on all starts below 0.75 m would bring
P95 within the limit in every seed. [Try other reductions](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/robust/poseTarget)
on those same shared completions. These changes are hypothetical.

### Does XMimic qualify against NablaMimic?

**Yes, on BONES Budget30.** The [paired decision](comparison/conditions.json)
checks the same motions within each seed, so the comparison includes
more motions than the all-policy table above. XMimic reduced nominal
failure counts, delay failures, randomized failures, MPJPE and foot
slide at every seed. No regression crossed a protocol limit. NablaMimic
had a lower controller P99 at every seed. The time budget includes
training and saving. It does not set an identical number of updates.

| Seed | Both completed | MPJPE decrease | Both had contact | Foot slide decrease |
|---|---:|---:|---:|---:|
| 1 | 128,222 | 50.1% | 127,399 | 13.7% |
| 2 | 127,601 | 53.1% | 126,716 | 19.8% |
| 3 | 126,867 | 50.8% | 126,395 | 21.2% |

## Which failures would a fixed delay test miss?

For each final policy, keep the motions it completed under nominal
control. Replay each of those motions under 20 ms delay and again
under randomized dynamics (DR). The first five counts pool pairs
of policies and motions across seeds 1–3. **Missed** is DR only
divided by all new DR failures, including those found by both tests.

| Tracker | Eligible pairs | Delay only | Both | DR only | Neither | Missed | DR only by seed | Motions missed at ≥2 seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XMimic | 388,542 | 44 | 3 | 15 | 388,480 | 83.3% | 6 / 3 / 6 | 4 / 5 |
| MimicNow | 388,539 | 59 | 1 | 13 | 388,466 | 92.9% | 3 / 5 / 5 | 0 / 0 |
| PartyMimic | 388,049 | 227 | 70 | 177 | 387,575 | 71.7% | 61 / 48 / 68 | 19 / 20 |
| NablaMimic | 382,690 | 4,727 | 2,045 | 3,238 | 372,680 | 61.3% | 1,023 / 1,103 / 1,112 | 392 / 559 |

The last column counts distinct motions that passed nominal control
in all three seeds. Its denominator counts those that failed DR in
at least two seeds. Its numerator counts those that also failed
the fixed delay test in fewer than two seeds.

For XMimic, delay caught only three of the 18 new DR failures. In
the reverse direction, DR caught three of 47 new delay failures.
Even with a two-seed rule, four of five repeatedly lost motions
under DR did not meet the same threshold under delay.

MimicNow has the highest fraction missed but just 14 new DR failures.
None occurred in two seeds on the three-seed nominal intersection,
so its last column has no eligible denominator. PartyMimic and
NablaMimic have much larger counts. Delay missed 19 of 20 and
392 of 559 repeatedly lost motions respectively. A single stress
condition misses failures for all four trackers.

See the [paired outcomes](comparison/conditions.json),
[analysis plan](../../docs/stress-overlap.md) and
[interactive counts](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/robust/stress).
DR changes gains, friction and delay together, so this comparison
cannot identify which change caused a failure.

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
