# BONES-129K official results

Use the [explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html) to switch between calibration
and comparison, filter by seed and inspect each policy. These results
use one H100 per run and the full 129,514-motion library. Training ends
at each method's official stopping point or the 1,800-second cap.
Each ranked policy has independent CPU MuJoCo evidence for nominal,
20 ms command delay and randomized dynamics, plus a single-core latency trace.

| Cohort | Checkpoint and screening data | Run provenance | Matched outcomes |
|---|---|---|---|
| Seed 0 | [Calibration](calibration.json) | [Manifest](calibration/dataset_manifest.json) | [Pairs](calibration/paired.json) |
| Seeds under comparison | [Results](comparison.json) | [Manifest](comparison/dataset_manifest.json) | [Pairs](comparison/paired.json) |

The [fixed-budget CSV](comparison/fixed_budget.csv) records the last eligible
save. The [speedrun CSV](comparison/speedrun.csv) distinguishes the first
certified pass from an observed pass with earlier checkpoints still unresolved.
The [frontier](comparison/pareto.json) requires complete nominal coverage.
PartyMimic is the reference for the paired improvement checks. Each pair
uses the motions completed by both policies for its error comparison.
This comparison includes **12 final policies** from the formal seeds.
The [replay inventory](comparison-replays.json) records the private inputs
for all twelve. See [how to verify the snapshots](../compute_v1/#can-we-still-rebuild-the-cpu-results).

## Three-seed results

Each row requires all three formal seeds. Save time, local joint
position error and horizontal root drift are medians. The failure counts
are shown individually. Errors use the same **118,260 motions** completed
by every policy in the comparison in all three conditions. Failure
counts use all 129,514 motions.

| Method | Final save, s | Nominal failures, seeds 1 / 2 / 3 | Local MPJPE, mm | Root drift, cm |
|---|---:|---:|---:|---:|
| XMimic | 62.50 | 0 / 1 / 1 | 14.62 | 4.71 |
| MimicNow | 893.19 | 3 / 0 / 1 | 20.37 | 6.02 |
| PartyMimic | 1,506.93 | 131 / 267 / 171 | 11.49 | 13.66 |
| NablaMimic | 1,764.72 | 1,819 / 2,486 / 2,248 | 24.96 | 12.92 |

XMimic reached full nominal coverage fastest. PartyMimic had the
smallest local joint position errors on shared successes. Against
PartyMimic, XMimic and MimicNow reduced failures in every paired seed
and exceeded the regression limits for mean and P95 MPJPE in every
paired seed. No tracker finished every nominal motion at all three
final saves. None qualifies for a three-seed recommendation against
any other tracker under the [published rules](../../docs/protocol.md#ranking-and-recommendation).
The official stopping points differ. Use the separate Budget30 runs
to study what happens if each trainer uses the full 1,800 s.

Among 129,071 motions that all six XMimic and PartyMimic policies
completed, 6,132 exceeded the paired PartyMimic P95 for XMimic
alone in at least one seed. Of those, 4,309 repeated in another seed
(70.3%). See the [interactive breakdown](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/official/comparison/robust/poseTail)
and the [fixed 25 mm check](../../docs/pose-tail.md#results).

For starts below 0.75 m, even taking the smaller error of the pair
on each motion would meet the P95 limit in just one seed. See the
[sensitivity study](../../docs/pose-target.md#results) or
[change the assumptions](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/official/comparison/robust/poseTarget).

In seed 1, XMimic first completed the entire library at 52.11 seconds.
Its final checkpoint reached 100% nominal coverage, including 131 clips
that PartyMimic failed. On the 129,383 motions both completed, local MPJPE
was 15.46 mm for XMimic and 12.99 mm for PartyMimic. That increase exceeded
the [predeclared regression limit](../../configs/protocols/boneseed_g1_h100_v1.yaml).
Full coverage and accuracy measure different properties.

In seed 2, MimicNow first completed the library at 893.25 seconds.
XMimic failed one motion after passing all 512 development clips.
Both policies recovered all 267 motions missed by PartyMimic. The one
XMimic failure was a motion that PartyMimic completed. On the 129,246
motions they both completed, XMimic reduced mean root drift from 15.48
to 5.33 cm while local MPJPE increased from 12.62 to 15.73 mm.

In seed 3, XMimic completed every motion at 51.23 s. Its final save at
63.16 s failed one motion. A speedrun record belongs to a particular
checkpoint. A later save can lose that coverage. XMimic seed 1 and
MimicNow seed 2 are the two final saves with full nominal coverage.

## NablaMimic

The last saves reached 3,000, 2,750 and 2,750 updates after 1,779.20,
1,723.85 and 1,764.72 s. Each policy had access to a different 16 of
65 shards (32,000 motions). All three policies ran on all 129,514
motions in each condition. MPJPE columns give the median of three
per-policy means. The first includes the executed part of each failure.

| Condition | Failures, seeds 1 / 2 / 3 | Full-library local MPJPE, mm | On the common set, mm |
|---|---:|---:|---:|
| Nominal | 1,819 / 2,486 / 2,248 | 28.02 | 24.96 |
| 20 ms delay | 3,781 / 4,339 / 3,795 | 30.75 | 27.15 |
| Randomized | 3,169 / 3,795 / 3,393 | 30.02 | 26.53 |

None of the 34 saved policies reached 99.9% nominal coverage. The
[earlier checks](../../docs/nabla.md#can-any-earlier-policy-reach-999-on-bones)
found at least 358 failures at each earlier save. The three complete
final replays also missed 99%. The 99% target remains unresolved for
the earlier saves.

On the nominal motions completed by both policies within each seed,
XMimic reduced local MPJPE by 41.8–45.3% relative to NablaMimic. On
motions with shared foot contacts it reduced foot slide by 14.9–20.5%.
XMimic still failed one motion in each of seeds 2 and 3. The
[Budget30 decision](../budget30_g1_v1/#does-xmimic-qualify-against-nablamimic)
uses a separate set of training runs.

In the [shard study](../../docs/nabla-access.md#official-results),
averaging both directions of each pair gave 0.086–0.114 percentage
points fewer nominal failures with access. Each pair reversed direction
between subsets. Different upstream revisions and exchange schedules
also prevent isolating the effect of time across recipes.

## Earlier passes on the frontier

The [frontier](comparison/pareto.json) contains four non-dominated
policies from 14 complete three-condition replays across 12 trainings.
Each of the following policies finished all 129,514 nominal motions.
All four have their own single-core latency traces. The fixed-budget
table and paired recommendations use only the final eligible save.

| Method | Seed | Save, s | MPJPE, mm | Root drift, cm | Delay failures | Randomization failures | P99, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| XMimic | 3 | 51.23 | 16.38 | 6.00 | 85 | 21 | 5.260 |
| XMimic | 1 | 52.11 | 16.02 | 5.46 | 28 | 23 | 5.130 |
| XMimic | 1 | 61.64 | 15.49 | 5.19 | 56 | 23 | 6.114 |
| MimicNow | 2 | 893.25 | 20.80 | 6.79 | 26 | 9 | 3.335 |

In seed 1, another 9.53 seconds of XMimic training reduced position error
and doubled failures with delay. In seed 3, the final save cut delay
failures to 66 but failed one nominal motion and left the frontier.
The [manifest](comparison/dataset_manifest.json) links each early
pass to its own weight and policy hashes.

The two earlier saves and the first of two independent measurements for
each final save used the same pinned CPU. The [isolation checks](../../docs/queue.md#keep-latency-measurements-isolated)
covered both SMT siblings. Each trial used the same 32 motions and
9,413 calls. No call reached the 20 ms control period. On seed 1 the
longest took 11.795 ms, other CPU activity was 3.33% and the thread
spent 3.76% of replay time off CPU. For seed 3 the corresponding
measurements were 10.562 ms, 1.35% and 0.39%. The table reports the first
guarded measurement for each final save. The [second measurements](../cpu_replay_v1/latency-bones-official.json)
used a different CPU and reversed run order. Host load varied. Differences
between these trials cannot isolate a policy-speed effect or establish
a worst-case latency bound.

The [XMimic checkpoint history](../g1_curves_v1/#xmimic-official-on-bones-129k)
includes both of these saves. Use **See this save in checkpoint history**
in the explorer to keep the selected seed and condition while inspecting
the 512-motion development sample.

Select either earlier save in **Pareto frontier** and change the
condition in the inspector. The [paired changes](comparison/conditions.json)
compare that save with the final policy from the same run. A loss is a
motion the earlier save completed and the final one failed. The last
column measures local error on the motions both completed.

| XMimic seed | Condition | Lost | Recovered | Shared | Earlier → final MPJPE, mm |
|---|---|---:|---:|---:|---:|
| 1 | Nominal | 0 | 0 | 129,514 | 16.02 → 15.49 |
| 1 | 20 ms delay | 47 | 19 | 129,439 | 18.17 → 17.82 |
| 1 | Randomized | 11 | 11 | 129,480 | 17.59 → 17.16 |
| 3 | Nominal | 1 | 0 | 129,513 | 16.38 → 15.81 |
| 3 | 20 ms delay | 43 | 62 | 129,386 | 18.65 → 18.45 |
| 3 | Randomized | 19 | 15 | 129,474 | 17.81 → 17.33 |

Both later policies improved accuracy on shared successes in all three
conditions. In seed 1, both saves failed exactly 23 motions under
randomization. Eleven failures persisted only at the earlier save
and eleven appeared only at the later one.

For seed 1, nominal local MPJPE fell on 100,134 motions and rose on
29,380. The median change was −0.48 mm and the P95 change was +0.79 mm.
For seed 3, the corresponding counts were 98,745 and 30,768 on shared
successes, with a median of −0.58 mm and P95 of +1.00 mm. The
[per-run comparison](comparison/conditions.json) counts the lost
motion separately.

## What changed under delay?

The [paired conditions](comparison/conditions.json) report links each
nominal rollout to its delayed and randomized counterparts. PartyMimic
seed 1 failed 131 motions without delay and 130 with delay. Looking at
the individual outcomes reveals that 82 successes turned into failures
and 83 failures turned into successes. In seed 2, 75 successes were lost
and 190 failures recovered. The smaller total with delay does not imply
that delay helps on every motion.

For PartyMimic seed 3, delay changed the outcome on 211 motions, with
106 losses and 105 recoveries. The net failure count rose by just one.
The **Robustness** panel compares error on the shared set above.
For XMimic seed 1, mean local MPJPE on this set rose from 14.28 to
16.46 mm under delay. The membership of this set can change when more
policies are included. The full-library table retains every motion.

## Which failures would a fixed delay test miss?

For each final policy, keep the motions it completed under nominal
control. Replay each of those motions under 20 ms delay and again
under randomized dynamics (DR). The first five counts pool pairs
of policies and motions across seeds 1–3. **Missed** is DR only
divided by all new DR failures, including those found by both tests.

| Tracker | Eligible pairs | Delay only | Both | DR only | Neither | Missed | DR only by seed | Motions missed at ≥2 seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XMimic | 388,540 | 145 | 12 | 53 | 388,330 | 81.5% | 19 / 16 / 18 | 7 / 7 |
| MimicNow | 388,538 | 88 | 11 | 42 | 388,397 | 79.2% | 27 / 6 / 9 | 4 / 4 |
| PartyMimic | 387,973 | 206 | 57 | 177 | 387,533 | 75.6% | 59 / 58 / 60 | 8 / 8 |
| NablaMimic | 381,989 | 4,859 | 2,332 | 3,463 | 371,335 | 59.8% | 1,234 / 1,168 / 1,061 | 414 / 623 |

The last column counts distinct motions that passed nominal control
in all three seeds. Its denominator counts those that failed DR in
at least two seeds. Its numerator counts those that also failed
the fixed delay test in fewer than two seeds.

For XMimic, the delay test caught only 12 of 65 new DR failures.
Conversely, DR caught only 12 of 157 new delay failures. At the
two-seed threshold, none of XMimic's seven repeated DR failures
also met the delay threshold. Both tests find distinct failures.
A high missed fraction alone says little about absolute risk. For
example, the delay test missed a smaller fraction of NablaMimic's
new DR failures, yet the count was 3,463 pairs.

See the [paired outcomes](comparison/conditions.json),
[analysis plan](../../docs/stress-overlap.md) and
[interactive counts](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/official/comparison/robust/stress).
DR changes gains, friction and delay together, so this comparison
cannot identify which change caused a failure.

## When do pose and root accuracy disagree?

Under nominal control, all three PartyMimic and all three XMimic
policies finished the same 129,071 motions. At least one PartyMimic
seed failed on 441 other motions. An XMimic seed failed on two.
None of these failures overlapped between methods.

For each shared success, compare the errors within the same seed.
In **58,469 motions (45.3%)** PartyMimic had lower local MPJPE while
XMimic had lower horizontal root error at all three seeds. The reverse
occurred on 129 motions. Both measurements favored PartyMimic on
19,922 motions and XMimic on 4,363. On the rest, at least one metric
changed direction or tied. The [pair table](comparison/conditions.json)
also covers delay and randomized dynamics.

On those same nominal successes, the median of the three mean local
errors was 12.75 mm for PartyMimic and 15.66 mm for XMimic. The root
errors were 15.41 cm and 5.31 cm. Each pair has its own sample, so
these values differ from the all-method table. See the
[reading guide](../../docs/results.md#compare-two-methods-on-six-final-policies).

## Do failures repeat across seeds?

Each row counts distinct motions out of 129,514 under one condition.
For example, PartyMimic had 569 nominal failures over three runs. They
affected 441 motions, with 329 failing once, 96 twice and 16 every time.
Under randomized dynamics, XMimic had three motions that failed in all
three runs, even though none failed in all three nominal runs.

| Method | Condition | Failed once | Failed twice | Failed three times | Passed all three | Median / P95 range, mm |
|---|---|---:|---:|---:|---:|---:|
| XMimic | Nominal | 2 | 0 | 0 | 129,512 | 1.52 / 4.43 |
| MimicNow | Nominal | 4 | 0 | 0 | 129,510 | 2.94 / 7.71 |
| PartyMimic | Nominal | 329 | 96 | 16 | 129,073 | 1.18 / 4.21 |
| NablaMimic | Nominal | 2,846 | 1,135 | 479 | 125,054 | 4.97 / 15.86 |
| XMimic | 20 ms delay | 130 | 14 | 0 | 129,370 | 1.65 / 5.39 |
| MimicNow | 20 ms delay | 77 | 11 | 1 | 129,425 | 3.00 / 8.57 |
| PartyMimic | 20 ms delay | 299 | 58 | 13 | 129,144 | 1.24 / 4.60 |
| NablaMimic | 20 ms delay | 5,572 | 1,958 | 809 | 121,175 | 5.35 / 18.23 |
| XMimic | Randomized | 48 | 4 | 3 | 129,459 | 1.64 / 5.00 |
| MimicNow | Randomized | 45 | 4 | 0 | 129,465 | 2.99 / 8.10 |
| PartyMimic | Randomized | 292 | 55 | 14 | 129,153 | 1.25 / 4.39 |
| NablaMimic | Randomized | 4,806 | 1,649 | 751 | 122,308 | 5.18 / 17.19 |

For motions that passed all three seeds in a row, the range is the
largest local MPJPE minus the smallest. The percentiles measure variation
among successful replays. A policy can have a narrow range and many
failures. The [counts by seed combination](comparison/conditions.json)
feed the **Robustness** panel of the [explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html).
See [how to read these counts](../../docs/results.md#check-whether-failures-repeat-across-seeds).

## Rebuild the explorer from aggregates

Run this Bash command from the repository root after installing the CPU
dependencies. The paired and provenance files are loaded from the directory
next to each JSON file. Raw policies and motion data are unnecessary.

```bash
.venv/bin/mplay dashboard benchmarks/official_g1_v1/{comparison,calibration}.json \
  --nabla-access benchmarks/g1_nabla_access_v1/official.json \
  --scaling benchmarks/scaling_g1_v1/summary.json \
  --cohorts benchmarks/scaling_g1_v1/cohorts/*.json \
  --diagnostics benchmarks/g1_dev_v1/{bones129k,full323k}.json \
  --out runs/official-results.html
```

See [publication and verification](../../docs/results.md) to produce an
independent release from authorized training and replay artifacts.
