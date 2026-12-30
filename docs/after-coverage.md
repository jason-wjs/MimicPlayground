# What changes after the first complete pass?

A tracker may finish the whole training library well before the end
of a run. Is it worth using the remaining training time? Compare the
first saved policy **certified at 100% nominal coverage** with the
last eligible save of the same run. The experiment holds the method,
recipe, training seed, evaluator and library fixed. It does not compare
the timing of two runs or infer what happened between saves.

## What qualifies

Use all runs with a distinct earlier certified pass in the selected
report. The primary follow-up is BONES-129K Budget30. Show the Official
recipe separately because it has a different stopping rule and save
intervals. This analysis was specified after reviewing the Official
frontier, the final scores, and the first Budget30 certificate for
XMimic seed 1, before examining its per-motion changes.

The first passing time must be resolved. A perfect replay with untested
earlier candidates only gives an upper bound. A failure on a subset
can rule out an earlier save. A subset cannot establish a pass.
If the first pass is the final save there is no further training to
measure. Include each eligible run once, even when the last policy
lost coverage or the first policy has no latency measurement.

## Measurements

1. Use the full nominal CPU MuJoCo replay of both policies. Prefer
   the nominal component of a complete three-condition replay when
   present. Align the two replays by motion ID. Check the timed saves,
   exports, library, evaluator and per-motion durations.
2. Report the difference between the observer timestamps. This is
   additional wall time between durable saves. It includes checkpoint
   work. It excludes CPU evaluation time.
3. Count motions lost by the last save against the entire library.
   The first policy completed every motion, so recovery is impossible.
4. Restrict error changes to the motions completed by both policies.
   Report each policy's mean local MPJPE and horizontal root error,
   weighting each motion equally. For each motion subtract the first
   MPJPE from the last. Report the median, 95th percentile and counts
   below, equal to and above zero, without rounding the inputs.
5. Show each seed separately. Report a method-level pattern only
   when all three formal seeds have eligible pairs. A distribution
   across repeated clips describes this library. It is not a confidence
   interval over new recordings.

Small numerical changes count in either direction. A positive tail
can coexist with a lower mean. Read the error magnitudes and lost
motions together. The first-pass selection depends on performance,
and many aspects of training evolve with time. These observations
cannot isolate a cause. A nominal comparison alone grants neither
a robustness score nor a place on the Pareto frontier.

## Reproduce from the original run

Keep the original checkpoint ledger, weights, exports and CPU evidence
for the first pass, earlier exclusions and final save. Build a report
in a fresh directory. The same command accepts several runs belonging
to the same benchmark cohort.

```bash
mkdir -p runs/reports
.venv/bin/mplay report "$RUN" --paired-conditions \
  --out runs/reports/coverage > runs/reports/coverage.json
```

The report records each earlier certified policy, save time, nominal
means and replay stage in `dataset_manifest.json` under `first_passes`.
The matching `after_coverage` entries in `conditions.json` use the
run name as the key. The two fields are absent when no run qualifies.
Reports from earlier versions can lack both fields.

The first-pass replay supplies each motion's planned number of steps.
The last replay must agree on that duration, including progress at any
early termination. The public comparison includes no per-motion IDs.
The loader checks that each first-pass time agrees with the speedrun.
When the same policy also appears on the frontier it cross-checks the
policy and checkpoint digests and the separately calculated paired
errors and counts.

## Follow-up on the 99.99% milestone

Can late failures identify additional nominal failures at early saves
that already missed perfect coverage? This check was specified after
the final scores became available. It is separate from the 100% analysis
above. On BONES, 99.99% allows 12 failures.

Select the four XMimic Budget30 saves whose original regression checks
found between one and 12 failures before the first candidate for perfect
coverage. They are update 600 at seeds 1 and 3 and updates 1,200 and
1,800 at seed 2. Update 600 at seed 2 already had 15 known failures.

Use the 18 final policies from XMimic, MimicNow and PartyMimic at all
formal seeds under both recipes plus the two earlier XMimic Official
frontier policies. [Nominate](queue.md#use-failures-found-during-an-ongoing-full-replay)
up to 4,096 motions failed under any condition, one vote per policy.
Replay this single list under nominal control at each of the four
early saves. Report costs, failures and which saves the new list
rules out at 99.99%. Use the largest individual count because the
subsets can overlap. No subset can prove a pass or change a certified
100% result in this selection.

The [screening audit](../benchmarks/cpu_replay_v1/#can-a-larger-screen-rule-out-9999)
reports the counts and compute cost for each of the four saves.
Where this leaves a save unresolved, replay the whole library in
chronological order until the first eligible pass. Keep this extra
work separate from the subset cost.

To check overlap after the test, use the verified private `tail` and
`witness` directories for each save. Read the same two directories for
each seed with [`replay_evidence`](../src/mimicplayground/boards.py),
passing the recorded checkpoint, the training manifest and the frozen
candidate IDs for the witness. Each result contains a summary and a
dictionary keyed by motion ID. Require matching evaluator settings and
equal nominal failure flags on the shared IDs. Intersect the failed
IDs to count repeated errors. At update 600, compare the two witness
failure sets from seeds 1 and 3 the same way. Publish only the counts.
This retrospective check does not change the preselected lower bound.

## Does the choice of earlier policy change the conclusion?

This exploratory XMimic check follows the six-policy analyses on
BONES. We saw 36 motions with at least 5 mm more local MPJPE in
each seed from the first Budget30 pass to its last save. Using the
Official final policies as the earlier reference gave 38. We specified
this check before looking at the overlap. The final Budget30 policies
are shared, so this is a sensitivity check on the reference choice.

Use the nine complete nominal replays for the two earlier policies
and the Budget30 last save at seeds 1, 2 and 3. First reproduce each
six-policy comparison on its own shared successes. For the comparison
across both references, restrict to motions completed by all nine.

- Count the same motions with at least **5 mm more** MPJPE against
  both references, separately requiring the threshold in all three
  seeds. Repeat for decreases and at 1 and 2 mm.
- Among the 5 mm changes that persist against both references,
  count how often horizontal root error also fell in every comparison,
  rose in every comparison or had a mixed direction or a tie.
- Use the [existing duration and starting height groups](../benchmarks/g1_recipe_pairs_v1/#where-do-the-5-mm-changes-occur)
  for the 5 mm counts. Distinguish the eligible population from the
  population before exclusions. Report counts for sparse cells.

The first pass depends on replay outcomes. The Official comparison
changes the training run as well as the stopping rule. Agreement
cannot establish why training helped or hurt a particular motion.

To reproduce from private records, set `O1`, `O2`, `O3` to the Official
XMimic runs and `X1`, `X2`, `X3` to the matching Budget30 runs. Use the
comparison files and their adjacent report directories. The first-pass
times and both policy digests must match the published evidence.

```bash
.venv/bin/python tools/earlier_references.py --method xmimic --store "$BONES_STORE" \
  --reports benchmarks/{official,budget30}_g1_v1/comparison.json \
  --series "$O1/eval/ckpt_001150.npz/final" "$X1/eval/ckpt_001200.npz/nominal" "$X1/eval/ckpt_042000.npz/final" \
  --series "$O2/eval/ckpt_001150.npz/final" "$X2/eval/ckpt_002400.npz/nominal" "$X2/eval/ckpt_042000.npz/final" \
  --series "$O3/eval/ckpt_001150.npz/final" "$X3/eval/ckpt_001800.npz/nominal" "$X3/eval/ckpt_040800.npz/final" \
  --out runs/xm-earlier-references.json
```

### Which changes persisted against both references?

The same **23 motions** had at least 5 mm higher local MPJPE in all
six comparisons. Of those, **13 started below 0.55 m** at the pelvis.
Low starts accounted for 4.47% of the 129,512 shared completions and
56.5% of those 23 increases. They also accounted for 687 of the
2,622 persistent decreases. The [aggregate](../benchmarks/g1_curves_v1/checks/xm-earlier-references.json)
contains the full cross-tabulation.

Each cell counts lower / higher MPJPE for the last Budget30 policy.
Both single-reference columns reproduce the original counts on their
own eligible motions. The last column counts intersections by motion
ID, with all nine policies completing each motion.

| Minimum per comparison | First pass, 129,514 | Official, 129,512 | Both, 129,512 |
|---|---:|---:|---:|
| 1 mm | 81,285 / 302 | 89,299 / 456 | 77,530 / 234 |
| 2 mm | 42,671 / 149 | 53,611 / 225 | 39,699 / 111 |
| 5 mm | 3,035 / 36 | 4,609 / 38 | 2,622 / 23 |

Horizontal root error also increased in every comparison on only
**4** of the 23 motions. It decreased in all six comparisons on 4
others. The remaining 15 had a tie or changes in both directions.
Among the 2,622 MPJPE decreases, root error fell consistently on
1,385, rose consistently on 55 and varied or tied on 1,182.

| Starting height | Shared completions | ≥ 5 mm lower | ≥ 5 mm higher |
|---|---:|---:|---:|
| Below 0.55 m | 5,788 | 687 | 13 |
| 0.55 to below 0.75 m | 6,931 | 234 | 2 |
| 0.75 through 0.85 m | 116,768 | 1,701 | 8 |
| Above 0.85 m | 25 | 0 | 0 |

| Duration | Shared completions | ≥ 5 mm lower | ≥ 5 mm higher |
|---|---:|---:|---:|
| Below 5 s | 50,864 | 659 | 7 |
| 5 to below 10 s | 56,921 | 1,424 | 14 |
| 10 to below 20 s | 18,194 | 464 | 2 |
| 20 s or more | 3,533 | 75 | 0 |

These small counts suggest checking both gains and regressions on low
starts in a future training experiment. They give no estimate of a
causal effect of height or of failure risk on a physical robot.

## How much accuracy is gained before full coverage?

This follow-up uses the original BONES Budget30 XMimic runs. We
specified it after seeing the first passes, last saves and subset
failures at update 600. The three complete nominal replays at update
600 were still outstanding. The primary question is how much of the
change in local MPJPE from the **first timed save** to the **last**
occurred before the first certified pass.

1. Use the first timed save at update 600, the first certified pass
   and the last timed save of each run. The middle updates are 1,200,
   2,400 and 1,800 in seed order. The three choices within a seed
   refer to the same training run. Use complete nominal replays.
2. Count failures on all 129,514 motions. Report losses and recoveries
   on both transitions. Count how many of the initial failures recur
   in one, two or all three seeds.
3. For errors use the motions completed by **all nine policies**.
   Report the three mean local MPJPE values in millimeters for each
   seed and the arithmetic means across seeds. Give each motion equal
   weight. Separately report the horizontal root error in centimeters.
4. For the primary fraction divide the first drop in mean MPJPE by
   the overall drop, after averaging the three seeds. Also show each
   seed's changes, the two elapsed training intervals and the individual
   fractions. If there is no overall reduction, report the signed
   changes and leave the fraction undefined. Do not clip reversals.
5. Count how often the same motion improves strictly on both transitions,
   first per seed and then in all three. Count ties separately from
   increases and decreases. A small change still counts. Report the
   intersection size alongside the error means.

This question differs from the two-save comparison above. The three
first saves can remove difficult motions from the common sample.
Reaching coverage determines the middle checkpoint, so the observed
fractions cannot prescribe a training schedule for a new policy.

## Does a longer budget help on Full-323K?

This separate case study uses XMimic seed 3. We chose it after
screening 568 Budget30 saves across three methods, before a complete
Budget30 replay on Full-323K. The only seven candidates still eligible
for perfect coverage belonged to this seed. That selection favors
a promising run. It cannot support a claim about an average seed.

Compare the **last eligible Official and Budget30 saves** on all
323,439 motions under nominal control. Count failures, losses and
recoveries on every motion. On the intersection of completions,
report local MPJPE, horizontal root error and the count of motions
where local MPJPE fell. Repeat for each source with its own intersection.
Keep the two training clocks separate. They measure independent runs.

Within Budget30, if a second full replay fits, select the earliest
save still eligible for perfect coverage when the last save enters
the queue. Compare it with the last save on their own shared successes
using the same measurements. Keep this result even if the earlier
policy fails. Only a complete pass with all earlier saves ruled out
can establish a first time. Neither nominal comparison qualifies a
policy for a three-condition ranking.

### Full-323K results for XMimic seed 3

The [two final saves](../benchmarks/g1_curves_v1/nominal/xm-full-recipes.json)
came from separate Official and Budget30 runs at 86.23
and 1,777.93 seconds. Read each pair in that order. A loss
is a motion only the Official policy completed. A recovery is a motion
only the Budget30 policy completed. Count both on the entire source.
The last three columns use only motions completed by both policies.
The last column counts decreases, ties and increases in local MPJPE.

| Source | Failed, Official / Budget30 | Lost | Recovered | Both finished | MPJPE (mm) | Root XY (cm) | Lower / equal / higher |
|---|---:|---:|---:|---:|---:|---:|---:|
| All motions | 64 / 1 | 1 | 64 | 323,374 | 13.85 → 11.34 | 6.88 → 4.17 | 304,017 / 0 / 19,357 |
| BONES-SEED | 8 / 1 | 1 | 8 | 129,505 | 16.49 → 13.54 | 6.20 → 3.62 | 122,058 / 0 / 7,447 |
| Motion Decode | 56 / 0 | 0 | 56 | 190,116 | 12.00 → 9.78 | 7.19 → 4.45 | 178,434 / 0 / 11,682 |
| 100STYLE | 0 / 0 | 0 | 0 | 3,753 | 16.60 → 13.94 | 14.56 → 8.58 | 3,525 / 0 / 228 |

Budget30 completed all 64 motions that Official missed but lost
one previously successful [BONES motion](../benchmarks/g1_failure_timing_v1/xm-budget30-s3.json)
between one and two seconds. It completed all 190,172 Motion Decode
and 3,753 100STYLE motions. On the 323,374 shared completions, mean
local MPJPE fell by 2.51 mm and mean root error fell by 2.71 cm.
Local MPJPE improved on 94.01% of them. Changes of at least 5 mm
favored Budget30 on 28,648 motions and Official on 787.

This [selected seed](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/full323k/budget30/3/nominal/failed/gains)
provides one comparison under nominal control. The two runs have
different training histories. The Official policy was never resumed
to make the Budget30 policy.

## Rebuild the comparisons from private replays

Use `mplay nominal-progress` to compare two or three complete nominal
replays. Each input points to the `nominal` or `final` directory inside
a checkpoint's `eval` tree. Keep the training ledger, weights, ONNX
export and parity fixture with the run. Every series must use the same
method, replay environment and library. Each series follows one formal
seed. The command reads the nominal condition even if other conditions
are present.

For the three-seed BONES comparison, let `X1`, `X2` and `X3` point to
the Budget30 XMimic training directories. Use the original clock and
the [speedrun results](../benchmarks/budget30_g1_v1/comparison/speedrun.csv)
to select the three points. The command checks their order. Coverage
certification is separate.

```bash
.venv/bin/mplay nominal-progress --store "$BONES_STORE" \
  --series "$X1"/eval/ckpt_{000600,001200}.npz/nominal "$X1/eval/ckpt_042000.npz/final" \
  --series "$X2"/eval/ckpt_{000600,002400}.npz/nominal "$X2/eval/ckpt_042000.npz/final" \
  --series "$X3"/eval/ckpt_{000600,001800}.npz/nominal "$X3/eval/ckpt_040800.npz/final" \
  --out runs/xm-nominal-progress.json
```

For the two-save comparison, omit update 600 from each series.
The [published example](../benchmarks/g1_curves_v1/nominal/xm-bones-covered.json)
uses the same 129,514 motions for all six policies. Open
[Training gains](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/gains)
to see the overlap across seeds. Filtering to a single seed keeps
the same shared motions so that the displayed errors stay comparable.

After examining agreement on direction in the six-policy comparison,
we added a magnitude check. Use the same 1, 2 and 5 mm thresholds as
the [recipe study](../benchmarks/g1_recipe_pairs_v1/#do-the-same-motions-improve-each-time).
At each threshold the two counts in `minimum_mm` give decreases and
increases in MPJPE. Require at least that change in the same direction
in **every seed and on every transition**. For three saves, a large net
improvement can miss the threshold in one of the two intervals.
Only shared completions are eligible. Counts for different thresholds
overlap and should never be summed.

For a single seed on Full-323K, use one `--series`. When the two
policies come from separate training runs, use the Official and
Budget30 last saves in that order. For a comparison within one
training run, supply the saves in chronological order.

```bash
.venv/bin/mplay nominal-progress --store "$FULL_STORE" \
  --series "$OFFICIAL3/eval/ckpt_001150.npz/nominal" "$BUDGET3/eval/ckpt_039600.npz/nominal" \
  --out runs/full-xm-recipes.json
```

Use `mplay dashboard --nominal-progress` with matching `--diagnostics`
to include comparisons ending at the last eligible save. For releases,
put the JSON under `g1_curves_v1/nominal/`. The explorer checks save
times, failure counts from the full replays and available policy digests.
It verifies that the source counts and error totals reproduce the full
results. This panel supplies no new ranking or coverage evidence.

Each result contains an `all` block. Full-323K also has a block for
each source. Counts use all motions in the block, and error means use
only shared completions. The `directions` array counts motions with a
decrease, tie or increase in local MPJPE, in that order. With three
points the rows describe the first transition and columns the second.
`better_seed_counts[k]` counts motions with strictly lower error on
every transition in exactly k seeds. Histograms start at zero.
`initial_failure_counts` uses the same indexing for failures at the
initial save. None of these diagnostics updates a ranking.

## When did the motions lost at the deadline start failing?

MimicNow Budget30 seed 3 first completed all 129,514 BONES motions at
save 25 and missed three at the last save, number 60. We specified
this follow-up after observing those two endpoints and before running
the intermediate policies on the three final failures.

1. Select exactly the three motions that failed under nominal control
   at the final save. Hold the set fixed throughout. Use the original
   full-library batch of 96 for each motion, including all its neighbors.
   Keep the same XML, store, controller and simulation settings. Reuse
   completed matching full replays where available.
2. Count failures in the selected set at every save from 25 through
   60. Record transitions from success to failure and back, the number
   of failing saves per motion, the first observed failure and the
   beginning of the uninterrupted failure sequence ending at save 60.
   The primary question is how many of the three motions ever recover
   after their first observed failure. A recovery followed by another
   loss still counts as a recovery.
3. As a sensitivity check use the same motions, batches and ordinal
   save numbers in seeds 1 and 2. Keep the individual training times.
   Compare how many of the selected motions ever failed over those
   36 saves. Record an initial failure separately from subsequent
   losses. Do not assume identical initialization or training speed.

The endpoints select a small group with a known outcome in seed 3.
This check describes persistence on that group. A clean intermediate
save for those motions leaves full-library coverage unknown. Counts
are over saved policies, with no interpolation between measurements.
No new rollout from this study can change a published score.

Run from a checkout with all timed weights and ONNX exports present.
The first pass in the reference run must already be certified. The
last save must have a complete three-condition replay.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m tools.late_failures --reference "$MN3" \
  --store "$BONES_STORE" --xml "$XML" "$MN1" "$MN2" "$MN3" \
  > runs/mimicnow-late-failures.json
```

`first_failure` counts the first observed failure within this interval.
`suffix_start` counts the first save of the final uninterrupted failure
sequence. Its sum is the number of selected motions failing at the last
save. The `failed_saves` histogram starts with motions that never failed.
The replay cost counts only fresh batches and includes their neighbors.

For the explorer, include the three-seed result alongside the
corresponding first-pass to last-save comparison in
`dashboard --nominal-progress`. Name release files
`benchmarks/g1_curves_v1/checks/<method>-late-failures.json`.
The explorer matches each saved time
to the training history, checks the reference endpoints, and reconciles
losses and recoveries against the number failing at every save. The
timeline displays only counts, training times and the type of replay.
It cannot establish coverage between the two full replays.

### What happened at the end of MimicNow seed 3?

**One of the three motions recovered** after its first failure. It
subsequently failed again. In seeds 1 and 2 the same three motions
passed at every saved policy in the 36-save interval. This selection
only includes the motions that failed at the end in seed 3.

| Save in seed 3 | Training time, s | Failing | Newly lost | Recovered | First failure | Final failure sequence begins |
|---:|---:|---:|---:|---:|---:|---:|
| 25 | 750.51 | 0 | 0 | 0 | 0 | 0 |
| 53 | 1,590.56 | 1 | 1 | 0 | 1 | 0 |
| 55 | 1,662.71 | 0 | 0 | 1 | 0 | 0 |
| 58 | 1,747.93 | 2 | 2 | 0 | 1 | 1 |
| 59 | 1,770.50 | 2 | 1 | 1 | 1 | 1 |
| 60 | 1,792.52 | 3 | 1 | 0 | 0 | 1 |

The table shows the initial state and every change in membership.
Between saves 58 and 59 the failure count stayed at two, but one
motion recovered and another failed for the first time. Across the
three motions we observed five losses and two recoveries. The final
uninterrupted failure sequences began at saves 58, 59 and 60.

Across seeds we reused six full nominal measurements. The other
102 measurements replayed two original batches of 96 motions apiece,
including their neighbors. That took 19,584 fresh rollouts and
3,925,337 control steps. In seed 1 the first certified pass was save
28, so checks at saves 25–27 precede that pass.

Inspect the [timeline](../benchmarks/g1_curves_v1/checks/mn-late-failures.json)
or choose MimicNow in [Training gains](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/gains).
The counts use observed transitions between saved policies. They
cannot identify when the policy changed between saves.

## Do the same motions improve for two trackers?

This follow-up uses the two BONES Budget30 methods with a distinct
first certified pass in every formal seed. We specified it after
reading the separate results for XMimic and MimicNow, before matching
their changes by motion. For each method we already knew the counts
at 1, 2 and 5 mm. We also knew that the last MimicNow policy in seed 3
lost three motions.

Take the first certified pass and the last eligible save from each
of the six runs. Require all twelve policies to complete a motion
under nominal control before comparing its local MPJPE. Count the
excluded motions separately. For each method, a motion improves
when its error falls by **at least 1 mm in every seed**. It regresses
when its error rises by that amount in every seed. Place all other
motions in a third group. Tabulate all nine combinations of the two
methods' outcomes. Repeat at 2 and 5 mm.

The primary comparison is the number improving for both methods
divided by the number improving for either method at 1 mm. Report
the raw counts, the two conditional fractions and the number moving
in opposite directions. Repeat for regressions. Leave fractions with
empty denominators undefined. For scale, also report the overlap
expected under independent assignment with the same marginal counts,
the product of the two counts divided by the eligible population.
This is a descriptive reference. Related motions can share a recording.

Use the same twelve-policy intersection for each of the six paired
changes in mean pose and root error. Show the time between the saves
for each run. These intervals differ, as do the methods' training
schedules and initial errors. The analysis cannot measure the causal
effect of one extra second of training.

As a separate sensitivity check, repeat the [two-reference analysis](#does-the-choice-of-earlier-policy-change-the-conclusion)
for MimicNow with its three Official final policies and the same
Budget30 saves. This puts the methods on the same analysis protocol,
with each method's own set of common successes.

### Which gains did both trackers share?

**16,280 of 87,631 motions (18.6%)** that improved for at least one
tracker improved for both at the 1 mm threshold. Among the motions
that improved for MimicNow, 71.9% also improved for XMimic. In the
other direction the fraction was 20.0%. XMimic had the larger set of
improvements at this threshold.

All twelve policies completed 129,511 of 129,514 motions. The three
exclusions failed only at the last MimicNow save in seed 3. Two of
them met the XMimic improvement threshold at both 1 and 5 mm. This
accounts for the different XMimic counts in the six-policy analysis.

| MPJPE | Minimum, mm | XMimic | MimicNow | Both | Either | Both / either | Both / XMimic | Both / MimicNow | Expected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lower | 1 | 81,283 | 22,628 | 16,280 | 87,631 | 18.6% | 20.0% | 71.9% | 14,201.66 |
| Lower | 2 | 42,669 | 10,914 | 5,490 | 48,093 | 11.4% | 12.9% | 50.3% | 3,595.75 |
| Lower | 5 | 3,033 | 3,016 | 565 | 5,484 | 10.3% | 18.6% | 18.7% | 70.63 |
| Higher | 1 | 302 | 1,321 | 8 | 1,615 | 0.5% | 2.6% | 0.6% | 3.08 |
| Higher | 2 | 149 | 308 | 2 | 455 | 0.4% | 1.3% | 0.6% | 0.35 |
| Higher | 5 | 36 | 23 | 0 | 59 | 0.0% | 0.0% | 0.0% | 0.01 |

Expected counts are the product of the two marginal counts divided
by 129,511. At 5 mm each method improved on about 3,000 motions.
They shared **565**, compared with 70.63 under independent assignment.
The two trackers moved in opposite directions on 687 motions at 1 mm,
100 at 2 mm and 10 at 5 mm. At 1 mm, 604 of those had lower error
for XMimic and higher error for MimicNow. The other 83 had higher
error for XMimic and lower error for MimicNow.

Read the [joint counts](../benchmarks/g1_curves_v1/checks/xm-mn-shared-gains.json)
or [explore the three thresholds](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/sharedGains).
XMimic trained for another 1,674–1,733 seconds after its first
certified pass. MimicNow trained for another 932–1,042 seconds.
The twelve-policy mean errors for each seed are in `means`.

### How sensitive are the MimicNow gains to the earlier policy?

For MimicNow, **1,066 motions** had at least 5 mm lower MPJPE at the
last Budget30 save than at both earlier references in every seed.
Seven had at least 5 mm higher error. The starting pelvis was below
0.55 m for 936 of those 1,066 improvements (87.8%). Only 5,786 of
the 129,507 joint completions (4.5%) started that low.

| Minimum change in every seed | Against the Official final | Against the Budget30 first pass | Against both |
|---|---:|---:|---:|
| 1 mm | 24,434 / 1,143 | 22,628 / 1,321 | 9,192 / 180 |
| 2 mm | 9,942 / 323 | 10,914 / 308 | 3,675 / 39 |
| 5 mm | 1,485 / 32 | 3,016 / 23 | 1,066 / 7 |

Each cell lists lower / higher MPJPE. The single-reference counts
use 129,507 and 129,511 shared successes respectively. For the
nine-policy comparison, 619 of the 1,066 motions with lower pose
error also had lower root error in every comparison. Nine had
higher root error in every comparison. The remaining 438 include
mixed directions or ties. See the [two-reference counts](../benchmarks/g1_curves_v1/checks/mn-earlier-references.json).

To rebuild this check, set `O1`, `O2`, `O3` to the MimicNow Official
runs and `M1`, `M2`, `M3` to the Budget30 runs.

```bash
.venv/bin/python -m tools.earlier_references --method mimicnow --store "$BONES_STORE" \
  --reports benchmarks/{official,budget30}_g1_v1/comparison.json \
  --series "$O1/eval/final.pt/final" "$M1/eval/at_0840s.pt/nominal" "$M1/eval/final.pt/final" \
  --series "$O2/eval/final.pt/final" "$M2/eval/at_0750s.pt/nominal" "$M2/eval/final.pt/final" \
  --series "$O3/eval/final.pt/final" "$M3/eval/at_0750s.pt/nominal" "$M3/eval/final.pt/final" \
  --out runs/mn-earlier-references.json
```

### Rebuild the cross-tracker counts

Use one Budget30 report and its six private run directories. The report
must record the first certified pass separately from the last save for
every run. The command checks both checkpoint hashes and the identities
of the exported policies, the motion selection and evaluator. It reads
existing measurements and writes no per-motion data.

```bash
.venv/bin/python -m tools.shared_gains \
  --report benchmarks/budget30_g1_v1/comparison.json --store "$BONES_STORE" \
  "$X1" "$X2" "$X3" "$M1" "$M2" "$M3" --out runs/bones-shared-gains.json
```

The first method supplied gives the rows, the other method the columns.
The 7 × 7 table `bins` retains the strictest threshold met in every seed.
Read both axes in the same order.

| Index | Local MPJPE in the last save, relative to the first pass |
|---:|---|
| 0 | Lower by at least 5 mm at every seed |
| 1 | Lower by at least 2 mm at every seed, falls short of 5 mm in at least one seed |
| 2 | Lower by at least 1 mm at every seed, falls short of 2 mm in at least one seed |
| 3 | Mixed direction, tie or a change smaller than 1 mm in at least one seed |
| 4 | Higher by at least 1 mm at every seed, falls short of 2 mm in at least one seed |
| 5 | Higher by at least 2 mm at every seed, falls short of 5 mm in at least one seed |
| 6 | Higher by at least 5 mm at every seed |

Each motion in the common set occupies exactly one cell. For example,
the upper left 2 × 2 corner counts improvements of at least 2 mm for
both trackers in all seeds. `means` follows method order, then seed
order. Each pair gives the first pass followed by the last save.

To include a study in the explorer, put the file in
`benchmarks/g1_curves_v1/checks/` with a name ending in
`-shared-gains.json`. Include the two first-pass comparisons under
`g1_curves_v1/nominal/`, the complete ranked report and the
corresponding development history. The explorer checks the twelve
checkpoint records and the six final policies. It also checks the
limits on every row and column from the two individual studies.

In **Gains across trackers**, select the minimum change, then choose
improvements or regressions. The shaded row and column cover motions
that met the selected criterion for at least one tracker. The
darker cell counts those meeting it for both. Regressions at the
other end of an improvement row count toward opposite changes.
