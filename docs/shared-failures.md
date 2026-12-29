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
