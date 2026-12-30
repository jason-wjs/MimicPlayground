# When do Full-323K policies lose tracking?

This is a descriptive follow-up to the first complete nominal rollout
of the last official XMimic save at seed 1. Of its 55 failures, 49
occurred on Motion Decode and six on BONES. The source blocks differ
in clip count, duration and motion content. The comparison below was
specified after seeing those counts and before inspecting failure times.

## Two ways to compare exposure

- Divide the number of failures by the actual simulated control hours.
  Each action contributes one 50 Hz step through termination. A long
  motion can contribute more exposure, and a fall shortens it. This
  rate describes the observed run. It is sensitive to both effects.
- At 1, 2, 5, 10, 20 and 40 seconds, include every clip whose **original**
  length reaches that horizon. Count a failure through the final step
  of that window, inclusive. A fall in the first second of a planned
  20-second motion stays in the denominator at 20 seconds.

Show both the count and the denominator. A zero with no eligible
motions is undefined. Different windows contain different sets of clips.
A lower rate at a longer horizon need not reflect recovery. The initial
two seconds match the primary window in the [paired starts study](start-height.md).
No height, speed or source filters from that study apply here.

### Does the order of trackers change after two seconds?

In the first complete Full-323K Official MimicNow replay, fewer
Motion Decode motions failed by two seconds than in the corresponding
XMimic replay. More failed by the end. Before inspecting MimicNow
seeds 2 and 3, we specified the following check of that pattern.

Use only the 190,165 Motion Decode references scheduled for at least
100 control steps. Compare last Official saves under nominal control.
For each policy, partition failures into those through step 100 and
those strictly later. Count both against the **same initial set**.
This describes the number of motions lost in each period. It does
not measure the later risk conditional on surviving the first period.
The later period also spans different lengths of time.

Report the two counts and their sum for each seed. Check whether
MimicNow loses strictly fewer early motions and strictly more later
motions than XMimic within each remaining seed. Separately check
whether the cumulative ordering also reverses. A tie does not count
as a reversal. Include PartyMimic descriptively as results arrive.
Use other cutoffs and sources only as sensitivity checks.

For each cutoff, sum the later failure intervals among eligible
references. The difference between total failures and the sum of
the two periods must equal failures on shorter references. Counting
those as late failures would assign them to a time they cannot reach.

## Interpretation

Use only complete, validated Full-323K replays. Report the three
sources separately. Inspect all available seeds before generalizing
a pattern. Recording content, retargeting, repeated windows and
starting poses may differ. Duration alone cannot explain a causal
effect, and these are training motions. Coverage and ranking still
use the [full benchmark protocol](protocol.md).

## Reproduce on a private store

Choose the complete nominal or final replay directory of the last
eligible save. The [published results](../benchmarks/g1_failure_timing_v1/)
use this command.

```sh
.venv/bin/mplay failure-timing "$REPLAY" --store "$FULL_STORE" \
  --out runs/xm-official-s1.json
```

The reader recomputes the summary from individual motions and checks
the full selection, ordering and step counts against the reference
store. The output contains aggregate counts and the policy and
evaluation identities. It contains no motion IDs or file paths.

The seven rows per source group motions by scheduled length in steps.
The lower edges are 1, 50, 100, 250, 500, 1,000 and 2,000. The
`falls` array in each row uses **upper** edges of 50, 100, 250, 500,
1,000 and 2,000 steps and a final open interval. Only reachable
intervals are stored. For example, a 100-step reference that fails
on step 50 belongs to scheduled row three and failure interval one.
It counts in the one- and two-second windows.

To include the aggregate in a release, put one file per policy in
`benchmarks/g1_failure_timing_v1/`. Supply the corresponding
[development audit](../benchmarks/g1_dev_v1/) with the complete
nominal trace. Rebuild and [verify the explorer](results.md#verify-a-release-offline).
The importer checks source totals and the reference schedule, requires
the same export, simulator and nominal failure count, and cross-checks
the ranked conditions and training-library breakdown when supplied.
A final replay replaces the nominal-only timing file for that policy.

## Do the same motions fail at different training seeds?

We specified this follow-up after examining the first XMimic seed
and drawing failure candidates from the other two partial replays,
before counting matches across complete replays. It is exploratory.
Use the final Official policies at seeds 1, 2 and 3 for each of
XMimic, MimicNow and PartyMimic. Compare the same global motion IDs
within each tracker, source and condition. Keep each tracker separate.

The primary comparison uses the complete Motion Decode block under
nominal dynamics. Among motions that fail at least once, how many
fail at all three seeds? Also count failures at exactly one and
exactly two seeds. Report all counts, including the motions that
never fail, and leave the fraction undefined when no motion fails.
One motion contributes one outcome, even if all three policies fail.

Repeat the comparison on BONES and 100STYLE and at the six scheduled
horizons above. Apply the same analysis to each stress condition when
all three final replays are available. No incomplete seed enters a
three-seed count. Retain both the planned duration band and each
seed's failure interval in a joint histogram. The histogram must
recover every single-seed count in every duration and failure band.

This measures repeatability on training motions. Multiple windows
can come from one recording. Seed agreement alone cannot separate
reference difficulty, controller limitations and simulator effects.

### Reproduce the overlap table

Choose the three `nominal` directories or the three `final` directories
of the final saves, in seed order. Each must cover the complete library.
The command reads one replay at a time and aligns motions by global ID.

```bash
.venv/bin/mplay failure-overlap "$SEED1" "$SEED2" "$SEED3" \
  --store "$FULL_STORE" --out runs/xm-official-overlap.json
```

Publish the aggregate beside its three single-seed files in
`benchmarks/g1_failure_timing_v1/`. Open [the Official seed group](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/full323k/official/comparison/nominal/failed/exposure)
under Full-323K in the explorer. Change **Count
failures through** to move between the whole motion and a fixed
horizon. Choosing one seed hides the joint table. Replace a nominal
aggregate with the three-condition version once all three are complete.

Each nonzero histogram entry has five integers. The first gives the
zero-based scheduled duration band. The next three give the zero-based
failure intervals for seeds 1, 2 and 3. A value of −1 means completion.
The last field counts distinct motions. The release check matches the
three export digests in order, requires the same method, recipe and
evaluation environment, and projects the joint table back onto each
single-seed table. Neither clip IDs nor source paths are needed in
the public release.

The [comparison across trackers](shared-failures.md) uses the same
intervals and nine complete Official replays to distinguish motions
that trouble one tracker from those that trouble several.
