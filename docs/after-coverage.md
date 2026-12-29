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
