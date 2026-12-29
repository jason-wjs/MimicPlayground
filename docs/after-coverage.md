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
