# Does the overlap persist within similar motions?

The [first comparison](after-coverage.md#which-gains-did-both-trackers-share)
found 565 motions with at least 5 mm lower local MPJPE in all three
seeds of **both** XMimic and MimicNow. Independent assignment with
the same marginal counts gives an expectation of 70.63. The separate
MimicNow comparison with two earlier policies also showed that large
improvements were common among motions with low starting heights.

We specified the following diagnostic after seeing those totals and
before computing the two methods' joint counts by height and duration.
All measurements already exist. No new training or replay is needed.

## Primary question

Do both trackers improve by at least 5 mm on more motions than we
would expect after accounting for starting height and duration?

Use the same 129,511 motions completed by all twelve BONES Budget30
policies. Keep the two saves per run, three training seeds per method
and threshold rule from the first comparison. Use reference motion
measurements, independent of policy outcomes.

1. Use the starting pelvis height bands from the [paired recipe
   study](../benchmarks/g1_recipe_pairs_v1/). In meters the boundaries
   are below 0.55, 0.55 to below 0.75, 0.75 through 0.85, and above
   0.85. Separate durations at 5, 10 and 20 seconds using the number
   of 50 Hz control intervals. A duration on a boundary belongs to
   the longer group.
2. For each of the sixteen cells, count eligible motions, those
   improving for each method and those improving for both. Check
   that the totals reproduce the twelve-policy comparison.
3. Within each nonempty cell multiply the two methods' marginal
   counts and divide by its eligible population. Sum across cells.
   Report the observed count, the sum of expectations and their
   difference. Compare with grouping by height alone, duration alone
   and neither. Report the contribution of motions starting below
   0.55 m to the observed overlap and to the difference.
4. Repeat for improvements of at least 1 and 2 mm as sensitivity
   checks. Retain the same bins even when few motions improve. For
   empty cells use zero expected counts and leave rates undefined.

These are descriptive comparisons under independent assignment
within the chosen groups. Motion families, source recordings and the
two trackers' starting errors can still be related within each group.
A remaining difference cannot identify the cause of improvement or
justify a new curriculum on its own.
