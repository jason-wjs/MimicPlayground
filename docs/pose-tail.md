# Which motions put XMimic above PartyMimic's pose error limit?

On BONES Budget30, XMimic completed every nominal motion in all
three training seeds. The paired recommendation against PartyMimic
still failed in every seed because the 95th percentile of per-motion
local MPJPE increased too much. The lower tail of the error distribution
and the mean cannot resolve this question.

## What the published pairs show

These numbers come from the nominal profiles of the [Official](../benchmarks/official_g1_v1/comparison/paired.json)
and [Budget30](../benchmarks/budget30_g1_v1/comparison/paired.json)
reports. Each row compares two last eligible policies on the motions
both completed. Each method's P95 is calculated separately on that set.

| Recipe | Seed | Shared completions | XMimic P95, mm | PartyMimic P95, mm | Relative increase |
|---|---:|---:|---:|---:|---:|
| Official | 1 | 129,383 | 30.82 | 25.42 | 21.24% |
| Official | 2 | 129,246 | 30.76 | 24.79 | 24.09% |
| Official | 3 | 129,342 | 30.81 | 25.12 | 22.66% |
| Budget30 | 1 | 129,297 | 27.58 | 24.27 | 13.67% |
| Budget30 | 2 | 129,406 | 27.77 | 24.48 | 13.41% |
| Budget30 | 3 | 129,346 | 27.72 | 24.17 | 14.67% |

## Do the same motions account for the gap across seeds?

We specified this check after reviewing the six published pairs, before
matching their high-error motions. Budget30 is the primary comparison.
Repeat the analysis separately for Official. Use existing nominal CPU
replays throughout. No new model selection or changes to scoring.

1. Reproduce each row above, including its exact shared completion
   count and both P95 values. Retain the unrounded PartyMimic P95
   from each seed as a common threshold for that pair. This is a
   diagnostic reference. The [recommendation rule](protocol.md#ranking-and-recommendation)
   has its own tolerance.
2. Restrict each recipe to the motions completed by all six policies.
   In each seed classify a motion as above the reference only for
   XMimic, only for PartyMimic, for both or for neither. Equality to
   the threshold stays in the lower group. Preserve the paired seed
   when counting a motion as exclusive to one method.
3. The primary result is the fraction of motions exclusive to XMimic
   in **at least two seeds** among those exclusive to XMimic in at
   least one seed. Report all three counts, including consistency in
   every seed, and the reverse fraction for PartyMimic. Also count
   motions above the reference for both methods in the same seed.
4. As a sensitivity check use the same 25 mm threshold for every
   policy and seed. For each recipe show the breakdown of persistent
   XMimic-only exceedances by reference starting height and duration
   using the [existing boundaries](gain-strata.md#primary-question).
   Report denominators. Leave rates undefined for empty groups.

A high local pose error need not imply a fall or a large root error.
The reference can identify a reproducible group to study in later
training. It cannot determine why a policy has higher error, or
predict how a new policy would perform.
