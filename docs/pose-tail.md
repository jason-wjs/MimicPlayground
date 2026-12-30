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

## Results

On **Budget30**, 3,123 of the 3,758 motions where only XMimic
exceeded the reference at least once did so again in a second seed
(**83.1%**). This includes 2,684 in all three seeds. In the other
direction, 1,445 of 2,414 motions repeated (**59.9%**). A fixed
25 mm reference gave similar repeat rates of 83.7% and 60.1%.
Improving just the mean error would miss this distinction.

Explore [Budget30](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/robust/poseTail)
and [Official](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/official/comparison/robust/poseTail)
on the 129,124 and 129,071 shared completions, respectively.
“Repeat” divides the second count by the first. A motion can appear
in different rows across seeds. The three columns are nested.

| Recipe | Reference | Above in the same seed | ≥1 seed | ≥2 seeds | 3 seeds | Repeat |
|---|---|---|---:|---:|---:|---:|
| Budget30 | Paired P95 | XMimic only | 3,758 | 3,123 | 2,684 | 83.1% |
| Budget30 | Paired P95 | PartyMimic only | 2,414 | 1,445 | 792 | 59.9% |
| Budget30 | Paired P95 | Both | 5,177 | 4,677 | 4,283 | 90.3% |
| Budget30 | 25 mm | XMimic only | 3,507 | 2,936 | 2,581 | 83.7% |
| Budget30 | 25 mm | PartyMimic only | 2,305 | 1,385 | 780 | 60.1% |
| Budget30 | 25 mm | Both | 4,913 | 4,471 | 4,114 | 91.0% |
| Official | Paired P95 | XMimic only | 6,132 | 4,309 | 3,254 | 70.3% |
| Official | Paired P95 | PartyMimic only | 1,480 | 654 | 265 | 44.2% |
| Official | Paired P95 | Both | 6,071 | 5,396 | 4,841 | 88.9% |
| Official | 25 mm | XMimic only | 6,131 | 4,385 | 3,326 | 71.5% |
| Official | 25 mm | PartyMimic only | 1,482 | 643 | 276 | 43.4% |
| Official | 25 mm | Both | 6,098 | 5,440 | 4,898 | 89.2% |

## Where does XMimic repeatedly exceed the reference alone?

Starting below 0.75 m accounts for 12,430 of 129,124 Budget30
motions (9.6%), yet 2,146 of the 3,123 repeated XMimic-only
exceedances (68.7%). This share is 2,118 of 2,936 (72.1%) at
25 mm. Low starts are a useful training target to investigate.
The results leave open whether start height, the motion that
follows, or another feature explains the difference.

Each percentage below uses all six-policy completions in that group.
Height and duration each partition the same population. Only 25
motions start above 0.85 m, so zero events there give little evidence
about the broader population.

| Recipe | Group | Completed | Paired P95, ≥2 | Rate | 25 mm, ≥2 | Rate |
|---|---|---:|---:|---:|---:|---:|
| Budget30 | Below 0.55 m | 5,504 | 1,251 | 22.73% | 1,252 | 22.75% |
| Budget30 | 0.55 to <0.75 m | 6,926 | 895 | 12.92% | 866 | 12.50% |
| Budget30 | 0.75–0.85 m | 116,669 | 977 | 0.84% | 818 | 0.70% |
| Budget30 | Above 0.85 m | 25 | 0 | 0.00% | 0 | 0.00% |
| Budget30 | Under 5 s | 50,777 | 870 | 1.71% | 816 | 1.61% |
| Budget30 | 5 to <10 s | 56,703 | 1,949 | 3.44% | 1,846 | 3.26% |
| Budget30 | 10 to <20 s | 18,119 | 260 | 1.43% | 240 | 1.32% |
| Budget30 | 20 s or more | 3,525 | 44 | 1.25% | 34 | 0.96% |
| Official | Below 0.55 m | 5,481 | 1,309 | 23.88% | 1,309 | 23.88% |
| Official | 0.55 to <0.75 m | 6,924 | 1,182 | 17.07% | 1,192 | 17.22% |
| Official | 0.75–0.85 m | 116,641 | 1,818 | 1.56% | 1,884 | 1.62% |
| Official | Above 0.85 m | 25 | 0 | 0.00% | 0 | 0.00% |
| Official | Under 5 s | 50,770 | 1,305 | 2.57% | 1,324 | 2.61% |
| Official | 5 to <10 s | 56,662 | 2,521 | 4.45% | 2,553 | 4.51% |
| Official | 10 to <20 s | 18,112 | 402 | 2.22% | 423 | 2.34% |
| Official | 20 s or more | 3,527 | 81 | 2.30% | 85 | 2.41% |

## Can reducing these errors close the gap?

The [P95 sensitivity study](pose-target.md#results) goes back to
each pair's full shared completion set and applies the 5% allowance.
It estimates how many motions would have to improve and how large
a uniform cut in error would need to be.

## Reproduce the counts

Each public [Budget30](../benchmarks/budget30_g1_v1/comparison-pose-tail.json)
or [Official](../benchmarks/official_g1_v1/comparison-pose-tail.json)
file records the six-policy digest, the paired thresholds and two
joint histograms. A row holds the group, three outcomes in seed order
and the number of motions. Group indices are four times the duration
index plus the height index, both starting at zero in table order.
Codes 0, 1, 2 and 3 mean neither, XMimic only, PartyMimic only
and both. The aggregates contain no motion identifiers.

Run from the repository root with the verified BONES store and
the six private run directories for the selected recipe. For Official,
switch the report and all six run paths together.

```bash
python -m tools.pose_tail --store "$BONES_STORE" \
  --report benchmarks/budget30_g1_v1/comparison.json --candidate xmimic \
  --pair "$X1" "$P1" --pair "$X2" "$P2" --pair "$X3" "$P3" \
  --out runs/pose-tail-budget30.json
cmp runs/pose-tail-budget30.json benchmarks/budget30_g1_v1/comparison-pose-tail.json
```
