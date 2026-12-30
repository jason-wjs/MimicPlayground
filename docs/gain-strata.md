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

## Results

**Yes.** At 5 mm, 565 motions improved in both trackers, compared
with **324.23 expected** after grouping by both duration and height.
The difference was 240.77 motions. Grouping by height alone increased
the expected count from 70.63 to 323.28. Grouping by duration alone
changed it to 77.79. The choice of comparison group matters most at
the largest threshold.

| Minimum gain per seed | Both observed | Expected without grouping | Height only | Duration only | Height and duration | Observed minus last column |
|---|---:|---:|---:|---:|---:|---:|
| 5 mm | 565 | 70.63 | 323.28 | 77.79 | 324.23 | 240.77 |
| 2 mm | 5,490 | 3,595.75 | 3,857.57 | 3,761.18 | 3,934.85 | 1,555.15 |
| 1 mm | 16,280 | 14,201.66 | 14,023.42 | 14,507.90 | 14,245.83 | 2,034.17 |

### How much comes from low starts?

Only 5,788 of 129,511 motions started below 0.55 m, yet they contributed
**458 of 565 shared improvements (81.1%)**. Within the four duration
bands for those starts, the expected count was 310.08. The difference
of 147.92 accounted for 61.4% of the total difference. The other
motions contributed 107 shared improvements against 14.16 expected.
Rounded components can differ from their sum by 0.01.

| Initial pelvis height | Eligible | XMimic ≥5 mm | MimicNow ≥5 mm | Both | Both / eligible |
|---|---:|---:|---:|---:|---:|
| Below 0.55 m | 5,788 | 806 | 2,220 | 458 | 7.91% |
| 0.55 to below 0.75 m | 6,931 | 259 | 35 | 1 | 0.01% |
| 0.75 through 0.85 m | 116,767 | 1,968 | 761 | 106 | 0.09% |
| Above 0.85 m | 25 | 0 | 0 | 0 | 0.00% |

The pattern depends on the threshold. Low starts contributed 7.8%
of the difference at 2 mm and 3.4% at 1 mm. These comparisons refer
to changes after the first pass. They do not describe the absolute
error of the final policies.

## Reproduce the groups

In [Gains across trackers](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/sharedGains),
choose 5 mm, improvements and **Duration and height**. Switch to a
single grouping to compare the expectations.

To rebuild the [aggregate](../benchmarks/g1_curves_v1/checks/xm-mn-shared-gains.json),
add `--by-start` to the [two-tracker command](after-coverage.md#rebuild-the-cross-tracker-counts).
The sixteen `duration_height` entries run from shortest to longest,
with four ascending height groups per duration. Each entry has the
number of reference motions and a 7 × 7 table of shared completions
with the [same axes](after-coverage.md#rebuild-the-cross-tracker-counts)
as the whole library. The reader sums all sixteen tables cell by
cell and verifies both population totals before displaying them.
