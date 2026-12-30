# Could reducing low-start error close the paired P95 gap?

The [paired tail analysis](pose-tail.md#results) found a concentration
of repeated XMimic-only exceedances below 0.75 m. The count uses
PartyMimic’s P95 itself. The [recommendation check](protocol.md#ranking-and-recommendation)
allows a 5% increase, tests each seed separately and compares
percentiles of two distributions. Many repeated exceedances in a
group need not mean that improving only that group would suffice.

This is an exploratory sensitivity analysis of existing measurements.
We chose the calculations after observing the repeated errors, before
testing these changes to the measured distribution. Budget30 is the
primary comparison. Repeat separately for Official.

## Primary question

For each paired seed, use the full set of nominal motions completed
by **both** final policies in that seed. Reproduce the published MPJPE
P95 for each side. The target is PartyMimic’s unrounded value times
the protocol’s relative allowance of 1.05. Keep this target and the
paired population fixed. Equality meets the limit.

For references starting below 0.75 m, take the smaller of the two
measured errors on each motion. Leave other XMimic errors unchanged.
Recompute P95 over the original pair. Would this optimistic choice
reach the target in every seed? It is a calculation on the measured
numbers. No policy gets to select the better measurement at runtime.

## Sensitivity checks

1. In the same group subtract 1, 2, 5 or 10 mm from each XMimic
   error, with a floor at zero. Also show what P95 would be if
   every error in the group became zero.
2. Find the smallest uniform subtraction in steps of 0.1 mm that
   meets the limit. Report both the first passing step and its
   immediately preceding value. Leave the step undefined if even
   zero error throughout the selected group cannot reach the limit.
3. Independently, allow arbitrary improvements within the group.
   What is the smallest number of motions whose errors would have
   to change? The most favorable edit for a given count is to zero
   the largest errors. Use the same linear percentile interpolation
   as the report, including ties. Report this lower bound and the
   number of motions in the group.
4. Repeat for starts below 0.55 m and for all shared completions.
   An early stop or a changed completion set invalidates the check.

All other measurements remain fixed. This cannot predict the effect
of more training or prove that any of these reductions are physically
achievable. It has no effect on scores, policy selection or recommended
methods. In particular, changing this one percentile says nothing
about other regression limits.

## Results

**The lower of each pair of errors sufficed in all three Budget30
seeds and only the first Official seed.** On Budget30, a 5 mm cut
across low starts also sufficed. The smallest margin was 0.056 mm
in seed 3. A 2 mm cut missed the limit in every seed. On Official,
even a 10 mm cut missed in seeds 2 and 3.

In this table, low means the reference pelvis starts below 0.75 m.
All error columns are P95 in mm over the **full pair**, including
motions outside that group. “Lower” takes the better measurement on
each selected motion. “Zero” sets all selected errors to zero.

| Recipe | Seed | Low / paired | Measured | Limit | Lower | Cut 5 mm | Zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| Budget30 | 1 | 12,550 / 129,297 | 27.58 | 25.48 | 23.32 | 25.24 | 18.84 |
| Budget30 | 2 | 12,655 / 129,406 | 27.77 | 25.71 | 23.42 | 25.30 | 18.56 |
| Budget30 | 3 | 12,591 / 129,346 | 27.72 | 25.38 | 23.42 | 25.33 | 18.85 |
| Official | 1 | 12,647 / 129,383 | 30.82 | 26.70 | 26.58 | 28.49 | 22.52 |
| Official | 2 | 12,514 / 129,246 | 30.76 | 26.03 | 26.68 | 28.51 | 22.82 |
| Official | 3 | 12,595 / 129,342 | 30.81 | 26.37 | 26.61 | 28.50 | 22.62 |

The next table gives two separate ways to quantify the gap. For
example, of 12,550 low starts in Budget30 seed 1, 5,810 errors were
above the limit. Even with unrestricted improvements, changing
fewer than 984 of those motions could not bring P95 within the limit.
Alternatively, reducing **all** 12,550 errors by 4.5 mm sufficed.
Any smaller uniform cut on the 0.1 mm grid fell short.

| Recipe | Seed | Fewest edits below 0.75 m | Above limit below 0.75 m | Cut below 0.55 m (mm) | Cut below 0.75 m (mm) | Cut at all heights (mm) |
|---|---:|---:|---:|---:|---:|---:|
| Budget30 | 1 | 984 | 5,810 | 6.3 | 4.5 | 2.2 |
| Budget30 | 2 | 887 | 5,824 | 5.8 | 4.3 | 2.1 |
| Budget30 | 3 | 1,070 | 5,861 | 6.8 | 4.9 | 2.4 |
| Official | 1 | 2,260 | 6,249 | 13.5 | 9.7 | 4.2 |
| Official | 2 | 2,960 | 6,305 | 20.8 | 12.7 | 4.8 |
| Official | 3 | 2,603 | 6,341 | 16.1 | 10.9 | 4.5 |

Starts below 0.75 m account for less than 10% of each pair. On
Budget30 they are a plausible training target. An experiment could
compare extra sampling of these motions with uniform sampling at the
same training budget. It would need to check falls, errors outside
the targeted group, root tracking and both stress tests again. On
Official, matching the better of the two measurements on low starts
alone would leave a gap. No change to either policy was tested here.

## Reproduce the check

Try the [Budget30](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/robust/poseTarget)
or [Official](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/official/comparison/robust/poseTarget)
view in the explorer. It compares unrounded values and leaves
the leaderboard unchanged. The two public files for
[Budget30](../benchmarks/budget30_g1_v1/comparison-pose-target.json)
and [Official](../benchmarks/official_g1_v1/comparison-pose-target.json)
include the first passing and preceding values. In `uniform`,
`amount` counts tenths of a millimeter. In `minimum` it counts motions.

Use the verified BONES store and paired private final run directories
in seed order, as for the [tail counts](pose-tail.md#reproduce-the-counts).
Change the recipe and all six run directories together for Official.

```bash
python -m tools.pose_tail --target --store "$BONES_STORE" \
  --report benchmarks/budget30_g1_v1/comparison.json --candidate xmimic \
  --pair "$X1" "$P1" --pair "$X2" "$P2" --pair "$X3" "$P3" \
  --out runs/pose-target-budget30.json
cmp runs/pose-target-budget30.json benchmarks/budget30_g1_v1/comparison-pose-target.json
```
