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
