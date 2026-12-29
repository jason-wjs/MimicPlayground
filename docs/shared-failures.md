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
