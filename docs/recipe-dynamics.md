# Do XMimic regressions survive a change in dynamics?

## Analysis plan

This is a follow-up to the [six-policy comparison](../benchmarks/g1_recipe_pairs_v1/consistency/xm.json).
We selected the question after seeing those results. This plan fixes the
sample, matching, new draws and primary outcome before the new replays.
It is a diagnostic experiment. It cannot grant a benchmark result.

The G1 protocol seeds dynamics with `[42, motion_id]`. This makes a fair
comparison within a motion, but the three training seeds share **one**
disturbance draw per motion. A large regression on every seed could still
be specific to that draw.

## Fixed sample

Use the six final XMimic policies on BONES-129K, official and Budget30 at
seeds 1, 2 and 3. For each seed, subtract official from Budget30 local
MPJPE in mm. Use the original unrounded randomized-dynamics measurements.

- Cases are all 1,075 motions with a change of at least +5 mm at **each**
  seed, among 129,455 motions completed by all six policies.
- For each case in increasing motion ID order, take one unused control
  from the same six-way successes outside the case set. Require the same
  duration and starting pelvis height bin from the [stratified analysis](../src/mimicplayground/recipe_strata.py).
  Minimize absolute difference in 50 Hz interval count, then absolute
  height difference, then ID. No caliper or replacement. Stop if matching
  cannot cover all cases. Publish the matching gaps.
- Freeze a digest of the ordered pairs and a digest of the six policies.
  Never publish individual motion records, motion IDs or weights.

## CPU MuJoCo replay

Keep the state array, reference slice, initial pose, G1 XML, control and
termination rules unchanged. In each draw use the same dynamics across
all six policies for a given motion. The RNG input is
`[42, motion_id + draw * 129514]` for draws 1, 2 and 3. The offset only
selects the RNG stream. Report results under the original motion ID in
private files. Draw 0 repeats the original perturbations with the new
batch composition, using the same maximum batch size of 96. Report its
failure count, errors relative to the original replays and any changes
in the +5 mm classification. Retain the original groups even if
repeating draw 0 changes a classification.

## Primary outcome

For each new draw mark a motion positive when all six policies finish and
each of the three paired differences is at least +5 mm. Mark it negative
when all six finish and the test is false. Mark it unknown if any policy
fails, regardless of observed partial error. Draw 0 never counts toward
this outcome.

Count motions positive in **at least two of three new draws** in each
group of 1,075. Give a lower bound using only known positives and an upper
bound counting unknown draws as potential positives. Show the paired
three-by-three table of definite yes, definite no and undecided, including
the discordant counts in both directions. Also give per-draw counts and
how many motions finish all 18 new rollouts. Do not drop failures from
the primary denominators.

These are conditional rates on a selected set and its matched controls.
Matching on duration and height does not balance all aspects of motion
difficulty. The study cannot estimate the population prevalence of
regressions, identify a causal training mechanism or establish hardware
performance.
