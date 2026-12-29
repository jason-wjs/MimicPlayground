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

### Sensitivity to height mismatch

We added this check after matching, during draw 0 and before observing
new outcomes. Every pair has equal duration. The 95th percentile height
gap is 3.70 mm but the maximum is 348.43 mm. Report how far the primary
rate difference (cases minus controls) can move if we remove **any 54
pairs**, rounding 5% up. This covers excluding every pair with a height
gap above 5 mm. First give each undecided case the least favorable
outcome and each undecided control the most favorable one. Remove the
54 largest case-minus-control differences to get a lower bound. Reverse
both choices for the upper bound. This deterministic check addresses
the influence of a small number of pairs. It gives no sampling interval.

## Results

The [aggregate](../benchmarks/g1_recipe_pairs_v1/draws/xm.json) covers
51,600 CPU MuJoCo rollouts. **60 of 1,075 cases (5.58%)** and **29 of
1,075 controls (2.70%)** crossed the 5 mm threshold at all three training
seeds in at least two new draws. Only 18 cases and five controls did so
in all three draws. A regression that recurred across training seeds on
the original draw rarely persisted across new perturbations.

| Draw | Cases Y / N / U | Controls Y / N / U |
|---|---:|---:|
| Original, repeated | 1,075 / 0 / 0 | 0 / 1,075 / 0 |
| New 1 | 110 / 965 / 0 | 63 / 1,012 / 0 |
| New 2 | 112 / 962 / 1 | 54 / 1,021 / 0 |
| New 3 | 99 / 975 / 1 | 54 / 1,021 / 0 |
| At least two of three new draws | 60 / 1,015 / 0 | 29 / 1,046 / 0 |

All 18 new rollouts finished for 1,073 cases and all 1,075 controls.
Each of the two remaining cases had two definite negatives, so neither
could reach the threshold. The lower and upper bounds coincide. Here
are the matched pairs for the primary outcome.

| Case ＼ control | Yes | No | Undecided |
|---|---:|---:|---:|
| Yes | 7 | 53 | 0 |
| No | 22 | 993 | 0 |
| Undecided | 0 | 0 | 0 |

The difference is **+2.88 percentage points**, from 53 case-only and 22
control-only pairs. All pairs have equal durations. Absolute starting
height gaps have median 0.028 mm, P95 3.701 mm and maximum 348.426 mm.
Removing any 54 pairs permits differences from **−2.15 to +5.19 points**.
That worst-case range includes zero. It does not tell us which pairs
had large height gaps or what would happen if we removed just those pairs.

On the original draw all 12,900 rollouts finished. Of these, 12,841
reproduced the original local MPJPE exactly. The P95 absolute change was
zero and the maximum was 0.00419 mm. All 2,150 classifications agreed.
For follow-up experiments, use fresh dynamics draws before treating
these motions as persistent training failures.

## Reproduce the study

First [build the original consistency report](results.md#check-whether-the-same-motions-improve-across-seeds).
Each private `final` directory must have the exported `policy.onnx` and
`policy.check.npz` alongside it. On a shared Linux host using cgroup v2
we used a single CPU worker with these memory limits.

```bash
.venv/bin/mplay recipe-draws "$O1" "$B1" "$O2" "$B2" "$O3" "$B3" \
  --method xmimic --store "$BONES" --xml "$G1_XML" \
  --official benchmarks/official_g1_v1/comparison.json \
  --budget30 benchmarks/budget30_g1_v1/comparison.json \
  --consistency benchmarks/g1_recipe_pairs_v1/consistency/xm.json \
  --max-anon-shmem-slab-mib 358400 --pause-on-full-psi \
  --private runs/draws/xm --out runs/xm-draws.json
```

The two cgroup flags are optional. The command checks the available
memory before dispatch, verifies the input policies and rebuilds results
from all six original replay directories. Repeat the command after an
interruption to resume. Keep the entire `--private` directory private.
It includes a frozen sample description, sealed batches and completed
per-policy errors. Only `--out` holds the shareable aggregate.

The original XMimic summaries include the ONNX and XML hashes, MuJoCo
and ONNX Runtime versions. They lack the parity fixture digest, NumPy
version and evaluator file hashes. We check parity when loading each
policy and record the current environment for the follow-up. The
draw 0 replication measures agreement on the selected sample.

Outcome letters and the row and column order of `paired` are `Y`, `N`,
`U` for positive, negative and unknown. Rows represent cases and columns
represent their controls. The `repeat.classifications` rows instead
represent the original cases and controls. Each row has the same three
outcome columns. Failure vectors follow the six policies in command
order. A motion counted by `possible` may already be in `certain`.

## Add the aggregate to the explorer

Place that one aggregate under `benchmarks/g1_recipe_pairs_v1/draws/`
next to the `consistency/` folder. A custom dashboard build takes
`--recipe-draws` alongside the three seed pairs, consistency table and
two ranked groups. The reader checks the six policy identities and
sample size, reconciles the per-draw counts with the outcome patterns
and verifies the paired table against both groups.

Open a final policy, select randomized dynamics for the recipe
comparison and expand **Do changes repeat across seeds?**. Switch
between the primary outcome, the three single draws and the repeated
original. A range includes all possible resolutions of undecided cases.
It does not express statistical confidence.
