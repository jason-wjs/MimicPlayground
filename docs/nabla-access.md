# Does access to a motion predict better tracking?

The [BONES training logs](nabla.md#upstream-schedule-under-the-same-time-limit)
show which motion shards were available to each NablaMimic policy. In
Official, each formal seed could use only its first 16 shards before
the last durable save. Each seed saw a different permutation. This
lets us compare two policies on exactly the same motions when only one
could have trained on them.

This exploratory analysis was specified after reviewing training
schedules, aggregate development scores and the first complete
Budget30 result, before examining outcomes by shard. It uses the whole
129,514-motion benchmark. It adds no training split or ranking rule.

## Compare both directions

1. Within one recipe, use the last eligible policy of each formal
   seed, 1, 2 and 3. Verify the training logs and declared order of
   the shuffled 2,000-motion shards, including the shorter last shard.
   The actor saved at an exchange still reflects the previous working
   set. Count a shard as available only if training could use it for
   at least one update before that save.
2. Mark membership in the first two working sets, eight shards each.
   For Official, the last actors at updates 3,000, 2,750 and 2,750
   had access to exactly those sets. For Budget30, the first two
   sets match the same seed in Official. All 65 shards were available
   before each final save. The Budget30 comparison therefore concerns
   order and possible repeated exposure.
3. For a seed pair A and B, select motions in A's first 16 shards and
   outside B's first 16. Compare A and B on those motions. Repeat with
   A and B reversed. Each side contributes the same number of motions.

| Seed pair | A only | B only | Both | Neither |
|---|---:|---:|---:|---:|
| 1 and 2 | 24,000 | 24,000 | 8,000 | 73,514 |
| 1 and 3 | 28,000 | 28,000 | 4,000 | 69,514 |
| 2 and 3 | 22,000 | 22,000 | 10,000 | 75,514 |

## Measures and limits

The primary measure is the **difference in nominal failure rate** in
percentage points. Subtract the rate outside the first 16 from the
rate inside them. Average the two directions equally and show them
individually. Report all three seed pairs. Keep motions failed by
both policies in both denominators.

Secondary measures use the same comparison with 20 ms delay or
randomized dynamics. For each condition separately, compare local
MPJPE and horizontal root drift only where all three policies completed
the motion. Average differences across motions in each direction
before giving both directions equal weight. If either direction lacks
shared successes, leave the balanced error difference undefined.

A negative result means fewer failures or smaller errors for the
policy with the motion in its first 16 shards. Motions can reappear in
multiple pairs and seeds affect optimization as well as order. Actual
per-motion sampling is unknown. Compare policies within a recipe only.
The [two training revisions](../benchmarks/g1_recipe_pairs_v1/) and
their exchange schedules differ. This design cannot isolate the causal
effect of showing the trainer a particular motion.

## Official results

All three [final policies](../benchmarks/official_g1_v1/#nablamimic)
could train on 32,000 motions. The [paired counts](../benchmarks/g1_nabla_access_v1/official.json)
compare access to a motion with no access. A and B indicate the lower
and higher seed numbers. Each direction lists failures by the policy
with access first.

| Pair | A only, with / without | B only, with / without | Balanced nominal change, pp | Local MPJPE change, mm | Root XY change, cm |
|---|---:|---:|---:|---:|---:|
| 1 and 2 | 314 / 460 | 439 / 340 | −0.098 | −0.197 | −0.247 |
| 1 and 3 | 383 / 506 | 460 / 385 | −0.086 | −0.231 | −0.217 |
| 2 and 3 | 427 / 403 | 354 / 428 | −0.114 | −0.255 | −0.330 |

The same seed had fewer nominal failures on both sides in every
pair. For seeds 1 and 2, access coincided with 146 fewer failures on
the first 24,000 motions and 99 more on the second 24,000. The net
change was 47 fewer failures across 48,000 motions. Balanced differences
in both pose error and root drift favored access in all three pairs.

| Pair | 20 ms delay, pp | Randomized dynamics, pp |
|---|---:|---:|
| 1 and 2 | −0.227 | −0.010 |
| 1 and 3 | −0.132 | −0.080 |
| 2 and 3 | −0.209 | −0.175 |

Under delay, the advantage for seeds 1 and 3 held in both directions.
Seed 1 failed 778 motions against 847 on its exclusive subset. Seed 3
failed 835 against 840 on its own. The two directions had opposite
signs for the other pairs under delay and for all pairs under randomized
dynamics. The small balanced differences leave substantial variation
between seeds.

## Budget30 results

The three [final actors](../benchmarks/budget30_g1_v1/) reached 2,880,
2,880 and 2,816 updates. Each had access to all 65 shards. The
[aggregate](../benchmarks/g1_nabla_access_v1/budget30.json) compares
early and later availability. For each pair, A and B denote the lower
and higher seed numbers. Each direction gives failures with early
access followed by failures with later access on the same motions.

| Pair | A only, early / later | B only, early / later | Balanced nominal change, pp | Local MPJPE change, mm | Root XY change, cm |
|---|---:|---:|---:|---:|---:|
| 1 and 2 | 213 / 344 | 313 / 233 | −0.106 | −0.080 | −0.102 |
| 1 and 3 | 263 / 604 | 545 / 256 | −0.093 | −0.097 | +0.009 |
| 2 and 3 | 331 / 452 | 429 / 327 | −0.043 | −0.050 | +0.041 |

The two directions have opposite signs in **every pair**. In the 1
and 3 comparison, for example, seed 1 failed less often in both
subsets. With seed 1 receiving early access, the difference was
−1.218 points. With seed 3 receiving early access it was +1.032
points. Averaging gives −0.093 points. Looking at only the first
direction would substantially overstate the association with order.

| Pair | 20 ms delay, pp | Randomized dynamics, pp |
|---|---:|---:|
| 1 and 2 | −0.090 | −0.025 |
| 1 and 3 | −0.107 | −0.111 |
| 2 and 3 | −0.050 | −0.020 |

These are small average differences on overlapping subsets. They do
not establish how much changing the exchange period would improve
tracking. A controlled study would keep the initialization and update
budget fixed and vary the order independently.

## Reproduce and verify

Use a BONES [comparison report](results.md#release-a-cohort) built with
`--paired-conditions`. Supply the three private training roots for the
same recipe in seed order. Each root must include the matching training
log, working sets, final weights, ONNX export and complete CPU replay.

```bash
.venv/bin/mplay nabla-access "$S1" "$S2" "$S3" \
  --report "$COMPARISON" --out runs/shard-order.json
.venv/bin/mplay dashboard "$COMPARISON" --nabla-access runs/shard-order.json \
  --out runs/shard-order.html
```

Open **Robustness** with NablaMimic visible. The replay condition in the
seed comparison applies to both tables. Use **Inspect both directions**
to see raw counts and means for the selected seed pair. The first value
on a card always comes from the policy with that motion in its first
16 shards. All three seeds participate even when the main table is
filtered to a single seed.

The [reader](../src/mimicplayground/nabla_access.py) verifies the
observed exchanges and reconstructs the same cache permutation used
in training. It reads each replay once. The public JSON includes an
8 × 8 count table for each condition. The row indicates membership in
the first 16 shards and the column indicates failure. In both indices
bits 0, 1 and 2 correspond to seeds 1, 2 and 3. Each row gives the mean
error per seed on the motions in column zero, or null for an empty cell.

For a combined release, include one JSON per recipe in
`benchmarks/g1_nabla_access_v1/`. The explorer checks the actor
identities, schedule and row totals and verifies column totals against
the [three-seed counts](results.md#check-whether-failures-repeat-across-seeds).
Only the private evidence can reproduce each individual cell.
