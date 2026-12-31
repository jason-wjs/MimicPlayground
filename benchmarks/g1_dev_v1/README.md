# G1 development replays

Open [Development results](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev)
to compare the **last eligible save** of each training run on a fixed
sample. The two **Full** columns show full-library results when the
same policy appears in the [BONES Official](../official_g1_v1/),
[BONES Budget30](../budget30_g1_v1/) or
[Full-323K Official](../full323k_official_g1_v1/) comparison.
Development scores do not enter the rankings.

| Training set | Aggregate | Evaluation |
|---|---|---|
| BONES-SEED | [bones129k.json](bones129k.json) | 512 of 129,514 training motions |
| Full-323K | [full323k.json](full323k.json) | 512 of 323,439 training motions |

Each library has its own fixed selection. For comparisons across training
sets, use [the 296 reserved motions](../scaling_g1_v1/). For comparisons
on these development sets, match the library, recipe, seed and condition.
Seed 0 is calibration. The official recipe uses each method's stopping
rule. Budget30 gives each trainer 1,800 seconds including initialization
and compilation. The last logged update can be later than the last save
written within budget.

## What a clean subset can miss

Among the nine BONES official final policies from XMimic, MimicNow
and PartyMimic at seeds 1–3, eight completed
every nominal development motion. Six of those eight later failed on
the full library. Under 20 ms delay, all eight policies that passed the
development check failed at least one full-library motion. These counts
describe the observed policies and the fixed 512-clip selection. They
do not estimate a failure rate for unseen policies.

The [Full-323K timing analysis](../g1_failure_timing_v1/) uses the same
policy identities but includes every training motion. Inspect
[failure counts and exposure by source](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/full323k/official/comparison/nominal/failed/exposure)
under nominal control.

### How often would a random sample catch a failure?

MimicNow seed 3 in Budget30 finished all 512 development motions.
The complete replay found three nominal failures. A uniform draw of
512 distinct motions would have only a **1.18%** chance of including
at least one of those three. Even 4,096 would give only 9.19%.

These examples use the final saves under nominal control. The first
two counts are observations. The last three columns describe hypothetical
draws from the same library, holding the outcome of every motion fixed.
The final column gives the smallest draw size with at least a 95% chance
of finding one or more failures.

| Policy and seed | Failed on fixed 512 | Failed on full library | Chance with 512 | Chance with 4,096 | Motions for 95% |
|---|---:|---:|---:|---:|---:|
| [BONES · XMimic Official 2](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/official/2/nominal/failed/sampling) | 0 | 1 | 0.40% | 3.16% | 123,039 |
| [BONES · MimicNow Budget30 3](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/3/nominal/failed/sampling) | 0 | 3 | 1.18% | 9.19% | 81,801 |
| [BONES · PartyMimic Budget30 2](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/2/nominal/failed/sampling) | 0 | 108 | 34.82% | 96.90% | 3,542 |
| [BONES · NablaMimic Official 1](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/official/1/nominal/failed/sampling) | 10 | 1,819 | 99.93% | >99.99% | 212 |
| [Full · XMimic Official 1](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/full323k/official/1/nominal/failed/sampling) | 0 | 55 | 8.35% | 50.39% | 17,145 |

For a library of size `N` containing `F` failures, the chance that a
uniform sample of `n` motions without replacement finds one or more is
`1 − C(N − F, n) / C(N, n)`. Here `C(a, b)` counts ways to choose
`b` of `a` motions. The [calculation](../../src/mimicplayground/coverage_view.py)
compares integer counts before rounding. If the complete replay has no
failures, the chance is zero and the 95% sample size is undefined.

The fixed development set and [targeted checks](../cpu_replay_v1/#finding-counterexamples-on-bones-129k)
use their own selections. The uniform calculation cannot tell us the
probability that a new policy will pass, or certify coverage from a
subset. A single nominal failure rules out 100%. Other targets allow
more failures. Stress conditions have their own results.

Across both BONES recipes we [matched each development motion](../cpu_replay_v1/#do-failures-repeat-on-the-same-motions)
to its full replay. Every observed failure decision agreed. A clean
development check can still miss failures elsewhere in the library.

## How much of the library was available during training?

NablaMimic's two BONES recipes both run for up to 30 minutes. In seed 1,
the official policy saved at update 3,000 after its sampler had loaded
16 of 65 shards containing 32,000 motions. Budget30 saved at update 2,880
after loading all 129,514 motions. In seed 2 the last eligible official
save came at update 2,750 with the same 16 shards loaded. Seed 3 also
reached 2,750 and loaded 16 shards. Budget30 loaded all 65 in each
seed. All policies ran on the same 512 development
motions. Errors include the executed portion of failed clips.

| Seed | Recipe | Save, s | Nominal failures | 20 ms failures | Randomized failures | Nominal MPJPE, mm |
|---|---|---:|---:|---:|---:|---:|
| 1 | Official | 1,779.20 | 10 | 13 | 15 | 29.00 |
| 1 | Budget30 | 1,770.91 | 3 | 9 | 4 | 25.65 |
| 2 | Official | 1,723.85 | 13 | 21 | 16 | 28.38 |
| 2 | Budget30 | 1,794.17 | 6 | 12 | 8 | 27.78 |
| 3 | Official | 1,764.72 | 8 | 12 | 8 | 28.38 |
| 3 | Budget30 | 1,768.98 | 9 | 15 | 16 | 27.48 |

The Budget30 policies have lower nominal mean errors in all three
seeds. In seed 3 they have more failures in all three conditions.

The [training audit](../../docs/nabla.md) verifies when each shard became
available. Individual motions may never be sampled. Rotation also changes
how often the collector restarts, and the two recipes save at different
intervals. The [training code revisions](../g1_recipe_pairs_v1/)
also differ. These results cannot isolate the effect of data exposure.

## When the number of failures stays the same

Choose a **20 ms delay** or **Randomized** condition in the development
panel. The paired table compares the same motion twice under the same
policy. A lost motion passes under nominal control and fails with the
perturbation. A recovery goes in the opposite direction. Both counts
can be positive even when the total number of failures stays the same.

Each row reports MPJPE over motions that pass both conditions for that
policy. This denominator can vary from row to row. A dash indicates
that the common set is empty. These comparisons use the development
sample. See the [checkpoint histories](../g1_curves_v1/) to study changes
between saves.

## What the numbers mean

- `saved` counts durable checkpoints, and `checkpoint_s` is the observer
  time of the one evaluated. The checkpoint and ONNX digests let you locate
  the same policy in other reports without publishing its weights.
- Where available, `gpu_samples` describes whole-device readings from
  launch through that save. Power and utilization are weighted by observed
  time. Each reading covers at most one sampling period plus one second.
  Startup and compilation count. Missing intervals have no weight. A
  sampled memory peak is a lower bound and can differ from the trainer's
  allocation counters. A short run may have only a few measurements.
- `nominal`, `delay20` and `dr` use the same controller, CPU MuJoCo model
  and motion IDs. Each condition starts a new rollout. See the [G1 protocol](../../docs/protocol.md).
- `failed` counts terminated motions. `steps` counts executed control steps.
  `progress` averages each motion's executed fraction with equal clip weight.
- A failure rules out a perfect score on that save. A 512-motion pass
  cannot certify coverage. Use [the coverage audit](../../docs/queue.md)
  to check which earlier saves still need evidence.
- For BONES Budget30 and the official recipes on both libraries, open
  **Controller latency on two CPU cores**
  to compare [independent timing measurements](../cpu_replay_v1/) of the
  same policies on 32 nominal motions.
- When `nominal_trace` is available, select **Nominal coverage by checkpoint**
  below the development table. Each mark corresponds to one saved policy.
  Move the slider to see the elapsed time and minimum known failure count.
  The targets refer to the whole library under nominal conditions.
  A pending save before an observed pass keeps the time to target unresolved.
- Error means include the executed portions of interrupted clips. A lower
  error can coincide with more early falls. Use the [paired studies](../g1_studies_v1/)
  to analyze changes in error on shared successes.

The [publication guide](../../docs/results.md) explains how to regenerate
the summaries from the private training ledger, policy export and replay
evidence. Missing runs have no result in the current snapshot.
