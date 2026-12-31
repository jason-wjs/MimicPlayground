# Does training on Full-323K change tracking on BONES?

Both training libraries include the same 129,514 BONES motions. We
matched motion IDs and starting joint positions, then replayed the
final Official policies in CPU MuJoCo. Training time, motion mix and some
data loaders also changed. These are comparisons on training motions.
For transfer, see the [296 held-out motions](../scaling_g1_v1/).

**Across all nine matched pairs, the policy trained on Full-323K
had higher mean pose and root errors on BONES.** For XMimic, mean local pose error
rose by 0.564 mm on the original training motions. On the 295
held-out motions that all six XMimic policies completed, it fell
from 15.13 to 10.81 mm. These measurements describe different
populations. The [Full-323K leaderboard](../full323k_official_g1_v1/)
measures tracking on the entire training library.

## Same motions, six policies per tracker

For each tracker, keep the motions that all six policies completed
under nominal control. Compare the two training libraries within
each seed, then average the three changes equally. **Change** means
Full-323K minus BONES. Negative values indicate lower error after
training on Full-323K. Each tracker has its own common set. A separate
[18-policy comparison](../../docs/shared-failures.md#changes-on-the-bones-block)
uses the same motions for all three trackers.

| Tracker | Common motions | Mean pose change (mm) | Mean drift change (cm) | Lost, seeds 1 / 2 / 3 | Recovered, seeds 1 / 2 / 3 |
|---|---:|---:|---:|---:|---:|
| [XMimic](consistency/xm-official.json) | 129,500 | 0.564 | 0.822 | 6 / 2 / 8 | 0 / 1 / 1 |
| [MimicNow](consistency/mn-official.json) | 129,470 | 1.503 | 4.226 | 10 / 21 / 11 | 3 / 0 / 1 |
| [PartyMimic](consistency/party-official.json) | 128,482 | 1.321 | 3.150 | 364 / 277 / 311 | 82 / 182 / 98 |

We count losses and recoveries on all 129,514 motions separately for
each seed. A loss means that only the policy trained on BONES
finished. A recovery means the policy trained on Full-323K was
the only one to finish.

## Changes by seed

Pose is mean local MPJPE in millimetres. Drift is horizontal root
error in centimetres. Both columns use the six-policy intersection
above. The linked two-policy files also give errors on each pair's
own shared successes, which can include more motions. Changes use
unrounded means.

| Tracker | Seed | BONES pose | Full pose | Change | BONES drift | Full drift | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| XMimic | [1](xm-official-s1.json) | 15.491 | 16.088 | 0.597 | 5.193 | 6.104 | 0.912 |
| XMimic | [2](xm-official-s2.json) | 15.822 | 16.241 | 0.419 | 5.364 | 6.143 | 0.779 |
| XMimic | [3](xm-official-s3.json) | 15.809 | 16.487 | 0.678 | 5.425 | 6.202 | 0.777 |
| MimicNow | [1](mn-official-s1.json) | 22.280 | 22.945 | 0.665 | 6.761 | 10.683 | 3.922 |
| MimicNow | [2](mn-official-s2.json) | 20.796 | 23.787 | 2.991 | 6.785 | 11.603 | 4.818 |
| MimicNow | [3](mn-official-s3.json) | 21.468 | 22.323 | 0.854 | 6.603 | 10.542 | 3.939 |
| PartyMimic | [1](party-official-s1.json) | 12.659 | 13.804 | 1.145 | 15.272 | 18.275 | 3.003 |
| PartyMimic | [2](party-official-s2.json) | 12.343 | 13.848 | 1.504 | 15.212 | 18.562 | 3.350 |
| PartyMimic | [3](party-official-s3.json) | 12.532 | 13.847 | 1.314 | 15.416 | 18.513 | 3.097 |

## How often does the direction repeat?

Count one motion when all three seeds favor the stated training
library on that measure. A tie or a change of direction across
seeds on either measure places the motion in the last column.
Each row sums to the number of common motions for that tracker.

| Tracker | Both favor BONES | Both favor Full | Pose favors BONES, drift favors Full | Pose favors Full, drift favors BONES | Tie or mixed direction |
|---|---:|---:|---:|---:|---:|
| XMimic | 11,258 | 5,301 | 2,676 | 1,321 | 108,944 |
| MimicNow | 19,259 | 1,839 | 951 | 4,468 | 102,953 |
| PartyMimic | 24,533 | 2,939 | 2,846 | 1,198 | 96,966 |

The [analysis plan and commands](../../docs/full323k.md#did-the-larger-library-change-tracking-on-bones)
explain the identity checks and source breakdowns. Select a final
policy in the [interactive explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/full323k/official/comparison/trade)
and expand **BONES → Full-323K** for the two stress conditions.
