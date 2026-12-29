# Failure timing on Full-323K

[Open the explorer](../index.html#dev) and choose Full-323K, Official,
nominal control. The timing panel uses all 323,439 training motions and
lets you vary the observation window. It is independent of the 512-clip
development measures above it.

## XMimic Official

The last saves of seeds 1 and 2 both reached 99.9% on all 323,439
motions under nominal control. Both exceeded the 32 failures allowed
for 99.99%. Each of the 22 earlier saves per seed had at least
35 [verified failures](../cpu_replay_v1/#did-xmimic-reach-9999-on-full).
This rules out 99.99% for both runs. The [first-pass record](../g1_dev_v1/full323k.json)
still has unresolved earlier saves for 99.9%. The save times below
give upper bounds for that target.

| Seed | Save time | Completed | Failed | BONES-SEED | Motion Decode | 100STYLE |
|---|---:|---:|---:|---:|---:|---:|
| [1](xm-official-s1.json) | 81.62 s | 323,384 | 55 | 6 | 49 | 0 |
| [2](xm-official-s2.json) | 87.40 s | 323,364 | 75 | 2 | 73 | 0 |

| Seed | Source | Failed / motions | Simulated hours | Failures per hour | Failed by 1 s / eligible | Failed by 2 s / eligible |
|---|---|---:|---:|---:|---:|---:|
| 1 | BONES-SEED | 6 / 129,514 | 262.24 | 0.0229 | 0 / 129,482 | 2 / 127,923 |
| 1 | Motion Decode | 49 / 190,172 | 919.01 | 0.0533 | 30 / 190,172 | 32 / 190,165 |
| 1 | 100STYLE | 0 / 3,753 | 19.61 | 0 | 0 / 3,753 | 0 / 3,753 |
| 2 | BONES-SEED | 2 / 129,514 | 262.24 | 0.0076 | 0 / 129,482 | 0 / 127,923 |
| 2 | Motion Decode | 73 / 190,172 | 918.94 | 0.0794 | 33 / 190,172 | 44 / 190,165 |
| 2 | 100STYLE | 0 / 3,753 | 19.61 | 0 | 0 / 3,753 | 0 / 3,753 |

Motion Decode had 5.56 and 24.86 times as many failures per motion as
BONES in seeds 1 and 2. Per simulated hour those ratios fell to 2.33
and 10.42. The ratios are sensitive to the small number of BONES
failures. In the first second the policies failed 30 and 33 Motion
Decode clips and no BONES clips. Longer exposure alone cannot account
for those early failures. The [start-height analysis](../../docs/start-height.md#which-starts-do-the-pairs-miss)
accounts for all 190,172 Motion Decode motions and separates those
used to select the height and speed thresholds.

The denominator at each horizon includes clips long enough to reach it,
even if the policy fell earlier. No Motion Decode or 100STYLE clip reaches
40 seconds. The rate there is undefined. See the [analysis plan and
reproduction steps](../../docs/failure-timing.md) before comparing sources
or seeds. All rates describe the observed motions under CPU MuJoCo.
