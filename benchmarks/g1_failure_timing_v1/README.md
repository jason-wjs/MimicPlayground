# Failure timing on Full-323K

[Open the explorer](../index.html#dev) and choose Full-323K, Official,
nominal control. The timing panel uses all 323,439 training motions and
lets you vary the observation window. It is independent of the 512-clip
development measures above it.

## XMimic Official

The [seed 1 policy](xm-official-s1.json) saved after 81.62 seconds
completed 323,384 of 323,439 nominal replays. Its 55 failures meet
the 99.9% threshold. They exceed the 32 allowed for 99.99%. The
[first-pass record](../g1_dev_v1/full323k.json) still has unresolved
earlier saves for 99.9%. The save time gives an upper bound on when
that level was reached. Each of the 22 earlier saves has at least
35 [verified failures](../cpu_replay_v1/#did-xmimic-reach-9999-on-full).
This rules out 99.99% for this entire seed.

| Source | Failed / motions | Simulated hours | Failures per hour | Failed by 1 s / eligible | Failed by 2 s / eligible |
|---|---:|---:|---:|---:|---:|
| BONES-SEED | 6 / 129,514 | 262.24 | 0.0229 | 0 / 129,482 | 2 / 127,923 |
| Motion Decode | 49 / 190,172 | 919.01 | 0.0533 | 30 / 190,172 | 32 / 190,165 |
| 100STYLE | 0 / 3,753 | 19.61 | 0 | 0 / 3,753 | 0 / 3,753 |

Motion Decode had 5.56 times as many failures per motion as BONES
and 2.33 times as many per simulated hour. Thirty of its failures
occurred during the first second. Longer exposure alone cannot account
for those early failures. The [start-height analysis](../../docs/start-height.md#which-starts-do-the-pairs-miss)
accounts for all 190,172 Motion Decode motions and separates those
used to select the height and speed thresholds.

The denominator at each horizon includes clips long enough to reach it,
even if the policy fell earlier. No Motion Decode or 100STYLE clip reaches
40 seconds. The rate there is undefined. See the [analysis plan and
reproduction steps](../../docs/failure-timing.md) before comparing sources
or seeds. All rates describe the observed motions under CPU MuJoCo.
