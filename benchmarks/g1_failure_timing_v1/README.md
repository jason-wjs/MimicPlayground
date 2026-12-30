# Failure timing on Full-323K

[Open the timing panel](../index.html#dev/full323k/official/comparison/nominal/failed/exposure)
for Full-323K Official under nominal control. It uses all 323,439 training motions and
lets you vary the observation window. It is independent of the 512-clip
development measures above it.

## XMimic Official

All three last saves reached 99.9% on the complete library under
nominal control. None reached 99.99%, which permits 32 failures.
Each of the 22 earlier saves per seed had at least
34 [verified failures](../cpu_replay_v1/#did-xmimic-reach-9999-on-full).
This rules out 99.99% for all 69 saves. The [first-pass record](../g1_dev_v1/full323k.json)
still has unresolved earlier saves for 99.9%. The save times below
give upper bounds for that target.

| Seed | Save time | Completed | Failed | BONES-SEED | Motion Decode | 100STYLE |
|---|---:|---:|---:|---:|---:|---:|
| [1](xm-official-s1.json) | 81.62 s | 323,384 | 55 | 6 | 49 | 0 |
| [2](xm-official-s2.json) | 87.40 s | 323,364 | 75 | 2 | 73 | 0 |
| [3](xm-official-s3.json) | 86.23 s | 323,375 | 64 | 8 | 56 | 0 |

### Which motions fail repeatedly?

Of the **114 distinct Motion Decode clips** that failed at least once,
**29 (25.4%)** failed for all three policies. Of those 29, **27** had
already failed for all three within the first second. At the other
extreme, 79 clips failed for only one seed. The 178 failed replays
therefore represent 114 motions. Each row below counts a motion once.

| Source and horizon | Never failed | One seed | Two seeds | Three seeds | Three / any |
|---|---:|---:|---:|---:|---:|
| Motion Decode, 1 s | 190,133 | 11 | 1 | 27 | 27 / 39 |
| Motion Decode, 2 s | 190,113 | 23 | 2 | 27 | 27 / 52 |
| Motion Decode, whole | 190,058 | 79 | 6 | 29 | 29 / 114 |
| BONES-SEED, whole | 129,502 | 10 | 0 | 2 | 2 / 12 |
| 100STYLE, whole | 3,753 | 0 | 0 | 0 | — |

The [joint histogram](xm-official-overlap.json) keeps the duration band
and each policy's failure interval. All 190,172 Motion Decode references
last at least one second. Seven are shorter than two seconds. A clip
can share a source recording with others, so this comparison cannot
establish how often failures recur on unseen recordings.

### How often does the same motion fail under a perturbation?

For each condition, count the number of seeds that fail each of the
323,439 motions. Each row uses the same three final policies. A motion
that fails in every seed contributes once to the **3 seeds** column
and three times to the last column.

| Condition | 0 seeds | 1 seed | 2 seeds | 3 seeds | Failed policy and motion pairs |
|---|---:|---:|---:|---:|---:|
| Nominal | 323,313 | 89 | 6 | 31 | 194 |
| 20 ms delay | 321,927 | 1,084 | 301 | 127 | 2,067 |
| Randomized dynamics | 322,916 | 372 | 96 | 55 | 729 |

Under fixed delay, 1,512 distinct motions failed at least once and
127 failed for all three seeds. On Motion Decode alone, 106 of the
1,161 affected motions failed for all three. The
[per-source counts](xm-official-overlap.json) group failures by
condition. To identify a new failure on a previously successful
motion, [match outcomes across conditions](../../docs/stress-overlap.md).

### How much of the difference is exposure?

| Seed | Source | Failed / motions | Simulated hours | Failures per hour | Failed by 1 s / eligible | Failed by 2 s / eligible |
|---|---|---:|---:|---:|---:|---:|
| 1 | BONES-SEED | 6 / 129,514 | 262.24 | 0.0229 | 0 / 129,482 | 2 / 127,923 |
| 1 | Motion Decode | 49 / 190,172 | 919.01 | 0.0533 | 30 / 190,172 | 32 / 190,165 |
| 1 | 100STYLE | 0 / 3,753 | 19.61 | 0 | 0 / 3,753 | 0 / 3,753 |
| 2 | BONES-SEED | 2 / 129,514 | 262.24 | 0.0076 | 0 / 129,482 | 0 / 127,923 |
| 2 | Motion Decode | 73 / 190,172 | 918.94 | 0.0794 | 33 / 190,172 | 44 / 190,165 |
| 2 | 100STYLE | 0 / 3,753 | 19.61 | 0 | 0 / 3,753 | 0 / 3,753 |
| 3 | BONES-SEED | 8 / 129,514 | 262.24 | 0.0305 | 0 / 129,482 | 3 / 127,923 |
| 3 | Motion Decode | 56 / 190,172 | 919.02 | 0.0609 | 31 / 190,172 | 32 / 190,165 |
| 3 | 100STYLE | 0 / 3,753 | 19.61 | 0 | 0 / 3,753 | 0 / 3,753 |

Motion Decode had 5.56, 24.86 and 4.77 times as many failures per motion as
BONES in seeds 1, 2 and 3. Per simulated hour those ratios fell to 2.33,
10.42 and 2.00. The ratios are sensitive to the small number of BONES
failures. In the first second the policies failed 30, 33 and 31 Motion
Decode clips and no BONES clips. Longer exposure alone cannot account
for those early failures. The [start-height analysis](../../docs/start-height.md#which-starts-do-the-pairs-miss)
accounts for all 190,172 Motion Decode motions and separates those
used to select the height and speed thresholds.

The denominator at each horizon includes clips long enough to reach it,
even if the policy fell earlier. No Motion Decode or 100STYLE clip reaches
40 seconds. The rate there is undefined. See the [analysis plan and
reproduction steps](../../docs/failure-timing.md) before comparing sources
or seeds. All rates describe the observed motions under CPU MuJoCo.


## MimicNow Official

The [first seed](mn-official-s1.json) finished 323,349 of 323,439 motions
under nominal control at the 892.79-second save. It missed 10 on
BONES-SEED, 80 on Motion Decode and none on 100STYLE. The fixed
512-clip development set had no nominal failures at that save.

| Seed | Source | Failed / motions | Simulated hours | Failures per hour | Failed by 1 s / eligible | Failed by 2 s / eligible |
|---|---|---:|---:|---:|---:|---:|
| 1 | BONES-SEED | 10 / 129,514 | 262.24 | 0.0381 | 0 / 129,482 | 4 / 127,923 |
| 1 | Motion Decode | 80 / 190,172 | 919.03 | 0.0870 | 3 / 190,172 | 5 / 190,165 |
| 1 | 100STYLE | 0 / 3,753 | 19.61 | 0 | 0 / 3,753 | 0 / 3,753 |

## PartyMimic Official

The [first seed](party-official-s1.json) completed 322,060 of 323,439
motions under nominal control at its 1,549.57-second save. The fixed
512-motion screen recorded one failure. The full replay recorded 1,379.

| Seed | Source | Failed / motions | Simulated hours | Failures per hour | Failed by 1 s / eligible | Failed by 2 s / eligible |
|---|---|---:|---:|---:|---:|---:|
| 1 | BONES-SEED | 413 / 129,514 | 261.79 | 1.5776 | 37 / 129,482 | 114 / 127,923 |
| 1 | Motion Decode | 964 / 190,172 | 917.65 | 1.0505 | 10 / 190,172 | 26 / 190,165 |
| 1 | 100STYLE | 2 / 3,753 | 19.60 | 0.1020 | 0 / 3,753 | 0 / 3,753 |

## Would a two-second replay change the ordering?

**Yes, for Motion Decode at seed 1.** In the first two seconds,
MimicNow lost 27 fewer motions than XMimic. It lost another 75 motions
after the cutoff, compared with 17 for XMimic. PartyMimic also lost
fewer than XMimic in the first two seconds, then lost 938 more.
All three policies completed the seven shorter motions excluded from
the table.

| Seed | Tracker | Eligible | Through 2 s | Later | By the end |
|---|---|---:|---:|---:|---:|
| 1 | MimicNow | 190,165 | 5 | 75 | 80 |
| 1 | PartyMimic | 190,165 | 26 | 938 | 964 |
| 1 | XMimic | 190,165 | 32 | 17 | 49 |

The [timing panel](../index.html#dev/full323k/official/1/nominal/failed/exposure)
splits each bar at the selected time. Both segments show failures
per 10,000 eligible motions. The later segment spans the rest of each
motion, which can be much longer than two seconds. These are different
training schedules and a single matched seed. See the
[follow-up plan](../../docs/failure-timing.md#does-the-order-of-trackers-change-after-two-seconds).
