# Failure timing on Full-323K

[Open the timing panel](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/full323k/official/comparison/nominal/failed/exposure)
for Full-323K Official under nominal control. It uses all 323,439 training motions and
lets you vary the observation window. It is independent of the 512-clip
development measures above it.

For a comparison on identical motions, see the
[nine-policy analysis](../../docs/shared-failures.md#results-for-the-nine-official-policies).
It also pairs each Full policy with its BONES-trained counterpart.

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

| Seed | Completed | Failed | BONES-SEED | Motion Decode | 100STYLE | Save time |
|---|---:|---:|---:|---:|---:|---:|
| [1](mn-official-s1.json) | 323,349 | 90 | 10 | 80 | 0 | 892.79 s |
| [2](mn-official-s2.json) | 323,289 | 150 | 21 | 129 | 0 | 892.76 s |
| [3](mn-official-s3.json) | 323,322 | 117 | 11 | 106 | 0 | 892.83 s |

| Seed | Source | Failed / motions | Simulated hours | Failures per hour | Failed by 1 s / eligible | Failed by 2 s / eligible |
|---|---|---:|---:|---:|---:|---:|
| 1 | BONES-SEED | 10 / 129,514 | 262.24 | 0.0381 | 0 / 129,482 | 4 / 127,923 |
| 1 | Motion Decode | 80 / 190,172 | 919.03 | 0.0870 | 3 / 190,172 | 5 / 190,165 |
| 1 | 100STYLE | 0 / 3,753 | 19.61 | 0 | 0 / 3,753 | 0 / 3,753 |
| 2 | BONES-SEED | 21 / 129,514 | 262.22 | 0.0801 | 0 / 129,482 | 0 / 127,923 |
| 2 | Motion Decode | 129 / 190,172 | 918.95 | 0.1404 | 8 / 190,172 | 16 / 190,165 |
| 2 | 100STYLE | 0 / 3,753 | 19.61 | 0 | 0 / 3,753 | 0 / 3,753 |
| 3 | BONES-SEED | 11 / 129,514 | 262.23 | 0.0419 | 1 / 129,482 | 1 / 127,923 |
| 3 | Motion Decode | 106 / 190,172 | 918.92 | 0.1154 | 37 / 190,172 | 38 / 190,165 |
| 3 | 100STYLE | 0 / 3,753 | 19.61 | 0 | 0 / 3,753 | 0 / 3,753 |

The [three-seed counts](mn-official-overlap.json) below describe
nominal failures. The last column counts motions that failed in all
three seeds as a fraction of those that failed in at least one.

| Source and horizon | Never failed | One seed | Two seeds | Three seeds | Three / any |
|---|---:|---:|---:|---:|---:|
| Motion Decode, 1 s | 190,126 | 44 | 2 | 0 | 0 / 46 |
| Motion Decode, 2 s | 190,111 | 49 | 5 | 0 | 0 / 54 |
| Motion Decode, whole | 189,902 | 229 | 37 | 4 | 4 / 270 |
| BONES-SEED, whole | 129,474 | 38 | 2 | 0 | 0 / 40 |
| 100STYLE, whole | 3,753 | 0 | 0 | 0 | — |

On Motion Decode, MimicNow missed more distinct motions than XMimic
under nominal control (270 versus 114). But just **4 of 270** failed
in all three MimicNow seeds, compared with **29 of 114** for XMimic.
By two seconds, no motion had failed in every MimicNow seed.
These counts measure repetition across seeds of each tracker. They
cannot tell us which motions the two methods have in common.

### MimicNow under perturbations

The following counts use all 323,439 motions. The middle columns
count distinct motions. The last column counts each failed seed separately.

| Condition | 0 seeds | 1 seed | 2 seeds | 3 seeds | Failed policy and motion pairs |
|---|---:|---:|---:|---:|---:|
| Nominal | 323,129 | 267 | 39 | 4 | 357 |
| 20 ms delay | 321,691 | 1,382 | 293 | 73 | 2,187 |
| Randomized dynamics | 322,496 | 782 | 126 | 35 | 1,139 |

With a fixed delay, 1,748 motions failed in at least one seed, up
from 310 under nominal control. Only 73 failed in all three delayed
runs. Motion Decode accounted for 64 of those 73 motions. The
[per-source counts](mn-official-overlap.json) also include randomized
dynamics, where all three seeds failed on 35 motions.

## PartyMimic Official

| Seed | Completed | Failed | BONES-SEED | Motion Decode | 100STYLE | Save time |
|---|---:|---:|---:|---:|---:|---:|
| [1](party-official-s1.json) | 322,060 | 1,379 | 413 | 964 | 2 | 1,549.57 s |
| [2](party-official-s2.json) | 322,363 | 1,076 | 362 | 706 | 8 | 1,574.93 s |
| [3](party-official-s3.json) | 322,253 | 1,186 | 384 | 800 | 2 | 1,556.19 s |

| Seed | Source | Failed / motions | Simulated hours | Failures per hour | Failed by 1 s / eligible | Failed by 2 s / eligible |
|---|---|---:|---:|---:|---:|---:|
| 1 | BONES-SEED | 413 / 129,514 | 261.79 | 1.5776 | 37 / 129,482 | 114 / 127,923 |
| 1 | Motion Decode | 964 / 190,172 | 917.65 | 1.0505 | 10 / 190,172 | 26 / 190,165 |
| 1 | 100STYLE | 2 / 3,753 | 19.60 | 0.1020 | 0 / 3,753 | 0 / 3,753 |
| 2 | BONES-SEED | 362 / 129,514 | 261.82 | 1.3826 | 68 / 129,482 | 134 / 127,923 |
| 2 | Motion Decode | 706 / 190,172 | 917.94 | 0.7691 | 12 / 190,172 | 25 / 190,165 |
| 2 | 100STYLE | 8 / 3,753 | 19.59 | 0.4084 | 0 / 3,753 | 0 / 3,753 |
| 3 | BONES-SEED | 384 / 129,514 | 261.84 | 1.4665 | 11 / 129,482 | 62 / 127,923 |
| 3 | Motion Decode | 800 / 190,172 | 917.86 | 0.8716 | 10 / 190,172 | 22 / 190,165 |
| 3 | 100STYLE | 2 / 3,753 | 19.60 | 0.1020 | 0 / 3,753 | 0 / 3,753 |

The [three-seed counts](party-official-overlap.json) below describe
nominal failures. The last column counts motions that failed in all
three seeds as a fraction of those that failed in at least one.

| Source and horizon | Never failed | One seed | Two seeds | Three seeds | Three / any |
|---|---:|---:|---:|---:|---:|
| Motion Decode, 1 s | 190,145 | 23 | 3 | 1 | 1 / 27 |
| Motion Decode, 2 s | 190,105 | 49 | 9 | 2 | 2 / 60 |
| Motion Decode, whole | 188,449 | 1,119 | 461 | 143 | 143 / 1,723 |
| BONES-SEED, whole | 128,660 | 607 | 189 | 58 | 58 / 854 |
| 100STYLE, whole | 3,741 | 12 | 0 | 0 | 0 / 12 |

Of the 1,723 Motion Decode clips on which at least one PartyMimic
policy failed, 143 failed for all three seeds. Only two had failed
for all three by two seconds. For XMimic the corresponding counts
were 29 and 27. Similar counts of early failures can hide different
patterns of failure later in a motion.

### PartyMimic under perturbations

The following counts use all 323,439 motions. The middle columns
count distinct motions. The last column counts each failed seed separately.

| Condition | 0 seeds | 1 seed | 2 seeds | 3 seeds | Failed policy and motion pairs |
|---|---:|---:|---:|---:|---:|
| Nominal | 320,850 | 1,738 | 650 | 201 | 3,641 |
| 20 ms delay | 321,535 | 1,501 | 330 | 73 | 2,380 |
| Randomized dynamics | 321,472 | 1,521 | 365 | 81 | 2,494 |

Each seed had fewer failures with a 20 ms delay than under nominal
control. This pattern varied by source. The number of distinct Motion
Decode clips that failed in at least one seed fell from 1,723 to
1,148, while the count on 100STYLE rose from 12 to 41. See the
[per-source counts](party-official-overlap.json). A lower total can
hide new failures on previously successful motions.

## Would a two-second replay change the ordering?

**MimicNow and XMimic reversed order in seeds 1 and 2.** On Motion
Decode, MimicNow lost 27 and 28 fewer motions than XMimic through
the first two seconds. By the end, it had lost 31 and 56 more.
**Seed 3 did not reverse.** MimicNow lost six more motions early
and 50 more by the end. In all three seeds, more motions failed
after two seconds with MimicNow than with XMimic.

We selected the two-second cutoff after observing seed 1. The other
two seeds provide one replication and one exception to the reversal.
Every row uses the same 190,165 Motion Decode motions scheduled to
reach two seconds. All nine policies completed the seven shorter
motions.

| Seed | Tracker | Eligible | Through 2 s | Later | By the end |
|---|---|---:|---:|---:|---:|
| 1 | MimicNow | 190,165 | 5 | 75 | 80 |
| 1 | PartyMimic | 190,165 | 26 | 938 | 964 |
| 1 | XMimic | 190,165 | 32 | 17 | 49 |
| 2 | MimicNow | 190,165 | 16 | 113 | 129 |
| 2 | PartyMimic | 190,165 | 25 | 681 | 706 |
| 2 | XMimic | 190,165 | 44 | 29 | 73 |
| 3 | PartyMimic | 190,165 | 22 | 778 | 800 |
| 3 | XMimic | 190,165 | 32 | 24 | 56 |
| 3 | MimicNow | 190,165 | 38 | 68 | 106 |

PartyMimic lost fewer motions than XMimic by two seconds in all
three seeds, then lost more by the end in all three. The early
advantage ranged from 6 to 19 motions. By the end the gap ranged
from 633 to 915 in the other direction. This comparison is descriptive.

The [timing panel](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/full323k/official/comparison/nominal/failed/exposure)
splits each bar at the selected time. Both segments show failures
per 10,000 eligible motions. The later segment spans the rest of each
motion, which can be much longer than two seconds. See the
[follow-up plan](../../docs/failure-timing.md#does-the-order-of-trackers-change-after-two-seconds).
