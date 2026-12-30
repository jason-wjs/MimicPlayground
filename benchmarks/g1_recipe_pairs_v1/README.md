# What changes with a 30-minute training budget?

In the [explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html), select a final policy under either
**Official** or **Budget30**. The **Official → Budget30** selector compares
that policy with the one from the other recipe, whenever both have a
verified full replay. Both runs start from scratch with the same method
and seed. The official stopping rule, update schedule or data rotation
can differ. The two policies belong to separate rankings.

The pairing check requires the same trainer and observer revisions.
For [NablaMimic](../../docs/nabla.md), the official runs recorded an
extra trainer clock before publishing each checkpoint. Their launcher
also changed the device reservation and audit logic. The motion cache
and residual adapter match, but the launcher and training script hashes
differ. Read the two recipes independently. The
[development table](../g1_dev_v1/#how-much-of-the-library-was-available-during-training)
records the motions available to each sampler.

## XMimic on BONES-129K

For [seed 1](xm-s1.json), the official save reached disk at 61.64 s
and the Budget30 save at 1,793.75 s. Each policy attempted all 129,514
motions in each condition. A loss means that only the official policy
succeeded. A recovery means that only the Budget30 policy succeeded.

| Condition | Lost | Recovered | Shared successes | Mean local MPJPE, mm | Lower / higher error | Median change, mm | P95 change, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 0 | 0 | 129,514 | 15.49 → 12.81 | 121,339 / 8,175 | −2.36 | +0.20 |
| 20 ms delay | 16 | 54 | 129,442 | 17.82 → 15.34 | 109,310 / 20,132 | −1.87 | +1.42 |
| Randomized dynamics | 5 | 21 | 129,486 | 17.16 → 16.03 | 88,537 / 40,949 | −1.05 | +3.49 |

Every error comparison uses the shared successes within its row. The
percentiles summarize per-motion differences, Budget30 minus official.
Under randomization, mean error fell by 1.13 mm, yet error rose on
31.6% of shared successes. The two aggregate failure counts also hide
five new failures.

For [seed 2](xm-s2.json), the longer recipe recovered the single
nominal failure and reduced error on 95.3% of the 129,513 shared
nominal successes. With delay, seven motions failed under Budget30.
Four of them had passed under the official recipe.

| Condition | Lost | Recovered | Shared successes | Mean local MPJPE, mm | Lower / higher error | Median change, mm | P95 change, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 0 | 1 | 129,513 | 15.82 → 12.68 | 123,437 / 6,076 | −2.88 | −0.06 |
| 20 ms delay | 4 | 33 | 129,474 | 18.29 → 15.43 | 108,519 / 20,955 | −2.14 | +1.64 |
| Randomized dynamics | 2 | 15 | 129,495 | 17.37 → 16.02 | 91,880 / 37,615 | −1.39 | +3.96 |

For [seed 3](xm-s3.json), both final checkpoints followed an independent
training run. The Budget30 policy recovered the one nominal failure.
Of the motions completed by both policies, 95.0% had lower nominal error
and 70.4% had lower error with randomized dynamics.

| Condition | Lost | Recovered | Shared successes | Mean local MPJPE, mm | Lower / higher error | Median change, mm | P95 change, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 0 | 1 | 129,513 | 15.81 → 12.85 | 123,009 / 6,504 | −2.71 | +0.004 |
| 20 ms delay | 11 | 55 | 129,437 | 18.46 → 15.58 | 109,859 / 19,578 | −2.03 | +1.53 |
| Randomized dynamics | 4 | 22 | 129,485 | 17.33 → 16.07 | 91,100 / 38,385 | −1.25 | +3.62 |

The mean error fell in all nine seed and condition pairs. The median
within-seed reduction was 2.96 mm under nominal conditions, 2.86 mm
with delay and 1.26 mm with randomization. The longer recipe still
introduced failures under both perturbations in every seed.

### Do the same motions improve each time?

The [six-policy comparison](consistency/xm.json) follows each motion
across the three pairs. Each row uses the motions that all six policies
completed under that condition. Lower and higher refer to local MPJPE
under Budget30 compared with the official recipe at the same seed.

| Condition | All six succeeded | Lower every seed | Direction varied | Higher every seed |
|---|---:|---:|---:|---:|
| Nominal | 129,512 | 113,848 (87.9%) | 14,600 | 1,064 (0.8%) |
| 20 ms delay | 129,356 | 90,906 (70.3%) | 32,487 | 5,963 (4.6%) |
| Randomized dynamics | 129,455 | 66,640 (51.5%) | 44,658 | 18,157 (14.0%) |

The mean error improved in every pair, yet 18,157 motions consistently
had higher error under randomized dynamics. A change of either sign
counts even when it is very small. These counts measure agreement on
direction. They do not measure the size of the effect.

To check magnitude, require a minimum change in the same direction in
every seed. Each cell below gives the number of motions with lower
error, followed by the number with higher error. The thresholds are
nested. Each 5 mm change also meets the 2 mm and 1 mm thresholds.

| Condition | ≥ 1 mm, lower / higher | ≥ 2 mm, lower / higher | ≥ 5 mm, lower / higher |
|---|---:|---:|---:|
| Nominal | 89,299 / 456 | 53,611 / 225 | 4,609 / 38 |
| 20 ms delay | 63,126 / 2,149 | 34,974 / 879 | 3,972 / 157 |
| Randomized dynamics | 42,150 / 9,769 | 22,069 / 5,324 | 2,731 / 1,075 |

In the randomized condition, 1,075 motions had at least 5 mm more
error under Budget30 in every seed. This suggests checking those
motions in the next training study. The three seeds alone cannot
establish why the error rose.

For coverage, count every motion once per condition. Under delay, 26
motions were lost in at least one seed and 132 recovered in at least
one seed. Four were lost in one seed and recovered in another. With
randomization the counts were 9, 52 and 4. No motion was lost in all
three seeds under either perturbation. See the [counting rules](../../docs/results.md#check-whether-the-same-motions-improve-across-seeds).

### Where do the 5 mm changes occur?

After observing the 1,075 repeated increases under randomized dynamics,
we grouped the motions by length and starting pelvis height. We used
the height boundaries from the [paired start study](../../docs/start-height.md)
and kept the full range of starting speeds. These groups cover the
BONES library. They do not pair nearby segments from one recording.

| Starting pelvis height | All six succeeded | ≥ 5 mm lower, every seed | ≥ 5 mm higher, every seed |
|---|---:|---:|---:|
| Below 0.55 m | 5,787 | 851 (14.71%) | 159 (2.75%) |
| 0.55 to below 0.75 m | 6,924 | 285 (4.12%) | 123 (1.78%) |
| 0.75 through 0.85 m | 116,719 | 1,595 (1.37%) | 793 (0.68%) |
| Above 0.85 m | 25 | 0 | 0 |

Both large reductions and large increases were more frequent among
low starts. Within the first three duration bands, the share of
increases was also higher at low starts than at 0.75–0.85 m. The
longest band has only four low starts with six successes.

| Motion length | All six succeeded | ≥ 5 mm higher, every seed | Below 0.55 m | 0.75–0.85 m |
|---|---:|---:|---:|---:|
| Below 5 s | 50,842 | 461 (0.91%) | 45 / 1,195 | 371 / 46,015 |
| 5 to below 10 s | 56,891 | 481 (0.85%) | 99 / 3,460 | 312 / 50,587 |
| 10 to below 20 s | 18,192 | 114 (0.63%) | 15 / 1,128 | 91 / 16,607 |
| 20 s or more | 3,530 | 19 (0.54%) | 0 / 4 | 19 / 3,510 |

The two height columns give increases over shared successes for that
height alone. Most motions start at 0.75–0.85 m. That range still
accounts for 793 of the 1,075 repeated increases. Motion type, contact
and initial speed may all vary with height and duration.

### Do the increases persist under new dynamics?

The [matched follow-up](../../docs/recipe-dynamics.md#results) repeated
the original draw and tried three new perturbations on each motion.
All 2,150 original classifications reproduced. On at least two new
draws, **60 of 1,075 cases (5.58%)** again had an increase of at least
5 mm at all three seeds. Among equal-duration controls matched by
starting height, **29 of 1,075 (2.70%)** did. The difference can change
sign if any 54 pairs are removed. See the [counts](draws/xm.json) or
select randomized dynamics in the explorer for the paired results.

## MimicNow on BONES-129K

For [seed 1](mn-s1.json), the official save took 892.70 s and the
Budget30 save took 1,793.84 s. The longer recipe recovered all three
nominal failures. With delay it recovered 35 motions and lost 12.
Of the 37 motions that failed with delay under the official recipe,
two still failed under Budget30.

| Condition | Lost | Recovered | Shared successes | Mean local MPJPE, mm | Lower / higher error | Median change, mm | P95 change, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 0 | 3 | 129,511 | 22.28 → 20.11 | 97,597 / 31,914 | −1.78 | +2.72 |
| 20 ms delay | 12 | 35 | 129,465 | 23.92 → 21.98 | 95,860 / 33,605 | −1.63 | +3.08 |
| Randomized dynamics | 3 | 31 | 129,480 | 23.37 → 21.36 | 96,310 / 33,170 | −1.68 | +2.93 |

For [seed 2](mn-s2.json), both policies completed every nominal motion.
Budget30 lowered nominal error on 63.0% of them. With delay it lost
six more motions than it recovered, even though the mean on shared
successes fell by 0.95 mm. The 95th percentile of the delayed error
change rose from +3.08 mm in seed 1 to +4.83 mm in seed 2.

| Condition | Lost | Recovered | Shared successes | Mean local MPJPE, mm | Lower / higher error | Median change, mm | P95 change, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 0 | 0 | 129,514 | 20.80 → 19.77 | 81,636 / 47,878 | −0.83 | +4.14 |
| 20 ms delay | 32 | 26 | 129,456 | 22.37 → 21.43 | 80,781 / 48,675 | −0.82 | +4.83 |
| Randomized dynamics | 6 | 9 | 129,499 | 21.94 → 21.05 | 78,835 / 50,664 | −0.72 | +4.75 |

In [seed 3](mn-s3.json) the longer recipe recovered the one nominal
failure and introduced three others. On the 129,510 motions both
policies completed, 77.2% had lower nominal error. Under delay,
recoveries outnumbered losses by 25.

| Condition | Lost | Recovered | Shared successes | Mean local MPJPE, mm | Lower / higher error | Median change, mm | P95 change, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 3 | 1 | 129,510 | 21.47 → 19.62 | 99,998 / 29,512 | −1.68 | +2.46 |
| 20 ms delay | 11 | 36 | 129,464 | 22.87 → 21.16 | 95,844 / 33,620 | −1.48 | +2.91 |
| Randomized dynamics | 2 | 10 | 129,499 | 22.46 → 20.88 | 93,776 / 35,723 | −1.37 | +2.99 |

### MimicNow across three seeds

The [six-policy measurements](consistency/mn.json) compare the same
motions across both recipes and all seeds within each condition. The
last column counts changes of at least 5 mm in **each** of the three
pairs. An increase or decrease smaller than 5 mm counts only in the
direction columns.

| Condition | All six succeeded | Lower every seed | Direction varied | Higher every seed | ≥ 5 mm, lower / higher |
|---|---:|---:|---:|---:|---:|
| Nominal | 129,507 | 48,566 | 77,063 | 3,878 | 1,485 / 32 |
| 20 ms delay | 129,381 | 46,784 | 77,937 | 4,660 | 1,490 / 91 |
| Randomized dynamics | 129,455 | 44,391 | 80,176 | 4,888 | 1,449 / 58 |

Mean nominal error fell in every pair. On 59.5% of the 129,507
shared nominal successes the direction depended on the seed. Of the
1,485 motions with a reduction of at least 5 mm in every seed, 1,177
started below a pelvis height of 0.55 m. These account for 20.3% of
the 5,786 shared successes in that height group. Height, motion type
and speed can vary together.

With delay, 49 distinct motions were lost in at least one seed and 89
recovered. Five motions belong to both sets. A loss at one seed and
a recovery at another can cancel in an overall failure count.

## PartyMimic on BONES-129K

For [seed 1](party-s1.json), the last saves took 1,500.04 s and
1,784.91 s. The longer recipe reduced mean local error and increased
the number of failures in every condition. Under nominal dynamics,
166 new failures and 80 recoveries account for the net increase of 86.
Among the 129,217 shared successes, 59,395 had a higher local error.

| Condition | Lost | Recovered | Shared successes | Mean local MPJPE, mm | Lower / higher error | Median change, mm | P95 change, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 166 | 80 | 129,217 | 12.92 → 12.48 | 69,822 / 59,395 | −0.09 | +1.82 |
| 20 ms delay | 157 | 94 | 129,227 | 13.10 → 12.68 | 69,188 / 60,039 | −0.09 | +2.01 |
| Randomized dynamics | 137 | 81 | 129,251 | 13.08 → 12.71 | 66,504 / 62,747 | −0.04 | +2.03 |

For [seed 2](party-s2.json), mean local error also fell in each
condition. Here the number of failures fell by 159 in nominal replay,
46 with delay and 50 under randomized dynamics. Nominal tracking error
still rose on 44.9% of shared successes.

| Condition | Lost | Recovered | Shared successes | Mean local MPJPE, mm | Lower / higher error | Median change, mm | P95 change, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 59 | 218 | 129,188 | 12.60 → 12.37 | 71,217 / 57,971 | −0.12 | +1.86 |
| 20 ms delay | 74 | 120 | 129,288 | 12.84 → 12.66 | 67,930 / 61,358 | −0.06 | +2.14 |
| Randomized dynamics | 75 | 125 | 129,277 | 12.83 → 12.67 | 68,105 / 61,172 | −0.07 | +2.06 |

For [seed 3](party-s3.json), the nominal failure count fell by just
three. The paired data show that 233 motions changed outcome. Under
delay and randomization, the longer recipe lost more motions than it
recovered. Local tracking error on shared successes fell in all
nine seed and condition comparisons.

| Condition | Lost | Recovered | Shared successes | Mean local MPJPE, mm | Lower / higher error | Median change, mm | P95 change, mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 115 | 118 | 129,228 | 12.83 → 12.42 | 85,906 / 43,322 | −0.39 | +1.64 |
| 20 ms delay | 143 | 112 | 129,199 | 13.01 → 12.63 | 83,843 / 45,356 | −0.38 | +1.83 |
| Randomized dynamics | 123 | 111 | 129,235 | 13.03 → 12.67 | 81,562 / 47,673 | −0.33 | +1.83 |

### How often does the direction of change repeat?

Across [all six policies](consistency/party.json), 128,893 motions
passed every nominal replay. Error improved at all three seeds on
24,843 of them (19.3%). On 95,873 (74.4%), the same motion improved
at one seed and got worse at another. A 5 mm improvement at every
seed occurred on 224 motions. Of those, 204 started in the lowest
height band, which accounts for only 5,357 of the shared successes.

| Condition | Six successes | Better at all seeds | Worse at all seeds | Mixed direction | Lost and recovered at different seeds |
|---|---:|---:|---:|---:|---:|
| Nominal | 128,893 | 24,843 | 8,177 | 95,873 | 105 |
| 20 ms delay | 128,901 | 23,175 | 9,318 | 96,408 | 65 |
| Randomized dynamics | 128,951 | 21,771 | 10,515 | 96,665 | 67 |

The last column counts changes in completion across all 129,514
motions. Under nominal dynamics 309 distinct motions were lost in
at least one seed and 370 recovered in at least one seed. The 105
motions counted both ways show why one seed can give a different
answer about coverage.

Use the [publication instructions](../../docs/results.md#pair-the-two-recipes-on-the-full-library)
to repeat this analysis. The public files contain no motion IDs.
