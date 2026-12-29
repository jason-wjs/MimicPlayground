# G1 training-set scaling

This development diagnostic measures transfer to 296 reserved G1 motions after training on [BONES-SEED or Full-323K](../../docs/full323k.md). It is separate from the coverage leaderboard. The sample has 247 Motion Decode and 49 100STYLE clips, representing 149 source paths and 290 byte-distinct native trajectories. It cannot establish transfer to other datasets or hardware.

The [overlap audit](overlap.json) found no complete held-out sequence of 29 joint positions embedded exactly in any of the 323,439 training clips. The scan used the 50 Hz references and ignored the root pose. It cannot rule out partial or near duplicates.

## What changed with more training data?

With XMimic's official 1,150-update recipe, the six policies from seeds 1–3 all succeeded on the same 295 clips. On those clips, mean MPJPE fell by 28.54% with Full-323K. Median wall time to the measured checkpoint rose by 37.96%. Full-323K adds two data sources and increases the control duration by 4.58×. This comparison combines changes in the training distribution and the amount of data.

| Official XMimic, nominal profile | BONES-SEED | Full-323K |
|---|---:|---:|
| Successes across three seeds, out of 888 | 886 | 888 |
| Median checkpoint time, s | 62.50 | 86.23 |
| Paired MPJPE, mm | 15.13 ± 0.43 | 10.81 ± 0.18 |
| Source-weighted MPJPE, mm | 16.64 | 12.53 |
| Distinct-trajectory-weighted MPJPE, mm | 15.07 | 10.74 |
| Root XY error, cm | 14.25 | 7.83 |

The table shows per-seed means averaged across seeds and, where shown, their sample standard deviation. Error rows use the same six-policy intersection. Seed 0 is calibration only. Its first Full-323K run includes cold compilation. Checkpoint times include process startup, compilation and durable storage on a single H100. They exclude dataset preparation, preflight and CPU replay.

The same comparison under a fixed 20 ms command delay gave 16.11 mm for BONES-SEED and 11.96 mm for Full-323K on 294 common successes. Under domain randomization all six policies completed all 296 clips, with 16.35 mm and 12.37 mm respectively.

## What changed at a fixed 30-minute budget?

For XMimic, median time to the last eligible checkpoint was 1,793.75 seconds on BONES-SEED and 1,790.86 seconds on Full-323K. Median update counts were 42,000 and 40,200. At this budget, all six policies completed the entire nominal and delayed evaluation. Under randomization, BONES-SEED seed 3 failed on one clip. The error means below use the common successes of all six policies within each profile.

| Profile | Shared clips | BONES-SEED MPJPE, mm | Full-323K MPJPE, mm | Reduction |
|---|---:|---:|---:|---:|
| Nominal | 296 | 11.635 ± 0.123 | 8.824 ± 0.127 | 24.16% |
| 20 ms delay | 296 | 13.424 ± 0.159 | 10.837 ± 0.057 | 19.27% |
| Domain randomization | 295 | 14.030 ± 0.322 | 12.303 ± 0.177 | 12.31% |

The nominal result also held when each of the 149 source paths had equal weight (13.34 to 10.35 mm) and when each distinct trajectory had equal weight (11.58 to 8.78 mm). These comparisons describe only the reserved sources.

## Other trackers on the two training sets

Each row pairs BONES-SEED and Full-323K in that order. The clip count is the common success set of six policies from one method and one recipe. Failures use all 888 rollouts per training set.

| Tracker and recipe | Profile | Shared clips | Failures | MPJPE, mm | Root XY, cm |
|---|---|---:|---:|---:|---:|
| MimicNow official | Nominal | 295 | 2 → 0 | 20.47 → 17.44 | 16.19 → 14.40 |
| MimicNow official | 20 ms delay | 294 | 3 → 1 | 21.14 → 18.32 | 20.57 → 22.36 |
| MimicNow official | DR | 295 | 3 → 0 | 21.13 → 18.32 | 19.18 → 18.19 |
| MimicNow 30 min | Nominal | 295 | 2 → 0 | 19.96 → 16.74 | 13.74 → 10.19 |
| MimicNow 30 min | 20 ms delay | 294 | 3 → 0 | 21.04 → 17.73 | 19.27 → 17.61 |
| MimicNow 30 min | DR | 296 | 0 → 0 | 21.37 → 18.05 | 17.11 → 14.61 |
| PartyMimic official | Nominal | 291 | 8 → 0 | 11.23 → 9.91 | 30.40 → 27.53 |
| PartyMimic official | 20 ms delay | 294 | 4 → 0 | 11.03 → 9.39 | 23.52 → 17.67 |
| PartyMimic official | DR | 293 | 4 → 1 | 11.12 → 9.71 | 27.31 → 21.75 |
| PartyMimic 30 min | Nominal | 291 | 9 → 0 | 10.92 → 9.59 | 31.00 → 26.94 |
| PartyMimic 30 min | 20 ms delay | 294 | 4 → 0 | 10.86 → 9.18 | 24.94 → 17.48 |
| PartyMimic 30 min | DR | 295 | 3 → 1 | 11.03 → 9.58 | 28.27 → 21.71 |

With MimicNow's official recipe, median update counts fell from 4,465 to 3,688 as median checkpoint time stayed near 893 seconds. MPJPE fell on all three profiles. Under the 20 ms delay the root position error rose by 1.79 cm, so the improvement in local pose tracking did not extend to global position tracking in that condition.

With 30 minutes of training, MimicNow's median update count fell from 8,564 to 5,800. Training on Full-323K reduced nominal error by 16.16% and eliminated the observed failures across all three profiles.

PartyMimic completed 12,000 updates on both sets with its official recipe. Median time rose from 1,506.93 to 1,556.19 seconds. Full-323K training recovered all eight nominal failures and lowered MPJPE by 11.74% on the 291 clips completed by all six policies.

With 30 minutes of training, PartyMimic reached a median of 15,367 updates on BONES-SEED and 13,727 on Full-323K. Full-323K training reduced nominal MPJPE by 12.24% on the 291 shared clips. Nominal failures fell from nine to zero. The one Full-323K failure across all three profiles occurred under randomized dynamics in seed 3.

## Did the gains extend across source paths?

The [source analysis](sources.json) gives every represented source equal weight. It uses only clips that all six policies completed. Of the original 149 sources, 144–149 remained comparable across the 18 combinations of tracker, recipe and profile. In each combination the source-weighted MPJPE fell with Full-323K in each of the three seeds. Omitting any one source preserved the direction of the three-seed mean.

For the nominal profile, “Lower” counts sources where the three-seed mean fell. “All seeds” counts the subset where every seed improved. Deltas are Full-323K minus BONES-SEED in millimetres. The final column gives the range of means after omitting one source at a time.

| Tracker and recipe | Shared clips | Comparable sources | Lower | All seeds | Mean Δ | Median Δ | Omit one source |
|---|---:|---:|---:|---:|---:|---:|---:|
| XMimic official | 295 | 148 | 142 | 127 | −4.109 | −3.742 | −4.156 to −3.969 |
| XMimic 30 min | 296 | 149 | 137 | 109 | −2.994 | −2.549 | −3.028 to −2.830 |
| MimicNow official | 295 | 148 | 114 | 72 | −2.246 | −2.200 | −2.298 to −2.174 |
| MimicNow 30 min | 295 | 148 | 120 | 74 | −2.605 | −2.497 | −2.668 to −2.525 |
| PartyMimic official | 291 | 144 | 121 | 73 | −1.427 | −0.976 | −1.452 to −1.367 |
| PartyMimic 30 min | 291 | 144 | 126 | 83 | −1.501 | −1.146 | −1.529 to −1.442 |

Global position errors sometimes moved in the opposite direction. For nominal MimicNow with its official recipe, source-weighted root XY error fell by 2.47 cm on Motion Decode and rose by 5.84 cm on 100STYLE. Across those sources the mean rose by 0.28 cm, even though the clip-weighted mean fell by 1.79 cm. A source can contribute multiple clips, so the two averages answer different questions.

## Does more training time help on Full-323K?

The [recipe comparison](recipes.json) keeps the training set fixed. Each row uses the same successful clips across both recipes and seeds 1–3 for that tracker and profile. The means and deltas report MPJPE in millimetres. Each delta subtracts the official checkpoint's error from the 30-minute checkpoint's error. Negative values favor the 30-minute recipe.

| Tracker | Profile | Shared clips | Official mean | 30-minute mean | Seed 1 Δ | Seed 2 Δ | Seed 3 Δ |
|---|---|---:|---:|---:|---:|---:|---:|
| XMimic | Nominal | 296 | 10.864 | 8.824 | −2.192 | −1.958 | −1.969 |
| XMimic | 20 ms delay | 296 | 12.342 | 10.837 | −1.533 | −1.689 | −1.293 |
| XMimic | DR | 296 | 12.371 | 12.521 | +0.005 | −0.093 | +0.540 |
| MimicNow | Nominal | 296 | 17.842 | 17.001 | −1.377 | −1.385 | +0.239 |
| MimicNow | 20 ms delay | 295 | 18.763 | 18.011 | −1.161 | −1.380 | +0.286 |
| MimicNow | DR | 296 | 18.762 | 18.054 | −1.117 | −1.350 | +0.342 |
| PartyMimic | Nominal | 296 | 10.347 | 10.017 | −0.530 | −0.338 | −0.122 |
| PartyMimic | 20 ms delay | 296 | 9.728 | 9.508 | −0.471 | −0.324 | +0.135 |
| PartyMimic | DR | 295 | 9.750 | 9.575 | −0.341 | −0.299 | +0.116 |

XMimic's longer recipe lowered nominal and delayed error in every seed. Under randomized dynamics, seed 3 accounted for most of the increase in mean error. For MimicNow, the 30-minute recipe lowered error on every profile in seeds 1 and 2 and raised it slightly on every profile in seed 3. PartyMimic improved nominal tracking in all three seeds. In the two perturbed conditions, its first two seeds improved and its third regressed.

Each comparison uses its own shared success set. This is why the official Full-323K means can differ between the training-set comparison, recipe comparison and tracker cohorts.

## Comparing trackers on unseen sources

The [BONES-SEED official cohort](cohorts/bones129k-official.json) compares XMimic, MimicNow and PartyMimic at seeds 1–3. Each profile uses the IDs completed by all nine policies. Failures count every held-out rollout, including IDs excluded from the error means. The table shows MPJPE in millimetres and the number of shared clips in parentheses.

| Tracker | Median checkpoint, s | Nominal failures / 888 | Nominal (291) | 20 ms delay (293) | DR (293) |
|---|---:|---:|---:|---:|---:|
| XMimic | 62.50 | 2 | 14.65 | 16.04 | 15.92 |
| MimicNow | 893.19 | 2 | 20.32 | 21.11 | 21.08 |
| PartyMimic | 1,506.93 | 8 | 11.23 | 11.01 | 11.12 |

PartyMimic had the lowest nominal error on common successes and the most nominal failures. The official recipes also use different training budgets. Each cohort file records the failures, checkpoint and shared-set errors for every seed so readers can examine the trade-off.

### Three official recipes on Full-323K

All nine policies in the [Full-323K official cohort](cohorts/full323k-official.json) completed all 296 nominal clips. The single delayed failure was from MimicNow and the single randomized failure from PartyMimic. MPJPE is in millimetres and root position error in centimetres.

| Tracker | Median checkpoint, s | Nominal MPJPE (296) | Nominal root XY | Delayed MPJPE (295) | DR MPJPE (295) |
|---|---:|---:|---:|---:|---:|
| XMimic | 86.23 | 10.864 | 7.81 | 12.283 | 12.093 |
| MimicNow | 892.79 | 17.842 | 14.69 | 18.763 | 18.317 |
| PartyMimic | 1,556.19 | 10.347 | 28.52 | 9.697 | 9.750 |

PartyMimic had the lowest local MPJPE on all three profiles. XMimic had the lowest root XY error on each profile and reached its official checkpoint in about one eighteenth of PartyMimic's time. MPJPE measures joint positions relative to the root, so a policy can match a pose closely while drifting from its intended path.

### Three trackers at 30 minutes on Full-323K

All nine policies in the [Full-323K 30-minute cohort](cohorts/full323k-budget30.json) completed every nominal and delayed rollout. The randomized profile has 295 shared successes. The last three columns give MPJPE in millimetres on the shared clips and failures out of all 888 rollouts for each tracker.

| Tracker | Median checkpoint, s | Median updates | Nominal root XY, cm | Nominal (296) | 20 ms delay (296) | DR (295) |
|---|---:|---:|---:|---:|---:|---:|
| XMimic | 1,790.86 | 40,200 | 4.67 | 8.824 / 0 | 10.837 / 0 | 12.303 / 0 |
| MimicNow | 1,792.73 | 5,800 | 10.35 | 17.001 / 0 | 18.069 / 0 | 17.804 / 0 |
| PartyMimic | 1,782.51 | 13,727 | 27.87 | 10.017 / 0 | 9.508 / 0 | 9.575 / 1 |

XMimic had the lowest nominal MPJPE in each seed. PartyMimic had the lowest MPJPE with delay and randomized dynamics in each seed. XMimic retained the lowest mean root XY error across all profiles, including 10.74 cm with delay and 9.76 cm under randomization.

### Four trackers with official recipes on BONES-SEED

The [four-tracker official comparison](cohorts/bones129k-official-four.json) uses a separate success intersection for each profile across all twelve policies. Each of the last three columns gives mean MPJPE in millimetres on that intersection and failures out of all 888 attempts per tracker. The official stopping rules differ, so the checkpoint times span about one minute to half an hour.

| Tracker | Median checkpoint, s | Nominal root XY, cm | Nominal (271) | 20 ms delay (258) | DR (258) |
|---|---:|---:|---:|---:|---:|
| XMimic | 62.50 | 13.35 | 14.184 / 2 | 15.205 / 2 | 15.061 / 0 |
| MimicNow | 893.19 | 15.21 | 19.915 / 2 | 20.319 / 3 | 20.316 / 3 |
| PartyMimic | 1,506.93 | 28.90 | 10.816 / 8 | 10.376 / 4 | 10.436 / 4 |
| NablaMimic | 1,764.72 | 38.86 | 26.802 / 37 | 27.966 / 53 | 27.103 / 52 |

PartyMimic had the lowest local pose error in all three conditions. XMimic had the lowest mean root XY error in each. The official NablaMimic schedule loaded 16 of 65 shards, or 32,000 available motions, in each run. Its measured checkpoints captured 3,000, 2,750 and 2,750 updates. The other two schedules for NablaMimic use different rotation and checkpoint intervals.

### Four trackers at 30 minutes on BONES-SEED

The [four-tracker comparison](cohorts/bones129k-budget30-four.json) uses all twelve policies from seeds 1–3. The [three-tracker comparison](cohorts/bones129k-budget30.json) retains XMimic, MimicNow and PartyMimic on 291, 293 and 295 shared successes. Adding NablaMimic changes the set averaged for every method. Compare errors within a single cohort and profile.

Each cell below gives MPJPE in millimetres on the common set, followed by failures out of all 888 rollouts for that tracker and profile.

| Tracker | Median checkpoint, s | Nominal (269) | 20 ms delay (256) | DR (259) |
|---|---:|---:|---:|---:|
| XMimic | 1,793.75 | 10.614 / 0 | 12.009 / 0 | 13.096 / 1 |
| MimicNow | 1,792.89 | 19.456 / 2 | 20.134 / 3 | 20.238 / 0 |
| PartyMimic | 1,782.23 | 10.538 / 9 | 10.118 / 4 | 10.293 / 3 |
| NablaMimic | 1,770.91 | 24.314 / 37 | 25.638 / 63 | 25.073 / 53 |

PartyMimic and XMimic differed by 0.076 mm in the nominal mean. XMimic had lower nominal error for seeds 1 and 3, and PartyMimic for seed 2. With a fixed command delay or randomized dynamics, PartyMimic had lower common-set error for all three seeds.

For NablaMimic, all 65 working-set shards had been loaded before each measured checkpoint. The final saves captured 2,880, 2,880 and 2,816 updates. Loading a shard does not imply that every motion contributed to a gradient. On eight reserved sources per seed, the largest absolute difference between the ONNX and pinned JAX outputs was below 0.000002 for both the raw residual and normalized action.

### NablaMimic on the same unseen motions

The [two-schedule diagnostic](nabla_recipes.json) holds the success set fixed across six NablaMimic policies per condition. The first two error columns give mean MPJPE in millimetres on that set. Each seed difference subtracts the official value from the Budget30 value. Failures count all 888 attempts per schedule.

| Profile | Shared clips | Official | Budget30 | Seed 1 Δ | Seed 2 Δ | Seed 3 Δ | Failures, official → Budget30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nominal | 259 | 26.491 | 23.848 | −6.858 | −0.110 | −0.960 | 37 → 37 |
| 20 ms delay | 243 | 27.310 | 24.974 | −6.528 | −0.063 | −0.417 | 53 → 63 |
| DR | 245 | 26.636 | 24.515 | −6.119 | −0.220 | −0.026 | 52 → 53 |

Seed 1 accounts for most of the decrease in mean pose error. Equal nominal failure counts hide different outcomes. Budget30 recovered 22 failed attempts and lost 22 successful ones. With delay it recovered 30 and lost 40.

Both schedules used the same motion cache, upstream revision and residual adapter. The [training scripts and launchers](../g1_recipe_pairs_v1/) differed. The official runs wrote an extra trainer clock before each checkpoint. Budget30 saved more often and its [faster rotation](../../docs/nabla.md) restarted the collector and replay buffer more frequently. These observations cannot isolate the effect of loading more motions. This comparison is excluded from the ranking.

## One-hour library pairs

The [one-hour report](long3600.json) covers seeds 1–3 for each tracker. Both sides of each pair trained on the same physical H100 with identical initial compiler cache contents and the same loader. Errors in the table use the motions completed by both policies for that seed and condition. The shared counts are in nominal, 20 ms delay and randomized order.

| Tracker and seed | Updates, BONES → Full | Shared clips | Nominal MPJPE, mm | 20 ms MPJPE, mm | DR MPJPE, mm | Nominal root XY, cm |
|---|---:|---:|---:|---:|---:|---:|
| MimicNow 1 | 17,059 → 9,435 | 295 / 295 / 296 | 18.414 → 16.334 | 19.311 → 17.560 | 19.589 → 17.723 | 12.26 → 9.07 |
| MimicNow 2 | 17,323 → 9,516 | 296 / 296 / 296 | 19.087 → 15.976 | 20.331 → 17.225 | 20.108 → 17.140 | 13.89 → 8.55 |
| MimicNow 3 | 17,235 → 9,154 | 296 / 295 / 295 | 19.493 → 16.710 | 20.081 → 17.640 | 20.053 → 17.618 | 14.38 → 8.96 |
| PartyMimic 1 | 28,825 → 25,150 | 295 / 296 / 296 | 10.682 → 9.396 | 10.934 → 9.197 | 11.065 → 9.641 | 30.57 → 26.99 |
| PartyMimic 2 | 29,664 → 25,964 | 294 / 293 / 296 | 10.277 → 9.532 | 10.073 → 8.862 | 10.735 → 9.717 | 31.38 → 27.80 |
| PartyMimic 3 | 29,724 → 25,709 | 293 / 295 / 295 | 10.227 → 9.429 | 10.232 → 8.933 | 10.508 → 9.348 | 28.36 → 26.97 |

On the nominal clips completed by all six policies for each tracker, mean MPJPE fell from 18.753 to 16.202 mm for MimicNow (295 clips, 13.60%) and from 10.359 to 9.430 mm for PartyMimic (293 clips, 8.97%). Under the 20 ms delay, MimicNow's mean root XY error increased from 15.51 to 16.15 cm on 295 shared clips even as local pose error fell in all three seeds.

Across both trackers and all conditions, the BONES-SEED policies failed on 15 of 5,328 attempts. The Full-323K policies failed once, on a nominal PartyMimic rollout in seed 2. The [one-hour protocol](#one-hour-training-on-matched-hardware) keeps this research run separate from the 30-minute ranking.

The [four-cut curves](long_curve.json) hold the references fixed across time and seeds. Each row uses the motions completed by all 24 policies for one tracker and condition. Each cell gives three-seed mean MPJPE in millimetres, BONES-SEED → Full-323K. The columns indicate observer limits. At 900 seconds the median [MimicNow](#how-does-transfer-change-during-the-hour) checkpoint times were 871.94 and 812.08 seconds.

| Tracker and profile | Shared clips | 900 s | 1,800 s | 2,700 s | 3,600 s |
|---|---:|---:|---:|---:|---:|
| MimicNow nominal | 295 | 19.210 → 18.203 | 19.382 → 17.130 | 18.954 → 16.529 | 18.753 → 16.202 |
| MimicNow 20 ms delay | 292 | 20.050 → 18.778 | 20.281 → 18.050 | 19.828 → 17.442 | 19.597 → 17.242 |
| MimicNow DR | 294 | 20.021 → 18.886 | 20.280 → 18.193 | 19.978 → 17.634 | 19.660 → 17.341 |
| PartyMimic nominal | 290 | 11.918 → 10.861 | 10.838 → 9.895 | 10.425 → 9.518 | 10.235 → 9.347 |
| PartyMimic 20 ms delay | 291 | 11.746 → 10.426 | 10.797 → 9.353 | 10.239 → 8.980 | 10.135 → 8.788 |
| PartyMimic DR | 290 | 11.771 → 10.597 | 10.887 → 9.674 | 10.485 → 9.377 | 10.363 → 9.229 |

Full-323K produced lower mean MPJPE at all four cuts. Individual seeds differed at the first cut. On MimicNow seed 3's eight-policy intersection, Full-323K increased pose error by 0.055, 0.120 and 0.082 mm across the three profiles. At the next three cuts both trackers had lower error on Full-323K in every seed and profile.

MimicNow's nominal mean root XY error rose from 15.44 to 17.80 cm with Full-323K at the first cut. By the final cut, the comparison favored Full-323K, 13.15 to 8.79 cm. Under the 20 ms delay, the mean root error remained higher on Full-323K at every cut.

## Independent NablaMimic working-set study

The [four-shard study](nabla_fast.json) compares seeds 1–3 under the same 1,800-second budget. BONES-SEED reached 3,840 updates in all three runs. Full-323K reached 3,520, 3,712 and 3,520. The first saves after every shard became available occurred at 622.86–628.69 seconds on BONES-SEED and 1,343.36–1,422.65 seconds on Full-323K. Availability does not establish that the trainer sampled every motion. This research recipe has a shorter replay window than the benchmark recipes and is excluded from the rankings.

The error columns use the common successes of all six policies in each condition. Coverage counts use every attempt in the three seed pairs, or 888 per training set.

| Profile | Shared clips | Recovered | Lost | Failures, BONES → Full | MPJPE, mm | Root XY, cm |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 266 | 28 | 11 | 37 → 20 | 25.400 → 23.047 | 39.40 → 35.09 |
| 20 ms delay | 250 | 53 | 15 | 68 → 30 | 25.518 → 23.276 | 40.14 → 41.35 |
| DR | 259 | 42 | 10 | 57 → 25 | 25.348 → 23.683 | 39.47 → 38.71 |

In each seed and condition, Full-323K had fewer failures across all 296 attempts and lower pose error on that pair's common successes. Global tracking varied. With the 20 ms delay, mean root XY error rose by 1.21 cm on the six-policy intersection. Across all six independent held-out probes, ONNX and JAX agreed to within 0.0000023 on both action and residual.

## Reading the [summary](summary.json)

- Each `rows` record describes a method, recipe, seed, training set and profile. `updates` is the method's outer iteration count from its numbered checkpoint or MimicNow's final timing record. It is null when no exact count is available. Iterations can include different work across methods. `checkpoint_s` measures the latest eligible save. Timing information repeats for profiles measured on the same policy.
- The `heldout_` fields describe all 296 clips, including failed trajectories through termination. Success is a fraction. The `paired_` fields use only clips completed by both policies at the same seed. MPJPE is measured in millimetres, root XY in centimetres and joint MAE in degrees.
- `pairs` compares Full-323K with BONES-SEED. A recovery means Full-323K succeeds where BONES-SEED fails. A loss is the reverse. Negative MPJPE deltas favor Full-323K.
- `matched` requires all six policies from seeds 1–3 per method, recipe and profile. It reports the mean and sample standard deviation of the three seed means on the shared successes. Source and qpos averages first combine windows of one source or identical native trajectory, then give each represented group equal weight.

The `official` recipes can have different stopping rules across methods. The `budget30` recipe takes the final durable checkpoint at or before 1,800 seconds. It can produce different update counts. The shared replay profiles are nominal, a 20 ms action delay, and domain randomization. Compare paired errors together with the coverage counts, especially for profiles where many clips fail.

## Reproduce privately

Use the [held-out evaluator](../../docs/full323k.md#separate-held-out-check) on the last eligible policy from each training run. Keep the resulting directories, training files and manifest private. Supply a JSON array with one object per policy. Paths may be absolute or relative to the manifest.

```json
[
  {"run": "runs/bones-xm-s1", "replays": ["heldout/bones-xm-s1"]},
  {"run": "runs/full-xm-s1", "replays": ["heldout/full-xm-s1"]}
]
```

Supply the same profiles for both sides of each pair. A single replay directory can contain all three profiles. Separate replay directories for disjoint profiles are also supported.

```bash
.venv/bin/python benchmarks/scaling_g1_v1/build.py "$MANIFEST" --store "$HELD" --out "$OUT"
```

The [builder](build.py) checks the training identity, checkpoint timing, last weight digest, ONNX export and parity fixture, simulator identity, action profiles, exact held-out selection, clip lengths and replay aggregates. Each method must use one upstream revision across both training sets and a consistent loader and motion representation within each set. The default comparison accepts XMimic, MimicNow and PartyMimic. The public fields omit filenames, machine identifiers, policy digests and clip-level results.

Use the same paired manifest with `--sources` to check how frequently each direction of change occurs across source paths.

```bash
.venv/bin/python benchmarks/scaling_g1_v1/build.py "$MANIFEST" --store "$HELD" --sources --out "$OUT"
```

The source comparison uses seeds 1–3. Each method, recipe and profile has a six-policy success set. Each row reports both the original and the shared counts of clips and source paths, plus failures on all attempts. A source missing every window from the success set contributes no observation. No shared sources gives null metrics.

Each delta is the Full-323K error minus the BONES-SEED error. For each seed, first average the paired deltas of surviving windows within each source. Give every represented source equal weight in `seed_deltas`. Average the three seed deltas within a source to count sources with lower, equal and higher errors. The `improved_all_seeds` and `worsened_all_seeds` counts require a strict change in the same direction for every seed. `leave_one_out` gives the minimum and maximum means obtained by omitting any one source, with null for fewer than two sources. This range measures sensitivity to one source and carries no confidence level.

For the recipe comparison, supply both Full-323K recipes and all three formal seeds for each included method and profile.

```bash
.venv/bin/python benchmarks/scaling_g1_v1/build.py "$RECIPE_MANIFEST" --store "$HELD" --recipes --out "$OUT"
```

In this mode, `shared_clips` is the number of IDs completed by all six policies. All reported errors use that fixed set. The `pair_` counts retain the coverage transitions for each seed across all 296 IDs, with the official recipe as the baseline.

For the tracker cohort, supply one training set and one recipe with all three methods, seeds 1–3 and all three profiles. The builder rejects incomplete groups. Each file represents one complete group. The `rows` array lists each seed and the `matched` array gives the mean, sample standard deviation, failure total and median checkpoint time for each method and profile.

```bash
.venv/bin/python benchmarks/scaling_g1_v1/build.py "$COHORT_MANIFEST" --store "$HELD" --cohort --out "$OUT"
```

### Adding NablaMimic to the BONES-SEED cohort

Use `--cohort-four` for a separate BONES-SEED comparison with NablaMimic. Supply exactly four trackers × three formal seeds × three profiles, using the last timed export for each policy. Each profile has its own twelve-policy success intersection. Recompute all method means on this set. The three-tracker cohort can have a different denominator. Neither the paired training-set comparison nor the Full-323K recipe comparison accepts NablaMimic.

To reproduce the two-schedule diagnostic, supply only the six NablaMimic entries from the official and Budget30 four-tracker manifests. Each schedule needs seeds 1–3 and all three profiles. The builder checks the script revisions within each schedule and records whether they match across schedules. It rejects changes to the motion cache or residual adapter.

```bash
.venv/bin/python benchmarks/scaling_g1_v1/build.py "$NABLA_MANIFEST" --store "$HELD" --nabla-recipes --out "$OUT"
```

For each NablaMimic run, keep the terminal weight, `weights/config.json`, `weights/log.jsonl`, `weights/working_sets.jsonl`, checkpoint observations and the verified ONNX export with its synthetic `jax-parity.json`. Run the [held-out probe](../../tools/full_nabla_probe.py) on a **private copy** of the training run. Pass the pinned NablaMimic checkout and its Python interpreter. The tool writes `heldout-probe.npz` and `heldout-parity.json` beside the ONNX file. The probe contains licensed reference data and must remain private.

```bash
.venv/bin/python tools/full_nabla_probe.py "$RUN" --store "$HELD" \
  --nabla-python "$NABLA_PYTHON" --nabla-root "$NABLA_ROOT"
.venv/bin/python benchmarks/scaling_g1_v1/build.py "$FOUR_MANIFEST" --store "$HELD" \
  --cohort-four --out "$OUT"
```

The probe selects four independent sources from each subset and rotates through nominal, delayed and randomized physics. An independent MuJoCo state reconstructs the first ten observations using the fixed initialization, joint gains, friction and command delays. The actor reads ten history rows and ten references from the current frame through nine frames ahead, with the last frame repeated at the boundary. History contains the previous raw residual. The applied target adds the scaled residual to the next frame's joint angles and respects the saved actuator limits. At the tenth decision, a CPU JAX run checks both outputs against the pinned upstream controller. The builder verifies the recorded errors, selection, model and private file digests alongside the training schedule and working-set logs.

### Separate NablaMimic working-set study

The [fast-rotation study](../../docs/nabla-full.md) uses a matched 1,800-second clock, four active shards and a new working set every 64 updates on both training sets. The recipes are `bones-fast-rotation` and `full-fast-rotation`. Both set `timing_eligible=false`. The [study builder](nabla_fast.py) excludes probes, standard leaderboard recipes, native six-hour runs and their intermediate snapshots.

The study pins the training adapter, observer and execution code to MimicPlayground revision `c8b7f89b7184812272759df36f3c9e6f3e40bdaf`. Use that revision for training. Use the current study builder to verify the archived hashes.

Prepare the complete private training archives, including all numbered weights, training logs, environment records and terminal ONNX exports. For each run, produce independent held-out parity evidence outside its training archive and replay the same 296 clips with all three profiles.

```bash
.venv/bin/python tools/full_nabla_probe.py "$RUN" --store "$HELD" \
  --nabla-python "$NABLA_PYTHON" --nabla-root "$NABLA_ROOT" --study-out "$PROBE"
.venv/bin/python tools/full_heldout.py evaluate "$ONNX" --store "$HELD" \
  --out "$REPLAY" --profiles nominal delay20 dr --workers 4 --batch 24 --resume
```

The private JSON manifest contains one object per policy. Give each object a `run` directory, a separate `probe` directory and a `replays` array as in the paired report. Include both training sets for every seed, starting with seed 1.

```bash
.venv/bin/python benchmarks/scaling_g1_v1/nabla_fast.py "$FAST_MANIFEST" \
  --store "$HELD" --out "$OUT"
```

The report keeps the simulator versions, training and evaluation fingerprints, per-seed outcomes and paired success counts. Each row reports the number of shards and clips available to the last saved actor. A null `first_all_shards_save_s` means no observed save followed a full rotation. A shard being available does not prove the trainer sampled every clip in it.

A snapshot containing one or two complete pairs has `complete=false` and an empty `matched` array. Only seeds 1–3 together produce six-policy means and sample standard deviations. The flag describes the completeness of the experiment, independently of shard availability or rollout success. These diagnostics stay separate from the coverage leaderboard and the standard three- and four-tracker comparisons.

### One-hour training on matched hardware

The [one-hour study builder](long3600.py) compares BONES-SEED and Full-323K at a 3,600-second external training budget. Both sides use the same loader for each tracker. MimicNow uses `--layout stream` and PartyMimic uses `--layout stream-fp32`. Train with `--recipe study --duration 3600 --sample-gpu 3` and retain the last checkpoint saved within the observer budget. Each training run must start from its own copy of the same [compiler cache](../../src/mimicplayground/study_cache.py) as its partner on the same physical H100. Keep the initial `cache-start.json` with the training files before archiving them.

Use the private manifest format from the paired report. Each entry points to a training archive with the final verified ONNX export and one or more replay directories covering the nominal, 20 ms delay and randomized profiles on all 296 references.

```bash
.venv/bin/python benchmarks/scaling_g1_v1/long3600.py "$LONG_MANIFEST" \
  --store "$HELD" --out "$OUT"
```

The builder checks the actual command, resolved trainer settings, streamed frame count, library fingerprints, GPU samples, timed terminal weight, export and replay records. Each matched pair must follow the [predeclared training order](../../docs/execution.md#one-hour-g1-studies) with no overlap between its two reservations. It compares physical device IDs and initial cache fingerprints privately. Only the decisions `same_gpu` and `same_cache_start` enter the report. The checkpoint clock includes startup, compilation and durable saving. Equal budgets can produce different update counts.

A snapshot can include completed pairs for one tracker while the other is still running. Each tracker needs seeds 1–3 before it contributes a six-policy mean. The `complete` flag becomes true after both trackers finish all three pairs. These unranked results stay separate from the official and 30-minute comparisons.

The [MimicNow clock audit](../../docs/execution.md#where-mimicnow-spends-the-hour) shows how often each policy checked the entire training set. Across three seeds, these checks took about 14 minutes on BONES and 30 minutes on Full. The larger library left time for 44.7–46.9% fewer saved updates. The [timeline](mimicnow_clock.json) separates the initial screening from the repeated checks.

### How does transfer change during the hour?

The [held-out curve builder](long_curve.py) replays the same four [observer cuts](../../docs/execution.md#one-hour-g1-studies) used for development curves. Extending the earlier checkpoints to the 296 reserved references was a follow-up analysis. The 3,600-second endpoint stays the primary comparison.

For each cut, take the latest durable save that appeared on or before the cut. A checkpoint's filename can describe a target time much earlier than the observed save. For example, in the first Full-323K MimicNow run, the checkpoint labeled 840 seconds appeared after 926 seconds. The 900-second measurement therefore uses the save observed at 812.077 seconds. Read `checkpoint_s` alongside `cut_s`. The intermediate MimicNow saves report null updates because the file and observer records have no exact count.

Reuse each verified ONNX export. Run the held-out evaluator on all 296 references and all three profiles for each earlier policy. Reuse the final policy's existing held-out replays. In the private manifest, each run has a `replays` object indexed by the four cuts. Each value lists directories containing disjoint profiles for that one policy.

```json
[
  {"run": "runs/bones-mn-s1", "replays": {
    "900": ["heldout/bones-mn-s1/900"], "1800": ["heldout/bones-mn-s1/1800"],
    "2700": ["heldout/bones-mn-s1/2700"], "3600": ["heldout/bones-mn-s1/last"]}},
  {"run": "runs/full-mn-s1", "replays": {
    "900": ["heldout/full-mn-s1/900"], "1800": ["heldout/full-mn-s1/1800"],
    "2700": ["heldout/full-mn-s1/2700"], "3600": ["heldout/full-mn-s1/last"]}}
]
```

```bash
.venv/bin/python benchmarks/scaling_g1_v1/long_curve.py "$CURVE_MANIFEST" \
  --store "$HELD" --out "$OUT"
```

Both one-hour reports include the SHA-256 digests of the weight and ONNX policy to bind shared points across reports. Timing, training identity, per-policy failure counts and pair coverage must agree at the final cut. Errors can differ because the curve holds the success set fixed across time.

- `rows` compares both libraries at all four times using the motions completed by all eight policies for that seed and profile.
- `pairs` counts recoveries, losses and joint outcomes at each time on all 296 motions.
- `matched` needs three seeds. It uses one 24-policy intersection per tracker and profile. Means and sample standard deviations summarize the three seed averages on that same set. An empty intersection gives null errors.
