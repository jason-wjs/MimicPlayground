# XMimic research on G1

These studies train on all 129,514 BONES-SEED motions. The same 512 development
motions are replayed on CPU MuJoCo under nominal conditions, a fixed 20 ms
action delay and randomized dynamics. They measure tracking on a subset of the
training library. Success on all 512 motions cannot establish full coverage,
generalization to unseen motions or performance on a physical robot.

The [research guide](../../docs/research.md) explains how to reproduce the
experiments and regenerate the reports from the private checkpoints and replays.
The training protocol is `research-fixed-updates-v1`. These reports are
ineligible for the [timed leaderboard](../official_g1_v1/).

## Training duration

The [control trajectories](training-duration.json) use XMimic `63858b80f0a8`,
the v003 store, MuJoCo 3.7.0 and ONNX Runtime 1.32.0. Each of the three seeds
completed every development motion under all three conditions at each save.
The median time to the 6,000, 36,000 and 72,000 update saves was 280, 1,570
and 3,122 seconds on one H100 80 GB with a warm compiler cache.

| Additional training | Nominal ΔMPJPE (mm) | 20 ms delay ΔMPJPE (mm) | Randomized ΔMPJPE (mm) |
| --- | ---: | ---: | ---: |
| 6,000 → 36,000 updates | −1.449 | −1.704 | −0.408 |
| 36,000 → 72,000 updates | −0.526 | −0.240 | +0.120 |

Each cell is the median of three within-seed changes. Doubling the updates
from 36,000 to 72,000 further reduced nominal and delayed tracking errors
in every seed. Randomized error rose by 0.105, 0.251 and 0.120 mm for seeds
1, 2 and 3. The last checkpoint had the lowest nominal error while the
36,000-update checkpoint had the lowest randomized error in all three runs.

To regenerate this report, use the control run twice per seed and pass
`--updates 6000 36000 --updates 36000 72000` to `mimicplayground.research_publish`.

## Joint-position reward

The [joint-reward comparison](joint-reward.json) changes only `w_q_track` from
0 to 0.3. Every policy completed all 512 motions in every condition. Values
are medians of candidate minus control within seeds 1, 2 and 3.

| Updates | Nominal ΔMPJPE (mm) | Nominal ΔP95 MPJPE (mm) | Nominal Δjoint MAE (°) | 20 ms delay ΔMPJPE (mm) | Randomized ΔMPJPE (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6,000 | −0.339 | −0.099 | −0.093 | −0.602 | −0.354 |
| 36,000 | −0.177 | −0.216 | −0.117 | −0.206 | −0.046 |
| 72,000 | +0.0315 | −2.031 | −0.121 | +0.247 | +0.038 |

The early reduction in mean nominal error faded during training. At 72,000
updates, changes were +0.0805, +0.0315 and −0.0001 mm. All three seeds still
had lower joint-angle MAE and lower P95 nominal MPJPE at that point. With a
20 ms delay, two seeds had higher mean error and one had lower mean error.
The median elapsed time to the last save was 3,122 seconds for the control
and 3,089 seconds for the candidate. Both reused compiled programs.

The [publication example](../../docs/research.md#publish-a-development-comparison)
regenerates the three matched updates from the private runs.

## Difficult starts

The [sampling comparison](hard-moments.json) raises the requested share of
starts near difficult moments from 20% to 40% after the initial 30% phase
ends at update 850. Every policy completed the 512 motions in each condition.
Each cell is the median of the three within-seed changes.

| Updates | Nominal ΔMPJPE (mm) | Nominal ΔP95 MPJPE (mm) | 20 ms delay ΔMPJPE (mm) | Randomized ΔMPJPE (mm) |
| --- | ---: | ---: | ---: | ---: |
| 6,000 | +0.146 | +1.496 | +0.214 | +0.044 |
| 36,000 | +0.164 | +0.205 | +0.275 | +0.081 |
| 72,000 | +0.230 | −1.155 | +0.168 | +0.236 |

At 72,000 updates, the nominal 95th percentile of per-motion MPJPE fell by
1.155, 1.296 and 0.419 mm for seeds 1, 2 and 3. Mean nominal error rose by
0.230, 0.525 and 0.153 mm. Only 193, 127 and 204 of the 512 motions improved.
Mean error also rose under delay and randomized dynamics in every seed.

## Action delay

The [delay comparison](delay-randomization.json) changes the training delay
from zero to a random choice of 0, 5, 10, 15 or 20 ms per episode. The control
uses the same generic rollout, replay starts and gain randomization. The
[training guide](../../docs/research.md#choose-one-intervention) explains why
this comparison needs its own control.

All six runs completed all 512 motions under every condition at each save.
The delay penalty is the 20 ms error minus nominal error for one policy.
Each cell is the median of the three within-seed changes.

| Updates | Nominal ΔMPJPE (mm) | 20 ms delay ΔMPJPE (mm) | Randomized ΔMPJPE (mm) | Δ delay penalty (mm) |
| --- | ---: | ---: | ---: | ---: |
| 6,000 | +0.449 | −3.136 | −0.676 | −3.585 |
| 12,000 | +0.446 | −2.793 | −0.500 | −3.439 |
| 18,000 | +0.296 | −3.023 | −0.460 | −3.348 |

At 18,000 updates, the delay penalty fell from 3.651, 4.744 and 3.656 mm to
0.303, 0.380 and 0.337 mm for seeds 1, 2 and 3. With 20 ms delay, 347, 384
and 397 motions improved. The median per-motion changes were −0.959, −1.290
and −1.387 mm. Under nominal conditions, mean error rose by 0.782, 0.286
and 0.296 mm. This tradeoff held across all three seeds at every save.
Median time through the final save was 951 seconds for the control and
959 seconds with delay training, both using a warm compiler cache.

## Can a joint reward recover the early cost of delay training?

Nine new training runs stopped at 3,000 updates. In each of seeds 1–3
we trained all three variants on one physical H100. The
[short delay study](early-delay.json) compares a zero-delay control
with a randomized training delay. The [joint reward study](early-delay-joint.json)
uses those same delay policies and adds a joint-position reward of 0.3.
The control has the same 3,000-update horizon. The longer experiment
above has its own training schedule.

At 3,000 updates every policy finished all 512 development motions in
each condition. The table gives the median **within-seed** change from
the first policy to the second. For the last row we compared the two
endpoints directly on all 512 successes. Medians of changes need not add.

| Training change | Nominal ΔMPJPE, mm | Delayed ΔMPJPE, mm | Randomized ΔMPJPE, mm | Nominal Δroot drift, cm | Delayed Δroot drift, cm |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control → delay | +0.536 | −4.124 | −0.592 | +0.462 | −3.302 |
| Delay → delay and joint reward | −0.413 | −0.447 | −0.571 | +0.207 | +0.215 |
| Control → delay and joint reward | +0.123 | −4.398 | −0.817 | +0.413 | −2.984 |

Adding joint reward reduced the mean nominal error in all three seeds
by 0.413, 0.012 and 0.445 mm. It reduced joint-angle error under every
condition in all three seeds. In seed 2 the delayed and randomized mean
position errors rose by 0.025 and 0.015 mm.

Against the zero-delay control, the combined policy reduced delayed
error by 4.398, 4.100 and 4.927 mm. Nominal changes were +0.123, +0.563
and −0.018 mm. Nominal root drift increased in every seed, by 0.328,
0.793 and 0.413 cm. A controller choice still depends on the delay it
will face and how much horizontal drift the task permits.

The 1,000-update saves had different success sets. In seeds 1 and 3,
the delay policy lost one nominal motion, one delayed motion and two
randomized motions relative to the control. The combined policy recovered
each of those losses. In the [explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#studies), select
**Joint reward with delay training**, choose a seed and switch between
conditions to see the shared motion count for each comparison.

The two delay settings started with matching compiler cache records.
Adding joint reward changed the starting cache records for seeds 2
and 3. Even with the same starting cache in seed 1, compiling the
joint variant took 452.9 seconds against 0.1 for delay alone. Compare
quality at matched updates. These timings cannot establish a speed advantage.

## Repeat the same training on a second H100

We repeated each 3,000-update control and delay run on a different
physical H100 80 GB. Each repeat used the same seed, trainer, software
environment and initial compiler cache as its original. We compared the
1,000, 2,000 and 3,000 update saves. The table shows the largest absolute
difference between the two trainers' saved actions on the same four
input histories and goals at each save.

| Run | 1,000 updates | 2,000 updates | 3,000 updates |
|---|---:|---:|---:|
| [Control, seed 1](repeats/delay-control-s1.json) | 0.012866 | 0.019660 | 0.009888 |
| [Control, seed 2](repeats/delay-control-s2.json) | 0.000012 | 0 | 0.013668 |
| [Control, seed 3](repeats/delay-control-s3.json) | 0 | 0.001372 | 0 |
| [Delay, seed 1](repeats/delay-s1.json) | 0 | 0 | 0.014419 |
| [Delay, seed 2](repeats/delay-s2.json) | 0 | 0.024024 | 0.005262 |
| [Delay, seed 3](repeats/delay-s3.json) | 0 | 0.006391 | 0 |

Ten of the 18 saved training fixtures differed. The archive hashes
also differed in every pair. Each archive includes run metadata and
the action fixture. Comparing the deployed arrays directly gave a
different result. All 468 parameter and normalization arrays matched
byte for byte. The ONNX files matched in all 18 pairs. Running both
FP32 exports on the same fixture inputs gave identical actions.

On CPU MuJoCo, all 27,648 pairs of motion records matched, including
failed attempts. This counts 18 saves × 512 development motions ×
three conditions. The result covers the recorded metrics on this
sample. It cannot establish that every simulated state matched or that
another seed, GPU model or training setup would reproduce the result.
The joint-reward arm had no second-card repeat. A delay policy that
appears in two contrasts counts once here.

Open **Second H100** under **Training studies** in the
[explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#studies). The [reproduction guide](../../docs/research.md#repeat-a-seed-on-a-second-h100)
explains how to check the two policies and their action fixtures.

## Read a report

Each JSON file records one contrast. Each entry in `pairs` holds one training
seed and two checkpoints. A duration comparison uses two saves from the same
run. A training intervention compares the same update on two runs, with one
training setting changed. The published records keep the policy, checkpoint,
configuration, source and evaluation hashes needed to trace the comparison.

- `checkpoint_s` measures elapsed time from launching training to observing the
  completed save. It includes startup and compilation. `compile_s` records
  XMimic’s compilation timer. Cache reuse can make the first save much faster.
- `common_success`, `common_failed`, `lost` and `recovered` partition all 512
  motions for each condition. A lost motion succeeded only on the baseline.
  A recovered motion succeeded only on the candidate.
- `paired` contains errors on motions both policies completed in that condition.
  Foot sliding also requires foot contact on both policies.
- `mpjpe_change_mm` reports the median change across paired motions and the
  number of motions with lower and higher mean error. Ties enter neither count.
  A large gap between the median change and the change in means can indicate
  a few motions with particularly large differences.
- `excess_mpjpe_mm` measures how much a perturbation adds to nominal error.
  It includes only motions both policies finish in both conditions. Its delta
  is the candidate's added error minus the baseline's added error.
- Compare changes within each seed, then take their median across seeds.
  A negative MPJPE change means lower tracking error. Count new failures
  separately before interpreting any improvement in tracking.
