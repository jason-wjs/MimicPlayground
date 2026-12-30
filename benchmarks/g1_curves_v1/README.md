# G1 checkpoint history

Open [Checkpoint history](https://jason-wjs.github.io/MimicPlayground/explorer.html#history) in the explorer.
Select a run group, condition and metric. A seed button brings its line
to the front. Select any saved point or its time in the table to see
when the policy changed and how many motions it lost or recovered.
Straight segments connect measurements. They provide no evidence about
unsaved policies.

These unranked histories use a fixed 512-motion development selection
for each dataset. A newly failed motion passed the preceding selected
checkpoint in that seed and condition. Recoveries count the reverse
transition. Counts include every motion. Joint errors, drift, saturation
and target rate use the same motion IDs for every cell in one report.
Only motions completed by all included policies in all three conditions
qualify. The two datasets have different development selections.

## XMimic official on BONES-129K

The [three training runs](xm-official-s123.json) use seeds 1, 2 and 3.
For each update, the observer time and position errors are medians over
the seeds. Failure counts sum over 1,536 replays per condition, ordered
as nominal, 20 ms delay and randomized dynamics. Each mean error uses
the same 509 motions completed by all 24 policies in all three conditions,
or 185,223 control steps per measurement. Each motion has equal weight.

| Update | Save, s | Failures by condition | Nominal MPJPE, mm | Delay MPJPE, mm | Randomized MPJPE, mm |
|---:|---:|---:|---:|---:|---:|
| 200 | 15.44 | 3 / 4 / 3 | 25.870 | 28.251 | 26.373 |
| 400 | 23.78 | 4 / 4 / 4 | 20.325 | 22.713 | 21.458 |
| 600 | 32.39 | 1 / 1 / 0 | 18.732 | 21.349 | 20.074 |
| 800 | 41.54 | 0 / 0 / 0 | 16.650 | 19.628 | 18.000 |
| 900 | 51.23 | 0 / 0 / 0 | 16.296 | 19.351 | 17.692 |
| 950 | 53.57 | 0 / 0 / 0 | 16.133 | 19.448 | 17.560 |
| 1,000 | 55.83 | 0 / 0 / 0 | 15.937 | 19.179 | 17.377 |
| 1,150 | 62.50 | 0 / 0 / 1 | 15.748 | 19.181 | 17.198 |

All three seeds first completed the entire development sample in all
conditions at the **selected** update 800. The untested saves between
600 and 800 may have passed earlier. At 1,150, seed 1 failed one motion
under randomization. Its nominal error continued to fall. On the full
library, the [first certified passes](../official_g1_v1/#earlier-passes-on-the-frontier)
were at 950 for seed 1 and 900 for seed 3. Seed 3 lost one nominal
motion by the final save. Every selected checkpoint after update 600
passed all nominal development motions, so the sample missed that loss.

In the Pareto inspector, follow **See this save in checkpoint history**
to inspect one of these two earlier policies. The full-library readout
uses that policy's own evidence. Its error includes the executed portion
of each failed trajectory. Compare the shared development errors in the
table separately.

```bash
.venv/bin/mplay learning-curve "$XM1" "$XM2" "$XM3" --store "$STORE" \
  --updates 200 400 600 800 900 950 1000 1150 --out runs/xm-official-history.json
```

## MimicNow official on BONES-129K

The [six-checkpoint history](mn-official-s123.json) covers seeds 1–3.
At each cutoff we take the last durable save. The save column is the
median observer time. Each failure count sums over 1,536 replays.
The last three columns use the [four later checkpoints](mn-official-s123-late.json).
They give the median across seeds of the mean error on 496 motions
that passed every later checkpoint in every seed and condition.

| Cutoff s | Save s | Failures, nominal / delay / randomized | Nominal mm | Delay mm | Randomized mm |
|---:|---:|---:|---:|---:|---:|
| 70 | 61.18 | 1,494 / 1,496 / 1,497 | — | — | — |
| 130 | 121.21 | 1,170 / 1,331 / 1,215 | — | — | — |
| 190 | 181.23 | 22 / 25 / 21 | 33.075 | 34.822 | 33.639 |
| 310 | 301.22 | 3 / 8 / 7 | 24.281 | 25.892 | 25.018 |
| 610 | 601.31 | 0 / 1 / 1 | 22.204 | 23.366 | 22.878 |
| 900 | 893.19 | 0 / 0 / 0 | 21.503 | 22.955 | 22.409 |

**Why two selections?** Only eight of 512 motions passed all 18
policies in all three conditions. Their final nominal MPJPE was
77.175 mm, compared with 21.503 mm on the 496 shared later motions.
The same final policies produced both measurements. The eight early
survivors give a poor picture of typical late performance. Switch
between selections in the explorer to see the change in sample size.

The last save passed all three development conditions in all three
seeds. Full nominal replays nevertheless found three failures in
seed 1, zero in seed 2 and one in seed 3. The [official comparison](../official_g1_v1/)
uses the full replays.

## PartyMimic official on BONES-129K

At each cutoff the [observer history](party-official-s123.json)
selects the last saved policy in each of the three seeds. The save
time and error columns show medians across seeds. Failure counts sum
over the 1,536 attempts in each condition. All 18 policies finished
the same 495 motions under all three conditions, with 179,502 steps
per measurement on this shared set.

| Cutoff s | Save s | Failures, nominal / delay / randomized | Nominal mm | Delay mm | Randomized mm |
|---:|---:|---:|---:|---:|---:|
| 240 | 223.86 | 20 / 21 / 19 | 20.339 | 20.195 | 20.071 |
| 480 | 463.89 | 6 / 6 / 5 | 13.631 | 13.736 | 13.643 |
| 720 | 703.79 | 3 / 4 / 6 | 12.734 | 13.201 | 12.854 |
| 960 | 943.89 | 2 / 4 / 3 | 12.593 | 12.876 | 12.535 |
| 1,200 | 1,183.89 | 5 / 4 / 2 | 12.224 | 12.598 | 12.320 |
| 1,800 | 1,506.93 | 1 / 2 / 3 | 11.942 | 12.161 | 12.019 |

From the 960 s cutoff to 1,200 s, median nominal error fell and three
new nominal failures appeared across seeds 1 and 2. The final save at
update 12,000 recovered five motions and lost one. Seeds 1 and 3 both
finished the nominal sample at that point. The [same final policies](../official_g1_v1/#three-seed-results)
missed 131 and 171 motions, respectively, on the complete library.

```bash
.venv/bin/mplay learning-curve "$PARTY1" "$PARTY2" "$PARTY3" --store "$STORE" \
  --before 240 480 720 960 1200 1800 --out runs/party-official-history.json
```

## NablaMimic native six-hour runs on BONES-129K

The [two-seed observer history](nabla-native6h-s01-time.json) holds
466 successful motions fixed across all eight saved policies and three
replay conditions. The [trainer clock](nabla-native6h-s01-trainer.json)
and [fixed updates](nabla-native6h-s01-updates.json) have their own
intersections. The explorer uses these two-seed histories. Individual
histories below preserve the initial calibration measurements.

### Seed 0 calibration

The observer starts before the trainer. A fixed budget uses the last
complete save that the observer saw by the cutoff. The trainer's own
clock gives a different answer. This seed 0 run saved 217 checkpoints.
We checked 12 selections covering 11 distinct policies, including the
same policy at 30 minutes on both clocks.

| Selection | Update | Observer, s | Trainer, s | Failures out of 512, nominal / delay / randomized |
|---|---:|---:|---:|---:|
| Both at 30 min | 4,250 | 1,779.56 | 1,701.08 | 8 / 17 / 14 |
| Observer at 3 h | 26,500 | 10,704.33 | 10,626.04 | 4 / 9 / 7 |
| Trainer at 3 h | 26,750 | 10,804.35 | 10,726.07 | 2 / 1 / 4 |
| Observer at 6 h | 53,750 | 21,529.50 | 21,451.21 | 5 / 6 / 5 |
| Trainer at 6 h | 54,000 | 21,629.32 | 21,551.01 | 3 / 2 / 4 |
| Final save | 54,125 | 21,678.52 | 21,600.24 | 5 / 7 / 4 |

The [observer history](individual/nabla-native6h-s0-time.json) includes a 22,800 s
inspection limit to capture the last save. It arrived 78.52 s beyond
the six-hour cutoff. The [trainer history](individual/nabla-native6h-s0-trainer.json)
ends at 21,600 s on the internal clock. Even though the 3 h selections
differ by just 250 updates, their delayed failure counts differ by eight.
Compare errors within one file because the two intersections differ.

### What happened around update 43,750

All 15 error measurements in the [update history](individual/nabla-native6h-s0-updates.json)
use the same 479 successful motions and 173,801 control steps. Counts
include all 512 motions. Lost and recovered refer to the preceding row
under nominal conditions.

| Update | Failures, nominal / delay / randomized | Lost / recovered | MPJPE in mm, nominal / delay / randomized |
|---|---:|---:|---:|
| 43,000 | 5 / 4 / 4 | — | 19.45 / 21.19 / 21.06 |
| 43,500 | 6 / 8 / 9 | 3 / 2 | 19.23 / 21.45 / 21.51 |
| 43,750 | 11 / 12 / 15 | 7 / 2 | 27.70 / 30.17 / 29.68 |
| 44,000 | 5 / 5 / 4 | 1 / 7 | 21.27 / 23.10 / 22.52 |
| 44,500 | 7 / 4 / 6 | 5 / 3 | 23.01 / 24.55 / 24.34 |

In the [aligned trainer log](traces/nabla-native6h-s0.json), the lowest sampled
reward and action-rate term occurred at iteration 43,650. Critic loss
peaked at 43,670 and termination rate at 43,680. The measured degradation
was already present before the working set changed at 44,000. The
timing alone cannot identify its cause. We selected the interval after
observing seed 0 and fixed the same five updates for the second run.

### Did the spike repeat in seed 1?

Between updates 43,500 and 43,750, nominal error increased by 7.80 mm
in seed 0 and decreased by 0.44 mm in seed 1. The table uses **one
common set of 467 motions** completed at all ten saves in all three
conditions, or 170,405 control steps per measurement. This explains why
the seed 0 means differ from the calibration table. Counts still cover
all 512 motions per condition.

| Update | Nominal failures, s0 / s1 | Nominal MPJPE, mm | Delayed MPJPE, mm | Randomized MPJPE, mm |
|---|---:|---:|---:|---:|
| 43,000 | 5 / 4 | 18.98 / 19.48 | 20.62 / 21.32 | 20.49 / 21.57 |
| 43,500 | 6 / 7 | 18.79 / 18.26 | 20.89 / 20.07 | 21.00 / 20.23 |
| 43,750 | 11 / 5 | 26.59 / 17.82 | 29.00 / 20.07 | 28.55 / 20.12 |
| 44,000 | 5 / 2 | 20.94 / 18.36 | 22.74 / 20.32 | 22.21 / 20.31 |
| 44,500 | 7 / 8 | 22.50 / 17.80 | 23.99 / 19.85 | 23.83 / 19.83 |

The [seed 1 log](traces/nabla-native6h-s1.json) has a maximum sampled
critic loss of 0.191 at iteration 44,010, compared with 171.343 at
43,670 for seed 0. Both exchanged motion shards at update 44,000.
The spike did not recur at these checkpoints in seed 1. Two runs
cannot determine its frequency or establish a cause.

### Seed 1 clock selections

The [observer](individual/nabla-native6h-s1-time.json) and
[trainer](individual/nabla-native6h-s1-trainer.json) selected the same
policy at 30 minutes and six hours. The twelve selections, including
the [five fixed updates](individual/nabla-native6h-s1-updates.json),
required ten distinct policy replays. The final save arrived 81.69 s
after the observer cutoff.

| Selection | Update | Observer, s | Trainer, s | Failures out of 512, nominal / delay / randomized |
|---|---:|---:|---:|---:|
| Both at 30 min | 4,250 | 1,793.74 | 1,712.31 | 10 / 14 / 10 |
| Observer at 3 h | 26,500 | 10,717.54 | 10,636.14 | 8 / 10 / 10 |
| Trainer at 3 h | 26,750 | 10,817.69 | 10,736.27 | 7 / 9 / 5 |
| Both at 6 h | 53,750 | 21,585.54 | 21,504.04 | 1 / 6 / 7 |
| Final save | 53,991 | 21,681.69 | 21,600.21 | 3 / 3 / 6 |

### Inspect or reproduce the comparison

In **Checkpoint history**, select the 43,000–44,500 update experiment
and keep **Training update** as the horizontal axis. Select a point in
the replay plot and inspect the aligned training log. Switch between
mean reward, critic loss, termination rate and the action-rate reward.
The slider moves by ten log iterations. The extreme-value button jumps
to the first sampled maximum or minimum. The log records a training
signal every ten updates. Only the five policy saves have CPU results.

```bash
.venv/bin/mplay learning-curve "$NATIVE0" "$NATIVE1" --store "$STORE" \
  --before 1800 10800 21600 22800 --out runs/by-observer.json
.venv/bin/mplay learning-curve "$NATIVE0" "$NATIVE1" --store "$STORE" \
  --trainer-before 1800 10800 21600 --out runs/by-trainer.json
.venv/bin/mplay learning-curve "$NATIVE0" "$NATIVE1" --store "$STORE" \
  --updates 43000 43500 43750 44000 44500 --out runs/by-update.json
.venv/bin/python tools/nabla_transition.py --run "$NATIVE0" \
  --windows "$WINDOWS0" > runs/transition-s0.json
.venv/bin/python tools/nabla_transition.py --run "$NATIVE1" \
  --windows "$WINDOWS1" > runs/transition-s1.json
```

See [native window preparation](../../docs/nabla.md) for the required
private inputs. The dashboard checks the five actor digests, both
clocks, the reward decomposition and the exchange interval before
linking the two plots.

## PartyMimic calibration on Full-323K

The [900 second FP32 run](party-fp32-900-s0.json) has two observation
cutoffs. At 600 and 900 seconds, the latest saved policies were from
updates 2,000 and 4,271. The trainer used one H100 80 GB.

| Condition | Failures at 599.32 s | Failures at 880.17 s | Lost | Recovered | Earlier MPJPE, mm | Later MPJPE, mm |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 7 | 1 | 0 | 6 | 13.82 | 12.89 |
| 20 ms delay | 6 | 3 | 0 | 3 | 13.99 | 12.78 |
| Randomized dynamics | 4 | 0 | 0 | 4 | 13.92 | 12.97 |

All six measurements use the same 501 successful motions, with
333,125 control steps per measurement. The [duration
study](../g1_studies_v1/) computes a separate intersection per
condition, so its mean errors differ. Seed 0 is a calibration run.

To reproduce this history after the two private dev replays finish,
run the following command from the repository root.

```bash
.venv/bin/mplay learning-curve "$RUN" --store "$FULL_STORE" \
  --before 600 900 --out runs/party-fp32-900-s0.json
```

See [the checkpoint and evidence requirements](../../docs/results.md#compare-saved-policies-along-a-training-run).
Only aggregate counts, measurements and source digests are published.
