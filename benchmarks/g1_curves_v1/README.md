# G1 checkpoint history

Open [Checkpoint history](../index.html#history) in the offline explorer.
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

## NablaMimic native six-hour calibration on BONES-129K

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

The [observer history](nabla-native6h-s0-time.json) includes a 22,800 s
inspection limit to capture the last save. It arrived 78.52 s beyond
the six-hour cutoff. The [trainer history](nabla-native6h-s0-trainer.json)
ends at 21,600 s on the internal clock. Even though the 3 h selections
differ by just 250 updates, their delayed failure counts differ by eight.
Compare errors within one file because the two intersections differ.

### What happened around update 43,750

All 15 error measurements in the [update history](nabla-native6h-s0-updates.json)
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
timing alone cannot identify its cause. This interval was selected
after observing seed 0, so replication requires the same updates in a
second run.

In **Checkpoint history**, select the 43,000–44,500 update experiment
and keep **Training update** as the horizontal axis. Select a point in
the replay plot and inspect the aligned training log. Switch between
mean reward, critic loss, termination rate and the action-rate reward.
The slider moves by ten log iterations. The extreme-value button jumps
to the first sampled maximum or minimum. The log records a training
signal every ten updates. Only the five policy saves have CPU results.

```bash
.venv/bin/mplay learning-curve "$NATIVE" --store "$STORE" \
  --before 1800 10800 21600 22800 --out runs/by-observer.json
.venv/bin/mplay learning-curve "$NATIVE" --store "$STORE" \
  --trainer-before 1800 10800 21600 --out runs/by-trainer.json
.venv/bin/mplay learning-curve "$NATIVE" --store "$STORE" \
  --updates 43000 43500 43750 44000 44500 --out runs/by-update.json
.venv/bin/python tools/nabla_transition.py --run "$NATIVE" \
  --windows "$WINDOWS" > runs/transition.json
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
