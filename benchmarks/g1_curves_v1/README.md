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
