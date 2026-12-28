# G1 training-set scaling

This development diagnostic measures transfer to 296 reserved G1 motions after training on [BONES-SEED or Full-323K](../../docs/full323k.md). It is separate from the coverage leaderboard. The sample has 247 Motion Decode and 49 100STYLE clips, representing 149 source paths and 290 byte-distinct native trajectories. It cannot establish transfer to other datasets or hardware.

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

The [builder](build.py) checks the training identity, checkpoint timing, last weight digest, ONNX export and parity fixture, simulator identity, action profiles, exact held-out selection, clip lengths and replay aggregates. It accepts XMimic, MimicNow and PartyMimic. The public fields omit filenames, machine identifiers, policy digests and clip-level results.
