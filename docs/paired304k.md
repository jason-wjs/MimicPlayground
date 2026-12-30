# Paired-304K

This research track asks how one Sparse5 training recipe transfers between
three robot designs. Train a separate controller for each robot. Keep the
same recording and source-frame interval at each clip ID. Use the target
robot's own kinematics, motor order, retargeted poses and MuJoCo model.
The resulting controllers and measurements have their own protocol IDs and
stay outside the full-joint G1 leaderboard.

| Robot | Alias | Protocol | CPU replay model |
|---|---|---|---|
| Unitree G1 | `g1` | `paired304k-g1-sparse5-v1` | G1 |
| Unitree H2 | `h2` | `paired304k-h2-sparse5-v1` | H2 |
| AgiBot A3 | `a3` | `paired304k-a3-sparse5-v1` | A3 closed chain |

## Data and interpretation

Training contains 126,803 BONES-SEED, 173,266 Motion Decode and 3,720
100STYLE source intervals. The held-out set contains 247 Motion Decode and
49 100STYLE intervals from 110 recordings. Construction removes 105
overlapping BONES entries from 101 sources. Validation checks the ordered
source keys, file content, retargeting bindings, clip bounds, floating-base
coordinates, joint order and exact trajectory collisions. Distinct source
intervals can still produce repeated poses. Clip-weighted metrics retain
those intervals. Exact hashes cannot rule out near-duplicates.

Retargeting changes the actual time needed to perform an interval. Report
the number of control intervals separately from the stored frame count.
Every 50 Hz training clip of length `n` contains `n - 1` transitions.
Training for equal update counts can expose the policies to different
fractions of their libraries.

The [published data audit](../benchmarks/paired304k_v1/data.json) covers
911,367 training trajectories and 888 held-out trajectories across the
three robots. Each split is positional. A clip ID has the same source
interval on all three robots. Identical trajectories on all three targets
reduce the training set to 300,086 distinct triples and the held-out set
to 290. The training and held-out sets have zero exact pose collisions
within each robot.

| Robot | Distinct training trajectories | Training steps | Training hours | Held-out steps |
|---|---:|---:|---:|---:|
| G1 | 300,081 | 203,276,616 | 1,129.31 | 269,480 |
| H2 | 300,080 | 239,344,459 | 1,329.69 | 317,290 |
| A3 | 300,080 | 232,864,336 | 1,293.69 | 308,684 |

Every H2 and A3 training and held-out interval has a different duration
from its G1 counterpart. H2 contributes 17.74% more control time than G1.
A3 contributes 14.56% more. These step counts use the intervals between
poses. S0 replay issues one target per stored pose, so its denominator
includes one additional target for every clip.

The held-out test uses six tracked body poses for the Sparse5 interface.
The reference comes from the serial kinematics model, including for A3.
Replay uses CPU MuJoCo at 500 Hz and controls at 50 Hz, with zero wrist
payload and the first reference pose at zero velocity. The S0 preset
determines the training payload and domain randomization. These assumptions
differ from the G1 benchmark's full-joint inputs and initialization.

Measure two conditions on the same checkpoint.

- **Native duration** uses each retargeted sequence directly.
- **G1 duration** matches H2 and A3 to each G1 clip's frame count. Interpolate
  positions linearly and use shortest-arc SLERP for orientations at equal
  normalized phase. The endpoints stay fixed. G1 is its own control.

The difference estimates sensitivity to playback speed for that trained
policy. It cannot separate all effects of training duration, dynamics,
retargeting and morphology. No hardware performance follows from this test.

## Reproduce on an authorized host

Use a private S0 checkout and its environment with the pinned assets and
the three authorized retargeted libraries. Set `S0` to the checkout, `ROOT`
to the parent of the robot data directories and `BONES` to the verified
local-v003 store. Run from the MimicPlayground root. Keep the work directory,
manifests, training artifacts, data caches and per-motion results private.
The registry command without `--assets` also works without S0.

```bash
umask 077
WORK=$PWD/runs/paired
PY=$PWD/.venv/bin/python
S0PY=$S0/.venv/bin/python
export PYTHONPATH="$PWD/src:$S0"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=disable
.venv/bin/mplay robots --assets "$S0/s0_assets"
"$PY" -m mimicplayground.paired --root "$ROOT" --bones "$BONES" \
  --assets "$S0/s0_assets" --out "$WORK/paired"
for ROBOT in g1 h2 a3; do
  CUDA_VISIBLE_DEVICES='' "$S0PY" -m mimicplayground.paired_verify \
    --index "$WORK/paired" --robot "$ROBOT" --out "$WORK/$ROBOT-verified" --pack --workers 3
  CUDA_VISIBLE_DEVICES='' "$S0PY" -m mimicplayground.paired_cache \
    --index "$WORK/paired" --robot "$ROBOT" --verified "$WORK/$ROBOT-verified" \
    --cache "$WORK/$ROBOT-cache" --stat-workers 6
  CUDA_VISIBLE_DEVICES='' "$S0PY" -m mimicplayground.paired_goals \
    --index "$WORK/paired" --robot "$ROBOT" --verified "$WORK/$ROBOT-verified" \
    --out "$WORK/$ROBOT-goals"
done
"$PY" -m mimicplayground.paired_audit --work "$WORK" --out "$WORK/aggregate.json"
```

The cache writer streams verified FP32 shards. A read-back verifies all
three arrays and their checksums before publication. The lookup key matches
S0 cache version 2 and includes size and modification time for each source.
The optional parallel file checks reduce metadata stalls on network storage.
Reissuing the verifier reuses valid shards with matching inputs and code.
Use a new directory after any source changes.

## Train and replay

The example uses stage 1 from scratch. A dry run validates the full manifest,
reads all cache bytes and asks the S0 interpreter to resolve the preset. The
runner refuses a fallback to building a library on the training device.
Set `DEVICE` to the physical GPU number and `RELEASE_ISO` to an expiry with
timezone. All jobs on that GPU must cooperate on the [same lock](execution.md).

```bash
ROBOT=h2
SEED=1
RUN=$WORK/training/$ROBOT-s$SEED
mkdir -p "$WORK/locks"
"$PY" -m mimicplayground.paired_train --work "$WORK" --s0 "$S0" \
  --robot "$ROBOT" --out "$RUN-dry" --seed "$SEED" --dry-run
CUDA_VISIBLE_DEVICES="$DEVICE" "$PY" -m mimicplayground.paired_train \
  --work "$WORK" --s0 "$S0" --robot "$ROBOT" --seed "$SEED" --out "$RUN" \
  --gpu-lock "$WORK/locks/gpu$DEVICE.lock" --release-by "$RELEASE_ISO" --sample-gpu 3
CUDA_VISIBLE_DEVICES='' "$S0PY" -m mimicplayground.paired_replay \
  --work "$WORK" --robot "$ROBOT" --run "$RUN" --g1-duration --workers 3 \
  --out "$WORK/replay/$ROBOT-s$SEED"
```

The standard run requires the final 12,000-update checkpoint and a complete
training log. `--debug` uses the smaller 80-update S0 preset for integration
tests. Use unique output directories for each. For a standing PD control
run, replace `--run "$RUN"` with `--pd-only` and choose a fresh output path.
Such controls never represent learned policies.

### Check training constraint capacity

The first A3 run reported `nefc overflow` while simulating a batch of
4,096 environments. At least one environment needed 737 constraint rows
with a limit of 600. Simulation steps may have lost constraints. The
number of printed warnings cannot establish how many steps were affected.
This run is excluded from the cross-robot comparison. The original G1
and H2 configurations are also kept separate as controls.

For the matched runs, the training adapter sets `njmax` to 1,536 in
the MuJoCo Warp configuration of each robot. It preserves the model,
5 ms physics step, solver settings and per-robot contact allocations
of 128 for G1, 160 for H2 and 192 for A3. It makes this change only
inside the training process. The CPU replay models and their settings
are unchanged.

The dry run checks the actual simulator configuration as well as the
motion cache. The observer records the upstream and selected capacities.
It rejects a missing or inconsistent configuration message and any Warp
warning asking to raise a simulation buffer limit. A release rechecks
the private log and capacity record. Future motion sets can require
more space even if these runs finish without a warning.

The command uses headless physics. Disabling the rendering backend avoids
requiring an EGL display inside the training container. The first call may
compile MuJoCo-Warp kernels and PyTorch graphs for several minutes before
the first update. Reuse a private cache directory for successive runs of
the same environment. The observer includes that compilation time. Keep
the complete `--duration` allowance within the GPU reservation, including
for a debug run. The preflight and waiting for the GPU lock happen before
the observer starts.

Replay checks export parity, joint names, model hashes, control frequency
and reference lengths. It reports completion count, mean per-clip completion,
fraction of total steps, pose and orientation errors, foot slip and torque
saturation. Prefix means include clips that end in a physical fall.
Complete means average only trajectories that reach the end. Compare
errors across policies on the same completed trajectory IDs.

### How replay handles a numerical stop

The `paired-heldout-s0-v2` evaluation checks the MuJoCo warning counters
and simulation clock after every 20 ms control interval. S0 resets its
per-step flag at the next interval. Checking the flag only at the end of
a motion can miss a mid-motion reset.

A single bad position, velocity, acceleration or control warning ends
the motion before S0 can measure the reset pose. Its target length stays
in the denominator. Only fully completed earlier intervals contribute to
progress. The motion cannot contribute to prefix errors, successful
trajectories or any intersection of successes. Each profile reports
physical falls, numerical stops and completions separately. Warnings
during initial pose projection, multiple or unsupported warnings, and
an unexplained discontinuity in simulation time invalidate the replay.

In the first matched A3 run, a native-duration rollout triggered a bad
acceleration warning at 11.638 s on the simulation clock, including the
initial closed-chain projection. The older check recorded a fall after
584 successful control intervals. The per-interval check stopped at
566, before the affected interval. Both classifications are incomplete.

We replayed the same seed 1 export from scratch on both time grids. Only
the evaluation version and replay source digest changed between manifests.
All 295 other native-duration results and all 296 G1-duration results
matched record for record. The number of completed motions stayed at 288
in each condition. In the native condition the eight incomplete motions
now comprise seven falls and one numerical stop.

Replay all controllers and the standing control with the new evaluator.
Older results and partial journals cannot be combined with this version.

## Compare results across robots

Open **Cross-robot transfer** in the [explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#morph)
to compare target counts, progress and completion under the two playback
conditions. The [reporting guide](results.md) shows how to add a cohort.

Under **Which robots completed the same motions?**, choose a playback
duration. Each of the 296 source intervals belongs to exactly one of eight
groups, from all three robots completing it to none. The count below the
chart follows the same intervals through both durations for one seed.
For error measurements the comparison uses a stricter intersection
across every seed in the selected file.

The optional `success_patterns` field stores these joint counts per seed.
Its five digits indicate completion by G1, H2 and A3 at native duration,
then H2 and A3 at G1 duration. A 1 means completion. For example,
`11001` means that G1 and H2 completed the native interval. At G1
duration H2 failed and A3 completed it. G1 uses one replay throughout.
The report stores counts without source names or motion IDs.

For two or more training seeds, `across_seeds` groups the same intervals
by their results across every seed. It concatenates the five outcomes
above in ascending seed order. The explorer checks each seed's counts
and the all-policy intersection before showing **Which outcomes repeat
across seeds?**. Switch duration to see how many motions every seed
completed, how many had mixed outcomes and how many none completed.
The last group includes numerical stops. Two seeds with the same
completion count can still fail on different intervals.

The [standing PD control](../benchmarks/paired304k_v1/standing_pd.json)
ignores the target after initialization. No control finished a full held-out
clip. For both H2 and A3, the fall step stayed identical for all 296 pairs
when the target duration changed. Only the denominator changed. The table
reports the total number of executed steps divided by all available targets.

| Robot | Executed steps | Native targets | Native progress | G1-duration progress |
|---|---:|---:|---:|---:|
| G1 | 15,405 | 269,776 | 5.71% | 5.71% |
| H2 | 20,033 | 317,586 | 6.31% | 7.43% |
| A3 | 19,840 | 308,980 | 6.42% | 7.35% |

### What changes when playback duration is held fixed?

The [Stage 1 results](../benchmarks/paired304k_v1/stage1.json) cover
296 held-out source intervals from 110 recordings. Each controller trained
on all 303,789 training intervals for 12,000 updates. Save time includes
initialization and on-device compilation. This is an unranked study with
a matched update count. Host load and compilation cache state varied.
Treat the times as observed costs for these runs.

| Seed | Robot | Save s | Completed at native duration | Completed at G1 duration | Lost / recovered |
|---:|---|---:|---:|---:|---:|
| 1 | G1 | 3,079.78 | 286 | 286 | 0 / 0 |
| 1 | H2 | 2,924.20 | 288 | 287 | 1 / 0 |
| 1 | A3 | 2,980.16 | 288 | 288 | 0 / 0 |
| 2 | G1 | 2,825.80 | 288 | 288 | 0 / 0 |
| 2 | H2 | 3,316.58 | 288 | 288 | 0 / 0 |
| 2 | A3 | 3,587.17 | 288 | 288 | 0 / 0 |
| 3 | G1 | 2,786.31 | 286 | 286 | 0 / 0 |
| 3 | H2 | 2,672.15 | 287 | 288 | 0 / 1 |
| 3 | A3 | 2,982.27 | 289 | 290 | 0 / 1 |

In seed 1, all three robots completed 285 intervals at native duration.
Matching G1 duration changed one outcome. H2 fell on a motion that it
had completed at native duration. The other 284 shared completions
persisted. Seven intervals were incomplete in all five replays. The A3
numerical stop above counts as incomplete.

In seed 2 the three totals match, but the successful motions differ.
G1 and H2 completed one interval A3 missed. A3 completed another
interval that both G1 and H2 missed. Both differences occurred at both
durations and in both seeds. The same seven intervals remained incomplete
in every replay. Another 284 passed every replay, leaving three intervals
whose outcome changed between the first two seeds.

In seed 3 matching G1 duration recovered one H2 motion and a
different A3 motion. At native duration all three completed the same
284 intervals. At G1 duration this rose to 286. A3 also finished one
interval at both durations that none of the robots completed in the
first two seeds. Neither seed 2 nor seed 3 had numerical stops.

Across all 4,440 rollouts, 283 intervals passed all 15 checks each.
One of the seven intervals with mixed results had the same outcome
pattern in all three seeds. Only A3 ever finished it, at both
durations. On two other intervals, H2 and A3 always finished but G1
varied. Use the joint counts to distinguish changes with training seed
from differences between robots.

In the [explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#morph), choose **Changed
outcomes only**. Each row groups source intervals with the same pattern
of five results. This exposes wins and losses even when a robot’s
completion count stays constant. Only aggregate counts are published.
The policies were trained separately. Differences include robot dynamics,
retargeting, control settings and optimization.

### Which reference motions remain hard across robots?

The [reference audit](../benchmarks/paired304k_v1/diagnostics/difficulty.json)
groups each held-out source interval by its 15 outcomes across three
seeds, three robots and two durations. G1 has one replay per seed.
Six intervals never completed. Their 90 attempts ended with 89 falls
and one numerical stop. None stopped during the first second. Median
progress before the stop was 33.0% of control targets. Four of the 33
stops in the mixed group occurred within one second.

| Completed replays per interval | Intervals | G1 / H2 / A3 drop, cm | G1 / H2 / A3 speed P99, m/s |
|---|---:|---:|---:|
| All | 283 | 2.4 / 3.2 / 3.0 | 1.42 / 1.67 / 1.69 |
| Some | 7 | 9.6 / 13.2 / 11.9 | 1.13 / 1.19 / 1.30 |
| None | 6 | 23.4 / 27.7 / 31.5 | 2.74 / 3.16 / 3.15 |

Each value is the median of one measurement per native reference clip.
At each frame, subtract the lower ankle body's height from pelvis height.
Drop is the initial separation minus its minimum over the entire clip.
For speed, divide the distance each of six reference points travels
between adjacent frames by 20 ms. Pool the six tracks within each clip
before taking the 99th percentile. Reference measurements include motion
after any stop. We use no simulated positions to define these features.

The largest median drop and highest median speed P99 occur in the
group that never finished. The speed ordering is sensitive to just a
few motions. With the first two seeds alone, the five mixed intervals
had the highest median speed P99 on every robot. With seed 3 included,
the seven mixed intervals have the lowest on every robot.
We selected these features after observing the outcomes. This small
sample suggests a follow-up on vertical motion and changes in support.
It does not isolate the role of speed, retargeting or control settings.

### Rebuild the controller cohort

The release tool verifies the goal arrays, clip order, fall steps, input
hashes and reported metrics. It checks that every robot used the same
simulator versions. For learned runs it also verifies the training log, last
checkpoint and ONNX evidence. Include all three robots for each seed and
keep seed 0 separate. A debug run cannot enter the comparison.

```bash
"$PY" -m mimicplayground.paired_results --work "$WORK" \
  --pd "$WORK"/replay/{g1,h2,a3}-pd --out "$WORK/standing_pd.json"

args=()
for robot in g1 h2 a3; do
  for seed in 1 2 3; do
    name=$robot-s$seed
    args+=(--run "$WORK/training/$name" "$WORK/replay/$name")
  done
done
"$PY" -m mimicplayground.paired_results --work "$WORK" \
  "${args[@]}" --out "$WORK/stage1.json"

"$PY" -m mimicplayground.paired_difficulty --work "$WORK" \
  "${args[@]}" --cohort "$WORK/stage1.json" --out "$WORK/diagnostics/difficulty.json"
```

The optional reference audit requires at least two seeds. It verifies
the replay evidence again, rebuilds the cohort and checks it against the
provided file before recording its SHA-256 digest. Publish both files
together when adding another seed.

Use Bash for the array example. In each profile, `common_mean` covers the
intersection of completed IDs across every robot, seed and duration in the
file. In `duration_change`, a recovery is an ID completed only at G1 duration
and a loss is the reverse. `delta_common` subtracts the native error from
the G1-duration error on the IDs completed in both runs of that controller.
An empty intersection yields a null error.
