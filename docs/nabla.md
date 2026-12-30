# NablaMimic on BONES-129514

[NablaMimic](https://github.com/sailab-ai/NablaMimic/tree/bfbb2a6773b4776c17402a34a93ec7589d9c7c18) trains the G1 tracker by differentiating through NablaEngine. This adapter uses the full shared 50 Hz reference store, the upstream BONES residual actor and the independent CPU MuJoCo evaluator. The adapter supports the G1 BONES-129514 protocol only. Its results use a different selection and preprocessing from the 129,418-clip upstream paper run.

The separate [Full-323K working-set study](nabla-full.md) explores short rotations over four shards. It keeps its own cache and excludes its results from the timed leaderboard.

## Prepare the environments and cache

Follow [the run guide](running.md) to prepare the common evaluator, an authorized BONES store including the evaluation fixture, and an export environment with PyTorch and ONNX. The examples below assume `STORE` is the absolute store path and `MN` is the path to that export environment's Python. The training environment uses Python 3.12, CUDA 12.8 nvcc and the upstream dependencies including JAX 0.12.0.1, MuJoCo 3.17.0 and NablaEngine commit `c61a6fe7f5ec47c7f4f9b0a4c055d60cbe40807c`.

```bash
umask 077
bash tools/upstreams.sh nabla
ROOT=$PWD
REPO=$PWD/external/NablaMimic
NB=$REPO/.venv/bin/python
CACHE=$PWD/runs/nabla-lib50
(cd "$REPO" && PYTHON=python3.12 bash scripts/setup_env.sh)
.venv/bin/python -m mimicplayground.nabla_cache --store "$STORE" --cache "$CACHE" --workers 4
```

Use a new cache directory on local SSD and allow about 45 GiB for the 65 uncompressed shards. All 47,333,530 frames keep the common clip boundaries, heights, joint positions and velocities. The converter transforms root angular velocity into the pelvis frame and computes world poses and velocities for the 14 tracked bodies using the pinned Menagerie G1. There is no second resampling or feasibility filter. A final `index.json` records the source digest and shard checksums. Timed runs verify these before starting the external clock. During training each working set loads directly into padded arrays. Padding repeats the last frame and disables starts in padded rows. A single CPU worker prepares the next set and its upstream goal features while the GPU trains. The adapter checks shard IDs, order and capacity against each request, then records only the sets handed to training.

Optionally verify the loader before training. Run this CPU check with at least 24 GiB of available host memory. It compares array dtypes, shapes and SHA256 digests with the upstream loader, including padded rows, clip order, clip boundaries and goal features. The default two sets exercise the first prefetch. Use `--sets 9` to include all 65 shards and the wrap to the next pass.

```bash
"$NB" tools/nabla_loader_check.py --cache "$CACHE" --seed 0 --sets 2 > "$ROOT/runs/nabla-loader.json"
```

## Train and score

Warm the compilation cache once on the same GPU architecture. Keep the warmup duration separate. Start each benchmark from fresh weights and a fresh replay buffer. The short warmup below exercises a working-set swap on the full store.

```bash
export CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.90
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
export DK_CACHE_DIR=$ROOT/runs/nabla-compiler/engine
export JAX_COMPILATION_CACHE_DIR=$ROOT/runs/nabla-compiler/jax
(
  cd "$REPO"
  "$NB" -u "$ROOT/tools/nabla_train.py" --config configs/bones.args \
    --motion-lib "$CACHE" --seed 0 --out "$ROOT/runs/nabla-warm/weights" \
    --iters 96 --ws-swap 64 --ckpt-every 32
)
RUN=$PWD/runs/nabla-budget30-s1
.venv/bin/mplay train nablamimic --store "$STORE" --cache "$CACHE" --python "$NB" \
  --recipe budget30 --seed 1 --out "$RUN"
CUDA_VISIBLE_DEVICES="" .venv/bin/mplay score-run "$RUN" --store "$STORE" \
  --python "$MN" --stage quick --workers 2
FILE=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))[-1]["file"])' "$RUN/checkpoints.json")
"$NB" tools/nabla_parity.py "$RUN/weights/$FILE" "$RUN/eval/$FILE/policy.check.npz"
```

For paired recipe comparisons, take a private copy of the warmed JAX directory before the first training launch for each seed. Start each recipe from a separate copy and set `JAX_COMPILATION_CACHE_DIR` to that copy. Include XLA's nested autotuning entries. Record file keys, sizes, modification times and SHA256 digests before launch. Keep the cache private because compiled constants can embed licensed reference data. A common warmup can still leave a new seed's initialization probe uncached. All remaining compilation consumes the measured budget.

For a second parity check, replay the exported ONNX policy in CPU MuJoCo and capture the tenth decision in eight quick clips. These samples cycle through the nominal, delay and randomization profiles. Each contains ten sensor rows, including the nine preceding raw residuals. The capture file includes licensed BONES frames. Keep it private and exclude it from published artifacts.

```bash
.venv/bin/python tools/nabla_capture.py "$RUN/eval/$FILE/policy.onnx" \
  --store "$STORE" --output "$RUN/replay.private.npz"
"$NB" tools/nabla_parity.py "$RUN/weights/$FILE" "$RUN/replay.private.npz"
```

The common observer enforces 1,800 seconds for both recipes. The external clock includes imports, working-set loads, remaining compilation, training and saves. `official` preserves the upstream 2,000-update working-set period and 250-update checkpoint interval. `budget30` uses 320 and 64 updates respectively. The faster rotation changes how often the upstream collector, replay and sampling statistics restart. Both recipes keep eight active shards, a 64-step horizon and the upstream 52,000-update learning-rate schedule. `weights/working_sets.jsonl` records load times and per-shard clip counts. The reported unique loaded clips measure availability to the sampler. A loaded clip may receive no samples.

The upstream loop changes sets, saves the current actor, then takes an update. With `budget30`, the ninth working set loads the last of 65 distinct shards at update 2,560. The snapshot numbered 2,560 therefore predates any updates on that set. The first scheduled snapshot trained on the ninth set is 2,624. The corresponding updates for `official` are 16,000 and 16,250.

The training audit checks the seed-specific working-set order, per-shard clip counts and the engine's replay mismatch counter. In a configured run, `first_all_shards_update` gives the exchange that completes the first pass through the shard list. `first_all_shards_save_s` is the observer time of the first accepted checkpoint with a strictly larger update count. Either field can be null if the run ends too early. These fields establish when training could have used all shards. Individual clip sampling remains unknown.

### Six-hour research run

The native wrapper keeps the upstream six-hour budget, starting after initialization. Its outer observer measures elapsed seconds from process launch and stops the job after 22,800 seconds if necessary. Allow extra time for the store and cache verification before launch. Keep the same store and upstream configuration as the timed runs. The example uses a preallocated BFC pool on a dedicated H100 80 GB and a warm compiler cache. The optional [GPU reservation and telemetry arguments](execution.md) work here too.

```bash
NATIVE=$PWD/runs/nabla-native6h-s1
XLA_PYTHON_CLIENT_ALLOCATOR=bfc XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.90 \
.venv/bin/python tools/nabla_native.py --repo "$REPO" --store "$STORE" --cache "$CACHE" \
  --python "$NB" --seed 1 --out "$NATIVE" --sample-gpu 2
CUDA_VISIBLE_DEVICES="" .venv/bin/mplay score-run "$NATIVE" --store "$STORE" \
  --python "$MN" --stage quick --workers 2
```

The wrapper verifies the upstream configuration, the `DONE` iteration, the final checkpoint digest and the numerical training audit before publishing a completed run. A timeout without the final save fails validation. The research manifest sets `timing_eligible=false` to exclude these runs from the fixed-budget leaderboard. Follow the [evaluation protocol](protocol.md) for the required full replays and independent seeds. Quick replays are for debugging.

`native_timeline.json` pairs each observer record with its matching row in `weights/checkpoint_clocks.jsonl`. The observer measures from process launch through the durable actor save. The trainer samples its elapsed time after initialization and before writing that checkpoint. The difference includes startup and save overhead. For each clock, `last_at_or_before` selects the most recent save at or before 1,800, 10,800 and 21,600 seconds. `final` names the completed actor, which usually lands just past six hours on the trainer clock. Use `mplay score-run --select` with the resulting filenames to compare these research checkpoints. Only the common observer determines eligibility in fixed-budget training.

The table gives update numbers from two six-hour runs. The three cutoff columns show observer / trainer selections. At three hours the trainer selected a later save for both seeds. At six hours seed 1 finished nine updates short of its next scheduled save. Its final snapshot passed the trainer cutoff by 0.210 seconds, so both clocks selected the previous actor.

| Seed | 30 min | 3 h | 6 h | Final update | Final observer (s) | Final trainer (s) |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 0 | 4,250 / 4,250 | 26,500 / 26,750 | 53,750 / 54,000 | 54,125 | 21,678.520 | 21,600.243 |
| 1 | 4,250 / 4,250 | 26,500 / 26,750 | 53,750 / 53,750 | 53,991 | 21,681.692 | 21,600.210 |

On the same H100 with four CPU cores, the first save after all shards became available was update 16,250 at 6,605.046 and 6,612.046 observer seconds respectively. The training loops averaged 2.506 and 2.500 updates per second, including 50.4 and 48.6 seconds of exchanges. Mean whole-device utilization including startup was 96.52% and 96.54%. Both runs sampled a device peak of 75,635 MiB. Across the two runs the largest logged JAX live allocation was 58.33 GiB and the largest individual process RSS was 33.64 GiB. The warm compiler cache and BFC allocation differ from the timed 30-minute runs.

To begin CPU replay while native training continues, freeze the observer's 1,800-second snapshot after a later save has closed the window. Use a fresh private output directory. The tool verifies the source actor and exported policy, then atomically publishes a copy of the checkpoint, `policy.onnx`, `policy.check.npz`, `export.json`, both clocks and the source manifest. Existing JAX parity records are included. The source manifest keeps its actual training status. The snapshot is excluded from fixed-budget comparisons.

```bash
SNAPSHOT=$ROOT/runs/nabla-native6h-s1-observer-1800
.venv/bin/python tools/nabla_window.py --run "$NATIVE" --python "$MN" --out "$SNAPSHOT" \
  --window 1800 --clock observer_s
.venv/bin/python tools/nabla_window.py --run "$NATIVE" --out "$SNAPSHOT" --verify
```

Select `--window 10800` or `--window 21600` for the later boundaries. Use `--clock trainer_s` for the upstream clock. Only a completed run supports `--window final`. Run `--verify` again against the archived run before reusing a replay. The archive must include the corresponding `eval/` export. The training-only archive command leaves these exports separate.

For a matched update across seeds, replace `--window 1800 --clock observer_s` with an exact update such as `--update 43000`. This option requires the requested checkpoint and its paired clock record to have been saved. It rejects missing updates. Label these comparisons by update count and report the elapsed times separately.

For the late-training diagnostic, freeze updates 43,000, 43,500, 43,750, 44,000 and 44,500 in directories named `update-43000` through `update-44500` under `WINDOWS`. The tool below verifies each export, aligns both clocks and emits a numerical trace every ten updates. Its exchange time is approximate because the process start timestamp has one-second resolution.

```bash
.venv/bin/python tools/nabla_transition.py --run "$NATIVE" --windows "$WINDOWS" > "$WINDOWS/transition.json"
```

The trainer saves after an exchange and before the next update. For a save numbered `n`, the two adjacent log rows are `n-10` and `n`. The latter follows one additional update. The training reward term `rew/action_rate` is −0.02 times the mean summed squared change in unclipped setpoints, scaled by each joint's action scale before squaring. The [upstream reward implementation](https://github.com/sailab-ai/NablaMimic/blob/bfbb2a6773b4776c17402a34a93ec7589d9c7c18/src/nablamimic/env.py#L332-L354) uses the neutral joint pose as the previous target at resets. CPU MuJoCo measures target rates in radians per second and saturation on independent rollouts. Keep each measure in its own units.

Replay the frozen policy on the 512 development motions while training continues. Once training has completed and the source export is archived, point `NATIVE` to the completed run and attach the result.

```bash
.venv/bin/mplay evaluate "$SNAPSHOT/policy.onnx" --store "$STORE" --split dev \
  --profiles nominal delay20 dr --workers 4 --out "$SNAPSHOT/dev"
.venv/bin/python tools/nabla_window.py --run "$NATIVE" --out "$SNAPSHOT" --store "$STORE" --attach-dev
```

`--attach-dev` repeats the snapshot verification, recomputes the three profile summaries and checks the exact development IDs against the store. It copies only `summary.json` and `clips.jsonl` into a temporary directory on the destination filesystem, checks their SHA256 digests and publishes the pair together using GNU `mv -nT`. An existing `eval/<checkpoint>/dev` directory is left untouched. The original replay stays in the snapshot for auditing.

## Memory and reproducibility checks

On one H100 80 GB with four CPU cores, an eight-shard working set held up to 6,053,563 frames. On the same first set, reading each array once reduced the observed loader peak RSS from 16.9 to 6.0 GiB. All nine sets in seed 0 order matched the upstream SHA256 values for all six motion arrays, starts, last-frame indices, names and precomputed goal features. This separate verification took 477 seconds on one low-priority CPU core with 17.3 GiB peak RSS. The prefetch worker uses its own copy of the upstream permutation logic and leaves the trainer's random number stream untouched.

In 96-update diagnostics with the original BFC allocator, switching sets at update 64 took 18.7 s with synchronous loading and 4.0 s with one set prefetched. The latter run waited about 10 ms for the prepared arrays. Host high-water RSS reached 31.9 GiB and sampled device memory reached 68,193 MiB, including allocator reservations. These are single-host observations. Compiler and file caches differed between launches. In particular, the first cold start took 391 s end to end and the repeat took 124 s, so a short run gives a poor estimate of steady-state speed.

The timed recipe defaults to the CUDA async allocator. With BFC and preallocation disabled, a 30-minute attempt failed to allocate a contiguous 15.06 GiB buffer after the first swap at update 320. We retained the full eight-shard capacity and 1,000-row replay, then tested the async allocator for 352 updates with swaps every 64 updates. All five swaps completed, in 4.4, 2.3, 1.8, 1.7 and 1.7 seconds. The allocator reported a peak of 61.27 GB in use, with a sampled device high of 61,445 MiB. Its reported memory limit was zero, so verify device headroom independently of the requested memory fraction. Reproduce the stress test by changing the warmup to `--iters 352 --ws-swap 64 --ckpt-every 64` and choosing a fresh output directory.

The timed recipe keeps the pinned JAX defaults for handling closed-over constants. New seeds can compile a large initialization probe because their first sets differ. Collect `train.log` and `weights/working_sets.jsonl` alongside the timed manifest. Keep a separate compiler cache from other JAX environments and compare independent seeds. In two runs with the same seed, input order and training graph, the first logged loss agreed while actor parameters differed by up to 0.0135 after 64 updates. Export parity compares the exact same saved actor across inference implementations.

### Recompute resource and timing summaries

Run [the offline checker](../tools/nabla_resources.py) on a completed BONES or [Full study](nabla-full.md) directory. It checks actor digests, checkpoint times, working-set order and exchange logs. When the run includes GPU samples, it recomputes the device statistics and checks them against the training manifest. Its JSON output contains aggregate measurements without private paths, device identifiers or motion records.

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/nabla_resources.py "$RUN"
```

- JAX reports live allocator usage and, for some allocators, pool size. The checker converts the rounded decimal GB in the upstream log to GiB. A final peak after the last recorded JAX sample can be missed.
- `--sample-gpu 2` during training records whole-device usage every two seconds. The summary shows the largest observed MiB, sample count, interval and mean utilization including startup. The common recorder has no per-process device samples, so `gpu_process_sampled_peak_mib` stays null.
- An optional `--host-usage` file named `<run-directory-name>.resources.json` supplies the largest single child RSS on Linux. A dedicated parent process can record `launch_utc`, `elapsed_s`, `exit_code` and `largest_child_peak_rss_kib` from `resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss` after waiting for the launcher. The checker matches its filename and time interval to the run and converts KiB to GiB. Concurrent child memory and total host memory need separate measurements.
- The difference between observer and trainer clocks at the first save includes initialization and saving. The checker reports both the update rate through the last durable save and the training loop rate through its last log entry. Exchange totals sum the trainer's rounded durations. CPU prefetch waits exclude the initial load.

### Observed 30-minute training times

On one H100 80 GB with four CPU cores and the async allocator, all three formal `budget30` seeds saved an actor after the ninth handoff. The initialization probe was already cached for calibration seed 0. Each formal seed wrote a new probe cache entry of about 1.55 GB during startup. The table reports training times only. A leaderboard entry also requires full CPU replays.

| Seed | Approx. startup (s) | Save after all shards, update 2,624 (s) | Last saved update | Last save (s) | Exchanges | Exchange time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0, calibration | 74 | 1458.106 | 3264 | 1793.789 | 10 | 22.1 |
| 1 | 218 | 1633.877 | 2880 | 1770.913 | 9 | 21.3 |
| 2 | 222 | 1654.182 | 2880 | 1794.168 | 9 | 22.3 |
| 3 | 254 | 1666.264 | 2816 | 1768.977 | 8 | 20.5 |

Save times come from `checkpoints.json`. Startup estimates subtract the last logged trainer time from the elapsed time between process launch and the final log write. Exchange totals sum the upstream trainer's rounded per-exchange durations. Across the formal seeds, CPU prefetch waits accounted for 0.09–0.12 seconds per run after the first load. Exchanges occupied 1.3–1.4% of the logged training loop. Sampled GPU memory reached 61,655 MiB and the largest observed training-process RSS was 31.4 GiB. Budget for additional memory in the controller and concurrent CPU replay processes.

### Upstream schedule under the same time limit

The [shard-order analysis](nabla-access.md) uses the seed-specific
permutations to compare the same motions across policies when only one
had the opportunity to sample them in Official.

Each `official` seed completed one exchange at update 2,000. Its last durable actor had access to 16 of 65 shards, containing 32,000 of the 129,514 motions. The first possible save after all shards is update 16,250. With `budget30`, all three formal seeds reached the corresponding update 2,624. These counts describe the training inputs available before a save. The [CPU MuJoCo comparison on 296 held-out clips](../benchmarks/scaling_g1_v1/README.md#nablamimic-on-the-same-unseen-motions) reports failures over every attempt and tracking errors on common successes across the six policies.

| Seed | Approx. startup (s) | Saved actors | Last saved update | Last save (s) | Exchange time (s) | Sampled device peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0, calibration | 117 | 12 | 3000 | 1772.495 | 4.5 | 61,563 |
| 1 | 217 | 12 | 3000 | 1779.201 | 4.7 | 61,465 |
| 2 | 250 | 11 | 2750 | 1723.847 | 4.6 | 61,533 |
| 3 | 228 | 11 | 2750 | 1764.719 | 4.6 | 61,497 |

Seeds 1–3 used four CPU cores and the same physical H100 as their `budget30` runs. All six used CUDA async with preallocation disabled and memory fraction 0.90. The three formal `official` runs each reported 57.06 GiB peak live JAX memory. The largest individual process reached 31.35 GiB RSS. The first two working sets had the same ordered shard lists for each seed across recipes, and the first logged actor losses matched exactly.

We reconstructed a private JAX cache for each `official` seed from files with modification times before the corresponding `budget30` launch. We checked the keys, sizes, modification times and SHA256 digests of the copied files. All three launches added the expected seed-specific initialization probe during the timed run. Each probe had the same key as the original and different compiled bytes. Existing entries stayed unchanged, which alone cannot establish a cache hit. This reconstruction approximates the original cache state.

The two series also used different observer revisions. The later adapter writes the trainer clock immediately before publishing each actor and the observer records device samples and audits working sets. Those checks, residual compilation, checkpoint cadence and rotation cadence all affect the comparison. Treat the times as separate observations of the two recipes.

Calibration seed 0 ran on a different H100 with three CPU cores and a private copy of a warm cache. The JAX, CUDA and engine file inventories stayed unchanged. Both seed 0 measurements are separate from the three formal seeds.

### Can any earlier policy reach 99.9% on BONES?

The [initial checks](../benchmarks/cpu_replay_v1/#finding-counterexamples-on-bones-129k)
found at least one nominal failure at every save. That settles the
100% target. The thresholds of 99.99% and 99.9% allow 12 and 129
failures respectively. We specified the following follow-up after the
three Budget30 final replays and the first Official final replay.

Use the six complete final policies from both recipes and formal seeds
1–3. Count one vote for each policy that failed a given motion under
nominal control. Choose the 576 motions with the most votes, breaking
ties by shorter duration and then motion ID. This fits six batches of 96
per policy. Use the same list for all 162 earlier saves, with the same
initial states and full references. The final policies already have
complete results.

```bash
.venv/bin/mplay nominate-failures --store "$STORE" --xml "$XML" \
  --out "$PRIVATE/nabla-576.json" --limit 576 \
  "$OFFICIAL_1" "$OFFICIAL_2" "$OFFICIAL_3" "$BUDGET_1" "$BUDGET_2" "$BUDGET_3"
```

Each input points to the corresponding `final` replay directory. For
each training run, submit a [witness replay](queue.md#use-failures-found-during-an-ongoing-full-replay)
with `--unresolved 99.9`, `--select all` and `--batch 96`. Report how
many saves are excluded at each threshold and the range of failures in
this one list. Never sum counts across overlapping lists. The subset
cannot rule out 99%, which allows 1,295 failures, or certify a pass.

#### Results on earlier saves

The [Official comparison](../benchmarks/official_g1_v1/#nablamimic)
rules out both targets at all 34 saves. The table counts **earlier**
saves only. The ranges count failures among the 576 selected motions.
The 31 earlier saves took 17,856 replays and 3,338,903 control steps.
Their replay times sum to 2,869.15 seconds, including time sharing a
CPU with other evaluations.

| Recipe | Seed | Earlier saves | Failures per save | Missed 99.99% | Missed 99.9% |
|---|---:|---:|---:|---:|---:|
| Official | 1 | 11 | 378–548 | 11 | 11 |
| Official | 2 | 10 | 358–556 | 10 | 10 |
| Official | 3 | 10 | 395–562 | 10 | 10 |
| Budget30 | 1 | 44 | 378–558 | 44 | 44 |
| Budget30 | 2 | 44 | 368–552 | 44 | 44 |
| Budget30 | 3 | 43 | 349–562 | 43 | 43 |

The 131 earlier [Budget30 saves](../benchmarks/budget30_g1_v1/comparison/speedrun.csv)
used 75,456 replays, 13,321,908 control steps and
9,930.45 seconds. Counting the six full final results and these
162 earlier checks, **none of the 168 saved policies** reached 99.9%.
At 99%, the Budget30 seed 1 last save passed with 1,292 failures.
This check cannot tell whether an earlier policy reached 99%.

These motions were chosen because several trained policies found
them difficult. Applying their failure rates to the entire library
would overstate what this test can show.
Training revisions differ across recipes. Use these results to test
coverage claims only.

#### Does any Official save still qualify for 99%?

All three Official final policies missed at least 1,819 motions.
After reviewing the 576-motion checks, we specified this follow-up
for the **31 earlier Official saves**. An earlier save can still
have better coverage than its final policy. The three Budget30 runs
are separate, and one already reached 99% at its last save.

Use the 4,096 highest-ranked nominal failures from the three Official
final policies alone, with the same vote and tie rules as above.
All 576 prior motions are in this selection. The larger list schedules
1,429,567 control steps per policy before early termination.

```bash
.venv/bin/mplay nominate-failures --store "$STORE" --xml "$XML" \
  --out "$PRIVATE/nabla-official-4096.json" --limit 4096 \
  "$OFFICIAL_1" "$OFFICIAL_2" "$OFFICIAL_3"
```

Submit each run with `--unresolved 99`, `--stage witness`,
`--select all`, `--batch 96` and the new list as `--failures-from`.
Count saves with **at least 1,296 distinct nominal failures** on the
new list alone. Report the rest as unresolved. For each save, match
the shared 576 IDs across both lists. Check failure flags, stopping
steps and the largest absolute local MPJPE difference. Batched
inference can group the same motions differently.

### Allocator and memory experiments

On a dedicated H100, preallocating a single BFC pool at fraction 0.90 passed two separate seed 0 stress tests. Both used the full eight-shard working set and the same 1,000-row replay. The short run completed 352 updates with five exchanges every 64 updates. The longer run completed 2,592 updates with eight exchanges every 320 updates and reached all 65 shards. For the latter, sampled device memory reached 75,635 MiB, JAX peak live memory reached 62.52 GB and peak host RSS reached 33.53 GiB. Check available memory before choosing this option.

At update 2,560 the observer recorded 1,127.737 seconds with preallocated BFC and 1,424.193 seconds in the async calibration run. These are single-run measurements with different cache histories and instrumentation. Both used seed 0, the same shard order and the same upstream training graph. Timing included startup and saves. Excluding the first exchange, an instrumented BFC exchange averaged 1.79 seconds. Python garbage collection took 0.69 seconds, the prepared CPU set took 0.01 seconds to hand over, and submitting the tables took 0.99 seconds. Those host timings introduce no extra synchronization with the device.

The optional [probe binding experiment](../tools/nabla_probe_binding.py) checks a separate source of memory pressure. In the pinned trainer, initialization makes a shallow environment copy for a one-time reset probe. That copy holds the first working set after training has moved on. The experiment lets the probe view the live environment only for its first identity binding. Every later binding and every transformed table still follows the upstream implementation. Run the two variants in separate processes from the same warm cache.

```bash
(
  cd "$REPO"
  export XLA_PYTHON_CLIENT_ALLOCATOR=bfc XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.90
  for tool in nabla_train nabla_probe_binding; do
    "$NB" -u "$ROOT/tools/$tool.py" --config configs/bones.args --motion-lib "$CACHE" \
      --seed 0 --iters 352 --ws-swap 64 --ckpt-every 64 --out "$ROOT/runs/$tool-s0/weights"
  done
)
```

Compare `gpu_mem_gb` in each `weights/log.jsonl`. In the five-exchange test, JAX peak live memory fell from 62.32 to 56.28 GB. Both processes reserved about 75,600 MiB on the device. Steady updates took about 0.393 seconds in both variants. They matched on all six working sets, five persistent compilation cache hits by key, the initialization mask (67 of 92 leaves) and the first loss. Real-history ONNX and JAX actions for each final actor agreed to within 1e-6. The experiment stays outside both the benchmark and the six-hour entry point.

## Policy contract

- The actor receives the same 10 observed history rows as other methods. It scales joint velocities by 0.2 and body angular velocities by 0.5, keeps the previous raw residual, and reconstructs relative torso orientation from the shared pelvis rotation error and waist joints. The first row is repeated with zero previous residual.
- Each 68-dimensional reference frame includes joint offsets and scaled velocities, gravity, local angular velocity, heading-frame linear velocity and reference height. The ten frames span the current frame through nine frames ahead, with final-frame padding. The actor gets no simulated global position, root linear velocity, contact state, critic inputs or extra simulator measurements.
- The setpoint adds the scaled residual to the next reference joint angles and clips to the training model's control range. ONNX returns this target in the common action units and a separate raw residual for the next observation. The physical command follows the same nominal, delay and randomization paths as other methods.
- Training writes the original upstream checkpoints plus atomic NumPy actor snapshots after nonzero updates. Exports read only numeric arrays. The evaluator checks scalar and batched ONNX against eight PyTorch probes for both outputs. The separate parity command reconstructs those probes using the upstream JAX environment, network and clipped controller. Both checks use `atol=1e-4` and `rtol=1e-5`.
