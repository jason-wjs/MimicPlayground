# NablaMimic working-set study on Full-323K

This research recipe tests whether a G1 residual actor can train on all 162 [Full-323K](full323k.md) reference shards in 1,800 seconds on one H100 80 GB. The fixed-budget leaderboard excludes the study and its short probe. Both use `timing_eligible=false`. The [BONES recipes](nabla.md) keep their original parameters and data checks.

## Estimate and build the cache

Prepare the authorized Full-323K store and evaluation fixture, the [pinned upstream environment and export interpreter](nabla.md#prepare-the-environments-and-cache). Set `FULL_STORE` to that store and `MN` to the Python interpreter with PyTorch and ONNX. Run these commands from the MimicPlayground root.

```bash
umask 077
REPO=$PWD/external/NablaMimic
NB=$REPO/.venv/bin/python
CACHE=$PWD/runs/nabla-full-lib50
STUDY=tools/nabla_full_study.py
CUDA_VISIBLE_DEVICES="" .venv/bin/python "$STUDY" plan --store "$FULL_STORE"
CUDA_VISIBLE_DEVICES="" .venv/bin/python "$STUDY" cache --store "$FULL_STORE" \
  --repo "$REPO" --cache "$CACHE" --workers 4
```

`plan` verifies the library metadata and uses the actual clip lengths to compute the padded capacity. It skips hashing the 61 GiB state array. Cache creation and each training launch verify the full state digest. The converter uses the original 50 Hz rows and G1 kinematics. Its fixed shuffle covers all 323,439 motions, so build a new cache even if the BONES shards are available. Allow about 210 GiB of local SSD space for the new cache plus space for compiler caches, checkpoints and exports. The six float32 motion arrays alone need 219,104,964,584 bytes.

The four largest shards together hold 5,518,713 frames. Each working set uses this padded capacity. Using eight shards would require 11,005,301 frames. The same 2,000-clip shard size on BONES needs 6,053,563 frames for eight shards. These sizes describe reference tables only. Device memory also includes the engine, model, replay buffer and allocator reservations.

One four-worker build on local SSD took 2,467 seconds including source verification. The 162 shards and index occupied 219,268,670,808 bytes (204.2 GiB) for 216,506,882 frames. The largest individual worker reached 3.44 GiB RSS. Concurrent processes reached 13.1 GiB summed RSS in periodic samples, which can count shared pages more than once. A separate preflight took 77 seconds to verify the source and 119 seconds to verify the cache. These times depend on the host and file cache. To run the checks while a previous job holds the GPU lock, add `--wait-seconds` with enough time to acquire the lock once validation finishes.

## Run a probe and a fresh study

Use fresh private compiler directories because compiled constants may contain licensed reference frames. The Bash example uses a preallocated BFC pool on a dedicated card and GNU `cp` to copy the warmed compiler cache. Set `CUDA_VISIBLE_DEVICES` to the allocated GPU and `GPU_LOCK` to its shared lock file. The [reservation options](execution.md) also support an absolute release deadline.

```bash
export XLA_PYTHON_CLIENT_ALLOCATOR=bfc XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.90
function use_nabla_study_cache() {
  export DK_CACHE_DIR="$1/engine" JAX_COMPILATION_CACHE_DIR="$1/jax" CUDA_CACHE_PATH="$1/cuda"
  mkdir -p "$DK_CACHE_DIR" "$JAX_COMPILATION_CACHE_DIR" "$CUDA_CACHE_PATH"
}
WARM=$PWD/runs/nabla-full-compiler
use_nabla_study_cache "$WARM"
COMMON=(--repo "$REPO" --store "$FULL_STORE" --cache "$CACHE" --python "$NB" \
        --gpu-lock "$GPU_LOCK" --sample-gpu 2 --workers 4)
.venv/bin/python "$STUDY" train "${COMMON[@]}" --seed 0 --probe --out runs/nabla-full-probe
RUN=$PWD/runs/nabla-full-s1
mkdir "$RUN-compiler" && cp -a --reflink=auto "$WARM/." "$RUN-compiler/" &&
use_nabla_study_cache "$RUN-compiler" &&
.venv/bin/python "$STUDY" train "${COMMON[@]}" --seed 1 --out "$RUN"
CUDA_VISIBLE_DEVICES="" .venv/bin/mplay score-run "$RUN" --store "$FULL_STORE" \
  --python "$MN" --stage quick --workers 2
FILE=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))[-1]["file"])' "$RUN/checkpoints.json")
CUDA_VISIBLE_DEVICES="" .venv/bin/python "$STUDY" capture --store "$FULL_STORE" \
  --run "$RUN" --out "$RUN/replay.private.npz"
"$NB" tools/nabla_parity.py "$RUN/weights/$FILE" "$RUN/eval/$FILE/policy.check.npz"
"$NB" tools/nabla_parity.py "$RUN/weights/$FILE" "$RUN/replay.private.npz"
```

Before GPU admission, the tool checks the upstream revision, G1 XML, store, per-clip offsets, order, counts and all cache SHA256 values. The probe requires 352 updates, five working-set exchanges and a final saved actor. The study starts from scratch with the pinned BONES network, 4,096 environments, a 64-step horizon and the original 52,000-update learning-rate schedule. The external observer includes imports, remaining compilation, loading, training and durable saves.

The capture command gathers eight ten-decision histories from the Full-323K quick split for the second JAX parity check. Keep `replay.private.npz` private because it includes licensed frames. Use the common Full-323K CPU MuJoCo splits for quality measurements. Keep probe and study results separate.

## Match the BONES training schedule

Use `--bones-control` with the original local-v003 store and its [BONES cache](nabla.md#prepare-the-environments-and-cache). This option verifies the exact library and state digests of the BONES prefix in Full-323K. It trains the same network with the same four-shard width, 64-update exchange and save intervals, replay capacity and external clock. The manifests distinguish `bones-fast-rotation` and `full-fast-rotation` from `budget30` and `official`.

```bash
WARM=$PWD/runs/nabla-control-compiler
use_nabla_study_cache "$WARM"
CONTROL=(--bones-control --repo "$REPO" --store "$BONES_STORE" --cache "$BONES_CACHE" \
         --python "$NB" --gpu-lock "$GPU_LOCK" --sample-gpu 2)
CUDA_VISIBLE_DEVICES="" .venv/bin/python "$STUDY" plan --bones-control --store "$BONES_STORE"
.venv/bin/python "$STUDY" train "${CONTROL[@]}" --seed 0 --probe --out runs/nabla-control-probe
RUN=$PWD/runs/nabla-control-s1
mkdir "$RUN-compiler" && cp -a --reflink=auto "$WARM/." "$RUN-compiler/" &&
use_nabla_study_cache "$RUN-compiler" &&
.venv/bin/python "$STUDY" train "${CONTROL[@]}" --seed 1 --out "$RUN"
```

Repeat the export and parity steps above with the control run and `BONES_STORE`. For multiple seeds, start each from a separate copy of its dataset's probe cache. Record the physical GPU and any remaining compilation. Compare the same seeds on the [common held-out G1 motions](full323k.md) using `tools/full_heldout.py`. In-library splits differ across stores.

The control uses 65 shards with a padded capacity of 3,044,211 frames per working set. All shards become available at update 1,024, and the first subsequent scheduled save is 1,088. The larger store changes the working-set frame count, motion mix and number of visits to each shard. Matching the schedule leaves these differences in place.

## Interpret coverage and replay depth

The study loads four shards at a time and exchanges them every 64 updates. Each exchange resets the collector, replay and reset-bin statistics. With one initial replay row and 2.5 collector steps per update, at most 161 of the 1,000 allocated rows are available per set. The BONES `budget30` recipe permits 801 rows. This difference can affect learning as well as throughput. The audit checks each logged `replay_fill` value and reports `max_logged_replay_rows`. Logging every tenth update can miss the end of a set.

The 41st set contains the last two unseen shards and two repeats. At update 2,560 the trainer switches sets and then saves the actor before using the incoming set. Update 2,624 is the first scheduled save after training on that set. The audit in `run.json` reports observed `first_all_shards_update` and `first_all_shards_save_s`, with null values for milestones the run missed. `shards_loaded` and `clips_loaded` include every set handed to the trainer. `last_actor_shards_available` and `last_actor_clips_available` count only sets available for at least one update before the last durable actor. None of these counts establishes which individual motions were sampled.

## Cold-cache checks

Both seed 0 probes used the same H100 80 GB. Each started with empty compiler directories, completed five exchanges and saved six actors through update 352. Each exposed 24 shards and 48,000 motions to training. The training logs reported zero nonfinite rows, nonfinite cotangent rows or replay mismatches. On eight real CPU MuJoCo histories per final actor, the largest absolute difference across the ONNX and JAX actions and residuals was below 1.5e-6.

| Library | CPU cores | Observer at save (s) | Trainer at save (s) | Exchanges (s) | Peak process RSS (GiB) | Peak JAX live (GiB) | Sampled device peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-323K | 4 | 511.667 | 163.297 | 11.1 | 32.28 | 56.62 | 75,483 |
| BONES | 2 | 634.891 | 171.523 | 8.4 | 20.05 | 50.60 | 74,779 |

The observer starts at process launch. The trainer clock starts after initialization and records its timestamp before writing the actor. The BONES probe shared two cores with the following Full data check. These probes test memory and working-set changes under different CPU loads. Use the paired 1,800-second runs for throughput. Device memory was sampled every two seconds and includes the reserved BFC pool. Exchange times sum the rounded entries in `train.log`. The [offline resource checker](nabla.md#recompute-resource-and-timing-summaries) recomputes these summaries.

## Paired 1,800-second runs

Each pair ran sequentially on one H100 80 GB with two CPU cores. Both members started from fresh weights and separate copies of their own library's warmed cache. File digests, sizes and modification times matched the probe cache before each launch. The copies had independent inodes. The first-save gap is observer time minus trainer time at the first durable save. Loop rates use logged updates through the last training log entry and include working-set exchanges.

| Seed | Library | First-save gap (s) | Loop updates/s | Last save | First save after all shards (s) | Exchanges | Exchange time (s) | Prefetch wait (s) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Full-323K | 296.0 | 2.371 | 3,520 | 1,397.517 | 55 | 99.9 | 8.828 |
| 1 | BONES | 164.2 | 2.375 | 3,840 | 626.138 | 60 | 67.4 | 0.333 |

| Seed | Library | Peak process RSS (GiB) | Peak JAX live (GiB) | Sampled device peak (MiB) | Mean device utilization (%) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Full-323K | 32.11 | 56.97 | 75,481 | 74.6 |
| 1 | BONES | 20.03 | 51.13 | 74,777 | 84.1 |

For seed 1, the loop rates were close but the first-save gap differed by 132 seconds. The Full launch added one 1.43 GB initialization probe to its JAX cache and the control added one 0.78 GB probe. The measured gaps include all startup and save costs. The Full run also spent 8.41 seconds waiting for a single handoff at update 2,816 while CPU validation of the next job and archival I/O overlapped. This comparison leaves dataset size, trajectory mix, startup costs and host contention coupled.
