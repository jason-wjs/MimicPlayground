# Reproducing a run

Start with Linux x86-64, Python 3.12, uv, Git, a C++ toolchain and one H100 80 GB with a CUDA 13-capable driver. The independent evaluator runs on CPU. Use separate environments and a fresh output name per run. Keep large files on local SSD during timing and copy the run tree to persistent storage afterwards.

```bash
umask 077
uv sync --locked --python 3.12
bash tools/upstreams.sh all
mkdir -p runs
.venv/bin/mplay verify
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=4
```

## Trainers

For **FlashMimic** on BONES, follow the [adapter setup](adapters.md#flashmimic-on-bones-129k)
for the extra upstream checkout and training environment. The
[Sprint-88 study](../benchmarks/flashmimic_g1_v1/#reproduction) pins the adapter used
for the three Budget30 runs. The [MJWarp runner](#experimental-mjwarp-replay)
can replay those same exports for comparison with CPU MuJoCo.

**PartyMimic** uses its frozen dependencies plus ONNX. The adapter imports the upstream source directly. Test the full pipeline on four synthetic references before using motion data.

```bash
(cd external/PartyMimic && uv sync --python 3.12 --frozen --no-dev --no-install-project)
PARTY=$PWD/external/PartyMimic/.venv/bin/python
uv pip install --python "$PARTY" onnx==1.23.2
.venv/bin/mplay train partymimic --python "$PARTY" --smoke --out runs/smoke
.venv/bin/mplay score-run runs/smoke --python "$PARTY" --smoke --workers 2
.venv/bin/mplay report --smoke runs/smoke
```

**MimicNow** uses the kit-less Isaac Lab source, including its `apps` directory. The pinned upstream lock contains incompatible dependency declarations. To reproduce the tested environment, install the complete list of pins without dependency resolution in an isolated environment.

```bash
(
  cd external/MimicNow
  git clone --filter=blob:none https://github.com/isaac-sim/IsaacLab.git
  git -C IsaacLab checkout --detach 46d6cc3d7b115906fad12efd372fbf69f4e3d3ed
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python --no-deps --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu130 -r requirements.lock.txt
)
MN=$PWD/external/MimicNow/.venv/bin/python
```

The tested lock has 249 distributions and eight `uv pip check` conflicts involving NumPy, the USD tools, MuJoCo and packaging. The headless training and Newton evaluation paths run on this stack. Keep it isolated from the CPU evaluator. If the node cannot fetch the default ground plane, mirror [the Isaac 6.2 asset](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1/default_ground_plane.usda) and its two referenced textures under `$ISAACSIM_ASSET_ROOT/Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1/`, preserving the relative paths.

**XMimic** uses Python 3.12, NablaEngine 1.0.5 and nvcc 12.8. Source the upstream helper in each training shell. It installs under `$XM_FAST` or `~/.xm_fast`.

```bash
source external/xmimic/tools/fast_env.sh
bash external/xmimic/native/build_xmk.sh "$("$PY_TRAIN" -c 'import sys; print(sys.prefix)')"
```

## Data

Use an authorized copy of [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed). For v003, set `RAW` to the extracted root containing `metadata/seed_metadata_v003.csv` and the G1 paths listed there. Use an isolated conversion environment with the same PyTorch and MuJoCo versions as PartyMimic. Do not change the training environment.

```bash
STORE=$PWD/data/g1-v003
uv venv --python 3.12 environments/convert
PREP=$PWD/environments/convert/bin/python
uv pip install --python "$PREP" torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$PREP" numpy==2.5.1 scipy==1.17.0 pandas==3.0.5 mujoco==3.11.0
"$PREP" tools/prepare_csv.py "$RAW" "$STORE" --workers 14
"$PREP" tools/prepare_eval.py "$STORE"
.venv/bin/mplay verify --store "$STORE"
"$PY_TRAIN" external/xmimic/tools/pack_bones.py "$STORE"
```

The v003 build selected 129,514 clips, 47,333,530 frames and 1,007,534 motion bins. The motion array takes 14.4 GB. Budget another 8 GB for the compact cache, plus space for run outputs. Compare SHA-256 values with the released manifest. For a separate v004 build, use `MPY="$MN" bash tools/prepare.sh "$RAW" "$STORE"` on a fresh store with the pinned archive and parquet metadata, then pack it for XMimic.

## Train

Set `CUDA_VISIBLE_DEVICES` to one allocated GPU. Warm compiler caches with independent throwaway runs. Record cold and warm times separately. Keep the cache directories unchanged across seeds. Each invocation creates a fresh process, weights, replay and curriculum. Check `run.json`, `environment.json`, `train.log` and `checkpoints.json`. For XMimic's lean collection mode, the reward and return columns are intentionally unavailable. The log audit checks losses, gradients, throughput and the nonfinite counter.

```bash
seed=0
.venv/bin/mplay train partymimic --python "$PARTY" --store "$STORE" --seed "$seed" --out "runs/party-s$seed"
.venv/bin/mplay train mimicnow --python "$MN" --store "$STORE" --seed "$seed" --out "runs/mn-s$seed" --cache runs/mn-cache
.venv/bin/mplay train xmimic --python "$PY_TRAIN" --store "$STORE" --seed "$seed" --out "runs/xm-s$seed"
```

The default is `--recipe official`. The separate `--recipe budget30` extends iteration limits or the trainer clock, with the same external cutoff. This can change schedules that depend on the iteration limit. The extended recipe requests a save every 30 s for PartyMimic and MimicNow, or every 600 updates for XMimic. Use new names and separate reports. Check the late training logs before interpreting an extended run.

## Benchmark one completed run

Once the training observer reports `completed`, use the same CPU command
for an Official or Budget30 run on BONES-129K or Full-323K. For example,
to score the XMimic calibration run above, set `CPU` to a logical CPU on
an idle physical core. Set `LOCKS` to a directory shared by all timing
jobs on this host. Choose the number of workers for your CPU and memory
allocation. This example allows up to eight.

```bash
RUN=runs/xm-s0
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/mplay benchmark "$RUN" --store "$STORE" --python "$MN" \
    --workers 8 --latency-cpu "$CPU" --latency-lock-dir "$LOCKS" \
    --out runs/xm-calibration
```

The command checks the training ledger, weight hashes and log. It exports
the last eligible save and checks inference against the native fixture.
It measures single-core latency first, so a contested core can be detected
before a long replay. Then it runs nominal, 20 ms delay and randomized
dynamics on the complete library. It builds the same tables, paired
condition analysis and offline HTML as `mplay report "$RUN" --paired-conditions`
with a fresh `--out` directory. Open `runs/xm-calibration/report.html`.
The command never uploads anything. Keep the source run and queue private.

The [adapter tutorial](adapters.md) shows how to pass a trusted exporter
for a new method. For training without real data, `--smoke` checks all
synthetic saves and prints an unranked result. Omit the store, latency
options and output directory for that check.

### Resume or inspect a submission

```bash
.venv/bin/mplay queue status "$RUN/benchmark-queue"
.venv/bin/mplay queue progress "$RUN/benchmark-queue" --counters-only
```

If the command stops before publication, inspect the error, correct it
and repeat the same command. It rechecks the requested stages, including
cached results, and resumes verified batches. Latency always requires
one uninterrupted measurement on the requested core. A cached trace
must pass [the isolation checks](queue.md#keep-latency-measurements-isolated).
Use one dispatcher per run. The command leaves unrelated queue entries
alone. It accepts the [queue's resource limits](queue.md#keep-headroom-for-other-projects)
and [shared CPU pool](queue.md#share-one-capacity-budget-across-queues).

If you already ran a full nominal replay of the same checkpoint, use
`--reuse-nominal` and keep the original batch size. To assess quality
limits, add `--gates FILE`. These limits apply to the report and leave
the required replay coverage unchanged. Earlier saves may still need
work to certify a speed record. For several runs or an asynchronous
training pipeline, use the [finite queue](queue.md#submit-and-drain-a-finite-queue)
and [release a cohort](results.md#release-a-cohort) after scoring.

## CPU verification and scoring

The [README](../README.md) shows how to export the public MimicNow policy. Export PartyMimic and replay its failures as a regression set. Use the PartyMimic environment for its own exports and the MimicNow environment for MimicNow and XMimic. The score command verifies the checkpoint digest, exports it once, then uses the independent CPU environment for all physics and inference.

```bash
mkdir -p runs/v2
git -C external/PartyMimic show HEAD:checkpoints/g1_mlp.pt > runs/party.pt
"$PARTY" tools/export.py partymimic runs/party.pt runs/v2/party.onnx
.venv/bin/mplay evaluate runs/v2/party.onnx --store "$STORE" --profiles nominal --workers 40 --out runs/b0
```

Choose a CPU count and an available core in your allocation. Repeat these steps for each run. Use `--select` with filenames from `checkpoints.json` to sample a learning curve. Repeating an identical command reuses finished stages. Add [`--resume`](queue.md) before starting a long replay to preserve completed batches across interruptions.

```bash
RUN=runs/xm-s0
EXPORT=$MN
SCORE=(.venv/bin/mplay score-run "$RUN" --store "$STORE" --python "$EXPORT")
"${SCORE[@]}" --stage quick --workers 4
"${SCORE[@]}" --stage dev --workers 16
"${SCORE[@]}" --stage tail --select all --failures-from runs/b0 --workers 8
"${SCORE[@]}" --stage screen --select ckpt_000600.npz ckpt_001100.npz --workers 40
"${SCORE[@]}" --stage final --workers 40
taskset -c 0 "${SCORE[@]}" --stage latency
"${SCORE[@]}" --stage nominal --certify 100 --workers 40 --resume
```

To stop work on earlier saves as soon as a failed batch rules out 100%
coverage, append [`--fail-fast`](queue.md#stop-a-perfect-coverage-check-after-a-failure)
to the last command. This option preserves complete batches for a
later full nominal replay. Use a worker count that fits the shared
machine's [available capacity](queue.md).

Final and latency stages default to the last eligible save. A report requires both for every training run. To reduce the cost of certification, [rule out earlier checkpoints](queue.md#rule-out-earlier-checkpoints) on known difficult motions. Then `--certify 100` checks earlier saves in timestamp order, skipping proven failures and stopping at the first full pass. The same command accepts `99`, `99.9` and `99.99`. Lower thresholds may require many additional full replays. Inspect `eval/<checkpoint>/<stage>/summary.json` and keep `clips.jsonl` and `latency_ms.npy` private.

For native diagnostics, run MimicNow's `scripts/evaluate.py` with `--start-gap 0.01`. XMimic uses its upstream NPZ converter and `tools/mimicnow_actor.py` in the same Newton evaluator. This checks the published scoring path. It does not measure direct transfer from NablaEngine. PartyMimic's native evaluator allocates one simulation per motion, so `tools/party_train.py --dev-eval` uses the 512-motion dev set.

```bash
"$PARTY" tools/party_train.py external/PartyMimic --dev-eval --robot g1mj --motion_dir "$STORE" \
  --run_dir runs/party-s0/weights --ckpt runs/party-s0/weights/ckpt_012000.pt --out runs/party-native.json
"$MN" external/MimicNow/scripts/evaluate.py --checkpoint runs/mn-s0/weights/final.pt \
  --motion-dir "$STORE" --start-gap 0.01 --output runs/mn-native.json
"$MN" external/xmimic/tools/xmimic_to_mimicnow.py runs/xm-s0/weights/ckpt_001150.npz runs/converted.pt
PYTHONPATH="$PWD/external/MimicNow" "$MN" external/xmimic/tools/mimicnow_actor.py \
  --checkpoint runs/converted.pt --motion-dir "$STORE" --start-gap 0.01 --output runs/xm-newton.json
```

The pinned Newton stack can emit a float32 overflow warning during solver initialization. A traced replay located it in the host copy of `efm_fluid`. Wind, density and viscosity were zero. On the first 4,096 library entries, replaying the 600 s calibration policy with this unused buffer zeroed produced the same nine failed IDs. One termination shifted by a control step. Retain the warning in the logs and investigate any nonfinite training statistics, actions or integrated states separately.

## Compare and publish

Repeat training and scoring with seeds 1, 2 and 3. The private compare command takes two completed replay directories with identical scopes. The release command computes numeric aggregates from the individual rollouts. It checks save hashes, step counts, profile coverage, ONNX metadata, the training logs and raw latency samples. See the [protocol](protocol.md) for the decision rules.

```bash
.venv/bin/mplay compare "$BASELINE_REPLAY" "$CANDIDATE_REPLAY" --out runs/regression.json
.venv/bin/mplay report runs/{party,mn,xm}-s{1,2,3} --baseline partymimic --out runs/release
```

Open `runs/release/report.html` locally. Only the aggregate files in that directory are intended for publication. Generate each release into a fresh directory.

### Quality limits

To measure time to quality, freeze a JSON file of numeric upper bounds
before comparing runs. Pass it to `mplay report` with
`--gates path/to/limits.json`. Valid keys are `mpjpe_mm`, `joint_deg`,
`dr_failed` (a whole number), `dr_mpjpe_mm`, `saturation` (a fraction
from zero to one) and `rate` (rad/s).
For example, these limits require the same policy to meet both criteria.

```json
{"mpjpe_mm": 16, "dr_failed": 40}
```

The report records the bounds and a checkpoint history under
`speedrun[].quality`. For an unresolved time,
[queue one stage](queue.md#budget-one-stage-toward-a-quality-target)
to check the earliest remaining save. The CSV distinguishes the first certified time
(`time_to_quality_s`) from an observed pass (`quality_observed_s`) and
the earliest unresolved save (`quality_next_save_s`). The
[explorer](results.md#how-soon-did-one-checkpoint-meet-my-quality-limits)
also supports exploratory bounds. An older gated report without
checkpoint checks remains readable, but needs regeneration for offline
verification of its quality timing.

## Experimental MJWarp replay

Keep the CPU evaluator and its pinned MuJoCo 3.7 environment for v1 scores.
The optional GPU runner uses the same G1 XML, initialization fixture, PD
limits, 50 Hz observation windows, four physics substeps and per-clip
randomization. It runs the exported ONNX with FP32 CUDA inference and
checks its native fixture before capturing a fixed-size CUDA graph. The
motion IDs determine randomization even after sorting by length. Crossing
a termination threshold on the final step still counts as a failure.

Use a separate Python 3.12 environment with the CUDA libraries on the
loader path. The example assumes a CUDA 13 driver and the same ONNX
Runtime version in the CPU and GPU environments.

```bash
uv venv --python 3.12 environments/mjwarp
GPU=$PWD/environments/mjwarp/bin/python
uv pip install --python "$GPU" torch==2.11.0 numpy==2.6.0 mujoco==4.1.0 mujoco-warp==4.1.0 \
  warp-lang==1.20.1 onnxruntime-gpu==1.32.0 pyyaml pytest
export PYTHONPATH="$PWD/src"
CUDA_VISIBLE_DEVICES=0 "$GPU" -m pytest -q tests/test_mjwarp.py

# Set STORE to the prepared library and EXPORT to the verified checkpoint export.
OUT=runs/gpu-dev
CUDA_VISIBLE_DEVICES=0 "$GPU" -m mimicplayground.mjwarp "$EXPORT/policy.onnx" \
  --store "$STORE" --out "$OUT" --split dev --profiles nominal delay20 dr --batch 512
.venv/bin/python -m mimicplayground.backend_parity "$EXPORT/dev" "$OUT" --out "$OUT/paired.json"
```

Match `quick`, `dev` and `screen` to the corresponding CPU stages. Match
`--split full` to a CPU `nominal` or `final` directory. The GPU profiles must
be a subset of the CPU profiles. Keep the ONNX file and its sibling
`policy.check.npz` together. Older CPU reports that lack a check digest
also need their original sibling `export.json`.

The paired report verifies both sets of per-clip measurements, their
aggregate metrics and the model, fixture and motion identities. It reports
coverage changes in percentage points, both directions of failure changes,
differences in failure timing, and MPJPE differences and Spearman
correlation on shared successes. The paired control metrics use this
intersection too. Foot sliding requires contact in both runs. Positive
error deltas mean larger GPU errors. Keep all per-clip evidence private.
GPU coverage has a separate diagnostic protocol and cannot certify CPU
coverage. Inspect `setup_s` and `replay_s` separately and include process
startup when timing a complete submission.

To compare several saves on one GPU, pass the ONNX files in training
order. A series shares the CPU queue's verified motion selection. Each
policy gets fresh inference buffers, physics state and a new CUDA graph.

```bash
CUDA_VISIBLE_DEVICES=0 "$GPU" -m mimicplayground.mjwarp \
  "$EARLY/policy.onnx" "$LATE/policy.onnx" --store "$STORE" --out runs/curve \
  --split full --profiles nominal --batch 4096 --mode ordered
```

The results are in `runs/curve/000`, `runs/curve/001`, and so on.
Only a complete series writes `series.json`, with one summary digest
per input in command order. Verify each policy digest against its
timed export. Use a standalone run to measure cold startup.
For CPU confirmation, [nominate difficult motions](queue.md#use-mjwarp-to-find-candidates-for-cpu-replay)
from any one verified replay per policy.

The G1 model has 35 generalized velocities. CPU MuJoCo chooses a dense
Jacobian, while MJWarp 4.1 defaults to sparse at this size. The runner
selects dense explicitly and disables MultiCCD, which MuJoCo 3.7 leaves
off by default. Check `multiccd` in the summary. The [version and backend
comparison](../benchmarks/mjwarp_g1/) shows how the setting affects
contact counts and closed-loop tracking. With 512 constraint slots per world, the strict
sparse Newton path exceeded Warp's 32-bit workspace limit at 512 worlds.
Dense worked through 4,096 worlds on our H100. Start with 2,048 and
keep the batch size, device, model and mode fixed for repeatability checks.

| `--mode` | Stable contact and constraint ordering | Reproducible atomic reductions |
|---|---|---|
| `strict` (default) | Yes | Yes |
| `ordered` | Yes | No |
| `off` | No | No |

Use the last two modes for throughput studies. Numerical variation can
change a fall decision. Keep the modes separate and check `determinism`,
`jacobian` and `batch` in the summary.

To check repeatability, run the same command twice with fresh output
directories. To compare modes, change only `--mode` between runs.
Use the same physical GPU and record its UUID privately. The summaries
identify the GPU model but cannot distinguish two cards of the same model.

```bash
.venv/bin/python -m mimicplayground.backend_parity "$A" "$B" --gpu-pair --out "$B/pair.json"
```

The report uses A as the reference. `lost` lists successes in A that
failed in B. `recovered` lists the reverse. `identical` counts equal
per-motion measurements within each profile. `same_clip_bytes` checks
the entire clip file. Compare independent runs with the same controller,
motion order, profiles, software, physics settings and batch size.

An overflow stops the run. Discard partial scores and rerun the full
selection in a fresh directory. The pinned MJWarp 4.1 rigid collision
code defaults to 24 edges for the expanding polytope algorithm (EPA).
G1 can exceed this capacity. During graph capture the runner reserves
at least 128 edges and records the capacity as `epa_horizon`. MJWarp
exposes this buffer size through a private module constant. Run one
capture at a time per process and check allocation again on upgrades.
All overflow and nonfinite checks remain enabled. For older parity and
learning curve rows, [match the archived runner](../benchmarks/mjwarp_g1/#match-the-runner-to-a-published-replay)
to the recorded buffer capacity.

The graph reuses one reference buffer sized for the longest group of
clips. Later groups replace its contents and reset physics, delays and
controller histories. `reference_bytes` is the buffer size on each side
of the transfer. `steps_per_s` counts executed control steps, including
the step that triggers a failure. Divide their sum across profiles by
`scheduled_steps` to measure the fraction of GPU work used for active
clips. Padding and inactive lanes cannot earn coverage.
