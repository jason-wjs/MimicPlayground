# Controlled XMimic experiments

Use a fixed update count to ask whether a training change improves tracking, or replay
two checkpoints of one run to measure how quality changes with more training. Every
run uses all 129,514 BONES-SEED motions and the pinned G1 evaluator. A research run
carries the separate `research-fixed-updates-v1` training protocol and cannot enter the
timed leaderboard.

## Choose one intervention

| Baseline | Candidate | Only changed setting |
| --- | --- | --- |
| `control` | `joint` | Add the joint-position reward with `w_q_track=0.3` |
| `delay-control` | `delay` | Randomize action delay over 0, 5, 10, 15 and 20 ms per episode |
| `delay` | `delay-joint` | Add the same joint-position reward with delay randomization enabled |

The upstream `bones1` world model with body features and the fused rollout chain
require zero delay. The generic rollout omits the decoder body features as well.
The three delay variants therefore share the generic rollout, disable both body
feature inputs and keep the same kernel switches. Both arms randomize training
PD gains by up to 15% and search for contacts at every 5 ms physics step. This
holds the actuator update path fixed when delay is toggled. A comparison between
`control` and `delay` would also change the architecture and training physics.

Use seed 0 to check the setup. Before comparing seeds 1, 2 and 3, choose the
intervention, checkpoint and evaluation split. Report every paired seed, including
regressions. A development subset drawn from the training library measures tracking
on those motions. It cannot certify full coverage or performance on a real robot.

## Train

Follow [the setup guide](running.md) to prepare the pinned XMimic checkout,
XMimic Python interpreter, compact BONES store and evaluation fixture. Set
`PY_TRAIN`, `MN` and `STORE` to absolute paths, `GPU` to a physical
H100 80 GB index, `LOCK_DIR` to the shared directory used by every GPU job and
`STOP_AT` to an absolute ISO 8601 deadline with UTC offset. Use a private writable
cache and the upstream build environment from the setup guide.

```bash
export CUDA_VISIBLE_DEVICES="$GPU"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for variant in control joint; do
  .venv/bin/python -m mimicplayground.research \
    --python "$PY_TRAIN" --store "$STORE" --lock-dir "$LOCK_DIR" \
    --variant "$variant" --seed 1 --updates 72000 --interval 6000 \
    --out "runs/research/$variant-s1" --deadline "$STOP_AT" || exit 1
done
```

Choose a checkpoint interval divisible by 50 that divides the update count.
The runner verifies the library, checks the device under an exclusive lock and
refuses to overwrite a run. By default a lock conflict stops the attempt. With
`--lock-wait 300` a queued run can verify its store while a preceding run finishes,
then wait up to 300 seconds for the device. After a handoff, it uses up to five
seconds of that allowance to recheck that the driver has released GPU memory.
A timeout, missing save or nonfinite
training statistic disqualifies the run. The deadline includes a termination margin.

`checkpoints.json` records the observed time from process launch through publication
of each checkpoint. This includes compilation. The XMimic training clock and its
reported compile duration are separate fields in `run.json`. Retain the cache state
and external timings when comparing end-to-end cost. Reuse with other seeds can
substantially reduce startup time.

## Check an active run

After a save appears in `checkpoints.json`, a separate shell can check it without
stopping training. The command verifies the checkpoint hash, exports the policy
once, then runs one CPU worker on the same 32 motions for all three profiles.

```bash
.venv/bin/python -m mimicplayground.research_probe runs/research/joint-s1 \
  --python "$MN" --store "$STORE" --update 6000
```

Results appear under `eval/ckpt_006000.npz/probe32`. This check does not change
the training status. Treat these small samples as diagnostics and wait for
completed runs to compare interventions.

## Replay and audit

The export environment uses the pinned repositories in `external/`. Score the
same checkpoint on the same 512 development motions in nominal, 20 ms delay and
randomized conditions. Set `WORKERS` to the CPU allocation for this evaluation.

```bash
export CUDA_VISIBLE_DEVICES=""
for variant in control joint; do
  .venv/bin/mplay score-run "runs/research/$variant-s1" --store "$STORE" \
    --python "$MN" --stage dev --workers "$WORKERS" \
    --select ckpt_006000.npz ckpt_072000.npz || exit 1
done

.venv/bin/python -m mimicplayground.research_pair \
  runs/research/control-s1/eval/ckpt_072000.npz/dev \
  runs/research/joint-s1/eval/ckpt_072000.npz/dev \
  --out runs/research/joint-s1-paired.json

.venv/bin/python -m mimicplayground.research_pair \
  runs/research/joint-s1/eval/ckpt_006000.npz/dev \
  runs/research/joint-s1/eval/ckpt_072000.npz/dev \
  --out runs/research/joint-s1-duration.json
```

The pair checker links replay, export and checkpoint manifests, checks the
resolved training settings, and rebuilds metrics from the per-clip records.
Deltas are candidate minus baseline. `failed_delta` counts new failures minus
recoveries. Tracking deltas use only clips both policies completed. Foot sliding
also requires contact for both policies. An empty delta means there are no valid
paired observations. Follow the [benchmark protocol](protocol.md) for full replay
and independent confirmation.
