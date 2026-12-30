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
| `control` | `hard-moments` | From update 850, raise the requested share of starts near difficult moments from 20% to 40% |
| `delay-control` | `delay` | Randomize action delay over 0, 5, 10, 15 and 20 ms per episode |
| `delay` | `delay-joint` | Add the same joint-position reward with delay randomization enabled |

The hard-moment arm keeps the initial 30% schedule and the separate 15% posture
share. It changes one phase of `practice_moments`, using XMimic’s own training
annotations. The unchanged simulator pass can replace a further 10% of starts
with difficult examples. The percentages in the table therefore describe
requested sampling probabilities. Training never reads benchmark failures.

The upstream `bones1` world model with body features and the fused rollout chain
require zero delay. The generic rollout omits the decoder body features as well.
The three delay variants therefore share the generic rollout, disable both body
feature inputs and keep the same kernel switches. Both arms randomize training
PD gains by up to 15% and search for contacts at every 5 ms physics step. Both
start imagined rollouts from the replay buffer (`pi_ref_share=0`). The reference
sampler lacks the previous action and delay state required by this XMimic version.
These settings hold the actuator update path fixed when delay is toggled. A comparison between
`control` and `delay` would also change the architecture and training physics.

Use seed 0 to check the setup. Before comparing seeds 1, 2 and 3, choose the
intervention, checkpoint and evaluation split. Report every paired seed, including
regressions. A development subset drawn from the training library measures tracking
on those motions. It cannot certify full coverage or performance on a real robot.

## Repetition plan for G1

Use the same seed on both sides of each comparison, repeated for 1, 2 and 3.
Check the 512 development motions under all three conditions at each point.
The latest checkpoint is the primary comparison. Earlier saves show whether
an effect persists as training continues.

| Comparison | Training updates | Replay updates | Main question |
| --- | ---: | --- | --- |
| Additional training on `control` | 72,000 | 6,000 → 36,000 → 72,000 | How much does each extension reduce MPJPE? |
| `control` and `joint` | 72,000 | 6,000, 36,000, 72,000 | Does better joint-angle tracking reduce Cartesian error? |
| `control` and `hard-moments` | 72,000 | 6,000, 36,000, 72,000 | Do more difficult starts reduce the P95 of per-motion MPJPE? |
| `delay-control` and `delay` | 18,000 | 6,000, 12,000, 18,000 | Does the 20 ms perturbation add less error without losing nominal accuracy? |
| `delay` and `delay-joint` | 3,000 | 1,000, 2,000, 3,000 | Can joint reward reduce the nominal cost of delay training while preserving delayed accuracy? |

Report both absolute error and the change from nominal with delay. A lower
penalty alone can result from higher nominal error. Inspect failure counts
before comparing errors and retain all three seeds, including regressions.

### Joint reward during delay training

Run two new policies per seed with the same 3,000-update horizon. The
primary endpoint is nominal MPJPE at update 3,000. Also report absolute
MPJPE under 20 ms delay, the delay penalty, randomized dynamics, failure
counts and joint error. The earlier saves are descriptive. If time permits,
run a third `delay-control` arm with the same settings to measure the
effect of delay training alone at this shorter horizon. Do not reuse an
intermediate save from the 18,000-update experiment as a control.

Run both members of each pair on one physical H100. Rotate the order of
the two variants between seeds. Independent seeds may use different
devices of identical model and memory. The comparison fixes updates.
Compilation and startup times can differ, so it cannot estimate a speed
advantage. Keep partial seed sets separate and display each seed.

The optional `--device-per-seed` flag on `research_cohort` and
`research_publish` enables this design. The default requires a single
physical GPU throughout a study. The flag retains the within-pair
identity check. The aggregate records the device model, memory and
number of distinct GPUs and omits their identifiers.

For runs with a recorded `cache-start.json`, the report preserves the
initial compiler cache digest for each save. It checks the trainer's
device index against the launcher and resolves the two compiler
directories relative to the recorded cache root. The XLA tuning flag
must name the same directory. All remaining compiler options and cache
subdirectory names still have to agree. The explorer identifies the
pairs with different initial cache contents. The comparison at matched
updates measures quality only. Never use it to rank training speed.

```bash
arms=()
for seed in 1 2 3; do
  arms+=(--pair "runs/research/delay3-s$seed" "runs/research/delayjoint3-s$seed")
done
.venv/bin/python -m mimicplayground.research_publish "${arms[@]}" \
  --store "$STORE" --device-per-seed --updates 1000 1000 --updates 2000 2000 \
  --updates 3000 3000 --out runs/research/delay-joint.json
```

### Repeat a seed on a second H100

To check reproducibility, train the same variant twice with one seed,
the same update schedule and separate copies of one initial compiler
cache. Record each starting `cache-start.json` in the run directory.
Export and replay all scheduled saves on the development set, then run

```bash
.venv/bin/python -m mimicplayground.research_repeat "$FIRST" "$REPEAT" \
  --store "$STORE" --out runs/research/repeated-seed.json
```

The audit requires distinct physical H100s of the same model and memory,
matching Python packages, driver, training arguments and cache records.
It checks the saved files and exports independently. For each condition,
`changed_rows` counts motions with any difference in the reported metrics,
including partial trajectories. Absolute MPJPE differences use only common
successes. File equality, agreement of motion scores and equality of every
simulation state are different claims. This audit checks the first two.
A repeated seed adds no independent seed to the method comparison.

`same_weights` compares entire NPZ files. Their metadata includes paths
and elapsed time. The [array check](../src/mimicplayground/xmimic_arrays.py)
compares each deployed parameter and normalization array byte for byte
in C order. It also checks that the four saved input histories and goals
match, then runs both ONNX policies on these inputs. The two action
differences report the largest absolute change between the original
and repeated runs, first for the training fixtures (`native_max_abs_delta`)
and then for the FP32 exports (`onnx_max_abs_delta`).

`native_onnx_relative_peak` compares each FP32 export to its own
training fixture. It divides the maximum absolute action difference by
the larger of one and the maximum absolute action in that fixture.
This check uses the saved training inputs. The ordinary export parity
test still compares FP32 predictions on a separate synthetic batch.

To inspect a repeat in the [explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#studies),
give `mplay dashboard` the original comparison under `--research` and
the second-card audit under `--research-repeats`. For an offline release,
place only the aggregate repeat JSON under `g1_research_v1/repeats/`.
Each audited checkpoint must match the original comparison, including
its initial compiler cache, policy hashes and replay settings. Open
**Second H100** under **Training studies**. Switch conditions to see
which motion counts changed. File and action checks stay fixed when
the replay condition changes.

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

Once training finishes, retain every saved actor without running more physics.
The exporter checks each checkpoint digest, validates single and batched ONNX
outputs against the model and writes `research-exports.json` after the complete
series passes. Existing exports are verified and reused.

```bash
.venv/bin/python -m mimicplayground.research_probe runs/research/joint-s1 \
  --python "$MN" --export-all
```

## Replay and audit

The export environment uses the pinned repositories in `external/`. Score the
same checkpoint on the same 512 development motions in nominal, 20 ms delay and
randomized conditions. Set `WORKERS` to the CPU allocation for this evaluation.

```bash
export CUDA_VISIBLE_DEVICES=""
for variant in control joint; do
  .venv/bin/mplay score-run "runs/research/$variant-s1" --store "$STORE" \
    --python "$MN" --stage dev --workers "$WORKERS" \
    --select ckpt_006000.npz ckpt_036000.npz ckpt_072000.npz || exit 1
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

The `mpjpe_change_mm` distribution pairs individual motion IDs before computing
the median, P95, best and worst changes. Its P95 differs from subtracting the two
policies’ P95 values. Improved and worsened counts exclude ties.

For each stress profile, `excess_mpjpe_mm` subtracts nominal error from stressed
error for each policy. It uses the intersection of motions both policies completed
in both conditions. A positive delta means the perturbation added more error to
the candidate. The `improvements` and `regressions` fields apply the repository's
effect-size rules to the measured split. A development result cannot enter the
leaderboard.

## Repeat the comparison across seeds

Use one `--pair` per seed, in baseline and candidate order. Run the training and
replay commands above for seeds 1, 2 and 3 before combining their evidence.

```bash
pairs=()
for seed in 1 2 3; do
  pairs+=(--pair "runs/research/control-s$seed/eval/ckpt_072000.npz/dev"
                 "runs/research/joint-s$seed/eval/ckpt_072000.npz/dev")
done
.venv/bin/python -m mimicplayground.research_cohort "${pairs[@]}" \
  --out runs/research/joint-72000-dev.json
```

The report retains each paired comparison in seed order. It checks that training
settings, source, device, intervention, updates, simulator versions and actual
motion IDs match across seeds. It takes the median of the within-seed changes
for each metric observed in every pair. Sample counts and failure changes remain
separate for each seed. The same command also accepts a pair of checkpoints from
one run per seed to measure additional training.

## Publish a development comparison

Use run directories with their original weights, ONNX files and development
records. The publisher verifies the store and selected motions, checks replay
lengths, validates checkpoint and policy hashes, reruns ONNX parity and
reconstructs the per-seed comparisons. Each update pair must use the same seeds.

```bash
runs=()
for seed in 1 2 3; do
  runs+=(--pair "runs/research/control-s$seed" "runs/research/joint-s$seed")
done
.venv/bin/python -m mimicplayground.research_publish "${runs[@]}" \
  --store "$STORE" --updates 6000 6000 --updates 36000 36000 --updates 72000 72000 \
  --out runs/research/joint-reward.json
```

To study training duration, give the same run directory twice per seed and use
an earlier and later checkpoint in each `--updates` pair. For example, use
`--updates 6000 72000` with the checkpoints scored above. The public record
keeps aggregate scores, counts, elapsed times and source and artifact hashes.
Paths, hardware identifiers, clip IDs and raw trajectories stay in the private
run directory. The [research reports](../benchmarks/g1_research_v1/) describe
the published comparisons.

To reproduce the delay comparison, train `delay-control` and `delay` for 18,000
updates with a 6,000-update interval for each seed. Score `ckpt_006000.npz`,
`ckpt_012000.npz` and `ckpt_018000.npz`. Use the two delay runs in that order
for each `--pair` and pass `--updates 6000 6000 --updates 12000 12000 --updates 18000 18000`
to the publisher.

## Calibration example

We trained two policies with XMimic `63858b80f0a8` on the full v003 BONES store.
Both used seed 0, 6,000 updates, a 1,200-update save interval and the same H100.
Their only training change was `w_q_track` from 0 to 0.3. The CPU replay used
MuJoCo 3.7.0 and ONNX Runtime 1.32.0. Each policy completed all 512 development
clips in all three profiles, with 186,072 steps per profile.

| Profile | Control MPJPE (mm) | Joint MPJPE (mm) | Joint MAE, control (°) | Joint MAE, added reward (°) | Control drift (cm) | Joint drift (cm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | 14.410 | 13.805 | 1.923 | 1.826 | 4.140 | 4.152 |
| 20 ms delay | 17.630 | 17.173 | 2.190 | 2.091 | 7.036 | 7.515 |
| Randomized | 16.415 | 15.877 | 2.118 | 2.014 | 6.598 | 6.726 |

Nominal MPJPE decreased by 0.606 mm (4.2%), below the protocol threshold of
1 mm and 5%. Delay increased MPJPE by 3.220 mm for the control and 3.369 mm
for the candidate. Delayed drift also increased by 6.8%. The result motivates
testing delay randomization separately. It does not establish better robustness.

The control reused the compiler cache. The changed reward required 256.5 s of
compilation. Total time through the last checkpoint was 275.4 s and 539.9 s,
respectively, so these runs cannot isolate a training-speed effect. SHA-256
prefixes for the development selection and the two ONNX policies were
`e34d06db336c`, `2091a2d3279a0327` and `a07c3e22d2f90a51`, respectively.

## Delay calibration

Both seed 0 runs used replay starts, the same training dynamics and 6,000
updates with a save every 1,200 updates. Only `delay_max_substeps` changed
from 0 to 4. Both policies completed all 512 development motions under every
condition. The generic rollout has its own control, so the numbers below
cannot isolate the effect of delay training against the joint-reward example.

| Profile | Control MPJPE (mm) | Delay-trained MPJPE (mm) | Median per-motion change (mm) | Motions with lower error |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 15.534 | 16.013 | +0.332 | 200/512 |
| 20 ms delay | 20.407 | 16.323 | −1.051 | 365/512 |
| Randomized | 17.201 | 16.814 | −0.326 | 292/512 |

The delay penalty fell from 4.874 to 0.310 mm. Five motions accounted for
59% of the drop in delayed mean error. Nominal mean error rose by 3.09% and
root drift rose from 5.070 to 5.444 cm. Both changes cross the protocol's
regression limits on this split. The [three-seed comparison](../benchmarks/g1_research_v1/README.md#action-delay)
found the same direction of change in nominal and delayed mean error at
6,000, 12,000 and 18,000 updates. The median change at 18,000 updates was
+0.296 mm under nominal conditions and −3.023 mm with 20 ms delay.

The control and candidate took 822.6 and 908.7 seconds through their last
saves, including 490.4 and 564.7 seconds of compilation. Their ONNX SHA-256
prefixes are `dfb8f9a9dd1fc9cc` and `078f7cf72eb91a84`.
