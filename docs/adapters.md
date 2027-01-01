# Add a G1 training algorithm

Keep the learner and simulator in their own environment. A trusted Python file
implements two commands, `train` and `export`. MimicPlayground owns the clock,
the checkpoint ledger, ONNX verification and all three CPU MuJoCo replays.
The same adapter can use BONES-129K or Full-323K if the learner supports the
selected store. These datasets have separate protocols.

## Try the complete path on a CPU

From the checkout root, install the [evaluator and G1 assets](../README.md#start-on-cpu).
The [linear example](../examples/linear_adapter.py) fits a per-joint gain on four
synthetic motions. It deliberately refuses real stores. Falls count as failures
and the report stays in the smoke scope. Use a new run directory each time.

```bash
uv venv --python 3.12 runs/adapter-env
uv pip install --python runs/adapter-env/bin/python numpy onnx
PY=runs/adapter-env/bin/python
FILE=examples/linear_adapter.py
RUN=runs/linear-smoke
.venv/bin/mplay train linear --repo . --out "$RUN" --smoke --python "$PY" --adapter "$FILE"
.venv/bin/mplay benchmark "$RUN" --smoke --python "$PY" --adapter "$FILE" --workers 2
.venv/bin/mplay check-controller "$RUN/eval/ckpt_000001.npz/policy.onnx" --smoke
.venv/bin/mplay archive "$RUN" --to runs/linear-private
```

## Implement the two commands

Choose a lowercase method ID of at most 48 characters. Begin with a letter
and use only ASCII letters, digits, underscores and hyphens. Built-in method
names are reserved. Only run scripts and checkpoints that you trust.

1. The observer starts the following command in the upstream Git checkout.

   ```text
   python -u adapter.py train --store STORE --out WEIGHTS --seed N --recipe official --budget-s 1800
   ```

   The observer sets `MPLAY_METHOD` to the requested method ID, so one
   adapter can implement several named recipes without untracked overrides.
   `MPLAY_START_MONOTONIC` exposes the observer's launch timestamp for
   scheduling saves. Only the external receipt establishes eligibility.
   `--smoke` appends the same flag to the command and hides CUDA.
   For real runs, pin the checkout with `--repo`, ensure tracked files are clean,
   expose one H100 80 GB and use the fixed [training protocol](protocol.md).
   `official` uses the published stopping rule within the budget. `budget30`
   extends training to the outer wall-clock limit. Both include imports,
   initialization, compilation and checkpoint persistence. Data validation
   and GPU lock waits precede the clock.

   Read `STORE/library.json` and the 50 Hz FP32 `STORE/states.npy` in the given
   order. The 76 columns contain root position (3), row-major rotation (9),
   world linear and angular velocities (3 each), joint coordinates (29) and
   velocities (29). Respect clip boundaries. Use the training references only.
   The evaluation fixture and held-out clips are reserved for scoring.

   Create `WEIGHTS` and publish each save by renaming a finished temporary
   file in that directory to a fresh name such as `ckpt_000100.pt` or
   `ckpt_000100.npz`. The observer syncs the file and directory before
   recording elapsed seconds. Flush `WEIGHTS/train_log.csv` regularly.
   Write integer `iteration` (strictly increasing), integer `sim_steps`
   (nondecreasing, zero when no simulation took place), finite `loss` and
   positive finite `it_per_s`. Additional columns are allowed.

2. Supply the same adapter explicitly to the CPU exporter.

   ```text
   python -u adapter.py export --checkpoint FILE --onnx DIR/policy.onnx
   ```

   Export runs from the MimicPlayground checkout with CUDA hidden. Install the
   upstream imports in its Python environment if needed. Write a self-contained
   FP32 model with a dynamic batch dimension. Also write `DIR/policy.check.npz`
   containing eight example inputs and the corresponding original framework
   outputs as finite FP32 arrays. The evaluator checks the batch and each
   individual row before publishing the export. The absolute and relative
   tolerances are 0.0001 and 0.00001.

| Interface | Inputs per example | Outputs per example |
|---|---|---|
| Standard | `history[10,99]`, `goal[730]` | `action[29]` |
| Pose-aware | Standard inputs plus `pose[47]` | `action[29]` |
| Residual | `history[10,99]`, `reference[10,68]` | `action[29]`, `residual[29]` |

See [the goal transform](../src/mimicplayground/g1.py),
[the reference transform](../src/mimicplayground/nabla.py) and
[the observation and control loop](../src/mimicplayground/sim.py).
The commanded joint positions are `Q0 + SCALE * action` in SDK order.
The residual interface puts the residual into the next history entry.

## Train once and submit the saved policy

Set `REPO`, `FILE`, `PY`, `STORE` and `CPU` to your checkout, adapter, Python
environment, verified store and one logical CPU on a free physical core.
Set `LOCKS` to the directory shared by timing jobs on this host. Keep the
chosen CPU and its SMT sibling free of competing work while measuring latency.

```bash
RUN=runs/custom-official-s1
CUDA_VISIBLE_DEVICES=0 .venv/bin/mplay train custom --recipe official --seed 1 \
  --out "$RUN" --store "$STORE" --repo "$REPO" --python "$PY" --adapter "$FILE"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/mplay benchmark "$RUN" --store "$STORE" --python "$PY" --adapter "$FILE" \
    --workers 8 --latency-cpu "$CPU" --latency-lock-dir "$LOCKS" --out runs/custom-report
```

Open `runs/custom-report/report.html` for a single-run leaderboard. The
[one-run procedure](running.md#benchmark-one-completed-run) checks the
training records and scores the last eligible checkpoint. A speed record can still be unresolved
until earlier saves are ruled out. See [CPU queue and reuse](queue.md) and
[the certification procedure](running.md). A formal comparison uses seeds 1,
2 and 3 with the same upstream commit and adapter digests. Seed 0 calibrates
the procedure separately. The public report contains aggregate measurements
and digests. Retain training artifacts, trajectories and motion names privately.

## Run a saved policy in another simulator

Use a [G1Controller](../src/mimicplayground/controller.py) per simulated
robot. Load a trusted ONNX file with its adjacent `.check.npz` fixture.
The controller accepts one observation at a time and returns 29 joint
position targets. It has no simulator clock or hardware transport.
Here is a single decision on a synthetic reference.

```python
import numpy as np

from mimicplayground.controller import G1Controller
from mimicplayground.data import examples
from mimicplayground.g1 import JOINTS, Q0

tracker = G1Controller.from_onnx("runs/v2/mimicnow.onnx", joints=JOINTS)
_, reference = next(examples())
tracker.reset()
target = tracker.step(
    q=Q0,
    dq=np.zeros(29),
    rotation=np.eye(3),
    omega=np.zeros(3),
    frames=reference[:11],
)
```

In an offline rollout, call `reset()` at each clip boundary and `step()`
once per 20 ms. Supply the new simulated sensor values before each call.

| Signal | Convention |
|---|---|
| `joints` | All 29 SDK joint names, ordered as in the external simulator |
| `q`, `dq` | Positions in radians and velocities in radians per second, in that external order |
| `rotation` | 3 × 3 root-to-world rotation matrix |
| `omega` | Three components of angular velocity in the root frame, in radians per second |
| `frames` | Slice `reference[t:t+11]` of one 50 Hz clip in the 76-column store format, always in SDK order |
| Return value | Joint position targets in radians, in the external order |

Stop after the transition from the penultimate frame to the last.
Short windows at the end repeat the last frame. Keep observations in
chronological order. The first observation fills all ten history slots.
The controller selects the goal, pose or residual interface from the
model. It saves the previous unscaled action or, for a residual model,
the raw residual. Command delay and actuator dynamics belong to the
simulator. A failed input or inference check leaves history unchanged.

### Compare with the benchmark loop

```bash
.venv/bin/mplay check-controller "$POLICY" --smoke
.venv/bin/mplay check-controller "$POLICY" --store "$STORE"
```

The [check](../src/mimicplayground/controller_check.py) runs two MuJoCo
states from identical initial conditions. One runs the frozen scalar
evaluator. The second reverses the joint order at the controller boundary
and maps the returned targets back. It requires equal input tensors, ONNX
outputs and targets at every step, then compares the whole outcome of each
clip. The check runs all three perturbation profiles on four synthetic
motions or the 32-motion quick selection. A fall on both paths is a
successful consistency check and a failed motion. These checks establish
agreement on those examples. They do not measure real-time latency, prove
agreement with a different physics engine or validate a physical robot.
See [the four seed 1 checks](../benchmarks/cpu_replay_v1/#does-the-offline-controller-reproduce-the-evaluator)
for both interfaces, with policy and fixture hashes for each run.

## FlashMimic on BONES-129K

The [experimental adapter](../tools/flash_adapter.py) targets Budget30 on one H100 80 GB.
Use the [pinned upstream source](https://github.com/caozx1110/FlashMimic/tree/f9c51ae00ee413aa55800bca8f782da349a1c8a2)
at `external/FlashMimic`. Keep its training dependencies separate from the
MuJoCo 3.7 evaluator. The ten H100 runs used Python 3.12.13 and the CUDA 13
build of PyTorch 2.11.0. Install the evaluator and G1 assets first.

```bash
REPO=external/FlashMimic
git clone https://github.com/caozx1110/FlashMimic.git "$REPO"
git -C "$REPO" checkout --detach f9c51ae00ee413aa55800bca8f782da349a1c8a2
uv venv --python 3.12 environments/flash
PY=$PWD/environments/flash/bin/python
uv pip install --python "$PY" -e "$REPO[mjwarp]" pytest torch==2.11.0 numpy==2.6.0 \
  mujoco==4.1.0 mujoco-warp==4.1.0 warp-lang==1.20.1 onnx==1.24.0 onnxruntime==1.32.0
FILE=tools/flash_adapter.py
export FLASHMIMIC_G1_MESH_DIR="$PWD/external/MimicNow/data/g1_description/meshes"
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q tests/test_flash_adapter.py
RUN=runs/flash-smoke
.venv/bin/mplay train flashmimic --recipe budget30 --repo "$REPO" --out "$RUN" --smoke --python "$PY" --adapter "$FILE"
.venv/bin/mplay benchmark "$RUN" --smoke --python "$PY" --adapter "$FILE" --workers 1
.venv/bin/mplay check-controller "$RUN/eval/ckpt_000001.pt/policy.onnx" --smoke
```

Smoke performs one CPU actor update with a small network and synthetic inputs.
It checks EMA serialization, the upstream decoder, the 1,749-value observation,
dynamic ONNX batching and closed-loop consistency. Falls still count as failures.

For an authorized calibration window, set `STORE` to the verified BONES store.
Run preparation once before timing. The private FP32 cache needs about 42.3 GiB
of disk. It preserves clip boundaries and the shared root and joint velocities.

```bash
"$PY" "$FILE" prepare --store "$STORE"
CUDA_VISIBLE_DEVICES=0 .venv/bin/mplay train flashmimic --recipe budget30 --seed 0 \
  --repo "$REPO" --store "$STORE" --out runs/flash-s0 --python "$PY" --adapter "$FILE"
```

Choose one method per output directory. Replay with the same adapter file used
for training. Its SHA-256 is part of the run record.

| Method ID | Starting point | Batch | Critic updates per environment step | Hip pitch limit |
|---|---|---:|---:|---:|
| `flashmimic` | `g1_default.yaml` | 8,192 | 2 | 139 Nm |
| `flashmimic-sprint` | `g1_h200_10m.yaml` | 4,096 | 3 | 139 Nm |
| `flashmimic-sprint-88` | `g1_h200_10m.yaml` | 4,096 | 3 | 88 Nm |
| `flashmimic-sprint-88-delay` | Sprint-88 plus one-cycle delay | 4,096 | 3 | 88 Nm |

All four use all 129,514 motions, GPU-resident references, compact replay,
6,144 environments and 384 replay steps per environment. The Sprint recipes retain
the paired actor, single-batch critic normalization and two sampled
transitions per new transition. All use upstream failure-bin and inverse
square-root coverage sampling without a prototype index or blacklist.
The actor sees the next ten consecutive frames. The exporter rejects the native
sparse one-second lookahead and checks scales against the declared actuator
profile. Sprint-88 selects upstream `g1_low_hip_stiffness` to match the two
hip pitch drives to the evaluator during training. Its other 27 drives and
randomization settings match Sprint. All controllers use the same G1 physics
and perturbations in replay. The ONNX wrapper converts both action history and
decoded targets between training and replay scales.

The delay variant changes only the training delay schedule. It borrows
the ramp from upstream `g1_robust.yaml`. At reset the simulator samples
whether to delay every control target in the episode by 20 ms. The
probability is zero for the first 30% of the internal schedule, rises
linearly to 15% at 70% and stays there. The `delay_prob` column of
`train_log.csv` records this probability before sampling.
Compare the last eligible saves at the same wall time. Report both
nominal and delayed tracking, including root drift and the P95 error.

The internal 30-minute schedule starts after setup. The outer observer includes
imports, GPU transfer, startup and saves. A prepared cache records the source
and reference digests. Copying or touching the reference triggers a rehash.
The first logged update triggers an EMA save. Then the adapter aims for
four seconds before each 30-second mark to allow for logging and I/O. Check peak VRAM,
active clip count, save times, skip counts and replay parity in calibration
before using seeds 1–3. The [H100 calibration](../benchmarks/flashmimic_g1_v1/)
compares the three recipes on CPU and explains how we selected Sprint-88.

## Preflight and candidate evidence

Run these shortcuts from the checkout root with the example environment
above. The static check compiles the script without executing it. It checks
tracked upstream changes, the current commit, interpreter, XML and output
location. Add `--store "$STORE"` for a full BONES input check. For
FlashMimic this also checks the cached reference against its receipt.
The trainer checks the compiled model and dependency identity at use.

```bash
mplay tracker check linear --repo . --python "$PY" --adapter examples/linear_adapter.py
mplay tracker smoke linear --repo . --python "$PY" --adapter examples/linear_adapter.py \
  --out runs/linear-integration
```

Smoke executes trusted code on synthetic motions with CUDA hidden. It
trains, exports, checks CPU replay and the controller, then writes private
training and replay snapshots. Use a fresh directory for each attempt.
Use the normal training and benchmark commands for real results.

```bash
mplay tracker candidate "$S1" "$S2" "$S3" --adapter "$ORIGINAL_ADAPTER" \
  --snapshots "$SNAP1" "$SNAP2" "$SNAP3" --link-root "$DURABLE"
```

Supply the original adapter bytes, even if the current implementation
has changed. Use one method, upstream commit and recipe. Start with just
one formal run to see missing seeds. Omit the snapshot options for an
initial inventory. Keep calibration seed 0 separate. The diagnostic
reports gaps, fixed-budget evidence and coverage milestones. The Pareto
count concerns only the supplied runs. A fixed-budget score can coexist
with missed motions or unresolved first-pass times.

Before publishing, [check the expanded cohort](results.md#check-an-expanded-leaderboard),
verify the private replay inventory and reproduce the report. Keep old
receipts with their original cohorts. A new set of policies needs a new
receipt. None of these tracker commands edits a published result.
