# MimicPlayground

**Training better humanoid controllers, faster.**

Inspired by SuperMimic and its rapidly growing ecosystem, MimicPlayground provides a unified playground for benchmarking, analyzing, and advancing the Pareto frontier of large-scale humanoid motion tracking.

**One H100 · 30 minutes · 129,514 motions**

How quickly can a single G1 controller track an entire fixed library? How good is it at the deadline? We train from scratch, timestamp saved policies and replay those policies in a common CPU MuJoCo environment. One training run produces both leaderboards and a set of Pareto candidates.

## Quick start

Run from this checkout on Linux with Python 3.12 and uv. The evaluator needs no CUDA or PyTorch. The smoke test uses four synthetic two-second references, independent of the gated motion library.

```bash
uv sync --locked
bash tools/upstreams.sh
.venv/bin/mplay verify
.venv/bin/pytest -q
```

To exercise a real controller without training, use the public MimicNow seed 0 weights. The separate export environment needs PyTorch, ONNX, NumPy and MuJoCo. The pinned upstream implementation provides the actor and motion features.

```bash
mkdir -p runs
git -C external/MimicNow show HEAD:checkpoints/mimicnow_seed0.pt > runs/mimicnow_seed0.pt
uv venv --python 3.12 .export
uv pip install --python .export/bin/python torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .export/bin/python onnx numpy mujoco==3.7.0
.export/bin/python tools/export.py mimicnow runs/mimicnow_seed0.pt runs/mimicnow.onnx
.venv/bin/mplay evaluate runs/mimicnow.onnx --smoke --out runs/mn-check --workers 2
```

Each export writes a matching `.check.npz` fixture. The evaluator compares eight native FP32 outputs against ONNX Runtime before replay. It writes per-clip measurements to `clips.jsonl` and an equal-clip aggregate to `summary.json`. Always choose a fresh output directory. Use only trusted upstream checkpoints and code.

## Training and evaluation

[Cluster and local GPU commands](docs/running.md) describe how to prepare the official library, train each method, export, score and compare. All outputs under `runs/`, third-party checkouts and motion data stay local.

| Adapter | Current scope |
|---|---|
| [PartyMimic](https://github.com/Roboparty/PartyMimic) | G1 MJLab MLP, direct packed reference loader, upstream full-joint deploy wrapper |
| [MimicNow](https://github.com/wangyenjen/MimicNow) | Official schedule with a 1,800 s budget and intermediate hand-ins, CPU export of the symmetric actor |
| [XMimic](https://github.com/nico-bohlinger/xmimic) | Published single-GPU bones1 schedule, upstream NPZ conversion and body features. The tilt-observation variant is outside this adapter |

The first milestone is full-library mastery. Training and evaluation use exactly the same [MimicNow selection](https://github.com/wangyenjen/MimicNow/blob/5b88138e0ceebb16f29b692da0d216090c216c86/tools/README.md) of BONES-SEED G1 motions. The benchmark makes no claims about unseen motions or hardware transfer. No H100 results ship with this repository.

## Two leaderboards

* **Speedrun** records the earliest saved checkpoint with zero nominal failures. Optional quality gates must all hold at the same checkpoint. A null time means no observed pass, or no configured quality target.
* **Fixed Budget** reports the last checkpoint observed within 1,800 seconds, ordered by nominal failures then local MPJPE. Its actual elapsed time is visible even when an upstream recipe ends early.
* **Pareto** retains fully covered checkpoints where no other entry matches or improves every objective and strictly improves at least one. Objectives are elapsed time, nominal local MPJPE and joint MAE, randomized failures, randomized MPJPE, saturation and target rate. Inspect the raw metrics before selecting a controller.

Scores are per run and seed. Repeat on seeds 0, 1 and 2 before drawing conclusions. Save cadence limits timing resolution. Quality thresholds remain open until baseline calibration. Smoke runs have a separate report scope and cannot enter the full boards.

## CPU protocol g1-v0.1

- Unitree G1 29-DoF with the pinned MimicNow MJCF, a flat plane, self-collisions, model-specific armatures, torque-limited implicit PD, 200 Hz physics and 50 Hz policy control. All methods receive the same motor model.
- Start at the reference pose and velocity, repeat the first observation for the 10-step history, and track 10 future targets. PartyMimic uses one additional pose to compute central differences. MimicNow reads the stored velocities. Each window is clamped within its clip.
- At every control step compare the post-step pelvis against the matching reference frame. Fail if absolute height error exceeds 0.25 m or absolute rotation matrix element Rzz error exceeds 0.8. The latter is dimensionless. The independent CPU run uses the original first frame without Newton's initial leg separation correction.
- Run nominal, fixed 20 ms command delay and a deterministic randomized profile. The last draws per-joint PD multipliers in [0.85, 1.15], friction in [0.4, 1.2] per clip and command delays of 5–20 ms per control step. The same clip ID always gets the same sequence across controllers.
- Report 14-body mean position error after removing pelvis translation and yaw, 29-joint MAE, horizontal pelvis drift, completion fraction, torque saturation fraction, RMS joint target rate and mean per-clip inference p99. Accuracy is over executed steps only. Always interpret it alongside failures and completion.
- The external clock starts at training process launch. Imports, data loading, compilation, screening and saves count. Offline data preparation, export and CPU replay are separate. Record the cache state consistently across comparable experiments.

## Credits

MimicPlayground builds on the ideas of [SuperMimic](https://github.com/HybridRobotics/supermimic) and the three upstream implementations linked above. Their code, robot assets, weights and [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) remain under their respective licenses. Keep motion files, names and per-motion results private.
