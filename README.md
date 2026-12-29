# MimicPlayground

**Training better humanoid controllers, faster.**

Inspired by [SuperMimic](https://github.com/HybridRobotics/supermimic) and its growing ecosystem, MimicPlayground measures the trade-off between training time and controller quality in large-scale humanoid motion tracking.

**One H100 · 30 minutes · 129,514 motions**

How quickly can a single controller master the entire library? How well does it track at the deadline? Train each method from scratch in its own simulator, timestamp the saved policies and replay them through ONNX on the same CPU MuJoCo model.

| Method | Training adapter | Official stopping point |
|---|---|---|
| [PartyMimic](https://github.com/Roboparty/PartyMimic) | MJLab G1 MLP with a packed motion loader | 12,000 updates |
| [MimicNow](https://github.com/wangyenjen/MimicNow) | Headless Isaac Lab with Newton and MuJoCo-Warp | 900 s |
| [XMimic](https://github.com/nico-bohlinger/xmimic) | Single-GPU `bones1`, NablaEngine and the upstream actor bridge | 1,150 updates |

The first protocol uses full-joint references on a Unitree G1 with 29 actuated joints. Training and evaluation use the same [MimicNow selection](https://github.com/wangyenjen/MimicNow/blob/5b88138e0ceebb16f29b692da0d216090c216c86/configs/bones_seed_paper_129514_indices.txt) from BONES-SEED. Results measure fixed-library mastery in simulation. Generalization to unseen motions and physical deployment remain open questions.

## Start on CPU

Use Linux, Git, uv and Python 3.12. Run all commands from the checkout root. The evaluator needs neither CUDA nor PyTorch.

```bash
uv sync --locked --python 3.12
bash tools/upstreams.sh
.venv/bin/mplay verify
.venv/bin/pytest -q
```

To replay the public MimicNow controller on four synthetic motions, use a separate export environment. Only load trusted checkpoints and upstream code.

```bash
mkdir -p runs/v2
git -C external/MimicNow show HEAD:checkpoints/mimicnow_seed0.pt > runs/mn.pt
uv venv --python 3.12 .export
uv pip install --python .export/bin/python torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .export/bin/python onnx numpy mujoco==3.7.0
.export/bin/python tools/export.py mimicnow runs/mn.pt runs/v2/mimicnow.onnx
.venv/bin/mplay evaluate runs/v2/mimicnow.onnx --smoke --out runs/mn-smoke
```

The matching `.check.npz` file provides FP32 parity inputs and expected outputs. Every evaluation verifies scalar and batched inference before the first simulation step.

## Reading the results

[Three-seed results](benchmarks/official_g1_v1/) · [Offline report](benchmarks/official_g1_v1/comparison/report.html)

- **Speedrun** reports the earliest saved policy with zero nominal failures. A subset can rule out an earlier checkpoint. A full run is required to certify a pass. Unresolved times stay blank.
- **Fixed budget** uses the last durable save within 1,800 s, including initialization and any runtime compilation. The official recipes can finish early. Compare the separate `budget30` runs to study extended training.
- **Pareto frontier** retains non-dominated, fully covered checkpoints with complete three-profile evidence. Evaluate accuracy, drift, contact, delay and control smoothness together before recommending a controller.

[Run a benchmark](docs/running.md) · [Protocol and metrics](docs/protocol.md) · [Thresholds](configs/protocols/boneseed_g1_h100_v1.yaml)

## Scope and data

This is a personal research repository. Interfaces may change. For a new G1 method, add its training invocation, log fields and FP32 export adapter. Keep the CPU observations, motor model, scoring rules and reports shared.

Training data includes Motion Data by [Bones Studio](https://bones.studio/). The [BONES-SEED dataset](https://huggingface.co/datasets/bones-studio/seed) is subject to the BONES Motion Capture Dataset License Agreement. Keep data, names, weights and per-motion results private. Upstream code and assets remain under their respective licenses.
