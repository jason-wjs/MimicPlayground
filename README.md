# MimicPlayground

**Training better humanoid controllers, faster.**

MimicPlayground is an open benchmark and research platform for large-scale humanoid motion tracking. Inspired by [SuperMimic](https://github.com/HybridRobotics/supermimic) and [its growing ecosystem](https://github.com/miao-org/awesome-supermimic), it measures how training time, data and robot design affect controller quality.

[Interactive leaderboard](benchmarks/index.html) · [BONES Official](benchmarks/official_g1_v1/) · [BONES Budget30](benchmarks/budget30_g1_v1/) · [Motion scaling](benchmarks/scaling_g1_v1/) · [Add a tracker](docs/adapters.md) · [Run experiments](docs/running.md)

<picture>
  <source media="(max-width: 600px)" srcset="benchmarks/bones-mobile.svg">
  <img src="benchmarks/bones.svg" alt="BONES-129K final checkpoints by tracker. Bars compare median save time and nominal position error. The last three columns count failures by seed.">
</picture>

Each bar shows the median of three formal seeds. Local MPJPE averages
all nominal motions, including the executed portion of a failed motion.
The two recipes cover 24 final policies. See the underlying [Official](benchmarks/official_g1_v1/comparison/fixed_budget.csv)
and [Budget30](benchmarks/budget30_g1_v1/comparison/fixed_budget.csv) tables.
For errors on exactly the same successful motions within each recipe,
use the [Official comparison](benchmarks/official_g1_v1/#three-seed-results)
or [Budget30 comparison](benchmarks/budget30_g1_v1/).

The [four-tracker snapshot](docs/initial-results.md#four-tracker-snapshot)
fixes the comparison populations and scores for this release.
[Results by question](benchmarks/README.md) links to the separate
scaling and research studies.

Two experiments extend this snapshot. The [FlashMimic study](benchmarks/flashmimic_g1_v1/)
tests off-policy training on one H100. The [MJWarp study](benchmarks/mjwarp_g1/)
checks how often GPU replay changes a CPU pass or failure for the same ONNX controller.

Across three XMimic Budget30 runs, the first policy to complete all
129,514 motions under nominal control took **87.70 seconds** of training
at the median, with a range of 61.11–112.98 seconds. By the last save,
mean local MPJPE had fallen another 16.4–17.2%. See the
[paired checkpoints](benchmarks/budget30_g1_v1/#what-did-xmimic-gain-after-full-coverage)
for the gains and regressions.

Open the [leaderboard](benchmarks/index.html) locally in a browser. It works offline. Start with the [Official speedrun](benchmarks/index.html#board/bones129k/official/comparison/speed), the [Budget30 Pareto frontier](benchmarks/index.html#board/bones129k/budget30/comparison/pareto) or [robustness under delay and dynamics changes](benchmarks/index.html#board/bones129k/budget30/comparison/robust). The [development results](docs/results.md) show how checkpoints perform on fixed 512-clip samples while full replays run. The [training studies](benchmarks/g1_studies_v1/) track motions recovered or lost with more training.

## One H100 · 30 minutes · 129,514 motions

How quickly can a single controller master the entire library? How well does it track at the deadline? Train each method from scratch in its own simulator, timestamp the saved policies and replay them through ONNX on the same CPU MuJoCo model.

| Method | Training adapter | Official stopping point |
|---|---|---|
| [PartyMimic](https://github.com/Roboparty/PartyMimic) | MJLab G1 MLP with a packed motion loader | 12,000 updates |
| [MimicNow](https://github.com/wangyenjen/MimicNow) | Headless Isaac Lab with Newton and MuJoCo-Warp | 900 s |
| [XMimic](https://github.com/nico-bohlinger/xmimic) | Single-GPU `bones1`, NablaEngine and the upstream actor bridge | 1,150 updates |
| [NablaMimic](docs/nabla.md) | Differentiable physics with eight active motion shards | Upstream schedule capped at 1,800 s |

The minimum ranked dataset is the complete [MimicNow selection](https://github.com/wangyenjen/MimicNow/blob/5b88138e0ceebb16f29b692da0d216090c216c86/configs/bones_seed_paper_129514_indices.txt) from BONES-SEED. The G1 protocols use full-joint references, 29 actuated joints, a 50 Hz controller and CPU MuJoCo. Training and evaluation on the same motions measure mastery of a fixed library. Performance on a physical robot requires separate validation.

| Dataset | Clips | What it measures |
|---|---:|---|
| [BONES-129K](docs/protocol.md) | 129,514 | Training time and fixed-library coverage over 262.24 control hours |
| [Full-323K](docs/full323k.md) | 323,439 | G1 scaling over 1,201.02 control hours including Motion Decode and 100STYLE |
| [Paired-304K](docs/paired304k.md) | 303,789 per robot | Matched source intervals retargeted to Unitree G1, Unitree H2 and AgiBot A3 |
| [Held-out](benchmarks/scaling_g1_v1/) | 296 | Transfer to unseen recordings, reported separately from library coverage |

The [cross-robot study](docs/paired304k.md#what-changes-when-playback-duration-is-held-fixed) trains a separate policy for each robot. Compare the same 296 held-out intervals at the retargeted duration and again at G1 duration. The [explorer](benchmarks/index.html#morph) shows which outcomes changed.

The [GPU runner](docs/execution.md) records saved checkpoints and training costs. The [CPU queue](docs/queue.md) verifies and resumes replay batches independently. [Replay measurements](benchmarks/cpu_replay_v1/) compare CPU throughput and check per-motion agreement. The [research recipes](docs/research.md) preserve the published baselines. See also [memory layouts](docs/training-memory.md) and [robot definitions](src/mimicplayground/robots.py).

The [four-H100 audit](benchmarks/compute_v1/) accounts for 68.69 GPU hours across 126 runs. Inspect training time alongside GPU activity and host memory in [Compute](benchmarks/index.html#compute). The [training inventory](benchmarks/compute_v1/#which-training-artifacts-are-still-available) also covers 18 earlier runs and verifies 5,530 timed saves.

## Start on CPU

Use Linux, Git, uv and Python 3.12. Run all commands from the checkout root. The evaluator needs neither CUDA nor PyTorch.

```bash
uv sync --locked --python 3.12
bash tools/upstreams.sh
.venv/bin/mplay verify
.venv/bin/pytest -q
```

After `uv sync`, [check the published results](docs/results.md#verify-a-release-offline)
and rebuild the offline leaderboard directly from the aggregates.
Both commands work without the upstream repositories or motion data.

```bash
.venv/bin/mplay verify-results benchmarks
.venv/bin/mplay dashboard --benchmarks benchmarks --out runs/results.html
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

Use the [offline controller](docs/adapters.md#run-a-saved-policy-in-another-simulator) to connect a G1 policy to a different simulator. The command below checks its observations, actions and joint targets against the benchmark's scalar CPU MuJoCo loop.

```bash
.venv/bin/mplay check-controller runs/v2/mimicnow.onnx --smoke
```

The [adapter tutorial](docs/adapters.md) exercises training, export, replay and reporting on synthetic data with NumPy and ONNX. Use it to test a new integration before reserving a GPU. After training on a complete library, [`mplay benchmark`](docs/running.md#benchmark-one-completed-run) exports the final policy, measures single-core latency, replays all three conditions and builds an offline leaderboard in one command.

## Reading the results

- **Speedrun** reports the earliest saved policy with zero nominal failures. A subset can rule out an earlier checkpoint. A full run is required to certify a pass. For unresolved times, [inspect the first save that still needs evidence](docs/results.md#inspect-earlier-saves).
- **Fixed budget** uses the last durable save within 1,800 s, including initialization and any runtime compilation. The official recipes can finish early. The [Budget30 track](benchmarks/budget30_g1_v1/) studies extended training. [Paired replays](benchmarks/g1_recipe_pairs_v1/) show which motions improve or regress.
- **Pareto frontier** retains non-dominated, fully covered checkpoints with complete three-profile evidence. Select a save and open **Why this result?** to inspect all seven criteria. See the [early passes](benchmarks/official_g1_v1/#earlier-passes-on-the-frontier) to compare earlier and later policies from the same training run.
- **Robustness** measures changes under 20 ms command delay and randomized gains, ground friction and command delay.
- **Scaling** compares matched training seeds on the same held-out motions. Both data composition and total duration change when moving to Full-323K.

One from-scratch run can earn a checkpoint result after complete replay and latency checks. Seed 0 is calibration. Formal method comparisons pair seeds 1, 2 and 3. Keep official stopping rules, the extended `budget30` recipes and exploratory studies separate. Subsets and incomplete jobs cannot certify full coverage.

Under **Robustness**, [choose either method as the candidate](docs/results.md#check-a-recommendation-in-either-direction)
to see which gains repeat and which checks fail. The [BONES Budget30 comparison](benchmarks/budget30_g1_v1/#does-xmimic-qualify-against-mimicnow)
shows why a recommendation can coexist with a latency trade-off.

To find a method that consistently fits your time and error limits,
open **Checkpoint limits** in the [leaderboard](benchmarks/index.html)
and select **Require all three seeds to meet the limits**. The
[walkthrough](docs/results.md#rebuild-the-published-explorer) shows how
to distinguish a missing result from a missed target.

[Run a benchmark](docs/running.md) · [Protocol and metrics](docs/protocol.md) · [Publish results](docs/results.md) · [Thresholds](configs/protocols/boneseed_g1_h100_v1.yaml)

When adding a tracker, [check the expanded leaderboard](docs/results.md#check-an-expanded-leaderboard)
against the previous release. A new policy can change which motions
all trackers finish, even when existing full-library results stay fixed.

## Scope and data

New G1 methods can use a [single Python adapter](examples/linear_adapter.py). Each method controls its own trainer, simulator and motion representation. Shared interfaces define the data, clock, controller inputs and outputs, motor model, scoring and reports.

Training data includes Motion Data by [Bones Studio](https://bones.studio/). The [BONES-SEED dataset](https://huggingface.co/datasets/bones-studio/seed) is subject to the BONES Motion Capture Dataset License Agreement. Keep data, names, weights and per-motion results private. Upstream code and assets remain under their respective licenses.
