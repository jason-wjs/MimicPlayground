# Use MimicPlayground

| Goal | Start here |
| --- | --- |
| Choose a controller | [Leaderboard](https://jason-wjs.github.io/MimicPlayground/) · [Results by question](../benchmarks/README.md) |
| Compare five trackers | [CPU and GPU results](https://jason-wjs.github.io/MimicPlayground/study.html) · [FlashMimic](../benchmarks/flashmimic_g1_v1/) · [Reproduce MJWarp](running.md#experimental-mjwarp-replay) |
| Understand the scores | [Protocol](protocol.md) · [Read the charts](#reading-the-results) |
| Test a flat policy on stairs or ramps | [Five-tracker results](../benchmarks/terrain_g1_dev_v1/) · [Blind terrain transfer](terrain.md) · [Contact and pass criteria](terrain.md#from-contacts-to-a-pass) |
| Try the evaluator | [CPU setup](../README.md#start-on-cpu) · [Replay a public policy](#replay-a-public-policy) |
| Train on one H100 | [Reproduce a run](running.md) · [GPU runner](execution.md) · [CPU replay queue](queue.md) · [Shared storage and replay](sessions.md) |
| Benchmark a new method | [Adapter tutorial](adapters.md) · [Publish results](results.md) |
| Study scaling | [Full-323K](full323k.md) · [Nine final policies](../benchmarks/full323k_official_g1_v1/) · [Cross-robot transfer](paired304k.md) · [Research recipes](research.md) |

## Replay a public policy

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

Use the [offline controller](adapters.md#run-a-saved-policy-in-another-simulator) to connect a G1 policy to a different simulator. The command below checks its observations, actions and joint targets against the benchmark's scalar CPU MuJoCo loop.

```bash
.venv/bin/mplay check-controller runs/v2/mimicnow.onnx --smoke
```

The [adapter tutorial](adapters.md) exercises training, export, replay and reporting on synthetic data with NumPy and ONNX. Use it to test a new integration before reserving a GPU. After training on a complete library, [`mplay benchmark`](running.md#benchmark-one-completed-run) exports the final policy, measures single-core latency, replays all three conditions and builds an offline leaderboard in one command.

## Reading the results

- **Speedrun** reports the earliest saved policy with zero nominal failures. A subset can rule out an earlier checkpoint. A full run is required to certify a pass. For unresolved times, [inspect the first save that still needs evidence](results.md#inspect-earlier-saves).
- **Fixed budget** uses the last durable save within 1,800 s, including initialization and any runtime compilation. The official recipes can finish early. The [Budget30 track](../benchmarks/budget30_g1_v1/) studies extended training. [Paired replays](../benchmarks/g1_recipe_pairs_v1/) show which motions improve or regress.
- **Pareto frontier** retains non-dominated, fully covered checkpoints with complete three-profile evidence. Select a save and open **Why this result?** to inspect all seven criteria. See the [early passes](../benchmarks/official_g1_v1/#earlier-passes-on-the-frontier) to compare earlier and later policies from the same training run.
- **Robustness** measures changes under 20 ms command delay and randomized gains, ground friction and command delay.
- **Scaling** compares matched training seeds on the same held-out motions. Both data composition and total duration change when moving to Full-323K.

One from-scratch run can earn a checkpoint result after complete replay and latency checks. Seed 0 is calibration. Formal method comparisons pair seeds 1, 2 and 3. Keep official stopping rules, the extended `budget30` recipes and exploratory studies separate. Subsets and incomplete jobs cannot certify full coverage.

Under **Robustness**, [choose either method as the candidate](results.md#check-a-recommendation-in-either-direction)
to see which gains repeat and which checks fail. The [BONES Budget30 comparison](../benchmarks/budget30_g1_v1/#does-xmimic-qualify-against-mimicnow)
shows why a recommendation can coexist with a latency trade-off.

To find a method that consistently fits your time and error limits,
open **Checkpoint limits** in the [leaderboard](https://jason-wjs.github.io/MimicPlayground/explorer.html)
and select **Require all three seeds to meet the limits**. The
[walkthrough](results.md#rebuild-the-published-explorer) shows how
to distinguish a missing result from a missed target.

[Run a benchmark](running.md) · [Protocol and metrics](protocol.md) · [Publish results](results.md) · [Thresholds](../configs/protocols/boneseed_g1_h100_v1.yaml)

When adding a tracker, [check the expanded leaderboard](results.md#check-an-expanded-leaderboard)
against the previous release. A new policy can change which motions
all trackers finish, even when existing full-library results stay fixed.

## Methods and datasets

| Method | Training adapter | Stopping point |
|---|---|---|
| [PartyMimic](https://github.com/Roboparty/PartyMimic) | MJLab G1 MLP with a packed motion loader | 12,000 updates |
| [MimicNow](https://github.com/wangyenjen/MimicNow) | Headless Isaac Lab with Newton and MuJoCo-Warp | 900 s |
| [XMimic](https://github.com/nico-bohlinger/xmimic) | Single-GPU `bones1`, NablaEngine and the upstream actor bridge | 1,150 updates |
| [NablaMimic](nabla.md) | Differentiable physics with eight active motion shards | Upstream schedule capped at 1,800 s |
| [FlashMimic](adapters.md#flashmimic-on-bones-129k) | Sprint-88 off-policy training with EMA exports | Budget30 study only, 1,800 s |

The minimum ranked dataset is the complete [MimicNow selection](https://github.com/wangyenjen/MimicNow/blob/5b88138e0ceebb16f29b692da0d216090c216c86/configs/bones_seed_paper_129514_indices.txt) from BONES-SEED. The G1 protocols use full-joint references, 29 actuated joints, a 50 Hz controller and CPU MuJoCo. Training and evaluation on the same motions measure mastery of a fixed library. Performance on a physical robot requires separate validation.

| Dataset | Clips | What it measures |
|---|---:|---|
| [BONES-129K](protocol.md) | 129,514 | Training time and fixed-library coverage over 262.24 control hours |
| [Full-323K](full323k.md) | 323,439 | G1 scaling over 1,201.02 control hours including Motion Decode and 100STYLE |
| [Paired-304K](paired304k.md) | 303,789 per robot | Matched source intervals retargeted to Unitree G1, Unitree H2 and AgiBot A3 |
| [Held-out](../benchmarks/scaling_g1_v1/) | 296 | Transfer to unseen recordings, reported separately from library coverage |

The [cross-robot study](paired304k.md#what-changes-when-playback-duration-is-held-fixed) trains a separate policy for each robot. Compare the same 296 held-out intervals at the retargeted duration and again at G1 duration. The [explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#morph) shows which outcomes changed.

The [GPU runner](execution.md) records saved checkpoints and training costs. The [CPU queue](queue.md) verifies and resumes replay batches independently. [Replay measurements](../benchmarks/cpu_replay_v1/) compare CPU throughput and check per-motion agreement. The [research recipes](research.md) preserve the published baselines. See also [memory layouts](training-memory.md) and [robot definitions](../src/mimicplayground/robots.py).

The [four-H100 audit](../benchmarks/compute_v1/) accounts for 68.69 GPU hours across 126 runs. Inspect training time alongside GPU activity and host memory in [Compute](https://jason-wjs.github.io/MimicPlayground/explorer.html#compute). The [training inventory](../benchmarks/compute_v1/#which-training-artifacts-are-still-available) also covers 18 earlier runs and verifies 5,530 timed saves.
