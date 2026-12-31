# MimicPlayground

**Training better humanoid controllers, faster.**

MimicPlayground is an open benchmark and research platform for large-scale humanoid motion tracking. Inspired by [SuperMimic](https://github.com/HybridRobotics/supermimic) and [its growing ecosystem](https://github.com/miao-org/awesome-supermimic), it measures how training time, data and robot design affect controller quality.

**[Interactive leaderboard](https://jason-wjs.github.io/MimicPlayground/)** · [Explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html) · [Research](benchmarks/README.md) · [Docs](docs/README.md) · [Add a tracker](docs/adapters.md)

## One H100 · 30 minutes · 129,514 motions

Train a Unitree G1 controller from scratch and replay its saved policies through ONNX in CPU MuJoCo.
[Speedrun](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/speed) asks when the first saved policy completes the library.
[Final quality](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/trade) measures tracking error and failures at the last eligible save.
Both use the same motions for training and evaluation. Physical deployment requires separate validation.

<picture>
  <source media="(max-width: 600px)" srcset="benchmarks/bones-mobile.svg">
  <img src="benchmarks/bones.svg" alt="BONES-129K final checkpoints by tracker. Bars compare median save time and nominal position error. The last three columns count failures by seed.">
</picture>

Bars show three-seed medians. Read error alongside failure counts because a failed motion contributes only the frames it ran.
Compare [Official recipes](benchmarks/official_g1_v1/) with the [30-minute budget](benchmarks/budget30_g1_v1/) or inspect the [Pareto frontier](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/pareto).

The [four-tracker snapshot](docs/initial-results.md#four-tracker-snapshot)
fixes the comparison populations and scores for this release.
[Results by question](benchmarks/README.md) links to the separate
scaling and research studies.

In a separate [five-method comparison](benchmarks/flashmimic_g1_v1/),
FlashMimic Sprint-88 had the lowest median nominal pose error on shared
successes (10.42 mm) and a median of 431 failed motions.
[MJWarp replay](benchmarks/mjwarp_g1/) preserved all 33 BONES rankings.
Individual outcomes changed, so CPU MuJoCo still decides coverage.

Across three XMimic Budget30 runs, the first policy to complete all
129,514 motions under nominal control took **87.70 seconds** of training
at the median, with a range of 61.11–112.98 seconds. By the last save,
mean local MPJPE had fallen another 16.4–17.2%. See the
[paired checkpoints](benchmarks/budget30_g1_v1/#what-did-xmimic-gain-after-full-coverage)
for the gains and regressions.

## What changes with 323,439 motions?

The [Full-323K comparison](benchmarks/full323k_official_g1_v1/) adds Motion Decode and 100STYLE to the entire BONES library. We tested the Official recipes of XMimic, MimicNow and PartyMimic with three seeds each. Every eligible save missed at least one motion.

We count failures on the full library and compare [tracking errors](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/full323k/official/comparison/robust) on the **317,227 motions** that all nine final policies finished in all three conditions. The [paired study](benchmarks/g1_library_pairs_v1/) measures how training on the larger library changed tracking on BONES.

## Start on CPU

After cloning, open `benchmarks/index.html` in a browser to explore results offline.
To verify the release or rebuild the explorer on Linux, install [uv](https://docs.astral.sh/uv/) and run these commands from the repository root.
No motion data, GPU or upstream repositories are needed for this step.

```bash
uv sync --locked --python 3.12
.venv/bin/mplay verify-results benchmarks
.venv/bin/mplay dashboard --benchmarks benchmarks --out runs/results.html
```

For simulation and adapter tests, fetch the pinned assets and check your environment.

```bash
bash tools/upstreams.sh
.venv/bin/mplay verify
.venv/bin/pytest -q
```

[Replay a public policy](docs/README.md#replay-a-public-policy) · [Train a controller](docs/running.md) · [Understand the metrics](docs/protocol.md) · [Publish results](docs/results.md)

## Scope and data

New G1 methods can use a [single Python adapter](examples/linear_adapter.py). Each method controls its own trainer, simulator and motion representation. Shared interfaces define the data, clock, controller inputs and outputs, motor model, scoring and reports.

Training data includes Motion Data by [Bones Studio](https://bones.studio/). The [BONES-SEED dataset](https://huggingface.co/datasets/bones-studio/seed) is subject to the BONES Motion Capture Dataset License Agreement. Keep data, names, weights and per-motion results private. Upstream code and assets remain under their respective licenses.
