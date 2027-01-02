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

Across three XMimic Budget30 runs, the first policy to complete all
129,514 motions under nominal control took **87.70 seconds** of training
at the median, with a range of 61.11–112.98 seconds. By the last save,
mean local MPJPE had fallen another 16.4–17.2%. See the
[paired checkpoints](benchmarks/budget30_g1_v1/#what-did-xmimic-gain-after-full-coverage)
for the gains and regressions.

## What does FlashMimic add?

In the [five-tracker study](https://jason-wjs.github.io/MimicPlayground/study.html),
FlashMimic Sprint-88 had the lowest median nominal pose error on shared
successes (**10.42 mm**). Its final policies failed on 251, 431 and 514
motions in CPU MuJoCo, a median of **431 failures**.
The [first 99% passes](benchmarks/flashmimic_g1_v1/#time-to-99-coverage)
took a median of 1,017.68 seconds. No save reached 99.9%, so the
full-coverage frontier stays the same.

<picture>
  <source media="(max-width: 600px)" srcset="benchmarks/flashmimic_g1_v1/delay-mobile.svg">
  <img src="benchmarks/flashmimic_g1_v1/delay.svg" alt="With 20 ms delay, median FlashMimic failures rose from 431 to 824 and local MPJPE rose from 10.42 to 14.96 mm. PartyMimic had the lowest delayed pose error at 11.33 mm.">
</picture>

Read each pair as nominal control followed by 20 ms of delay.
The [CPU study](benchmarks/flashmimic_g1_v1/) measures error on 118,262
motions completed across all five trackers, seeds and conditions.
[Comparing engines](benchmarks/mjwarp_g1/) narrows this to 117,593 shared
successes. Both studies count failures over all 129,514 motions.

MJWarp preserved all 33 Budget30 rankings by seed median across
11 metrics and three conditions on BONES. Individual pass decisions still changed.
Use GPU failures to [prioritize CPU checks](benchmarks/mjwarp_g1/#can-a-gpu-shortlist-rule-out-999-coverage).
CPU MuJoCo certifies coverage.

[Reproduce Sprint-88](docs/adapters.md#flashmimic-on-bones-129k) · [Run MJWarp](docs/running.md#experimental-mjwarp-replay)

## Can flat-ground trackers handle stairs?

We replayed five trackers on the same 256 BONES walking windows without a terrain map.
After 30 minutes of training, XMimic and MimicNow passed all 768 flat controls each.
Across eight slopes, stairways and platforms, XMimic passed **59.91%** of attempts
and MimicNow **61.87%**. The order varied by seed and training time.

The [blind terrain study](benchmarks/terrain_g1_dev_v1/) covers 45 saved policies and
149,760 CPU MuJoCo trials. This development sample has a separate
[protocol](docs/terrain.md) and leaves the flat leaderboard unchanged.

## What changes with 323,439 motions?

The [Full-323K comparison](benchmarks/full323k_official_g1_v1/) adds Motion Decode and 100STYLE to the entire BONES library. We tested the Official recipes of XMimic, MimicNow and PartyMimic with three seeds each. Every eligible save missed at least one motion.

We count failures on the full library and compare [tracking errors](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/full323k/official/comparison/robust) on the **317,227 motions** that all nine final policies finished in all three conditions. The [paired study](benchmarks/g1_library_pairs_v1/) measures how training on the larger library changed tracking on BONES.

A separate [Full-323K GPU study](benchmarks/mjwarp_g1/#how-do-the-two-recipes-compare-on-full-323k)
compares those nine policies with nine trained under Budget30. On ordered
MJWarp, Budget30 lowered median failures for all three trackers in every
condition. Individual seeds varied. PartyMimic seed 2 improved nominal
pose error by 0.24 mm on shared successes and failed 184 more motions.
The error comparison uses the 315,917 motions completed in all 54 GPU replays.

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

[Replay a public policy](docs/README.md#replay-a-public-policy) · [Train a controller](docs/running.md) · [Share a host](docs/sessions.md) · [Understand the metrics](docs/protocol.md) · [Publish results](docs/results.md)

## Scope and data

New G1 methods can use a [single Python adapter](examples/linear_adapter.py). Each method controls its own trainer, simulator and motion representation. Shared interfaces define the data, clock, controller inputs and outputs, motor model, scoring and reports.

Training data includes Motion Data by [Bones Studio](https://bones.studio/). The [BONES-SEED dataset](https://huggingface.co/datasets/bones-studio/seed) is subject to the BONES Motion Capture Dataset License Agreement. Keep data, names, weights and per-motion results private. Upstream code and assets remain under their respective licenses.
