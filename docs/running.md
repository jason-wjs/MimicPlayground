# Running MimicPlayground

Run the commands below from the repository root. Use Linux, Git, uv and Python 3.12. Use an unused run name for each launch. Keep the benchmark environment and each upstream trainer in separate virtual environments.

```bash
uv sync --locked
bash tools/upstreams.sh all
.venv/bin/mplay verify
mkdir -p runs
```

The first verification only checks the official index. Fetching the pinned checkouts and running synthetic tests requires no BONES-SEED access. To check an existing installation, pass its repository root via `train --repo` and the matching Python executable via `--python`. Use the pinned revisions in `tools/upstreams.sh` for comparable results.

## Local GPU smoke test

Set up the baseline and run three iterations on four synthetic motions. A cold PyTorch compile can take several minutes. This checks the training process, checkpoint observer, ONNX export, CPU replay, and report even when the policy fails to track.

```bash
(cd external/PartyMimic && uv sync --frozen && uv pip install onnx)
PARTY=$PWD/external/PartyMimic/.venv/bin/python
.venv/bin/mplay train partymimic --smoke --python "$PARTY" --out runs/pipeline
.venv/bin/mplay score-run runs/pipeline --smoke --python "$PARTY" --workers 2
.venv/bin/mplay report --smoke runs/pipeline > runs/pipeline/report.json
```

For a trained controller, reuse the public G1 MLP from the baseline.

```bash
git -C external/PartyMimic show HEAD:checkpoints/g1_mlp.pt > runs/g1_mlp.pt
"$PARTY" tools/export.py partymimic runs/g1_mlp.pt runs/party.onnx
.venv/bin/mplay evaluate runs/party.onnx --smoke --out runs/party-check --workers 2
```

The [README](../README.md) has the corresponding MimicNow instructions and CPU export environment. To exercise the XMimic bridge with random weights after that setup, run `.export/bin/python tests/xmimic_fixture.py`, then `.export/bin/python tools/export.py xmimic runs/synthetic-xmimic.npz runs/synthetic-xmimic.onnx`. The fixture is only a conversion test.

## Prepare the fixed library once

Obtain access under the [BONES-SEED license](https://huggingface.co/datasets/bones-studio/seed) and use the cluster's Hugging Face credential mechanism. Keep the data and per-clip results on private storage. The G1 archive takes about 23.5 GB and the 50 Hz motion array takes another 14.4 GB. Reserve additional space for metadata, compiled kernels, XMimic caches and run outputs.

The pinned MimicNow setup requires CUDA 13 compatible drivers, a C compiler and Python development headers. Skip the download if the pinned archive and metadata are already available.

```bash
(cd external/MimicNow && bash tools/setup_env.sh)
MN=$PWD/external/MimicNow/.venv/bin/python
STORE=$PWD/data/g1_50hz
"$MN" external/MimicNow/tools/download_bones_seed.py --output-dir "$PWD/data/raw"
WORKERS=8 bash tools/prepare.sh data/raw "$STORE"
.venv/bin/mplay verify --store "$STORE"
```

The raw directory must contain `g1.tar.gz` and `metadata/seed_metadata_v004.parquet`. The preparation script uses the MimicNow paper indices, builds the curriculum and runs XMimic's independent mask verification. It expects 129,514 clips and 47,333,530 frames. The same library serves training and evaluation. Retain the store and its checksum unchanged across methods and seeds.

For XMimic, prepare its native libraries and compact cache once. Source the environment again in each new XMimic training shell. The upstream script installs its toolchain under `$XM_FAST` or `~/.xm_fast`.

```bash
source external/xmimic/tools/fast_env.sh
XM_PREFIX=$("$PY_TRAIN" -c 'import sys; print(sys.prefix)')
(cd external/xmimic && bash native/build_xmk.sh "$XM_PREFIX")
"$PY_TRAIN" external/xmimic/tools/pack_bones.py "$STORE"
```

## Train on one H100 80 GB

Run each command in its own single-GPU allocation, restoring the paths above in that shell. Respect the scheduler's `CUDA_VISIBLE_DEVICES`. Record the node, driver and compiler cache state with each experiment. Compare cold starts together or warm starts together. For a warm MimicNow run with outputs under `runs/`, its optional cache command is `(cd external/MimicNow && .venv/bin/python scripts/warm_cache.py --cache-dir ../../runs/mn_cache)`.

```bash
.venv/bin/mplay train partymimic --python "$PARTY" --store "$STORE" --seed 0 --out runs/party-s0
.venv/bin/mplay train mimicnow --python "$MN" --store "$STORE" --seed 0 --out runs/mn-s0
.venv/bin/mplay train xmimic --python "$PY_TRAIN" --store "$STORE" --seed 0 --out runs/xm-s0
```

The external timer begins immediately before process launch, after hardware and store verification. It polls for published checkpoints every 50 ms and stops the training process group at the 1,800 s limit. Only observed, fully published policy checkpoints count. A run needs at least one such checkpoint. Inspect `run.json`, `train.log`, `checkpoints.json` and `weights/` before scoring. The trainer's internal time can differ from the external time.

PartyMimic requests timed saves every 30 seconds. MimicNow requests hand-ins at selected elapsed times plus its final save. XMimic uses the single-GPU bones1 recipe with 1,150 iterations and saves every 50 iterations. A run that finishes early keeps its last observed policy. An early finish does not measure what an extended recipe could achieve.

## Score on CPU

Release the training allocation first. Use the PartyMimic Python environment for its export and the README's CPU export environment for the other methods. Each CPU worker loads one ONNX Runtime session and one MuJoCo model and memory-maps the store.

Start by checking a small sample with a previously exported policy. This produces a subset result that cannot enter the leaderboards.

```bash
.venv/bin/mplay evaluate runs/mimicnow.onnx --store "$STORE" --limit 32 --workers 4 --out runs/subset
```

A full checkpoint requires 388,542 rollouts across three profiles. Budget CPU time separately and set the worker count to match the allocation. Repeating a score command resumes at the first unfinished checkpoint. A partial replay of that checkpoint starts over.

```bash
EXPORT=$PWD/.export/bin/python
.venv/bin/mplay score-run runs/party-s0 --python "$PARTY" --store "$STORE" --workers 16
.venv/bin/mplay score-run runs/mn-s0 --python "$EXPORT" --store "$STORE" --workers 16
.venv/bin/mplay score-run runs/xm-s0 --python "$EXPORT" --store "$STORE" --workers 16
.venv/bin/mplay report runs/party-s0 runs/mn-s0 runs/xm-s0 > runs/report.json
```

Each checkpoint has an `eval/<filename>/result.json` with the timing and digest, plus the exported policy, parity fixture and `replay/` details. The report requires scores for every timed checkpoint. Use `report --gates gates.json` for an optional time-to-quality target. Supply a nonempty JSON object of upper bounds on any of `mpjpe_mm`, `joint_deg`, `dr_failed`, `dr_mpjpe_mm`, `saturation` and `rate`. The last two are randomized-profile torque saturation fraction and RMS target rate in rad/s. Freeze thresholds before comparing methods. Always retain nominal coverage, raw quality metrics and actual times.
