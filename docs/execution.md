# Running experiments on a shared GPU host

Use the [environment and store preparation](running.md) for the selected trainer. Every job sees one GPU. Processes sharing a physical device also share one lock path on that host. Create the lock directory in a private, writable location. A lock coordinates cooperating launchers only. The runner rechecks device memory and rejects a busy GPU before starting a timed job.

```bash
umask 077
mkdir -p runs/locks
export CUDA_VISIBLE_DEVICES=2
.venv/bin/mplay train mimicnow --store "$FULL_STORE" --python "$MN" \
  --recipe official --seed 1 --out runs/full-mn-official-s1 --cache "$MN_CACHE" \
  --gpu-lock runs/locks/gpu2.lock --wait-seconds 2100 \
  --release-by "$RELEASE_ISO" --sample-gpu 3
```

Set `RELEASE_ISO` to the end of your reservation with an explicit offset, for example `2030-09-30T17:55:00+08:00`. All launchers must use the same physical device identifier and lock for a given card. Run the next preflight while the current job is training. The observer checks the data, writes the resolved command, waits for the lock and checks the remaining window again. The maximum observer duration plus 30 seconds of shutdown margin must fit before release. An expired reservation leaves a failed record. Run a new attempt in a fresh directory. For an infrastructure-enforced cutoff, also use the job limit of the host scheduler.

Only the interval from process launch through checkpoint durability counts toward the benchmark. `gpu_wait_s` reports admission time separately. `--sample-gpu N` writes utilization, allocated device MiB and power in watts to `gpu.csv` every N seconds. `run.json` includes the sampling interval, count, invalid rows, mean utilization including idle samples and maximum sampled MiB. Short peaks between samples can be higher. Use the training log to check the loader's own peak allocation.

## Isolated training studies

Use `--recipe study --duration 3600` for a one-hour wall clock limit. The study variant uses the extended recipe with a chosen observer duration. The final checkpoint may precede the limit. Use `--layout stream` with MimicNow, or `--layout stream-fp32` and `--layout compact-qd` with PartyMimic for memory ablations. Each invocation uses the complete selected store. Hold the training set, seed, hardware, cache state, budget and CPU replay selection constant. Duration and layout overrides are exclusive to this research recipe. All such records carry `timing_eligible=false`, including studies lasting exactly 1,800 seconds.

## Compare training studies

Use `--sample-gpu 3` during training. Score each selected save with
`mplay score-run --stage dev`, supplying the same store, XML and export
environment as for the corresponding ranked method. Multiple checkpoint
filenames can follow `--select`. The default is the last durable save.

For a one-hour experiment, find the most recent checkpoint that was durable
within 1,800 seconds of launching the **same** trainer. Replay that checkpoint
and the final save to measure the effect of training for longer.

```bash
early=$(python -c 'import json, sys
print([c["file"] for c in json.load(open(sys.argv[1])) if c["seconds"] <= 1800][-1])' \
  "$STUDY/checkpoints.json")
.venv/bin/mplay score-run "$STUDY" --stage dev --store "$STORE" --python "$EXPORT_PY" \
  --select "$early" --workers 4 --resume
.venv/bin/mplay score-run "$STUDY" --stage dev --store "$STORE" --python "$EXPORT_PY" \
  --workers 4 --resume
.venv/bin/mplay study "$STUDY" --before 1800 --store "$STORE" --out runs/long-study.json
```

Pass several runs with distinct seeds to compare the same recipe and
implementation. For the [six-hour NablaMimic recipe](nabla.md), the cuts
`--before 1800 10800 21600` refer to observer seconds including initialization.
Every cut needs a distinct save earlier than the final one. An early point
in a longer training schedule is a within-run comparison. It cannot replace
an independent Budget30 submission.

For PartyMimic precision studies use [paired runs](training-memory.md).
The command below requires a development replay of `ckpt_004000.pt` and of
the last save in **both** runs. Choose the update before examining quality.

```bash
.venv/bin/mplay study "$FP32" "$PACKED" --update 4000 \
  --store "$FULL_STORE" --out runs/velocity-study.json
```

For each seed, both layouts must use the same GPU, environment, training
arguments and clock limit. Keep compiler caches equally warm and alternate
the order across seeds. Paths to caches cannot prove that their contents
were identical. The report separates the exact update comparison from the
last checkpoint within the time budget. It records the loader's allocation
peak and the sampled whole-device high-water mark separately. A peak
between samples can be missed.

Every pair uses the exact development selection, ONNX export and solver
identity. The report counts motions lost and recovered in each profile.
Tracking errors use the intersection of successes. That intersection can
change across checkpoints and seeds. No trajectory IDs or machine paths
are needed to share the aggregate JSON. All studies remain outside the
ranked tables.

## Private, verified copies

```bash
.venv/bin/mplay archive runs/full-mn-official-s1 --to "$PERSISTENT/full-mn-official-s1"
.venv/bin/mplay archive "$PERSISTENT/full-mn-official-s1"
```

Use a completed local training run and a private destination outside it. The first command checks the timed saves in order, inventories top-level files and the entire `weights/` subtree, copies and reads back every byte, and renames the verified staging directory into place. A repeated invocation verifies the existing destination and refuses to overwrite a mismatch. Keep the reported manifest SHA-256 with your experiment ledger. CPU replay can add `eval/` to the durable copy without changing the training inventory. The archive excludes evaluation directories, external datasets, toolchains and caches. Preserve those separately where authorized. Keep these private artifacts out of public reports.
