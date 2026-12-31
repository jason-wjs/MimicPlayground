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

## Check utilization across a reservation

Sample **all** reserved GPUs from one host process. Keep sampling through
compilation, checkpoint writes and handovers, including idle time. Record
one row per device every 15 seconds in a private CSV with no header. The
fields are Unix seconds, device index, utilization in percent, used MiB
and watts. A single observation can be captured as follows.

```bash
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw \
  --format=csv,noheader,nounits | sed "s/^/$(date +%s), /" >> runs/reservation.csv
```

Supply the actual boundaries of the reservation to count missing coverage
at both ends. With no boundaries the first and last timestamps define the
interval. The output contains relative seconds and slots in argument order.

```bash
.venv/bin/python -m mimicplayground.gpu_window runs/reservation.csv --devices 0 1 2 3 \
  --start "$START_UNIX" --end "$END_UNIX" --period 15 --bucket 1800 \
  > runs/reservation-summary.json
```

`utilization_pct` weights each reading by the time until the next sample,
capped at one period plus one second. The fleet combines observed device
seconds across slots. Gaps count as `missing_s` and are excluded from all
means. Empty intervals have null means. `busy_pct` is the fraction of
observed time with at least 80% utilization. `resident_pct` measures how
often at least 1 GiB was allocated. A process can hold memory while waiting
for data or compiling. None of these measures proves exclusive ownership,
training progress or FLOP efficiency. Check the training ledger as well.

Add `--runs` followed by the private run directories to measure how much
of the reservation led to saved policies. For example, add
`--runs "$ROOT"/{mn,party,xm}-s{1,2,3}` for nine training runs. Use
the same host, physical device numbering and clock as the sampler.
Choose a single copy of each run. The tool rejects overlapping training
intervals on one card. Select the experiments to include before comparing
measurements. Keep allocation probes and debug runs separate.

For each supplied run, the audit checks the times and final weight
digest. It counts from launch through the last durable save by the
requested end, clipped to the reservation. This includes initialization
and compilation. It excludes time spent waiting for a lock, time after
the last save and failed attempts. An in-progress run without a save
contributes zero. If the cutoff precedes a completed run's final save,
the earlier selected weight must also match its digest.

For the six-hour NablaMimic study the trainer stops at 21,600 seconds.
The GPU ledger uses its external observer limit of 22,800 seconds, which
includes setup and file writes. A cutoff at 21,600 observer seconds can
therefore select an earlier save than the trainer's final one. The
official and Budget30 clocks retain their 1,800-second limit.

In each `training` block, `completed_s` and `ongoing_s` distinguish runs
finished by the cutoff from runs still in progress at that point.
`covered_pct` divides their sum by the entire reserved device time,
including sampling gaps. A run can span several windows, so use the
overall run counts. `unaccounted_s` includes any training omitted from
the supplied directories. It cannot be interpreted as idle time.
The GPU activity counters and these training intervals are independent.
Only relative times and counts are published.

Optional `--host` accepts a whitespace-separated log sampled on the same
clock with the following cgroup v2 counters in order.

```text
unix_s anon file shmem inactive_file usage_usec throttled_usec oom oom_kill high max
```

Use `memory.stat`, `cpu.stat` and `memory.events` for the three groups of
values after the timestamp. The report includes the actual host span,
CPU usage in equivalent cores, sampled peak anonymous bytes and increases
in OOM counters over that span. A counter reset invalidates the report.
This reservation log has a distinct format from each trainer's `gpu.csv`.

### Inspect the reservation alongside the scores

For a report with `--runs`, add `--reservation runs/reservation-summary.json`
to a dashboard build with individual inputs. The standard
`mplay dashboard --benchmarks benchmarks` build picks up
`benchmarks/compute_v1/reservation.json` when present. The builder checks
the field list, contiguous time ranges, per-slot totals, time-weighted
means and feasible counts. An internally consistent aggregate still
requires the private logs to audit which experiments contributed.

Open **Compute**, then choose a device slot or the entire fleet. The time
axis shows elapsed hours. Drag the slider or use the arrow keys to inspect
each interval. The table covers the whole reservation. The board energy
estimate in kWh is the time-weighted power in watts multiplied by observed
device seconds and divided by 3,600,000. It includes other activity on
those devices, excludes sampling gaps and does not estimate host, cooling
or per-method energy.

## Isolated training studies

Use `--recipe study --duration 3600` for a one-hour wall clock limit. The study variant uses the extended recipe with a chosen observer duration. The final checkpoint may precede the limit. Use `--layout stream` with MimicNow, or `--layout stream-fp32` and `--layout compact-qd` with PartyMimic for memory ablations. Each invocation uses the complete selected store. Hold the training set, seed, hardware, cache state, budget and CPU replay selection constant. Duration and layout overrides are exclusive to this research recipe. All such records carry `timing_eligible=false`, including studies lasting exactly 1,800 seconds.

### Match the compiler cache across two runs

For paired one-hour studies, use the same physical H100, trainer version,
starting cache and seed for both libraries. Alternate which library goes
first. Give each run its own writable copy. This prevents the second
trainer from inheriting code compiled by the first. Initialization and
remaining compilation still count toward the elapsed time.

The following commands prepare an initial cache once and copy it before
each run. Use trusted local caches generated by the same software stack.
The initial directory for MimicNow contains `cuda/` and `mn/`. PartyMimic
uses `cuda/`, `inductor/`, `triton/` and `warp/`. Other directories in
the source are ignored. Use a private, previously unused destination.

```bash
METHOD=mimicnow
FROZEN="$LOCAL_SSD/initial-$METHOD"
.venv/bin/python -m mimicplayground.study_cache "$EXISTING_CACHE" "$FROZEN" \
  --method "$METHOD"

# Repeat with a fresh RUN_ID for each trainer invocation.
ENV_ROOT="$LOCAL_SSD/start-$RUN_ID"
.venv/bin/python -m mimicplayground.study_cache "$FROZEN/cache" "$ENV_ROOT" \
  --method "$METHOD" --expect "$FROZEN/cache-start.json"
export XDG_CACHE_HOME="$ENV_ROOT/cache"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
```

For MimicNow, supply `--cache "$XDG_CACHE_HOME/mn" --layout stream`.
For PartyMimic, use `--layout stream-fp32`. Keep the same layout on the
two datasets. Train with `--recipe study --duration 3600 --sample-gpu 3`.
After training and before archiving, copy the starting record into
the run directory.

```bash
cp "$ENV_ROOT/cache-start.json" "$STUDY/cache-start.json"
.venv/bin/mplay archive "$STUDY" --to "$ARCHIVE"
```

The copy check covers relative names, directory structure, modes and
file contents. It rejects links and special files. The private archive
binds the starting record to the run. `study_cache.check_pair` compares
the two archived records. The comparison says nothing about host page
cache state, driver behavior or whether the trainer reused every copied
file. Keep cache files and fingerprints out of public results.

## Compare training studies

Use `--sample-gpu 3` during training. Score each selected save with
`mplay score-run --stage dev`, supplying the same store, XML and export
environment as for the corresponding ranked method. Multiple checkpoint
filenames can follow `--select`. The default is the last durable save.

### One-hour G1 studies

Run a fresh trainer for each library and seed. The order below balances
which library goes first across the six pairs. Each pair stays on one
physical H100. Reuse the initial compiler cache described above and
keep the two jobs of a pair consecutive.

| Method | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| MimicNow | Full then BONES | Full then BONES | BONES then Full |
| PartyMimic | BONES then Full | BONES then Full | Full then BONES |

For each run, select the last durable save at or before 900, 1,800,
2,700 and 3,600 observer seconds. Keep the actual save times. Use four
distinct checkpoints, including the final eligible save. Replay all
four on that library's development set. For a fixed method and library,
set `RUNS` to the three archived run directories in seed order.

```bash
.venv/bin/mplay learning-curve "${RUNS[@]}" --store "$STORE" \
  --before 900 1800 2700 3600 --out runs/quarter-hours.json
.venv/bin/mplay study "${RUNS[@]}" --store "$STORE" \
  --before 900 1800 2700 --out runs/until-last-save.json
```

The curve uses the motions all selected checkpoints completed. The
duration study pairs each earlier save with the final save of the same
seed. Within each condition, count newly completed motions and losses
alongside the change in error on shared successes. The two libraries
have different development samples. Use the same 296 held-out motions
on both final policies for the [cross-library comparison](../benchmarks/scaling_g1_v1/).

### Where MimicNow spends the hour

The [clock audit](../benchmarks/scaling_g1_v1/mimicnow_clock.json) tracks
each time MimicNow asks its world model to check every training clip.
The first screening uses the current policy. Later exams use a frozen
copy to select segments for further practice. The interval of 60 seconds
starts **after** an exam ends. A longer exam therefore reduces both the
number of exams and the time remaining for updates.

| Seed | Training set | Initial screening | Exams | Median exam | Total exam time | Updates saved |
|---:|---|---:|---:|---:|---:|---:|
| 1 | BONES | 18.6 s | 36 | 23.9 s | 862.2 s | 17,059 |
| 1 | Full | 86.4 s | 16 | 111.7 s | 1,787.8 s | 9,435 |
| 2 | BONES | 18.4 s | 36 | 23.6 s | 849.8 s | 17,323 |
| 2 | Full | 86.6 s | 16 | 111.5 s | 1,790.9 s | 9,516 |
| 3 | BONES | 18.5 s | 36 | 23.9 s | 862.5 s | 17,235 |
| 3 | Full | 86.5 s | 16 | 112.0 s | 1,791.4 s | 9,154 |

The logged exams took 23.6–24.0% of each hour on BONES and 49.7–49.8% on
Full, excluding the initial screening. The median rates over 50-update
logging intervals changed from 6.62 to 6.56 updates per second for seed 1,
6.68 to 6.65 for seed 2 and 6.70 to 6.57 for seed 3. The median can hide
occasional long pauses. Full produced 44.7–46.9% fewer saved updates.
Use the number of
saved updates and the [paired transfer results](../benchmarks/scaling_g1_v1/long3600.json)
to interpret the entire run. A training-time risk prediction is not a
CPU MuJoCo failure.

To rebuild the timeline, pass both private archives for each seed in
the [one-hour study](#one-hour-g1-studies). The builder verifies the
commands, saved policies, streaming loader, physical device pairing,
compiler cache and training log digests. It uses the trainer's logged
durations, rounded to 0.1 s, and completion times, rounded to a second.
The observer's save clock still determines all checkpoint selections.
The trainer also reports overlapping CPU phase times, which cannot be
added to obtain GPU compute time.

```bash
.venv/bin/python benchmarks/scaling_g1_v1/exam_time.py \
  "$MN_BONES_S1" "$MN_FULL_S1" "$MN_BONES_S2" "$MN_FULL_S2" "$MN_BONES_S3" "$MN_FULL_S3" \
  --out runs/mimicnow_clock.json
```

### Compare one earlier save with the final save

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
Choose the updates before examining quality. This example requires
development replays of `ckpt_002000.pt`, `ckpt_004000.pt` and the last
eligible save in **both** runs.

```bash
.venv/bin/mplay study "$FP32" "$PACKED" --update 2000 --update 4000 \
  --store "$FULL_STORE" --out runs/velocity-study.json
```

Pass all six directories to compare both layouts across three seeds.
Repeat `--update` in increasing order to include earlier comparisons.
The last fixed target remains in `fixed_update`, with any earlier ones in
`earlier_updates`. Each pair has just one `last_save` comparison, even
with several targets. The explorer groups repeats by exact update number.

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

## Inspect storage and queued readers

Use `storage status` to count files under explicit private roots. For example,
set `SCRATCH` to a local run directory, `PERSISTENT` to its archive tree and
`QUEUE` to the directory used by `mplay queue`. Repeat any flag for other
sessions. Each directory must exist. Use disjoint storage roots so a file
cannot be assigned to two storage roles.

```bash
.venv/bin/mplay storage status --scratch "$SCRATCH" --persistent "$PERSISTENT" --queue "$QUEUE"
.venv/bin/mplay storage why "$SCRATCH/weights" --scratch "$SCRATCH" --persistent "$PERSISTENT" --queue "$QUEUE"
```

Both commands are read-only. Keep the JSON private because it contains paths.
The scan reads directory entries and queue records. Check `queues_checked`
for the job counts in each queue. The scan avoids opening payloads and
inspects the immediate and resolved targets of symbolic links. It flags
unresolved links, archive links to scratch and destinations outside the
declared archive roots. Supply every relevant persistent
root before interpreting an outside link. The summary includes up to 20
examples. Use `why` to list the links and unfinished jobs referring to a file
or tree, including through aliases. Failed jobs may still be retried.

`logical_bytes` adds the length of every regular file entry. `allocated_bytes`
uses filesystem block counts and counts hard-linked files once per root.
Use `totals` for the deduplicated figure across roots. Neither figure predicts
how much free space a deletion would create. Directory metadata, symlink
storage, bind mounts and filesystem-level compression or sharing can affect
the space shown by the storage provider.

An empty reference list covers only the roots and queues you supplied.
A running process, another host or a future job can still need the file.
The scan takes no locks and can race with writers. Confirm live readers
and verify the corresponding [training](#audit-a-collection-without-copying-the-weights)
and [replay](#verify-a-cohort-of-replay-snapshots) archives separately
before managing any copies.

## Private, verified copies

```bash
.venv/bin/mplay archive runs/full-mn-official-s1 --to "$PERSISTENT/full-mn-official-s1"
.venv/bin/mplay archive "$PERSISTENT/full-mn-official-s1"
```

Use a completed local training run and a private destination outside it. The first command checks the timed saves in order, inventories top-level files and the entire `weights/` subtree, copies and reads back every byte, and renames the verified staging directory into place. A repeated invocation verifies the existing destination and refuses to overwrite a mismatch. Keep the reported manifest SHA-256 with your experiment ledger. CPU replay can add `eval/` to the durable copy without changing the training inventory. The archive excludes evaluation directories, external datasets, toolchains and caches. Preserve those separately where authorized. Keep these private artifacts out of public reports.

### Preserve the inputs to a CPU report

Use `archive-replay` on a trusted private experiment directory. The
default snapshot is self-contained for the selected run. It records
timed weights, the run and checkpoint ledgers, training metrics, available
training logs and configuration, and the exports and raw evidence for
each published replay stage. Unfinished journals, temporary directories,
external motion stores, nomination files and separate latency repetitions
remain outside this snapshot. Preserve those separately when needed.

```sh
snapshot="$PERSISTENT/replay-copy"
.venv/bin/mplay archive-replay "$RUN" --to "$snapshot"
# Keep the reported manifest_sha256 outside the snapshot.
.venv/bin/mplay archive-replay "$snapshot" --expect "$DIGEST"
```

When the weights or earlier evaluations already live on durable storage,
use an explicitly trusted root. The example below limits new file
content to 512 MiB plus a private manifest.

```sh
snapshot="$PERSISTENT/replay-view"
.venv/bin/mplay archive-replay "$RUN" --to "$snapshot" \
  --link-root "$PERSISTENT" --reuse "$PERSISTENT/previous-run" --max-copy-mib 512
.venv/bin/mplay archive-replay "$snapshot" --link-root "$PERSISTENT" --expect "$DIGEST"
```

This version depends on the existing files. Keep their absolute paths
stable and treat them as read-only. Only a byte-identical file below
the specified root can be linked. Each optional `--reuse` directory
uses the same relative filenames as the original run. A mismatched
candidate or a link back to a scratch disk outside that root forces
a copy. Set `--max-copy-mib 0` to allow links only. Verification reads
the files again, including linked targets. For an independent portable
copy, pass a verified view as the source of another snapshot without
`--link-root`.

Use the snapshot as the run argument to `mplay report`. The archive
checks bytes and the connection between each export and its weights.
Only the reporting step recomputes the scores. Finish scoring before
publishing a snapshot, or repeat into a fresh destination when new
stages become available. Keep the snapshot and manifest private.

### Verify a cohort of replay snapshots

Supply one snapshot per method and seed for one protocol and recipe.
The last eligible save of each run must include a complete final replay.
Keep seed 0 separate from the three formal seeds.

```sh
.venv/bin/mplay audit-replays "${snapshots[@]}" --link-root "$PERSISTENT" > runs/replays.json
.venv/bin/mplay audit-replays "${snapshots[@]}" --link-root "$PERSISTENT" --expect runs/replays.json
```

Omit `--link-root` for portable copies. The aggregate records file counts,
logical sizes and stage counts. Its inventory hash covers the private
manifests. Its second hash binds the last checkpoint and ONNX policy of
each run to the corresponding public dataset manifest. Check this second
hash independently from a checkout or an installed package.

```sh
.venv/bin/python - runs/replays.json "$REPORT/dataset_manifest.json" <<'PY'
import json, sys
from mimicplayground.replay_archive import policy_digest
receipt, manifest = [json.load(open(path)) for path in sys.argv[1:]]
assert policy_digest(manifest["runs"]) == receipt["policies_sha256"]
PY
```

This equality checks the identities of the final policies. An earlier
replay, latency repeat or coverage claim requires the underlying evidence
and the corresponding report checks.

Place the public aggregate at `comparison-replays.json` beside
`comparison.json`, or use `calibration-replays.json` for a calibration
cohort. `mplay verify-results` checks the counts and final policy digest
of each available inventory. Its `replay_snapshots` count covers only
runs with such a receipt. Rechecking the private file hashes requires
`audit-replays` on the original storage.

### Reproduce a published cohort from the private snapshots

Add `--reproduce` to recalculate the scores from the private measurements
and check every byte of the published cohort JSON and its JSON and CSV
tables. Supply the snapshots in the original report order. This order
resolves some ties and controls how Pareto points are listed. Use the
same scoring revision as the release. A nearby replay inventory, if
present, must match the snapshots too.

For a cohort with two guarded latency measurements per policy, prepare
parallel arrays of snapshot paths, primary timing directories and
repeat directories. Use the same verified reference store as the
original timing study.

```bash
timings=()
for i in "${!snapshots[@]}"; do
  timings+=(--latency-pair "${primary[i]}" "${repeat[i]}")
done
.venv/bin/mplay audit-replays "${snapshots[@]}" --link-root "$PERSISTENT" \
  --reproduce benchmarks/official_g1_v1/comparison.json \
  --latency-store "$BONES_STORE" "${timings[@]}"
```

Omit both latency options for a cohort that used one measurement in
each snapshot. The command builds a temporary report using the release's
baseline, quality gates and paired-condition setting. Any mismatch
stops the check. On success it prints the same inventory as a plain
audit. No new simulation or timing trial runs. This checks the scoring
calculation and the published values. It cannot establish how faithfully
the simulator represents the robot.

### Read each final replay once

For a paired G1 report covering several methods, `--final-readers 1`
loads and validates the final replays in sequence, retaining the
measurements as columns indexed by motion ID. Later comparisons reuse
those measurements. A larger argument allows concurrent readers.
Leave the option out to use the original report reader. Either path
checks the same motion evidence. The option leaves earlier checkpoint
checks, policy timings and simulation unchanged.

Use a positive limit with `report --out` and a baseline or
`--paired-conditions`, or with `audit-replays --reproduce`. Every
run needs a complete final replay. Use stable private inputs. If an
input changes during the read, check the snapshots before retrying.
The reader checks the CPU quota with a one-core reserve where possible.
The memory check allows for a 2 GiB reserve, space for
two copies of the retained columns and a per-worker allowance of
256 MiB plus 16 KiB per motion in the largest replay. A low memory
budget can reduce concurrency or stop the read.

To time the rebuild with the arrays above on Linux, use a fresh output
path in each trial. Zero selects the original reader in this timing
tool. It uses the published baseline and quality gates and checks the
cohort JSON plus all six companion files before saving a measurement.

```bash
for readers in 3 0 1; do
  .venv/bin/python -m tools.time_report "${snapshots[@]}" \
    --expect benchmarks/official_g1_v1/comparison.json \
    --latency-store "$BONES_STORE" "${timings[@]}" \
    --final-readers "$readers" --out "runs/official-readers-$readers.json"
done
```

See [the measured cost](../benchmarks/cpu_replay_v1/#how-long-does-a-report-take)
for the wall time, process CPU time and memory measurements.

### Check selected training histories in a mixed release

The BONES [development file](../benchmarks/g1_dev_v1/bones129k.json)
contains calibration and formal runs for both recipes. To check the
Official comparison, supply the same twelve snapshots as above and
the original GPU sample log. This reads the snapshots and compares
all fields of the selected records, including earlier coverage, subset
costs, GPU samples where present and the final 512-motion replay.

```bash
.venv/bin/mplay diagnostics "${snapshots[@]}" --store "$BONES_STORE" \
  --gpu-log "$GPU_LOG" --gpu-period 15 --coverage-from "${snapshots[@]}" \
  --coverage-costs --expect benchmarks/g1_dev_v1/bones129k.json
```

Use the same measurement options as the original release. A missing
field, duplicate run key or mismatched split fails the check. JSON
formatting, key order and run order do not affect the comparison.
`matched_runs` counts the records checked, while `published_runs` counts
the entire file. A check of twelve records out of 32 leaves twenty
unchecked. No diagnostic file is written in this mode.

### Audit a collection without copying the weights

For runs already on durable storage, supply one copy of each completed
run. Save the report **outside** the run directories. The order of the
arguments can change between audits.

```bash
roots=("$PERSISTENT"/full-mn-official-s{1,2,3})
.venv/bin/mplay audit-training "${roots[@]}" > runs/inventory.json
.venv/bin/mplay audit-training "${roots[@]}" --expect runs/inventory.json
```

The command reads the same files as `archive`, verifies every timed
checkpoint against its training ledger, and checks the complete inventory
against `training-archive.json` where available. It rejects a duplicate
`run.json` fingerprint. `runs_with_config` counts runs containing
`weights/args.json` or `weights/config.json`. Live replay files under
`eval/` stay out of the digest.

The aggregate combines the sorted fingerprints of the individual
inventories. It contains no run paths or weights. For directly written
runs without an earlier index, the first audit establishes the reference
for logs and configuration files. Use `--expect` to detect subsequent
changes, including a missing run or a changed log with the same length.
