# Resumable CPU replay

See [sharing a host](sessions.md) for cross-queue reuse, disk reservations and training priority.

Use the same checkout, XML, store, ONNX export and simulator versions for all attempts. Both the replay command and the queue keep the original 50 Hz controller and four 5 ms MuJoCo steps. Subsets only diagnose behavior or disprove a threshold. A full three-profile replay and separate pinned latency trace are required for a leaderboard entry.

For one completed run, [`mplay benchmark`](running.md#benchmark-one-completed-run)
combines guarded latency, full replay and publication. The commands
below let you schedule those stages separately.

## Run directly

```bash
.venv/bin/mplay score-run "$RUN" --python "$EXPORT_PY" --store "$STORE" \
  --stage final --workers 32 --batch 96 --resume
```

Reissue the command after an interruption. The worker count can change. The first attempt fixes the batching, since changing which rows run together can affect floating-point inference. The identity binds the policy, parity fixture, XML, ordered selection, initial-state correction, replay code and simulator versions. The private sibling directory `.final.partial` contains the input manifest, progress and one checksummed part per completed batch. A truncated batch is recomputed. Changed inputs require a new output location.

Only a complete replay is published by directory rename. The published directory contains the usual `summary.json` and `clips.jsonl`. The summary records the number of attempts and reused clips. Active seconds across recovered attempts exclude downtime and are a lower bound after an abrupt exit. They never enter the training clock. The queue and all partial results belong on private storage.

### Do the same motions give the same answers in different batches?

After the final replay finishes, compare it with the 512-motion
development check of the same policy. To check several runs together,
list them after `check-subset`. Use one library and evaluator throughout.
This command reads saved CPU results and needs no new simulation.

```bash
.venv/bin/mplay check-subset "$RUN" --store "$STORE" --out runs/dev-check.json
```

By default this compares `dev` and `final` at the last eligible save.
For an earlier save, pass the exact ledger filename with `--checkpoint`.
Use `--reference nominal` when only a full nominal replay is available.
Choose `--subset quick`, `screen`, `tail`, `witness` or the exact
`witness-<digest>` directory name to check a different selection.
Only conditions present in both replays enter the comparison.

The command verifies each weight, export and selection, recomputes the
aggregates and checks the planned duration of every rollout. A different
batch size or membership is allowed. If either replay lacks a NumPy
version, evaluator fingerprint or parity fixture hash, the record lists
the missing fields. Conflicting values stop the comparison.

Read `subset_only` and `full_only` as failures in just one replay among
the **same** motions. Failures on motions absent from the subset have
their own `outside_failed` count. The `changed` count includes any
difference between the decoded measurements. Check `step_changes` and
the largest absolute changes in local MPJPE and horizontal root drift
to judge the size of a discrepancy. This diagnostic never changes
scores or allows a subset to certify a pass.

### Did a larger screen change the outcomes of the original motions?

When a second frozen list contains every motion from a smaller one,
check the repeated rollouts before interpreting the new failures.
Run this from a checkout with the original private nomination files
and the same robot XML. The check needs no new simulation.

```sh
.venv/bin/python tools/witness_pairs.py "$RUN1" "$RUN2" "$RUN3" \
  --store "$STORE" --xml "$XML" --smaller "$FIRST_LIST" --larger "$SECOND_LIST" \
  > runs/witness-pairs.json
```

The script verifies strict inclusion and finds both lists by file
digest. Each pair uses the same timed checkpoint and export. It checks
both summaries against the underlying trajectories and matches motions
by ID. The one-based `save` number refers to the training ledger.
`only_smaller` and `only_larger` count saves with just one of the two
directories present. These unpaired saves contribute no outcomes.

Within a pair, `failed_smaller_only` and `failed_larger_only` count
disagreements on the original motions. `outside_failed` counts failures
on the newly added motions. Read `changed`, `step_changes` and the error
differences on shared motions just as for the full replay check above.
For a coverage bound, use the largest verified count from any single
screen. Never sum the two failure counts or infer a pass from a subset.
On [two Full-323K screens](../benchmarks/cpu_replay_v1/#does-changing-the-batch-ever-change-a-failure-decision),
the failure decision changed three times on the same motion at
different checkpoints. Keep the original batch membership and order
when verifying or resuming a score.

### Keep the original neighbors in a new witness replay

Use `--library-batch` when a small change in the simulated batch could
affect a decision. Choose the **effective** batch size in the reference
replay's `summary.json`. For example, nominate the shortest nominal
failure from a completed replay and include the other motions from its
batch. Keep the original private nomination and replay directories.

```sh
ids=runs/private/with-neighbors.json
.venv/bin/mplay nominate-failures "$SOURCE" --store "$STORE" --xml "$XML" \
  --limit 1 --library-batch 96 --out "$ids"
.venv/bin/mplay queue add "$Q" "$RUN" --python "$EXPORT_PY" --store "$STORE" \
  --xml "$XML" --stage witness --select last --failures-from "$ids" --batch 96
.venv/bin/mplay queue run "$Q" --workers 1
```

`--limit` counts targets before adding neighbors. Each selected batch
appears once, even if it contains several targets. The evaluator sorts
by decreasing duration with global ID as the tie breaker. Complete
groups stay together, including the shorter final group. The command
rejects an expansion above 4,096 motions or one that would bring back
an excluded ID. The worker checks the list at dispatch, rejects a
different requested width and caps concurrency when the evaluator
would otherwise split a group. Single-threaded latency probes use a
separate stage.

All members receive fresh nominal rollouts. Their failures count like
any other witness. When checking a completed policy with `check-subset`,
the reference must use the chosen width and each batch must match the
library order. For the first list use `--subset witness`. When an older
list is present, use `--subset witness-<nomination_sha256>` instead.

In a [check of 24 BONES policies](../benchmarks/cpu_replay_v1/#does-a-witness-with-the-original-neighbors-reproduce-a-full-replay),
all 1,632 rows from the original batches matched the full replay.
Seven of the 17 targets changed slightly when run alone.

### Check a counterexample in its full-library batch

Use the original checkout environment and a single CPU thread.
The following [sensitivity checks](../benchmarks/cpu_replay_v1/#checks-with-the-full-library-batch-order)
simulate whole batches of up to 96 motions with the same neighbors
and ordering as a complete nominal replay. They never write into an
experiment or alter a score. Keep standard output for the aggregate.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m tools.batch_context "$RUN" --store "$STORE" --xml "$XML" \
  --flips "$FIRST_LIST" "$SECOND_LIST"
.venv/bin/python -m tools.batch_context "$RUN" --store "$STORE" --xml "$XML" \
  --near "$SECOND_LIST"
.venv/bin/python -m tools.batch_context "$PASSED_RUN" --store "$STORE" --xml "$XML" \
  --before-pass
```

- `--flips` checks pairs with a disagreement. Both original screens
  must repeat exactly before the tool runs the full-order batches.
- `--near` requires the same frozen list at every save before the
  last one. It checks all failures at saves exceeding the 99.99%
  limit by one through four.
- `--before-pass` requires an already certified 100% pass. It checks
  every earlier exclusion that depends on a subset and stops at
  the first reproduced failure within each save.

`selected` and `tested` count the targeted motions. `failed` and
`target_steps` refer only to the tested targets. `clips` and `steps`
include the neighbors and exclude repetitions of the original screens.
`legacy` marks incomplete historical runtime metadata. A disagreement
calls for further inspection. A successful batch cannot certify a pass.

### Recover from another copy of the same run

If one copy already finished while another stopped partway through,
verify the completed replay against the interrupted journal. Use
the original checkpoint filename and the same XML and store. Leave
the interrupted copy idle. A live writer holds an exclusive lock.

```bash
.venv/bin/mplay recover-replay "$COMPLETE_RUN" "$INTERRUPTED_RUN" "$CHECKPOINT" \
  --stage nominal --store "$STORE" --xml "$XML"
```

The default command only checks the evidence. Add `--publish` to
copy the original `summary.json` and `clips.jsonl` into the absent
destination in one rename. A private `recovery.json` records both
file checksums, the journal digest and the number of motions compared.
The source and the partial journal remain intact. Run the interrupted
queue again so it can validate the cached result and mark the job done.

Both copies need the same training record, checkpoint ledger, weights
and verified ONNX export. Recovery accepts a complete `nominal` or
fresh three-condition `final` replay. It recomputes the aggregate,
checks every motion duration and requires exact agreement on every
sealed batch in the interrupted copy. This includes the composition
and order of the batch. At least one seal is required. For a single
copy or a mismatch, use the original resume command above.

Some earlier complete reports lack the evaluator source hashes,
NumPy version or parity fixture hash. Inspect the original environment
before choosing `--allow-legacy`. The command lists missing fields,
checks both exports and every shared result, and preserves the
original report unchanged. Missing values remain unknown. Such a
nominal replay still lacks the provenance required by `--reuse-nominal`.

## Submit and drain a finite queue

```bash
Q=runs/cpu-queue
.venv/bin/mplay queue add "$Q" "$RUN" --python "$EXPORT_PY" --store "$STORE" \
  --stage final --select last --priority 10
.venv/bin/mplay queue add "$Q" "$RUN" --python "$EXPORT_PY" --store "$STORE" \
  --stage latency --select last --priority 20
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/mplay queue run "$Q" --reserve-cpus 16 --reserve-mib 16384 \
  --worker-mib 2048 --latency-cpu "$LATENCY_CPU"
.venv/bin/mplay queue status "$Q"
.venv/bin/mplay queue progress "$Q"
```

A training manifest must exist before submission. Jobs waiting for GPU admission (`ready`), training (`running`) or passing native checks (`validating`) stay in the waiting state until a later drain sees `completed`. Specify the same export environment as `score-run`, including `--party` if required. Use an absolute path to the actual virtual environment interpreter. Submit trusted local runs only. A queue entry can load checkpoint data and execute the selected exporter.

- Lower priority numbers run first. Duplicate submissions share a job ID. By default one dispatcher runs one checkpoint stage at a time and rechecks the queue between jobs. A submitted training process can keep running independently.
- Each invocation visits each job at most once. It exits after draining ready work. Re-run after waiting jobs finish training or after memory pressure subsides. Add `--retry` to reconsider failed jobs. Inspect `counts` and each error in the JSON output, including after a successful dispatcher exit.
- Worker count is limited by CPU affinity, the cgroup CPU quota minus the requested reserve, available host and cgroup memory, and optionally `--workers`. An explicit CPU mask intersects the quota after the reserve. The dispatcher considers inactive file cache reclaimable. It stops submitting work when memory falls below the reserve. Already running work still needs headroom. Size `--worker-mib` for the largest batch and choose a reserve for GPU jobs, the parent process and concurrent tasks.
- On a 48-core quota, reserving 16 cores leaves up to 32 for replay. Lower the reserve to 2 only when competing jobs are idle. Separate queues can share the budget below. Without one, assign disjoint CPU masks and cap their combined worker count.
- A latency job uses one specified CPU, one environment and a fresh uninterrupted measurement. Keep the chosen CPU and its SMT sibling free of other work. The dispatcher restores its affinity afterwards.

Use the same filesystem for an output and its private working directory. It must support exclusive file locks, atomic rename and hard links. Keep raw policies, journal files, job metadata and clip results out of public reports.

### Wait for enough workers for a long replay

A full-library job keeps the worker count it receives at startup. If
memory is tight for a few seconds, the default minimum of one can turn
that brief shortage into hours of slower replay. Set a minimum per job
and a finite memory wait when draining long jobs.

```bash
.venv/bin/mplay queue run "$FULL_Q" --workers 20 --min-workers 12 \
  --reserve-cpus 16 --reserve-mib 16384 --worker-mib 1536 \
  --memory-wait-seconds 180
```

Here the dispatcher waits up to 180 seconds for at least 34,816 MiB of
estimated headroom. It starts with 12 to 20 workers as CPU, memory and
shared pool capacity permit. If the wait expires, the CPU mask is too
small or a competing job holds too many pool slots, the job stays
`blocked` without starting a new attempt. Only memory has a timed wait.
Run the drain again once capacity returns. The checks between batches
still protect the reserve. With `--parallel-jobs`, every simultaneous job
needs its own minimum. Latency measurements always run alone on one CPU.

### Keep headroom for other projects

If several applications share a Linux cgroup v2 allocation, the file
cache can fill most of `memory.current`. Check the kernel's pressure
readings and leave a separate allowance for other applications.
For example, the following settings fit a shared 503 GiB allocation
with a local eight-core assignment and a 350 GiB ceiling on the sum of
`anon`, `shmem` and `slab`.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/mplay queue run "$FULL_Q" --workers 8 --reserve-cpus 4 \
  --reserve-mib 16384 --worker-mib 1536 --memory-wait-seconds 420 \
  --max-anon-shmem-slab-mib 358400 --pause-on-full-psi
```

Both extra checks are optional. They read the dispatcher's cgroup.
The ceiling uses the three byte counters from `memory.stat`. Remaining
room under it limits the reserve and worker estimates even when clean
file cache is reclaimable. This sum includes reclaimable slab and can
overestimate memory that must stay resident. A positive `full avg60`
in `memory.pressure` means all non-idle tasks in the group experienced
memory stalls at the same time during the measurement period.

Missing or invalid readings for an enabled check block dispatch. The
checks apply before starting a job and at batch submission boundaries.
Running batches can still allocate memory. After the wait expires, use
the same queue command to resume a blocked job. A shared pool can also
bound worker requests across participating dispatchers. It cannot reserve
resources on behalf of unrelated applications. Set CPU affinity or worker
limits to match your share of the node.

### Check capacity before dispatch

Run this under the CPU mask intended for a new dispatcher. Pass the
same worker, reserve, memory and optional pool limits as `queue run`.
The example samples a shared cgroup for four seconds without starting
or stopping a job. The command reads existing reservations without
creating a pool, locking a queue or changing a worker allocation.

```bash
.venv/bin/mplay queue capacity --sample-seconds 4 \
  --workers 8 --min-workers 4 --reserve-cpus 4 --reserve-mib 16384 \
  --worker-mib 1536 --max-anon-shmem-slab-mib 358400 --pause-on-full-psi \
  --pool "$POOL" --pool-cpus 42 --pool-mib 73728
```

* `dispatch_workers` estimates how many workers one ordinary replay
  would receive now under the queue's rules. It takes the minimum of
  the CPU, memory and remaining pool allowances. A blocked request
  returns zero and a reason. The pool's `workers` count is reserved
  capacity. A worker may be waiting for data or sharing a CPU.
* `sample.used_cpus` measures CPU seconds charged to the current
  cgroup per elapsed second, including work outside the pool.
  `sample.additional_workers` also limits the estimate to whole spare
  cores after the reserve. It checks quotas at every visible ancestor,
  includes demand from siblings there and returns zero after throttling
  or when fewer than `--min-workers` fit. It never subtracts the pool
  workers twice. Omit `--sample-seconds` for only the dispatch estimate.

These counts are a snapshot. Load can change, CPU masks can overlap
and other projects can have a claim on idle cores. Respect reservations
even if usage is low. Recheck after changing concurrency. The dispatcher
checks admission separately and can grant a different count.

Pass `--sample-seconds 4` to `queue run` or `benchmark` to apply this
additional CPU limit before starting replays. By default both skip
sampling. Parallel jobs starting together split one sampled allowance.
The dispatcher samples again when another job can start. For example,
with 5.8 spare CPUs and a two-worker minimum, two jobs can start with
three and two workers. A latency job needs one spare CPU.

Throttling, missing counters or too few spare CPUs leave the next job
blocked without consuming an attempt. Run the queue again when capacity
returns. Admitted jobs record the reading under `resources.cpu_sample`.
This check does not resize running jobs or coordinate concurrent drains.
Keep a shared pool and explicit CPU limits when sharing a machine.

### Run independent jobs together

For a queue of short development replays, try splitting the worker
budget across distinct runs. For example, with four CPU workers and
two ready runs, each receives at most two workers when they start
together. The default concurrency is one job. A single long replay
can already distribute its batches over the full worker budget.
In a [two-worker experiment](../benchmarks/cpu_replay_v1/#should-two-workers-split-two-policies),
the two settings produced identical per-motion results. The faster
setting by total queue time changed when we reversed their order.
Measure total time on the intended workload before increasing concurrency.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/mplay queue run "$DEV_Q" --workers 4 --parallel-jobs 2 \
  --reserve-mib 16384 --worker-mib 3072 --cache-selections
```

The dispatcher uses separate processes and gives idle workers to the
next independent runs in priority order. It serializes jobs that share
a resolved run directory, including symlink aliases, or read another
active run as their failure baseline. A latency job waits for earlier
work to finish and runs alone. A memory or isolation blockage stops
new admissions while other active jobs finish. The limit on inspected
jobs applies to the whole drain. A failed export can be retried on
its own. Existing private journals retain their original batch boundaries.

Each scoring process may keep its own validated selection cache. Allow
memory for each process, its exports and its private cache in addition
to the replay workers. Use immutable stores with `--cache-selections`.
Set CPU and memory reserves for other applications on the node. Queue
locking protects a single queue directory. Keep dependent stages for
one run in the same queue and avoid overlapping output paths across
independent dispatchers.

### Share one capacity budget across queues

Several dispatchers can observe the same available memory before any
one of them starts its workers. Give cooperating queues a common local
directory and fixed worker and memory limits. Use the same directory
on one machine with local Linux file locks. The examples below reserve
up to 32 workers and 64 GiB of worker memory in total. Each dispatcher
still checks its own CPU affinity, cgroup limits and memory headroom.

Set the same three options in both shells. In Bash, run the first queue
in one shell and the second on the same host in another.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
pool=(--pool "$LOCAL_SSD/replay" --pool-cpus 32 --pool-mib 65536)
taskset -c 0-23 .venv/bin/mplay queue run "$FULL_Q" "${pool[@]}" \
  --workers 24 --worker-mib 2048 --reserve-cpus 16 --reserve-mib 16384
taskset -c 24-31 .venv/bin/mplay queue run "$DEV_Q" "${pool[@]}" \
  --workers 8 --worker-mib 3072 --reserve-cpus 16 --reserve-mib 16384
```

With 24 workers already using 48 GiB of the budget, up to five 3 GiB
workers fit. The pool grants available workers at dispatch and holds
that count until scoring returns. When no worker fits, the job is
`blocked` without starting a replay. Drain again after a slot opens.
The `resources.pool` record on each admitted job includes earlier
reservations and the worker count and memory estimate granted to it.
Active dispatchers must agree on both totals. They can use different
`--worker-mib` estimates. A latency measurement only requests one slot.

The pool also prevents two dispatchers from replaying the same
full-library condition at the same time, even under different run
directories. After resolving each save it checks the checkpoint record,
ONNX digest, XML, selection and batch size. A fresh final replay claims
all three conditions. A final replay with `--reuse-nominal` claims only
the two stress conditions. A collision marks the second job `blocked`.
The dispatcher moves on to unrelated jobs. Check the first job before
retrying. If a different copy finished,
[check its evidence](#recover-from-another-copy-of-the-same-run).
This coordination only covers active dispatchers sharing the same pool.
Direct `score-run` commands and separate pools run independently.

Locks release automatically when the dispatcher exits. An unlocked
slot can be reused even if its last owner crashed. Keep the directory
private and leave its files in place while any queue is running.
Check for orphan workers before restarting a killed process. The pool
does not pin workers, limit actual RSS or track other applications.
Choose masks that leave GPU workers and measurement cores free. Budget
separately for the parent processes, page cache, exports, and jobs
outside the pool. Continue using the per-batch memory checks.

### Keep latency measurements isolated

Pin the latency dispatcher to the core chosen for the measurement. Supply
the same lock directory to every participating queue on the physical host.
Use a distinct directory per host on shared storage. For example, when the
CPU number and lock directory are already set, run

```bash
taskset -c "$LATENCY_CPU" .venv/bin/mplay queue run "$Q" \
  --workers 1 --latency-cpu "$LATENCY_CPU" \
  --latency-lock-dir "$LOCKS" --max-other-cpu-pct 10 --max-off-cpu-pct 10
```

The lock covers the entire physical core, including its SMT siblings as
reported by Linux. It protects against other dispatchers using the same
directory. It cannot keep unrelated processes off the core. The second
check reads CPU activity counters before and after each replay, subtracts
the measured thread's CPU time from its logical CPU and adds activity on
its siblings. The result is expressed as a percentage of elapsed replay
time. A separate check measures the fraction of that time the replay
thread spent off CPU. A container can exhaust its CPU quota while the
chosen core looks idle. Slow I/O can also leave the thread waiting.
Both limits default to 10% with a lock. Short bursts can escape interval
averages. Keep other traffic off the core and reserve enough CPU quota
for an uninterrupted replay.

On lock contention or excessive activity the queue records `blocked` and
stops. No result from the contested attempt enters the run. Drain again
when the core is free. Successful guarded measurements include a private
`latency/isolation.json` with the counters and summary digest. The
leaderboard checks that evidence when present. Under the guard a cached
measurement must have compatible isolation evidence.
Completed queue entries are skipped. To replace an earlier unguarded
measurement, retain the old latency directory outside the run and submit
the job to a new queue. Never merge latency samples across attempts.

### Check whether latency holds on a second core

Choose two physical cores on the same host before measuring. Run the
guarded queue above on the first core for each policy. Keep that result for
the benchmark, including when the second run is faster. Run the policies
in reverse order on the second core. Keep each core fixed across policies.
Both runs must have limits of at most 10% on other activity and off-CPU
time. Let `REPEAT` be a fresh private directory. This Bash example copies
only the final save and its verified export for one policy.

```bash
set -eu
umask 077
last=$(.venv/bin/python -c 'import json,sys
print(json.load(open(sys.argv[1]))[-1]["file"])' "$RUN/checkpoints.json")
mkdir "$REPEAT"
mkdir -p "$REPEAT/weights" "$REPEAT/eval/$last"
cp "$RUN"/{run,checkpoints}.json "$REPEAT/"
cp "$RUN/weights/$last" "$REPEAT/weights/"
cp "$RUN/eval/$last"/{policy.onnx,policy.check.npz,export.json} "$REPEAT/eval/$last/"
.venv/bin/mplay queue add "$Q2" "$REPEAT" --stage latency --select last \
  --store "$STORE" --python "$EXPORT_PY"
taskset -c "$CPU2" .venv/bin/mplay queue run "$Q2" --latency-cpu "$CPU2" \
  --latency-lock-dir "$LOCKS" --workers 1
.venv/bin/mplay latency-study --store "$STORE" --pair "$RUN" "$REPEAT" \
  --out runs/timing-pair.json
```

Repeat `--pair` to include more policies from the same recipe and seed
cohort. The audit requires matching training provenance, evaluation code,
model, clip order and per-motion results. It verifies the isolation records,
checks the raw timings and rejects copies of the same timing trace. Use
the same XML and thread settings for both runs. The output keeps the two
distributions separate. Each has its own P99 and count of controller
calls taking at least 20 ms. A passing P99 permits occasional overruns.
These measurements exclude physics, transport and real hardware I/O.
The diagnostic table cannot certify real-time operation. To use the
prespecified first measurement when a cohort spans multiple original
timing cores, see [publishing a common timing run](results.md#use-one-timing-core-across-a-cohort).
This keeps the original run directories intact.

## Rule out earlier checkpoints

A single nominal failure rules out 100% coverage. To find likely failures
cheaply, take the final save's completed development replay and test the
motions it failed at earlier saves. The `witness` stage also accepts a
`quick` or `screen` source. The `tail` stage uses a full-library baseline.
Choose a source containing at least one nominal failure.

```bash
readarray -t saves < <(.venv/bin/python -c 'import json,sys
for x in json.load(open(sys.argv[1])): print(x["file"])' "$RUN/checkpoints.json")
last=${saves[-1]}
if (( ${#saves[@]} > 1 )); then
  .venv/bin/mplay queue add "$Q" "$RUN" --python "$EXPORT_PY" --store "$STORE" \
    --stage witness --failures-from "$RUN/eval/$last/dev" \
    --select "${saves[@]:0:${#saves[@]}-1}"
  .venv/bin/mplay queue run "$Q" --workers 1 --cache-selections
fi
```

Add the same export options as for training, including `--adapter` for
an external algorithm. The source supplies global motion IDs only. The
evaluator checks the store, XML, split, initial-state fixture and clip set,
then reruns the selected policies from frame zero. One small failure set
usually needs only one worker. The new evidence lives in each checkpoint's
private `witness/` directory. Keep that first result intact. Additional
frozen lists have their own directories as described below.

The board uses the largest failure count recorded by any one subset.
Overlapping failures never add up. Passing every witness leaves coverage
unresolved. Run a full nominal replay for the remaining contenders and a
final three-condition replay plus latency for the last eligible save.

### Stop a perfect-coverage check after a failure

Use `--fail-fast` when the only question is whether a checkpoint
passed **every** nominal motion. It supports BONES-129K and Full-323K.
It checks the usual full library in decreasing duration order with
the same batch neighbors. A worker may finish out of order. The
dispatcher checks consecutive sealed batches starting at the first
one before submitting more work. Once it sees a failure in that
sequence it stops submitting jobs for this checkpoint. Already
submitted batches can finish. If everything is already dispatched,
the ordinary full result is published.

For a run with final and latency evidence, use the synchronous command.
It looks for the first eligible full pass and implies `--resume`.

```bash
.venv/bin/mplay score-run "$RUN" --python "$EXPORT_PY" --store "$STORE" \
  --stage nominal --certify 100 --fail-fast --batch 96 --workers 8
```

To schedule the work independently of final scoring, submit a queue
job instead. It skips checkpoints that already have a verified failure,
then considers the remaining candidates in training order until the first
full pass. Add `--select next` to pin only the earliest unresolved save.
The worker checks that the save is still needed before dispatch.

```bash
.venv/bin/mplay queue add "$Q" "$RUN" --python "$EXPORT_PY" --store "$STORE" \
  --stage nominal --unresolved 100 --fail-fast --batch 96
.venv/bin/mplay queue run "$Q" --workers 8 --cache-selections
```

The request must use a batch size of at least two. The private
`eval/<checkpoint>/first-failure/` directory records only the
consecutive batches up to and including the first failed batch.
Its summary binds the original journal digest, store, policy, XML,
runtime and both batch widths. Neither a successful prefix nor an
unfinished journal can prove coverage. Even several failures together
count as one for the lower bound. Use ordinary full replays to measure
the exact failure count, certify other thresholds or publish a final
score.

The `first_failure` cost row counts motions and steps in that recorded
prefix. Its timer includes prior journal time and the time to record
the prefix. In-flight results outside the prefix can consume additional
CPU time. The full journal stays in `.nominal.partial/`. Resume with
the original batch size, store, exporter and XML to complete a specific
save. The full result takes precedence. The first-failure record stays
available for audits and can coexist with `witness/`.

```bash
.venv/bin/mplay score-run "$RUN" --python "$EXPORT_PY" --store "$STORE" \
  --stage nominal --select "$SAVE" --resume --batch 96 --workers 8
.venv/bin/mplay check-subset "$RUN" --store "$STORE" --subset first-failure \
  --reference nominal --checkpoint "$SAVE" --out runs/first-failure-check.json
```

The subset check uses the complete library to verify group membership,
including motions tied in duration, and compares the stored outcomes
against the full replay. Resumed batches use the same measurements.
For an independent rerun, use a separate run copy with no saved batches.

### Read legacy first-failure replays

The original BONES evaluator could stop a nominal run when the first
completed batch contained a failure. Its private `witness/` directory has
no source selection. The reader checks that exact summary format, hashes
the IDs in file order and verifies that the last recorded batch alone
contains failures. Complete batches may arrive out of order. With the
original store, `check-subset` and `tools/batch_context.py` also check the
exact duration-sorted neighbors against the complete library.

An early stop contributes one failure to the lower bound even if several
motions failed together. The explorer counts the completed work under
`early_stop` separately from fixed witness lists. It can exclude a 100%
pass only. A later complete nominal replay supplies the measured count.
Only the legacy format goes in this cost row. New [first-failure
checks](#stop-a-perfect-coverage-check-after-a-failure) record their
own batch order and provenance.

### Use failures found during an ongoing full replay

If a completed subset has no failures, a full replay may already have
found useful motions. Freeze a private list while that replay continues.
Use one or more `.nominal.partial` or `.final.partial` directories containing
fresh nominal batches from distinct policies on the same store.

```bash
ids="$PRIVATE/nomination-01.json"
.venv/bin/mplay nominate-failures --store "$STORE" --out "$ids" --limit 32 \
  "$RUN/eval/$last/.nominal.partial"
.venv/bin/mplay queue add "$Q" "$RUN" --python "$EXPORT_PY" --store "$STORE" \
  --stage witness --failures-from "$ids" --unresolved 100
.venv/bin/mplay queue run "$Q" --workers 1 --cache-selections
.venv/bin/mplay coverage "$RUN"
```

The reader verifies the full selection, robot XML, checksums, batch order
and nominal durations. It ignores uncommitted files. It prefers motions
failed by more policies, breaking ties by shorter duration then global ID.
The default limit is 32 and the maximum is 4,096. The output path must be
new. Keep the file private. A queue pins its digest at submission, so the
source journals can finish and disappear before dispatch.

The same command can combine an ongoing full replay with completed
`quick`, `dev`, `screen`, `nominal` or `final` replay directories.
For example, build a list from three different official policies, then
use the list to screen a later time-budget run.

```bash
.venv/bin/mplay nominate-failures --store "$STORE" --out "$PRIVATE/official-ids.json" \
  "$FIRST/eval/$CK1/.nominal.partial" \
  "$SECOND/eval/$CK2/dev" "$THIRD/eval/$CK3/dev"
```

Pass one source per policy. For completed sources the reader rebuilds
all aggregates, checks the exact selection and nominal durations, and
records digests of the summary and the per-motion file. A policy with no
nominal failures contributes no votes. The `parts` count refers only to
sealed batches from live journals. When a journal finishes, use the
published directory for future lists. A single full baseline is also
available directly through the `tail` stage.

### Use MJWarp to find candidates for CPU replay

A completed [MJWarp replay](running.md#experimental-mjwarp-replay) can
also supply a vote. Use the same splits and profiles as a completed CPU
source. The reader checks the diagnostic protocol, motion selection, XML,
per-motion digest and aggregates. A CPU and GPU replay of the same policy
share one vote, so choose only one as a source.

```bash
ids="$PRIVATE/gpu-candidates.json"
.venv/bin/mplay nominate-failures "$GPU_RUN_1" "$GPU_RUN_2" "$GPU_RUN_3" \
  --store "$STORE" --out "$ids" --limit 384
.venv/bin/mplay queue add "$Q" "$RUN" --store "$STORE" --python "$EXPORT_PY" \
  --stage witness --failures-from "$ids" --unresolved 99.9
.venv/bin/mplay queue run "$Q" --workers 1 --cache-selections
```

The private list identifies each GPU source by `diagnostic_protocol`.
It selects motion IDs only. For BONES, 130 fresh nominal CPU failures
in one replay rule out 99.9% at that save. Do not add failures from
overlapping subsets or count a GPU failure toward the CPU threshold.
A CPU pass still requires the full library.

### Select failures by condition

By default the command uses only nominal failures. Choose
`--from-profile delay20` or `--from-profile dr` to nominate motions that
failed under one perturbation. Use `stress` for either perturbation and
`any` for any of the three conditions. Each policy casts at most one
vote per motion. The private list records the selection rule and source
checksums.

For example, to look for difficult motions even when a final policy
has no nominal failures, run

```bash
.venv/bin/mplay nominate-failures --store "$STORE" --from-profile any \
  --limit 24 --out "$PRIVATE/three-conditions.json" \
  "$FIRST/eval/$CK1/final" "$SECOND/eval/$CK2/final"
```

Live batches must contain every requested condition. When a final
replay uses `--reuse-nominal`, the sealed batches contain only new
delay and randomized outcomes. Use `stress`, `dr` or `delay20` on that
journal. For nominal failures, use the complete `nominal` directory.
To use `any`, wait for the combined `final` directory or use a replay
that runs all three conditions from scratch.

```bash
.venv/bin/mplay nominate-failures --store "$STORE" --from-profile stress \
  --exclude "$ids" --out "$PRIVATE/stress.json" --limit 128 \
  "$FIRST/eval/$CK1/.final.partial" "$SECOND/eval/$CK2/final"
```

This checks the batch contents, selection, per-condition durations
and control outcomes. It skips the unfinished portion of the journal.
Long motions usually run first. Do not estimate a failure rate from the
selected motions or from a partial journal.

The command never publishes a score or updates a source. It fails if
the requested conditions supply no failures, if a completed source
changes, or if publication removes a batch during the scan. A witness job
always tests the selected motions afresh under nominal control. A failure
under delay or randomization alone cannot rule out nominal coverage.

To avoid repeating motions from the first round, add `--exclude` once
for each prior frozen list. The reader checks the store, fixture,
XML and ID digest before excluding the union of those motions. It
applies the size limit after removing them. An empty remainder is an
error and leaves the output path unused.

```bash
.venv/bin/mplay nominate-failures --store "$STORE" --limit 32 \
  --exclude "$ids" --out "$PRIVATE/nomination-02.json" \
  "$FIRST/eval/$CK1/.nominal.partial" \
  "$SECOND/eval/$CK2/dev" "$THIRD/eval/$CK3/dev"
```

Submit another `witness` job with the new file and `--unresolved 100`. The
queue skips saves already ruled out. If a checkpoint already has a
witness replay, the new result goes to `witness-<list digest>/` beside
it. Rerunning either list reuses its verified result. The board checks
the digest in the folder name and takes the largest observed failure
count across rounds. Lists may overlap, so their counts never add up.

### Test slow, low starts from Motion Decode

The [population check](start-height.md#which-starts-do-the-pairs-miss)
identified slow starts with low pelvis height as candidates for early
failure. The `nominate-starts` command uses the same height, speed and
length thresholds on the complete Full-323K reference library. It needs
the original private discovery list. All segments from the recordings
in that list are ineligible. Each `--exclude` removes only the individual
motions on a previous list. Include every earlier list tested across
the remaining policies.

```bash
first="$PRIVATE/low-shortest.json"
prior=(--exclude "$ids" --exclude "$PRIVATE/nomination-02.json")
.venv/bin/mplay nominate-starts --store "$FULL_STORE" --xml "$XML" \
  --discovery "$DISCOVERY" "${prior[@]}" --limit 256 --out "$first"
.venv/bin/mplay queue add "$Q" "$RUN" --python "$EXPORT_PY" \
  --store "$FULL_STORE" --xml "$XML" --stage witness \
  --failures-from "$first" --unresolved 100
```

The command takes the shortest eligible clips first, breaking ties by
library ID. `planned_steps` counts the reference control steps per policy
in the selected list. Failures can reduce the executed count. Run the
queue with the [resource limits above](#submit-and-drain-a-finite-queue)
and check `mplay coverage`. For a second round, repeat the nomination with
`--limit 4096 --exclude "$first"`, retaining the earlier exclusions and
choosing a fresh output file. Each witness uses the whole reference,
including every step after the first two seconds. The selection alone
cannot change the coverage record.

### Measure which checks helped

Run `.venv/bin/mplay coverage "$RUN" --costs` to audit completed subsets.
Add `--trace` to record the failure lower bound and the full-replay flag
for each timed save. Requesting both outputs together hashes each
checkpoint only once and uses the same evidence for the trace and costs.
Both options leave the underlying replays and the ranked results untouched.
For each stage, `clip_replays` counts a motion once per condition and
`steps` counts executed control steps, including interrupted rollouts.
`replay_s` sums recorded replay durations across saves. It excludes
checkpoint export and initial store verification. Worker counts can vary,
so this sum does not measure CPU core time or overall job duration.
When one stage tests a checkpoint more than once, `saves` counts distinct
checkpoints and the additional `replays` field counts all rounds. Every
round contributes to steps, clip replays and time.

At each threshold, `unique_exclusions` counts saves that only this stage
can rule out with the available evidence. A full nominal replay supersedes
subset evidence. Saves after a verified pass do not affect its first-pass
time. Their measurements still contribute to the observed cost. If two
subsets can both rule out a checkpoint, neither earns a unique exclusion.
The audit cannot predict how long an alternative queue would take.

The [Full-323K measurements](../benchmarks/cpu_replay_v1/#finding-counterexamples-on-full-323k)
show the cost of applying this procedure to three official XMimic runs.
The [paired starts study](start-height.md) uses the private nomination
list to exclude the recordings that motivated a follow-up experiment.

### Filter a queue at dispatch time

Use `--unresolved 100` to test only saves that can still change the first
observed 100% pass. This option defaults to all timed saves in observer
order. An explicit `--select` narrows that list. Each stage rereads the
verified evidence when it starts, so a failure in an earlier job can save
work in later jobs. For example, with a completed development replay that
has at least one nominal failure, submit the following finite sequence.

```bash
common=("$Q" "$RUN" --python "$EXPORT_PY" --store "$STORE" --unresolved 100)
.venv/bin/mplay queue add "${common[@]}" --stage witness --priority 1 \
  --failures-from "$RUN/eval/$last/dev"
.venv/bin/mplay queue add "${common[@]}" --stage quick --priority 2
.venv/bin/mplay queue add "${common[@]}" --stage screen --priority 3
.venv/bin/mplay queue run "$Q" --workers 4 --cache-selections
.venv/bin/mplay coverage "$RUN"
```

Omit the witness job if the development replay has no nominal failures.
Use the same adapter or PartyMimic export arguments on each job. A subset
pass leaves that save eligible. If many candidates remain, review the
cost of full replays before queuing them.

```bash
.venv/bin/mplay queue add "${common[@]}" --stage nominal --priority 4
.venv/bin/mplay queue run "$Q" --workers 8 --cache-selections
```

The filtered nominal job stops at the first full pass in its selection.
The supported thresholds are 99, 99.9, 99.99 and 100 percent. The cutoff
uses the selected dataset's exact integer failure allowance. A previously
verified full pass excludes that save and later ones from the search.
If no candidates remain, `scored` is zero. Recheck `coverage` after any
failure or interruption. A later job can still run if an earlier job
failed, so inspect the queue status as well. The filter is unavailable
for `final` and `latency`. Always evaluate the last eligible checkpoint
for those two stages, even when an earlier checkpoint reached the target.

### Budget one full nominal replay

If CPU time is limited, submit just the first save still in contention.
For a completed run, this matches **First pending save** in the
[coverage history](results.md#inspect-earlier-saves) as long as the
local evidence agrees with the published history.

```bash
.venv/bin/mplay queue add "$Q" "$RUN" --stage nominal --unresolved 100 \
  --select next --python "$EXPORT_PY" --store "$STORE"
```

At submission, the queue verifies the checkpoint ledger, weights and
current nominal evidence. It stores one filename in observer order.
Submitting the same file explicitly with the same options returns the
same job. At dispatch, the queue verifies that the save can still
change the record. If new evidence rules it out, the job scores zero
checkpoints. It cannot spend the budget on a later save.

After a failed replay, submit the command again to choose the next
candidate. Once the first pass is certified or every save is ruled out,
submission returns `state: skipped` and writes no job. Use
`mplay coverage "$RUN"` to distinguish the two cases. With a different
threshold the next candidate may also differ.

Check what remains while another job is scoring the same run.

```bash
.venv/bin/mplay coverage "$RUN"
```

This read-only audit verifies the checkpoint ledger and reads only completed
replay directories. It can take time when many full replays are present. It
does not require a final score or start new work. For each success threshold,
`observed_s` is the earliest full nominal pass seen so far. Only saves
earlier than that pass can change its certification. With no pass yet, all
saves count. `ruled_out` gives the number of saves already excluded,
`unresolved` counts those still in contention and `next_save_s` identifies
the earliest one. A certified time appears in `seconds`. This diagnostic
provides no fixed-budget rank or quality recommendation.

### Budget one stage toward a quality target

Use the [same limits](running.md#quality-limits) for the coverage audit,
the next queue submission and the report. The first qualifying save
must finish every nominal motion and meet every limit at once.

```bash
.venv/bin/mplay coverage "$RUN" --gates "$LIMITS" --trace
.venv/bin/mplay queue add "$Q" "$RUN" --stage quality --gates "$LIMITS" \
  --python "$EXPORT_PY" --store "$STORE"
.venv/bin/mplay queue run "$Q" --workers 8
```

The audit gives `quality.next_save_s` and `quality.next_stage`.
The queue pins that one save and stage. Read the audit again after
the job finishes, then submit another stage if the target is unresolved.
The following rules apply in training-time order.

| Current evidence | Next action |
|---|---|
| Any verified nominal failure | Exclude this save. |
| No failure and incomplete nominal coverage | Run all nominal motions. |
| Full nominal coverage but a nominal limit is exceeded | Exclude the save and skip the two stress replays. |
| Full nominal coverage within the available limits | Verify and reuse the nominal result, then complete the two stress conditions. |
| Three complete conditions | Accept if every limit is met. Otherwise continue to the next candidate. |

A subset mean can never exclude a policy on error. Even with only a
nominal error limit, all three profiles are required for a pass. When
no candidate remains, submission returns `skipped`. The audit distinguishes
a certified pass from a target never reached. The job stores the numeric
bounds. Changing the limits file after submission cannot alter a retry.
Before starting a queued replay, the dispatcher checks the evidence again.
A superseded job scores zero saves and cannot move to a new one.

## Estimate remaining work

The evaluator groups longer clips first. Early clip counts can therefore
understate how much work has finished. `queue progress` reads the partial
journals of running or interrupted jobs without locking the queue or
opening policies. By default a full job requires a checksum scan of the
saved batches. Use `status` for a cheaper job listing.

For a quick check between scans on a shared filesystem, run

```sh
.venv/bin/mplay queue progress "$BONES" "$FULL" --counters-only
```

This reads the journal inputs and the latest counter record. It skips
listing and opening batch files. Each available record has status
`counters_only`, a batch count, clip counts and the age of the last
update. A missing counter record, including during the first batch, gives
`unavailable`. Clip counts can lag a new batch or a recovery. This mode
cannot verify saved work, measure a rate or estimate a finish time.
Omit `--since`, `--steps-per-core-s` and extra readers. Use the default
scan for the work and time estimates below.

- `clip_fraction` is the fraction of motions with a saved batch.
- `awaiting_first_batch` means the full replay has recorded its inputs
  but has no sealed batch or progress record yet. The longest motions
  run first. The work estimate includes the requested conditions at
  zero completed steps. The age is measured from the input record.
  An elapsed time or an observed rate only becomes available after the
  first progress record. A batch without that record stays `unavailable`.
- `work_fraction` weights each finished motion by its original control
  length. A fall closes the whole motion. `executed_steps` counts only
  simulated steps. Reused nominal profiles are excluded from both.
- `projected_remaining_s` divides the outstanding control steps by the
  observed simulation rate. It assumes unchanged throughput and that all
  remaining motions reach the end. It excludes future jobs, checkpoint
  preparation and final aggregation. An interrupted process can leave a
  stale running state. Check `last_write_age_s` before using a projection.

One snapshot provides a rate only on the first uninterrupted attempt.
For a resumed job or a more recent rate, save a snapshot outside the queue,
allow several new batches to finish, then measure the interval.

```sh
.venv/bin/mplay queue progress "$Q" > progress-before.json
# After more batches have been saved
.venv/bin/mplay queue progress "$Q" --since progress-before.json
```

An interval estimate uses the increase in executed steps divided by the
increase in active time. Inspect `measured_s` and `measured_steps` before
using a short interval. Both readings must cover the same running job,
checkpoint, inputs, worker count, dispatcher and replay attempt. The number
of recovered clips must stay fixed. If any of these change, take another
baseline. Subsets never receive a time projection.
If a batch cannot be verified or publication races a scan, the affected
snapshot is unavailable. Recheck the queue and its logs. Only the complete
replay is evidence of coverage.

### Inspect several queues on one host

Pass multiple queue directories to check them in a single process.
The top-level `counts` sums queue entries by state. Each entry under
`queues` follows the single-queue format. Use distinct directory names
and keep the snapshots private. The labels are the final directory names
and run names. A queue entry can cover several saves, and independent
queues can overlap in time. Adding their projected times would give a
misleading wall-clock estimate.

```sh
.venv/bin/mplay queue progress "$DEV" "$BONES" "$FULL" --readers 4 > before.json
# After several new batches
.venv/bin/mplay queue progress "$FULL" "$BONES" "$DEV" --readers 4 --since before.json
```

The order can change between snapshots. A new queue or job starts
without an interval estimate. Use a multi-queue baseline for multi-queue
queries, even when the second query includes only some earlier queues.
For one queue, start with its own snapshot.

### Budget CPU hours across queues

Use `--steps-per-core-s` with your measured control steps per CPU second
to include waiting full-library work. For example, at an assumed rate
of 1,250 steps per CPU second, run

```sh
.venv/bin/mplay queue progress "$NOMINAL" "$CONDITIONS" --readers 4 \
  --steps-per-core-s 1250
```

The top-level `work` record gives `remaining_steps`, `core_hours`, the
number of included jobs and the reasons for omissions. This estimate
covers `nominal` and `final` jobs for one save of a completed training
run. Use `--select last` or a single file from the checkpoint ledger.
A queued full three-condition job contributes three times
the library's control steps. A job with `--reuse-nominal` contributes
only two, assuming the nominal replay will pass verification. A running
job with `estimate_basis: before_journal` has been claimed but has no
published result or replay journal yet. During export and store checks
it still contributes its queued budget. This marker alone cannot
confirm that the worker is alive. If it persists, inspect the dispatcher.
A running or interrupted job gets credit for every checksummed batch, including
the unexecuted remainder of a motion that terminated early. Two queues
targeting the same stage and save are rejected, even if one uses
`last` and the other uses the filename.

Look for `work.possible_overlap_groups` when several queues work on
copies of the same training run. For instance, a nominal job and a
fresh three-condition job may both simulate nominal control. The
affected rows show a shared `possible_overlap.group` number and list
the overlapping profiles. A final job with `--reuse-nominal` only
requests the two stress profiles. It can complement the nominal job.

The warning compares the recorded run manifest, checkpoint record
including its weight digest, requested batch size and XML path.
It does not open the weights, ONNX models or XML, and it cannot detect
commands outside the listed queues. Group numbers are local to one
snapshot. The estimate still charges all requested work, including
deliberate repeats. Inspect the flagged submissions before dispatch.
Use a [shared pool](#share-one-capacity-budget-across-queues) to
protect against simultaneous replays on the same host.

Check `omitted` before using the total. Subsets, multi-save selections
and jobs with unavailable evidence have no projection. A job with
`--unresolved` or `--stage quality` can still be skipped at dispatch. The estimate includes
it only once a single selected save is running with a verifiable
journal. If no jobs qualify the estimate is null. The calculation
assumes that remaining motions run to completion at the chosen rate.
It omits export, file checks and aggregation. Dividing core hours by
your CPU allocation assumes all cores stay busy and the jobs can run
concurrently. Use separate rates for workloads with different costs.

### Check progress on a shared filesystem

By default one thread reads completed batches. On a network filesystem,
`--readers 4` can overlap file reads. The scan keeps one pending batch
per reader and verifies every checksum and motion ID. It never starts
simulation workers or writes to the journal. Reader count affects query
cost only. If the writer seals a batch during the directory listing,
the reader retries that listing once before checking file contents.
It reads each selected batch once. If the count still differs or the
worker pool restarts, the reader leaves work and rate estimates blank.
Try a single reader first when batches are already in memory.

On hosts with large memory-mapped stores, use `--memory-wait-seconds 45` to
allow a brief cache reclamation stall to clear. Each check pauses new submissions
for at most the specified time. The same reserve applies throughout. If headroom
stays too low, the dispatcher records a blocked job and stops. The default wait
is zero. A subsequent drain can resume checksummed batches.

## Reuse a verified local store

For a read-only local SSD store, add `--cache-selections` to `queue run` to
share the initial verification across jobs using the same split. The
dispatcher retains two selections in memory. It checks the device, inode,
size, modification time and change time of each input before reuse. A change
forces verification from scratch. No cache survives a dispatcher restart.
The queue still checks the run identity, checkpoint, export and XML for each
job. Leave this option off on mutable stores or filesystems with unreliable
metadata coherence. The default performs full input verification for every job.

## Measure batch size on one worker

Set `POLICY` to a trusted ONNX export with its adjacent parity fixture and
`CPU` to one free logical CPU. Keep its SMT sibling idle. The following
commands measure a single pinned worker. They leave the leaderboard protocol
and the batch boundaries of existing replays unchanged.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/mplay replay-bench "$POLICY" --cpu "$CPU" --synthetic 192 \
  --batches 96 32 192 --repeats 3 --out runs/bench-synthetic.json
.venv/bin/mplay replay-bench "$POLICY" --cpu "$CPU" --store "$STORE" \
  --profile nominal --batches 96 32 192 --repeats 3 --out runs/bench-dev.json
```

The synthetic mode repeats four two-second motions. Store mode replays
the actual 512-clip development selection with its corrected starts. The
first pass warms each shape and supplies per-clip reference measurements.
Timed passes rotate through the requested sizes. Every repeated pass at a
given size must match its warm-up exactly. The first size is the comparison
baseline. Throughput divides executed steps by median rollout time. The
JSON also reports elapsed times, termination disagreements and changes in
tracking error. Its process RSS peak spans all shapes and setup.
These timings exclude verification, model
loading, worker startup, file output and other workers.

The [measured CPU results](../benchmarks/cpu_replay_v1/) link each
experiment to the corresponding development policy and solver version.

Check the number of different clips even if the total number of falls is
unchanged. Different arithmetic order in ONNX can change contact timing.
Use the actual policy and motion distribution before changing a future
protocol. A synthetic match cannot establish equivalence on the full library.

## Measure time spent inside a rollout

To decide which part to optimize, run the reference rollout in an
isolated Python process with one pinned CPU and the same thread limits
as above.

```bash
.venv/bin/mplay replay-bench "$POLICY" --cpu "$CPU" --store "$STORE" \
  --profile nominal --breakdown 96 --repeats 2 --out runs/components.json
```

An untimed warm-up establishes the expected result for each motion.
Every repeat runs once with timers and once without, reversing order
on the next repeat. All results must match the warm-up exactly.
Use the plain passes for throughput. Compare thread CPU time between
plain and timed passes to estimate instrumentation overhead. Wall time
also counts stalls and contention for the CPU.

For timed passes, divide each entry of `components_s` by `cpu_s` to
obtain its measured share. The `integrate` entry times four calls to
`mj_step` per control interval. The `control` entry excludes that time
and includes setting gains, sampling body poses, forward kinematics
and termination checks. The `predict` entry includes ONNX inference and
output validation. The `reference` entry times conversion of the goal
or residual reference. Array stacking and dispatch contribute to `other`.
Timers add a small amount of work inside their enclosing functions.
The probe checks call counts and leaves the scoring implementation
unchanged.

## Measure a compiled control interval

The optional step probe requires a Linux installation of the pinned
MuJoCo 3.7.0 Python wheel, a C11 compiler named `cc` and an executable
temporary directory. Run the command in its own process. Only this
diagnostic loads a temporary shared library. Regular evaluation and
queue jobs always use the reference implementation.

```bash
.venv/bin/mplay replay-bench "$POLICY" --cpu "$CPU" --store "$STORE" \
  --profile nominal --step-probe 96 --repeats 2 --out runs/step-dev.json
```

Use identical batches and initial states in both paths. The probe moves
the four MuJoCo substeps, actuator saturation checks and body sampling
into a single C call. It uses the wheel's own double-precision solver and
retains substep delays, randomized gains and the original contact sample
time. Observations, inference, terminal conditions and metric reduction
stay in Python. The bindings check model and array layouts and the
MuJoCo version before taking pointers to data owned by the episode.

Each implementation first runs a complete untimed replay. The benchmark
rejects any differing per-motion result, including differences between
repeats. Timed trials alternate order. The report records the source
hashes, reference throughput and measured speed ratio. Repeat with
`--profile delay20` and `--profile dr` to exercise perturbations. A speedup
on one model or host can be smaller on others, especially when policy
inference dominates. These timings do not enter the leaderboard.

## Complete a previously scored nominal checkpoint

Add `--reuse-nominal` to the `final` stage of `queue add` or `score-run` after the same checkpoint has a full nominal replay. Use the original batch size. The reader rebuilds all metrics from the per-clip evidence and checks the motion IDs, policy, parity checks, model, input library, simulator version, implementation and batching. Only delay and dynamics rollouts then consume simulation time. The new final summary records the original nominal evidence digests. A missing or incompatible source fails this explicit reuse request.
