# Share a host across experiments

Use one private local disk pool and one [CPU pool](queue.md) per host. All
participants must see the same paths, devices, locks and queues. Keep the
inputs immutable and the training outputs separate. Use only trusted
commands, checkpoints and queues. These commands target Linux.

## Budget each write before acquiring a GPU

Create the pools once under a private local directory. Use existing
directories on the filesystems that will receive the writes. Set each
growth limit in MiB to cover its peak **additional** bytes, including
staging, logs and exports. Include the persistent destination if the
command also archives results. The floor applies to each device.

```bash
umask 077
mkdir -p "$LOCAL/disk" "$LOCAL/cpu"
disk=(--pool "$LOCAL/disk" --growth-mib "$SCRATCH" "$RUN_MIB"
      --growth-mib "$DURABLE" "$ARCHIVE_MIB" --floor-mib "$FLOOR_MIB")
mplay storage capacity "${disk[@]}"
mplay storage reserve "${disk[@]}" --protect "$STORE" --protect "$CACHE" -- \
  mplay train nablamimic --store "$STORE" --cache "$CACHE" \
  --out "$RUN" --python "$TRAIN_PY" --recipe budget30 --seed 1 --gpu-lock "$LOCK"
```

Capacity is a snapshot. Reserve repeats the decision under a directory
lock before launching the foreground command. Growth on the same device
adds up. Each participant holds its whole estimate until the last copy of
the reservation descriptor closes. This can temporarily double count
bytes already written. A full pool prevents launch. Use the wrapper for
each writer, and add a separate `--protect` for every input outside the
declared trees. Run commands directly. Daemons, wrappers that close file
descriptors, background children and cross-host filesystems can lose or
prolong a reservation. A reservation cannot enforce a quota on other
programs. A wrapped trainer rechecks the floor before GPU admission and when it observes a new checkpoint. A breached floor blocks admission or emits a warning during active training. Monitor real free space with `storage capacity` during a run.

For a shared cache, point both [Nabla builders](nabla.md) at the same
destination or use the same [FlashMimic store](adapters.md#flashmimic-on-bones-129k).
One builder writes a private staging directory, checks it and renames it
on the same filesystem. Other builders verify the published data.
Training readers lock the resolved directory. Keep links stable and use
a plain directory for building. A mismatched key, damaged table or
incomplete destination requires inspection. Existing unversioned caches
retain their original reader checks. Use a fresh location to get the
stronger builder, model and input checks.

## Reuse complete CPU evidence

```bash
mplay queue reuse-plan "$OLD_QUEUE" "$QUEUE" --workers 8
mplay queue add "$QUEUE" "$RUN" --stage final --store "$STORE" \
  --python "$EXPORT_PY" --reuse-from "$ORIGINAL"
mplay storage reserve --pool "$LOCAL/disk" --growth-mib "$SCRATCH" "$REPLAY_MIB" \
  --floor-mib "$FLOOR_MIB" --protect "$ORIGINAL" --protect "$STORE" -- \
  mplay queue run "$QUEUE" --workers 8 --pool "$LOCAL/cpu" \
    --pool-cpus 8 --pool-mib 16384 --yield-to-training "$LOCK"
```

Choose budgets from the host's available memory, CPU affinity and cgroup
limits. Give every dispatcher the same pool limits. Use the same existing
lock file as the trainer. A missing lock also blocks dispatch. The queue
checks the lock and any inherited disk floor at admission and batch
boundaries. Active batches may finish. Drain blocked jobs again after
capacity returns. Keep latency measurements on a separate reserved CPU.

The read-only plan searches completed jobs in the listed queues for
copies of the same run. It checks single full checkpoints with existing
exports and loads their ONNX policies on CPU. Missing exports, dynamic
selections, other stages and local results need dispatch-time checks.
The plan never edits a queued job. Choose the donor when submitting a
job. The same option works with `score-run` and `benchmark`. Use
`--adapter` as usual for external methods.

A matching training manifest, checkpoint ledger, weights, export, parity
input, XML, dataset selection, effective batch and runtime are required.
The scorer checks every row and copies both original evidence files for
a complete stage. A nominal donor for a final job saves only nominal
work. The CPU still runs delay20 and dr. Interrupted full copies require
[recovery](queue.md) or a normal resume. Latency is separate. Avoid
adding overlapping requests with different selectors.

For an isolated throughput experiment, use a spare CPU and a fresh output.

```bash
mplay replay-bench "$POLICY" --cpu "$CPU" --synthetic 96 --step-probe 96 \
  --buffered --repeats 3 --profile nominal --out "$WORK/probe.json"
```

The probe alternates the reference, compiled stepping and reusable
ONNX buffers. Any disagreement fails the probe. Replace `--synthetic 96` with `--store "$STORE" --full` to compare all
motions in the frozen length order. Budget for the entire run, including
warmups and every engine. The probe has no resume journal. Synthetic
throughput does not establish full-library speed or certification.

## Review scratch copies

```bash
mplay storage plan "$RUN" --scratch "$SCRATCH" --persistent "$DURABLE" \
  --queue "$OLD_QUEUE" --queue "$QUEUE" --pool "$LOCAL/disk" \
  --archive "$TRAINING_SNAPSHOT" --replay "$REPLAY_SNAPSHOT"
```

Include every root and queue. The run's own benchmark queue is also
checked. Add `--managed` only when all readers use this host's pool and
the inventory is complete. Otherwise the plan reports unknown readers.
The optional replay snapshot must belong to the same training run.
Archive links must stay within the durable root. Use independent
mounts and avoid bind aliases when interpreting allocated bytes.

A review lists only timed scratch weights with matching independent
copies. The observations can become stale immediately. Recheck readers,
links and hashes before any manual action. Keep unique results, archives,
replays, locks and partial work. No command here deletes experiment data.
