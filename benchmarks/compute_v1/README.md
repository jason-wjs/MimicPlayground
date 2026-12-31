# Where did the four H100s spend their time?

During 18 h 4 min 46 s of monitoring, 126 completed training runs
accounted for **68.688 of 72.318 GPU hours**. This covers 94.98% of
the measured allocation. The mean device utilization was 85.30%.
The two quantities answer different questions.

Open **Compute** in the [explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#compute) to
inspect a slot or time interval. The [aggregate record](reservation.json)
covers 23:55:14 on December 28 through 18:00:00 on December 29, 2026
in Beijing time. The last training process finished at 17:53:37.
The denominator includes the remaining minutes.

| Slot | Runs | Training hours through save | Share of allocation | Mean GPU utilization | Time at ≥80% utilization |
|---|---:|---:|---:|---:|---:|
| 0 | 16 | 17.008 | 94.08% | 88.23% | 86.44% |
| 1 | 26 | 16.133 | 89.23% | 78.22% | 69.56% |
| 2 | 48 | 17.692 | 97.86% | 86.11% | 83.59% |
| 3 | 36 | 17.855 | 98.76% | 88.64% | 88.66% |
| Fleet | 126 | 68.688 | 94.98% | 85.30% | 82.06% |

## Which training runs contributed?

The [training ledger](../../src/mimicplayground/gpu_ledger.py) clips
each launch to the window, checks checkpoint digests and rejects
overlapping intervals on one card. Each interval ends at the last
eligible save. It includes initialization and compilation. It excludes
time waiting for a device, failed attempts, and time after a save
when no further eligible checkpoint followed.

| Training runs | Runs | GPU hours through save |
|---|---:|---:|
| MimicNow | 20 | 10.997 |
| NablaMimic | 16 | 18.956 |
| NablaMimic rotation pilots | 2 | 0.318 |
| PartyMimic | 27 | 13.994 |
| Cross-robot PartyMimic | 11 | 9.594 |
| XMimic | 15 | 3.707 |
| XMimic research | 35 | 11.121 |

The counts include calibration, short studies and repeats. The
[cross-robot runs](../../docs/paired304k.md) include the two initial
G1 and H2 trials and nine matched runs. The preliminary A3 run with
constraint overflow, memory allocation checks and debug jobs were
excluded. Three selected attempts failed, and three runs ended before
monitoring began. All six contributed zero seconds. Totals use unrounded
intervals. These hours describe the mix of experiments scheduled on
these cards. Use the individual [training clocks](../official_g1_v1/)
to compare methods.

Two [rotation pilots](../../docs/nabla-full.md) trained to 352 updates
and saved actors. Removing both leaves 68.369 GPU hours and 94.54%
coverage. Charging the additional 10 min 14 s back to 23:45 as wholly
unused on all four cards lowers that estimate to 93.66%.

## What did the devices report?

The [sampler](../../docs/execution.md#check-utilization-across-a-reservation)
covered all 260,344 device seconds using 15-second readings. A reading
holds until the next sample for at most 16 seconds. The final window
lasts just 286 seconds. The devices had at least 1 GiB allocated for
98.13% of observed time. Estimated board energy was 24.61 kWh.

The measurements include all users. Another process used slot 0
after release at the two readings at 17:59:14 and 17:59:29. Those
samples contributed 0.0115 percentage points to mean fleet utilization
and zero seconds to this project's training ledger.

Over 65,085 seconds the host cgroup averaged 44.40 CPU cores, with a
sampled peak of 163.85 GiB of anonymous memory. The OOM and OOM-kill
counters stayed flat. Anonymous memory excludes the file cache.
CPU MuJoCo replays continued after this window.

## Which training artifacts are still available?

The [training inventory](training.json) covers 144 completed training
directories on private persistent storage. It includes the 126 runs
charged to the reservation and 18 earlier runs. Summing the eligible
intervals again using the archived training clocks gives 68.687844 GPU
hours in the window. The earlier runs add no time.

| What the audit read | Count | Size |
|---|---:|---:|
| Complete training files | 9,254 | 412.62 GiB |
| Timed saves within those files | 5,530 | 185.87 GiB |

Every run contains the training log, environment, launch and timing
records, and a saved configuration. There are 126 `args.json` files
and 18 `config.json` files. All 5,530 timed checkpoint hashes agreed
with their training ledgers. For 47 runs the full file list, lengths
and hashes also matched an existing archive index. For the other 97
runs this audit establishes the reference for the other training files.
A second pass read all 144 directories in reverse order through the
command line. Every count and the combined SHA-256 matched.

The [verification command](../../docs/execution.md#audit-a-collection-without-copying-the-weights)
accepts this inventory as `--expect`. It needs the same private training
directories and can read them in any order. Evaluation outputs, data
and toolchains are outside the training inventory. The public file
contains counts, sizes and one aggregate fingerprint.

## Can we still rebuild the CPU results?

The [Official replay inventory](../official_g1_v1/comparison-replays.json)
covers all twelve formal BONES runs. It records 289 timed saves and
410 published replay stages across 2,070 files (21.32 GiB of logical
content). The 14 final stages include two earlier saves. Only the
twelve last eligible policies enter the fixed-budget comparison.

The [Budget30 inventory](../budget30_g1_v1/comparison-replays.json)
adds all twelve formal runs in the second recipe. Its 4,917 files
(49.61 GiB) cover 716 timed saves and 983 replay stages. The 16
development stages include four earlier saves. Across both recipes
the private views cover 1,005 timed saves, 1,393 replay stages and
70.93 GiB of logical content.

The [Full-323K Official inventory](../full323k_official_g1_v1/comparison-replays.json)
covers nine runs, 258 saves and 472 replay stages. The 2,048 files
represent 21.06 GiB. We regenerated all seven comparison files and
the training histories twice, first using the run directories and
then using the archive links and persistent motion store. The two
outputs agreed byte for byte. The [Full-323K report](../full323k_official_g1_v1/)
counts each nominal rollout once, even when a final stage reused it.

Across the three inventories, 9,035 file entries account for
91.99 GiB of logical content. This includes 1,263 timed saves
and 1,865 replay stages across 33 training runs. These totals
exclude the motion stores, build caches and temporary working space.

The private snapshots use symbolic links to files on persistent storage.
Every file matched a fresh read of the source. These are views of the
same bytes, so counting their size a second time would overstate the
storage used. Retain the original files at their recorded paths.
Moving or deleting an original breaks its link. The training inventory
above also overlaps with these files.

The [verification procedure](../../docs/execution.md#verify-a-cohort-of-replay-snapshots)
checks the private snapshots and the identities of the final policies.
We ran `mplay audit-replays --reproduce` on all twelve Official snapshots.
All seven comparison files matched the report at `288efa9` byte for
byte. A separate rebuild from the same snapshots reproduced all twelve
training histories exactly. The independent inventory also matched.
After adding joint stress counts, the same check reproduced the
seven files at `cdeb425` and returned the identical inventory.

For Budget30, a fresh reconstruction from all twelve snapshots
matched the seven comparison files at `ae06182` byte for byte.
The inventory matched all 4,917 files across 983 replays and
716 checkpoints. A separate check of the 512-motion development
replays reproduced the twelve corresponding histories in the
32-run release. The rebuilt comparison confirms the first passes
of 750.84 s and 750.51 s for MimicNow seeds 2 and 3.
The [pose tail study](../../docs/pose-tail.md) has its own inputs
and reproduction command outside those seven files.

Rebuilding a paired latency result also uses the two guarded CPU trials
per policy and the matching motion store. These external inputs must
be kept separately. The public aggregate contains no motion identifiers,
per-motion trajectories, weights or private paths.
