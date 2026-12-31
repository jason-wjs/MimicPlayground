# FlashMimic on BONES-129K

## Full-library results after 30 minutes

Sprint-88 achieved the lowest median nominal pose error but missed
the [controller gates](../../docs/protocol.md). Seeds 1–3 failed on
251 / 431 / 514 motions under nominal control,
634 / 824 / 864 with 20 ms of delay and 368 / 634 / 644 under
randomized dynamics. The three runs leave the
[Budget30 frontier](../budget30_g1_v1/) unchanged.

| Method | Nominal failures | Delay failures | DR failures | Nominal MPJPE | Delay MPJPE | DR MPJPE | Nominal drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| XMimic | 0 | 18 | 7 | 11.73 | 14.16 | 14.90 | 2.95 |
| MimicNow | 0 | 14 | 5 | 18.83 | 20.23 | 19.99 | 5.02 |
| PartyMimic | 168 | 193 | 168 | 11.11 | 11.33 | 11.38 | 13.18 |
| FlashMimic Sprint-88 | 431 | 824 | 634 | 10.42 | 14.96 | 11.74 | 7.52 |
| NablaMimic | 1,913 | 3,633 | 3,111 | 23.68 | 26.13 | 25.68 | 11.89 |

Each cell is the median of three CPU MuJoCo 3.7 replays, one per
training seed. Failure counts cover all 129,514 motions. Mean local
MPJPE (mm) and horizontal root drift (cm) use the **118,262 motions
completed in all 45 replays**. The [five-tracker chart](https://jason-wjs.github.io/MimicPlayground/study.html)
shows these CPU results by default. Select **Compare with MJWarp** to
recompute the comparison on the 117,593 motions shared by both engines.
The [paired study](../mjwarp_g1/) counts every change in pass or failure.

The [CPU table](cpu_budget30.csv) has one row per method, seed and profile.
To rebuild the CSV from the [paired report](../../docs/results.md#compare-each-tracker-across-control-conditions)
containing these 15 final policies, run the following from the repository
root. Set `REPORT` to the private report directory.

```sh
mkdir -p runs
.venv/bin/python -m tools.replay_study "$REPORT" > runs/cpu_budget30.csv
cmp runs/cpu_budget30.csv benchmarks/flashmimic_g1_v1/cpu_budget30.csv
```

The exporter checks the report and joins the shared errors in
`conditions.json` to the final policies in `dataset_manifest.json`.
Rebuilding with only the four original trackers gives 118,824 shared
successes. Changing the set affects the errors, while each replay
keeps its original failure count and step count.

On nominal motions completed by both controllers within each seed,
Sprint-88 reduced root drift by 42.4%, 40.6% and 42.3% against PartyMimic.
Its target rate rose by 15.9%, 14.5% and 15.0%. Seeds 2 and 3
also regressed on P95 pose error and delayed failure rate.

## Time to 99% coverage

The median training time to the first pass was **16 min 57.68 s**
on one H100, including startup and checkpoint I/O. CPU replay confirmed
each pass on all 129,514 motions. At most 1,295 failures are allowed.
None of the 180 saves reached 99.9%.

| Seed | First 99% (s) | Failures then | Earlier saves | Fewest proven failures before pass | Failures at 20 / 25 / 30 min | MPJPE (mm) at 20 / 25 / 30 min |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,137.86 | 1,144 | 37 | 1,406 | 791 / 302 / 251 | 14.23 / 12.09 / 11.70 |
| 2 | 1,017.68 | 1,196 | 33 | 1,354 | 872 / 594 / 431 | 14.41 / 12.62 / 12.18 |
| 3 | 1,017.45 | 1,276 | 33 | 1,359 | 786 / 392 / 514 | 14.19 / 12.57 / 12.21 |

The last column uses the same 128,022 motions completed by all nine
policies at the three fixed budgets. From 25 to 30 minutes, seed 3
improved local MPJPE by 0.36 mm, yet lost 241 successes and recovered
only 119 failures. We kept the last eligible save for each budget.

The [full replays](full.csv) report the first 99% pass and the three
fixed budgets per seed. `cpu_lost` and `cpu_recovered` compare adjacent
fixed budgets. `cpu_common` and the two errors use the nine-policy
intersection. The engine-specific columns count motions that failed
only on CPU or only on GPU for the same ONNX. GPU comparisons use
ordered MJWarp at batch 4,096.

At the three CPU first passes, GPU replay counted 1,144 / 1,202 / 1,290
failures in seed order. All three policies met 99% on GPU. The two engines
disagreed on 86 / 106 / 122 motions. We did not replay every earlier
save on GPU, so these times establish the first pass on CPU only.

## Sprint-88 at eight training budgets

We froze Sprint-88 after seed 0 and trained seeds 1–3 independently.
Each run kept all 129,514 motions active on one H100 80 GB, with 60
timely EMA saves and no skipped actor updates. The last saves reached
disk at 1,796.49, 1,796.35 and 1,797.58 seconds, respectively.
Each final policy passed the three-profile Quick controller check.

The three runs each peaked at 63,935 MiB of sampled GPU memory and
averaged 96.47–96.65% GPU utilization. The exported controllers met
the 20 ms control deadline in both pinned CPU measurements.

| Seed | P99, primary (ms) | P99, repeat (ms) | Slowest call across both (ms) |
|---:|---:|---:|---:|
| 1 | 2.482 | 5.876 | 13.194 |
| 2 | 2.662 | 6.900 | 10.272 |
| 3 | 6.026 | 5.806 | 15.153 |

Each measurement covers 9,413 batch-one calls on a Xeon Platinum 8468.
The timer includes observation construction, ONNX inference and target
calculation. Physics is excluded. These are observed latencies on a
shared host. Small differences between policies can fall within the
variation between cores.

### CPU learning curve

| Budget (s) | Quick failures | Dev failures | Screen failures | Dev MPJPE (mm) | Mean Dev progress |
|---:|---:|---:|---:|---:|---:|
| 60 | 31 / 31 / 31 | 499 / 498 / 500 | 4012 / 3989 / 4009 | 125.89 | 20.47% |
| 180 | 1 / 1 / 2 | 17 / 17 / 19 | 161 / 162 / 159 | 34.50 | 97.98% |
| 300 | 1 / 0 / 1 | 18 / 16 / 17 | 155 / 146 / 145 | 28.43 | 98.03% |
| 600 | 0 / 0 / 0 | 11 / 13 / 12 | 103 / 96 / 112 | 24.78 | 98.53% |
| 900 | 0 / 0 / 0 | 7 / 10 / 7 | 62 / 54 / 50 | 18.87 | 99.05% |
| 1,200 | 0 / 0 / 0 | 2 / 4 / 3 | 30 / 29 / 19 | 14.76 | 99.59% |
| 1,500 | 0 / 0 / 0 | 1 / 3 / 1 | 9 / 24 / 11 | 12.78 | 99.91% |
| 1,800 | 0 / 0 / 0 | 1 / 1 / 3 | 12 / 14 / 15 | 12.57 | 99.91% |

These are CPU MuJoCo nominal replays. Counts follow seed order.
The last two columns show the median of the three per-seed means,
including the executed part of each failed motion. The
[per-seed data](formal.csv) include save times, updates, policy
digests, 20 ms and randomized Dev results, and nominal Screen scores
at every budget. Quick uses 32 motions, Dev 512 and Screen 4,096.

From 1,500 to 1,800 seconds, median Dev MPJPE improved, yet seeds
1 and 3 missed more Screen motions. We kept the last eligible save
for every seed. The final policies' mean MPJPE on the same 4,070
Screen successes was 12.08, 12.68 and 12.85 mm
(1,475,399 control steps per policy). All three passed Quick by
600 seconds. Quick alone cannot establish full-library coverage.

### How do the five methods compare at equal training time?

All five Budget30 methods used the same 4,096 Screen motions.
Each entry is the median of seeds 1–3. Triples show 10, 20 and 30
minutes of training, in that order. The 30-minute drift column
measures horizontal root error.

| Method | Failures | Local MPJPE (mm) | Drift (cm) |
|---|---:|---:|---:|
| XMimic | 0 / 0 / 0 | 12.44 / 11.87 / 11.53 | 2.98 |
| MimicNow | 1 / 0 / 0 | 21.52 / 19.83 / 18.67 | 5.14 |
| PartyMimic | 9 / 5 / 2 | 12.41 / 11.64 / 11.18 | 13.40 |
| FlashMimic Sprint-88 | 103 / 29 / 14 | 21.34 / 12.10 / 10.41 | 7.62 |
| NablaMimic | 137 / 77 / 53 | 31.86 / 24.71 / 23.39 | 12.26 |

Accuracy uses the same 3,707 successes across all 45 policies
(1,316,518 steps each). Foot sliding uses the 3,697 with contact
in every replay. The [per-seed table](screen.csv) also tracks
motions lost or recovered since the previous budget. All CPU
replays use MuJoCo 3.7 and ONNX Runtime 1.32. XMimic, MimicNow
and PartyMimic used batch 48, FlashMimic and NablaMimic batch 96.
[Batch composition can affect individual outcomes](../cpu_replay_v1/#does-changing-the-batch-ever-change-a-failure-decision).

XMimic finished Screen in every seed by 10 minutes. At 30 minutes,
FlashMimic had the lowest local error on common successes. XMimic
had less than half its root drift. Screen cannot certify full coverage.

### Does training with delay help?

We kept **Sprint-88**. Training with delay reduced failures under
a fixed 20 ms delay in all three seeds on both engines. Under
nominal control, horizontal root drift exceeded the 5% regression
limit in every pair. On the motions completed by both controllers
within each seed, drift increased by 15.6% / 7.8% / 20.7%
on CPU and 15.6% / 7.9% / 20.7% on GPU.

Each arrow goes from Sprint-88 to the [delay variant](../../docs/adapters.md#flashmimic-on-bones-129k).
During training, the probability of delaying every command in an
episode by one control cycle rose from 0 to 15%. Within each seed,
both policies trained on the same H100. All six runs kept physical
randomization, used all 129,514 motions and saved 60 times in 30 minutes.

| Replay | Profile | Failures | MPJPE (mm) | Root XY (cm) | Target rate (rad/s) | Foot sliding (cm/s) |
|---|---|---:|---:|---:|---:|---:|
| CPU BONES | Nominal | 431 → 341 | 12.07 → 12.16 | 8.52 → 9.84 | 2.50 → 2.45 | 1.93 → 1.87 |
| CPU BONES | 20 ms | 824 → 452 | 16.69 → 13.44 | 10.49 → 7.32 | 4.95 → 2.58 | 3.64 → 1.97 |
| CPU BONES | DR | 634 → 431 | 13.41 → 13.09 | 7.61 → 8.10 | 2.90 → 2.52 | 2.74 → 2.40 |
| GPU BONES | Nominal | 417 → 351 | 12.06 → 12.18 | 8.52 → 9.84 | 2.50 → 2.45 | 1.94 → 1.87 |
| GPU BONES | 20 ms | 825 → 478 | 16.71 → 13.45 | 10.50 → 7.31 | 4.95 → 2.58 | 3.64 → 1.97 |
| GPU BONES | DR | 634 → 438 | 13.43 → 13.10 | 7.60 → 8.10 | 2.90 → 2.52 | 2.74 → 2.40 |

Each cell is the median over seeds 1–3. Failures cover all motions.
Quality uses the 126,836 motions completed in all 36 replays,
with 46,118,968 steps per replay. Sliding requires contact in
every replay (125,265 motions). We ran each GPU pair in one
process using ordered MJWarp, batch 4,096 and EPA capacity 128.
Ordered runs can differ from the [original GPU scores](../mjwarp_g1/).

Seed 1 improved from 12 to 10 nominal failures on CPU Screen, yet
failed 463 motions on the full CPU replay, up from 251. It lost 294
successes and recovered 82 failures. The [per-seed data](delay.csv)
include the smaller splits and separate seed 0 calibration.
`lost` and `recovered` compare training recipes. The GPU rows for
seeds 1–3 also report where the two engines disagreed on the same ONNX.

### Finding counterexamples with MJWarp

After training, we replayed all three final ONNX policies in
[ordered MJWarp](../mjwarp_g1/) and froze 384 motions for fresh CPU
replay. We ranked nominal failures by the number of policies that
failed, breaking ties by duration and motion ID. The
[candidate list](../../docs/queue.md#use-mjwarp-to-find-candidates-for-cpu-replay)
is private. Its SHA-256 is
`326ee60005aef4f8fac6a46a3dc8436babbbfdd577452c8ec2cd2fb627bffef6`.

| Seed | GPU failed on the list | CPU failed on the list | Both | CPU only | GPU only |
|---:|---:|---:|---:|---:|---:|
| 1 | 192 | 186 | 185 | 1 | 7 |
| 2 | 289 | 285 | 276 | 9 | 13 |
| 3 | 344 | 336 | 333 | 3 | 11 |

Full CPU replay reproduced the CPU failure set on these 384 motions
for all three final policies. Only CPU failures count toward v1. We
checked other saves still in contention on the same list, starting
fresh CPU rollouts from frame zero.
For every one of the **180 formal saves**, at least one CPU subset
exceeded the 129 failures allowed at 99.9%. The smallest verified lower
bounds across the 60 saves per seed were 183, 235 and 229. This rules
out an earlier 99.9%, 99.99% or perfect pass under the v1 witness rules.

For **99%**, each seed used 2,560 nominations from GPU replays at 600
and 900 seconds. Screen ruled out the save selected at 60 seconds.
The targeted CPU subset ruled out the other 29 saves through 900
seconds. We then combined GPU failures at 930, 960 and 990 seconds
within each seed and tested that list on CPU at all three saves.

The [witness table](witnesses.csv) records this stage, with 33 earlier
saves excluded per seed. Seeds 2 and 3 passed at the very next save.
For seed 1, reusing its list on the next four saves proved at least
1,534, 1,523, 1,537 and 1,406 failures, respectively. The following save
passed [on the full library](#time-to-99-coverage).

Subsets can overlap. We retain the largest count from one subset
per save. Targeted failures give a lower bound on the full failure
count. CPU batches held up to 96 motions. Batch composition can affect
outcomes, so a complete CPU replay takes precedence.

## Choosing a recipe

We chose **Sprint-88** for seeds 1–3. On the 4,096-motion screen it lost
14 motions, compared with 30 for Sprint. Changing the two hip pitch
drives during training also reduced pose error and root drift on the
same 4,049 completions. These are **seed 0 calibration results**.
All subsets come from the training library. They measure mastery of
a fixed library and do not estimate performance on unseen motions.

| Recipe | Dev failures, nominal / 20 ms / DR | Screen failures | MPJPE (mm) | Root XY (cm) | Foot sliding (cm/s) |
|---|---:|---:|---:|---:|---:|
| Aligned | 4 / 11 / 5 | 27 | 16.291 | 15.773 | 2.455 |
| Sprint | 4 / 2 / 6 | 30 | 16.474 | 14.016 | 2.420 |
| Sprint-88 | 2 / 2 / 2 | 14 | 12.537 | 8.426 | 2.030 |

Failures count all 512 Dev motions per condition and all 4,096 nominal
Screen motions. The last three columns use the shared Screen completions
(1,468,540 control steps, 100% progress). Foot sliding uses the 4,006
of these with contact in all three runs. The [calibration CSV](calibration.csv)
uses **all** motions per stage, including the executed prefix of each failure.
It gives every motion equal weight. Progress is a fraction.

At 180 seconds Sprint-88 completed Quick (32/32) while losing 15 Dev motions.
At 300 seconds mean nominal Dev MPJPE dropped from 34.39 to 27.38 mm
but failures rose to 17. A lower error alone cannot establish coverage.
Replaying the original full-library batches containing the 14 Sprint-88
Screen failures reproduced all 14 at the same failure steps.

## Did an earlier save reach 99.99%?

The v1 limit is 12 failures in 129,514 motions. Across **all 179
seed 0 saves**, the smallest number of failures witnessed at any
save was 15 for Aligned, 13 for Sprint and 13 for Sprint-88.
This rules out both 99.99% and 100% under the
[v1 witness rules](../../docs/protocol.md). The times to 99% and
99.9% remain unresolved.

The [witness counts](witnesses.csv) use the largest nominal failure
count from any one verified subset per save. Subsets can overlap.
For saves still in contention we replayed motions selected from
seed 0 failures, including Dev and Screen, from frame zero on CPU.
The numbers are lower bounds within this protocol. Batch composition
can affect marginal failures. A full replay takes precedence.

## Reproduction

Follow the [adapter setup](../../docs/adapters.md#flashmimic-on-bones-129k)
and [v1 protocol](../../docs/protocol.md). Use the same prepared BONES
store and unchanged G1 model for all recipes. The upstream revision is
[`f9c51ae`](https://github.com/caozx1110/FlashMimic/tree/f9c51ae00ee413aa55800bca8f782da349a1c8a2).
We used the adapter at `111a50a` for Aligned and Sprint, `dcf247b` for
Sprint-88 and `6f3f1a0` for the delay variant. All retained physical
randomization during training. The fixed delay and randomized replay
are independent checks.

For Sprint-88, prepare the store once as in the adapter guide. Keep
the adapter one directory below the repository root so it can locate
the pinned source. Use the same file [for export and replay](../../docs/adapters.md#train-once-and-submit-the-saved-policy)
with CPU batch 96. Repeat for seeds 2 and 3 with fresh output paths.

```bash
mkdir -p runs
FILE=$(mktemp runs/flash-XXXXXXXX.py)
git show dcf247b:tools/flash_adapter.py > "$FILE"
RUN=runs/flash-sprint88-s1
CUDA_VISIBLE_DEVICES=0 .venv/bin/mplay train flashmimic-sprint-88 --recipe budget30 --seed 1 \
  --repo "$REPO" --store "$STORE" --out "$RUN" --python "$PY" --adapter "$FILE"
```

### Seed 0 calibration costs

| Recipe | Peak sampled MiB | Timely EMA saves | Last save (s) | Last saved update | CPU P99 (ms), primary / repeat |
|---|---:|---:|---:|---:|---:|
| Aligned | 66,837 | 59 | 1,796.513 | 68,500 | 5.402 / 2.433 |
| Sprint | 63,935 | 60 | 1,797.351 | 152,400 | 4.148 / 2.508 |
| Sprint-88 | 63,935 | 60 | 1,796.273 | 152,250 | 2.027 / 2.505 |

Each run used one H100 80 GB for up to 1,800 seconds, including imports,
reference transfer and saves. All 129,514 clips stayed active and no actor
updates were skipped. Select the last observed save by each budget.
Aligned first saved at 60.161 seconds, so the 60-second row has no score.
Seed 0 used Screen only at 1,800 seconds. The CSV includes digests for the
selected ONNX and replay summaries. The source states have SHA-256
`088d5caaa935ca1fad9c6f09d0145fad12af1a97f2d5437b592a95cd5a5098ce`.

Replay used MuJoCo 3.7.0 and ONNX Runtime 1.32.0 on CPU. Each final
controller passed the three-condition Quick check. The largest absolute
ONNX fixture error across scored saves was 3.10 × 10⁻⁶. Latency uses
9,413 batch-one control calls per measurement on two different pinned
cores. The spread between measurements limits comparisons of small
differences. Keep seed 0 separate from the [Budget30 board](../budget30_g1_v1/).
