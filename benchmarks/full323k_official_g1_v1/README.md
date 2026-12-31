# Full-323K Official results

The [interactive leaderboard](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/full323k/official/comparison/trade)
compares nine final G1 policies trained on the same 323,439 motions, with
one H100 per run. Seeds 1, 2 and 3 used each method's Official
stopping rule within 1,800 seconds. Training and replay use the same
library. See the [held-out study](../scaling_g1_v1/) for separate
transfer measurements. The [standard-control comparison](../../docs/shared-failures.md#results-for-the-nine-official-policies)
uses a larger common set because it only requires nominal completions.

## What did the final policies achieve?

**No Official policy finished every motion.** We verified at least
one nominal failure for each of the 258 eligible saves. A single
failure rules out an earlier save without a complete replay.
All final saves have complete replays. The [100% speedrun](comparison/speedrun.csv)
has no finisher and the [coverage-gated frontier](comparison/pareto.json)
is empty. Training time here means the timestamp of the last eligible
save, including setup.

| Tracker | Median save time | Nominal failures by seed | 20 ms delay failures by seed | Randomized failures by seed | Median controller P99 |
|---|---:|---:|---:|---:|---:|
| XMimic | 86.23 s | 55 / 75 / 64 | 529 / 845 / 693 | 241 / 247 / 241 | 6.00 ms |
| MimicNow | 892.79 s | 90 / 150 / 117 | 755 / 784 / 648 | 396 / 386 / 357 | 2.84 ms |
| PartyMimic | 1556.19 s | 1,379 / 1,076 / 1,186 | 873 / 756 / 751 | 919 / 786 / 789 | 2.75 ms |

XMimic reached its final save first and missed the fewest motions
under nominal control in every seed. PartyMimic had the lowest
local pose error in all three conditions on the shared motions below.
With nominal control its median horizontal root error was 22.68 cm,
compared with 6.52 cm for XMimic.

Each failure count uses all 323,439 motions. Read the three values
in seed order. The [single-core study](../cpu_replay_v1/latency-full-official.json)
contains two guarded runs per final policy. The first run supplies
the P99 even when the second was faster. All 18 P99 values were
below the 20 ms control period.

## How close is tracking on the same motions?

All nine policies completed **317,227 motions** in all three
conditions. For each cell we average the error on that fixed set
for each policy, then take the median over the three seeds.
Lower values indicate closer tracking. The [fixed-budget CSV](comparison/fixed_budget.csv)
also includes the executed part of failed motions, so its error
columns answer a different question.

| Tracker | Condition | Local MPJPE (mm) | Horizontal root error (cm) | Newly failed by seed | Recovered by seed |
|---|---|---:|---:|---:|---:|
| XMimic | Nominal | 13.44 | 6.52 | — | — |
| XMimic | 20 ms delay | 15.22 | 10.49 | 492 / 787 / 646 | 18 / 17 / 17 |
| XMimic | Randomized dynamics | 15.03 | 9.56 | 204 / 196 / 197 | 18 / 24 / 20 |
| MimicNow | Nominal | 20.26 | 11.86 | — | — |
| MimicNow | 20 ms delay | 21.51 | 17.14 | 716 / 706 / 579 | 51 / 72 / 48 |
| MimicNow | Randomized dynamics | 21.32 | 14.70 | 355 / 315 / 298 | 49 / 79 / 58 |
| PartyMimic | Nominal | 11.94 | 22.68 | — | — |
| PartyMimic | 20 ms delay | 11.78 | 16.53 | 475 / 426 / 380 | 981 / 746 / 815 |
| PartyMimic | Randomized dynamics | 12.01 | 18.94 | 463 / 403 / 350 | 923 / 693 / 747 |

**Newly failed** and **recovered** use all motions and compare the
same saved policy against its own nominal outcome. See the
[paired contrasts](comparison/paired.json) for comparisons against
XMimic, the preselected reference for this library, and the
[robustness panel](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/full323k/official/comparison/robust)
for direct tracker comparisons.

## Which failures would a fixed delay test miss?

For each final policy, keep the motions it completed under nominal
control. Replay each of those motions under 20 ms delay and again
under randomized dynamics (DR). The first five counts pool pairs
of policies and motions across seeds 1–3. **Missed** is DR only
divided by all new DR failures, including those found by both tests.

| Tracker | Eligible pairs | Delay only | Both | DR only | Neither | Missed | DR only by seed | Motions missed at ≥2 seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XMimic | 970,123 | 1,738 | 187 | 410 | 967,788 | 68.7% | 153 / 126 / 131 | 79 / 106 |
| MimicNow | 969,960 | 1,643 | 358 | 610 | 967,349 | 63.0% | 227 / 185 / 198 | 65 / 111 |
| PartyMimic | 966,676 | 984 | 297 | 919 | 964,476 | 75.6% | 340 / 316 / 263 | 59 / 67 |

The last column counts distinct motions that passed nominal control
in all three seeds. Its denominator counts those that failed DR in
at least two seeds. Its numerator counts those that also failed
the fixed delay test in fewer than two seeds.

On PartyMimic, adding 20 ms of delay reduced total failures in
every seed. Even so, the delayed run lost 1,281 previously successful
policy and motion pairs and recovered 2,542 others. Of 1,216 new
failures in randomized dynamics, the delay test missed 919.

See the [paired outcomes](comparison/conditions.json),
[analysis plan](../../docs/stress-overlap.md) and
[interactive counts](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/full323k/official/comparison/robust/stress).
DR changes gains, friction and delay together, so this comparison
cannot identify which change caused a failure.

## Evidence and reproduction

The [Full-323K protocol](../../docs/full323k.md) keeps the entire
BONES prefix and adds Motion Decode and 100STYLE. Each policy ran
under CPU MuJoCo with batches of 96. We verified and reused its
nominal result when replaying the two perturbations. This gives
8,732,853 policy, motion and condition combinations, counting each
nominal result once.

The [report](comparison.json) and [manifest](comparison/dataset_manifest.json)
bind the results to their training saves, ONNX exports, protocol,
simulator and latency records. The [inventory](comparison-replays.json)
covers 2,048 private files across 258 training saves. We rebuilt the
comparison from the run directories and again from the archived replay
links with the persistent motion store. Both produced identical files.
This checks reproducibility from saved evidence. It does not repeat
training or simulation. Public files contain aggregates and digests.
Compare [the two training libraries](../g1_library_pairs_v1/) on
their shared motions, or inspect [when failures occurred](../g1_failure_timing_v1/).

In a checkout of [the release](https://github.com/jason-wjs/MimicPlayground/tree/full323k-g1-v1),
verify the frozen [checksums](../full323k-g1-v1.sha256) and rebuild
the explorer offline after installing the locked dependencies.

```bash
sha256sum --check --strict benchmarks/full323k-g1-v1.sha256
uv sync --locked --python 3.12
.venv/bin/mplay verify-results benchmarks
```
