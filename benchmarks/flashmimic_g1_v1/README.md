# FlashMimic on BONES-129K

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
Aligned maps to `flashmimic`. The first two runs used the adapter at
`111a50a`, Sprint-88 used the revision at `dcf247b`. Keep each adapter
with its own exports. All three retain physical randomization in training.
The fixed delay and the v1 randomized replay are independent checks.

| Recipe | Peak sampled MiB | Timely EMA saves | Last save (s) | Last saved update | CPU P99 (ms), primary / repeat |
|---|---:|---:|---:|---:|---:|
| Aligned | 66,837 | 59 | 1,796.513 | 68,500 | 5.402 / 2.433 |
| Sprint | 63,935 | 60 | 1,797.351 | 152,400 | 4.148 / 2.508 |
| Sprint-88 | 63,935 | 60 | 1,796.273 | 152,250 | 2.027 / 2.505 |

Each run used one H100 80 GB for up to 1,800 seconds, including imports,
reference transfer and saves. All 129,514 clips stayed active and no actor
updates were skipped. Select the last observed save by each budget.
Aligned first saved at 60.161 seconds, so the 60-second row has no score.
Screen was run only at 1,800 seconds. The CSV includes digests for the
selected ONNX and replay summaries. The source states have SHA-256
`088d5caaa935ca1fad9c6f09d0145fad12af1a97f2d5437b592a95cd5a5098ce`.

Replay used MuJoCo 3.7.0 and ONNX Runtime 1.32.0 on CPU. Each final
controller passed the three-condition Quick check. The largest absolute
ONNX fixture error across scored saves was 3.10 × 10⁻⁶. Latency uses
9,413 batch-one control calls per measurement on two different pinned
cores. The spread between measurements limits comparisons of small
differences. Keep seed 0 separate from the [Budget30 board](../budget30_g1_v1/).
