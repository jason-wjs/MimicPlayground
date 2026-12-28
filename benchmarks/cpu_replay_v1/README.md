# CPU MuJoCo replay measurements

These measurements use a single pinned thread on an Intel Xeon Platinum 8468.
The host was also running training and other CPU jobs. For each policy, use
the 512 BONES-SEED development motions and the corrected initial states.
The identities and control-step totals for the reference batches match
the [published development replays](../g1_dev_v1/bones129k.json).

## Batch size

Each rate is the number of executed control steps divided by the median
time of two full passes after warm-up. Compare rates within the same row.
The last column counts motions with any difference from the batch of 96,
including changes in the per-motion errors.

| Policy, seed 1 | Batch 96 | Batch 32 | Batch 192 | Changed motions, 32 / 192 |
|---|---:|---:|---:|---:|
| [MimicNow Official](batches/mimicnow-official-s1-nominal.json) | 1,203 | 1,124 | 1,217 | 0 / 0 |
| [NablaMimic Budget30](batches/nablamimic-budget30-s1-nominal.json) | 1,221 | 1,157 | 1,308 | 8 / 4 |
| [PartyMimic Official](batches/partymimic-official-s1-nominal.json) | 1,366 | 1,178 | 1,404 | 0 / 0 |
| [XMimic Official](batches/xmimic-official-s1-nominal.json) | 1,155 | 1,021 | 1,193 | 0 / 0 |

Rates are control steps per second. Each control step spans
four physics steps. The timer includes observation construction, policy
inference, integration and metric calculation. It excludes initial store
verification, loading the model, warming the runtime and writing results.
The files include raw durations and the peak process RSS across all passes.

All four policies had identical failure decisions and step counts at the
three sizes. For NablaMimic the largest per-motion MPJPE difference from
batch 96 was 5.75 × 10⁻⁷ mm or less. These small numerical differences
make exact replay sensitive to batch boundaries. Keep the original batches
when resuming a measurement or reusing nominal trajectories.

Use [the CPU benchmark commands](../../docs/queue.md) with
`--batches 96 32 192 --repeats 2 --profile nominal` and the final eligible
ONNX policy for each run. Worker throughput can vary with memory locality,
host load and policy size. Do not multiply a single-worker result by the
host core count to predict a full run.

## Four physics steps per control interval

The [step probe](../../docs/queue.md) compares the reference loop with one
compiled call for each four-step interval. Both paths use batch 96 and the
same CPU MuJoCo library. Each path gets a warm-up pass followed by two
measured passes in alternating order. The checks compare every reported
motion metric, including termination and contact. A mismatch stops the
probe. These timings come from a separate run from the batch sweep.

| Policy, seed 1 | Condition | Reference steps/s | Compiled steps/s | Change | Changed motions |
|---|---|---:|---:|---:|---:|
| [MimicNow Official](step/mimicnow-official-s1-nominal.json) | Nominal | 1,159 | 1,253 | +8.1% | 0 |
| [NablaMimic Budget30](step/nablamimic-budget30-s1-nominal.json) | Nominal | 1,279 | 1,456 | +13.9% | 0 |
| [PartyMimic Official](step/partymimic-official-s1-nominal.json) | Nominal | 1,295 | 1,458 | +12.6% | 0 |
| [XMimic Official](step/xmimic-official-s1-nominal.json) | Nominal | 1,179 | 1,262 | +7.1% | 0 |
| [MimicNow Official](step/mimicnow-official-s1-delay20.json) | 20 ms delay | 1,036 | 1,154 | +11.4% | 0 |
| [NablaMimic Budget30](step/nablamimic-budget30-s1-delay20.json) | 20 ms delay | 1,496 | 1,662 | +11.1% | 0 |
| [PartyMimic Official](step/partymimic-official-s1-delay20.json) | 20 ms delay | 1,343 | 1,456 | +8.4% | 0 |
| [XMimic Official](step/xmimic-official-s1-delay20.json) | 20 ms delay | 1,184 | 1,232 | +4.1% | 0 |
| [MimicNow Official](step/mimicnow-official-s1-dr.json) | Randomized | 1,134 | 1,262 | +11.2% | 0 |
| [NablaMimic Budget30](step/nablamimic-budget30-s1-dr.json) | Randomized | 1,305 | 1,326 | +1.6% | 0 |
| [PartyMimic Official](step/partymimic-official-s1-dr.json) | Randomized | 1,482 | 1,587 | +7.0% | 0 |
| [XMimic Official](step/xmimic-official-s1-dr.json) | Randomized | 1,143 | 1,176 | +2.8% | 0 |

Use `--step-probe 96 --repeats 2` with the corresponding `--profile`.
The twelve comparisons reuse the same 512 motions. Across 6,144
policy, condition and motion combinations covering 2,230,255 control
steps per pass, all reported metrics and termination decisions matched.
Agreement on this sample does not guarantee identical results on other
motions, policies or machines. All published scores use the reference loop.
