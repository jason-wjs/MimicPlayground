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

Rates are control steps per second. Each control step spans
four physics steps. The timer includes observation construction, policy
inference, integration and metric calculation. It excludes initial store
verification, loading the model, warming the runtime and writing results.
The files include raw durations and the peak process RSS across all passes.

Use [the CPU benchmark commands](../../docs/queue.md) with
`--batches 96 32 192 --repeats 2 --profile nominal` and the final eligible
ONNX policy for each run. Worker throughput can vary with memory locality,
host load and policy size. Do not multiply a single-worker result by the
host core count to predict a full run.
