# Training larger motion libraries

The Full-323K reference contains 216,506,882 rows with 76 FP32 values each. The uncompressed state array alone occupies 61.30 GiB. Training processes use method-specific layouts. CPU replay always reads the original FP32 store, including the original initial-state corrections.

| Trainer | Resident reference | What changes on Full-323K |
|---|---|---|
| XMimic | Upstream compact representation | Versioned store validation and a separate compact manifest |
| MimicNow | FP32 root positions, remaining 73 fields stored in FP16 | Stream 262,144-row blocks directly into the final tensors. A full-size FP32 tensor never coexists with the compact tensor. |
| PartyMimic | All 76 state values in FP32 | Build contact flags and reset indices in bounded chunks. Rotate only requested velocity vectors into the local frame. |

The BONES recipes keep their original layouts. Both Official and Budget30
use `stream-fp32` for PartyMimic on Full-323K. The optional FP16 joint
velocity conversion requires a separate study. The loader targets the
default sampling recipe. Optional adaptive allocation would require
separate validation of its whole-library statistics.

## Validation

For a precision study, select the same library, seed, cache state and clock
limit with [two study commands](execution.md). PartyMimic accepts
`--layout stream-fp32` or `--layout compact-qd`. Both representations
store clip IDs in 32 bits, use the same 64-bit time bins and compute the
two Boolean foot contacts in bounded blocks of complete clips. They rotate
root velocities into the local frame after gathering the requested rows.
Only the second layout rounds joint velocity to FP16. Its state payload is
58 bytes smaller per frame, about 11.69 GiB less across Full. Whole-device
memory savings depend on simulator allocations and compilation.

The first [FP32 duration calibration](../benchmarks/g1_studies_v1/)
records the observed device high-water mark during policy updates and
the paired quality measurements at two checkpoints.

The following check uses the actual kinematics of the pinned G1 robot on
the fixed 512-clip development selection. It compares all the streamed
FP32 reference states, contact flags, sampling features and 10-step goals
against the original unbounded operations. A CPU run needs enough memory
for both development representations, plus filesystem cache for the store.

```bash
PYTHONPATH=src "$PARTY_PY" tools/verify_party_layout.py \
  --repo external/PartyMimic --store "$FULL_STORE" --device cpu
```

Run the training integrations in an environment with Torch, the pinned PartyMimic MJLab dependencies, the CPU evaluation dependencies and both upstream checkouts.

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/test_training_store.py
```

The tests exercise 2-frame clips and one-second boundaries, including a last frame exactly on the next bin. MimicNow's gathered state, joint goals, reset bins, IDs and dtypes must exactly match its native compact loader. For PartyMimic the reference test rounds only the 29 joint velocities, then compares poses, goals and diversity features with the existing FP32 implementation. Each training log records peak CUDA allocation during loading. A separate sampled device-memory trace includes the simulator, optimizer, compiler and framework reservations. The two measurements answer different questions.
