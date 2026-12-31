# Full-323K on the Unitree G1

[Official results](../benchmarks/full323k_official_g1_v1/) · [Explore the nine policies](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/full323k/official/comparison/trade) · [Changes on BONES](../benchmarks/g1_library_pairs_v1/)

Full-323K measures how well one policy learns a fixed library. Its protocol is `full323k-g1-h100-v1`. Keep results separate from the BONES-SEED protocol. Both use the same G1 control and CPU MuJoCo [replay rules](protocol.md).

| Ordered block | Global clip IDs | Clips | 50 Hz frames | Control hours |
|---|---|---:|---:|---:|
| BONES-SEED local-v003 | 0–129,513 | 129,514 | 47,333,530 | 262.24 |
| Motion Decode | 129,514–319,685 | 190,172 | 165,640,458 | 919.17 |
| 100STYLE | 319,686–323,438 | 3,753 | 3,532,894 | 19.61 |
| Full-323K | 0–323,438 | 323,439 | 216,506,882 | 1,201.02 |

One full pass has 216,183,443 control transitions before early terminations. This is 2.50 times the clip count and 4.58 times the control time of BONES-SEED. The final frame of each clip has no outgoing transition. A nominal success rate of at least 99%, 99.9%, 99.99% or 100% allows 3,234, 323, 32 or zero failures respectively.

## Provenance and exclusions

The first block preserves every original v003 metadata record, control row and clip ID. The two additions use only `motion_decode` and `100style` from the pinned `unitree_g1/train_manifest_s2_v6_super_plus.json`. Within each block we sort by the relative motion path. An allowlist excludes synthetic and augmented subsets. Existing BONES-SEED mirror clips stay in their original positions.

Each extra NPZ must contain finite 30 Hz float32 qpos with the G1 retargeting binding, a floating base and 29 joints in SDK order. The conversion uses samples at exact integer ticks from zero through the last complete tick. Positions and joints interpolate linearly. Root rotations use shortest-arc SLERP on normalized wxyz quaternions. Centered differences give the linear and joint velocities. The rotation increment between adjacent stencil endpoints gives world angular velocity. Boundaries use one-sided differences. No stencil crosses a clip boundary.

The builder rejects duplicate source intervals and overlap with held-out recording labels. The extension contains 96,336 distinct source paths. Removing segment and window suffixes for the overlap check leaves 85,008 training labels and 110 held-out labels with no intersection. All 193,925 added source intervals are distinct. Exact qpos hashing finds 189,646 unique arrays, with 3,901 repeat entries in Motion Decode and 378 in 100STYLE. These retain their source identities and contribute to clip-weighted coverage.

The original hold-out manifest has 105 BONES entries from 101 sources already represented by the fixed prefix. Those entries cannot support a generalization claim. The private `index.json` records exact content duplicates and lists hashed paths to exclude from any future unseen evaluation. All leaderboard coverage counts refer to clips.

## Build on an authorized machine

Prepare the Python environments and local-v003 prefix in the [running guide](running.md). Set `G1_RAW` to the authorized retargeted G1 directory containing both the training manifest and `heldout_manifest_full.json`. The inputs, caches, clip identities, policies and per-motion results are private. Keep all of them out of version control.

Budget about 150 GiB of local SSD space above the prefix and raw inputs, plus training outputs. The float32 reference array takes 61.3 GiB. The XMimic arrays take 33.5 GiB. Another 47.9 GiB is used by resumable conversion blocks in `.blocks/`. The directory can be left out when archiving a verified store.

```bash
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
FULL_STORE=$PWD/data/full323k-v1
.venv/bin/python tools/full_build.py --raw "$G1_RAW" --prefix "$STORE" --store "$FULL_STORE" --workers 4
CUDA_VISIBLE_DEVICES="" "$MN" tools/prepare_eval.py "$FULL_STORE"
CUDA_VISIBLE_DEVICES="" "$PY_TRAIN" tools/full_pack.py "$FULL_STORE" --workers 4
.venv/bin/python - "$FULL_STORE" <<'PY'
import sys
from mimicplayground import full
meta, states = full.library(sys.argv[1])
full.verify_compact(sys.argv[1])
print(meta["revision"], len(meta["motions"]), states.shape, meta["index_sha256"])
PY
```

An interrupted conversion resumes by rerunning the builder with the same paths. The builder checks each 256-clip block before reuse. Use `--stage convert` and `--stage assemble` for separate jobs. To overlap them, give the assembler a bounded wait such as `--wait-seconds 1800`. It reads each block only after the writer publishes its checksum. The library is published only after assembly. A published library or packed cache requires a fresh destination for a rebuild.

The [reader](../src/mimicplayground/full.py) pins the array, input selection, ordered names, taxonomy and evaluation fixture. The compact packer streams root positions as float32, the other 73 state columns as float16 and clip/bin indices as int32. It also computes XMimic's moment, posture and speed tables on CPU. The [XMimic adapter](../tools/full_xmimic.py) validates the loaded Full-323K identity in the trainer and sizes its padded tables to fit the larger library. Upstream files remain unchanged.

## Train and check a checkpoint

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/mplay train xmimic --python "$PY_TRAIN" \
  --store "$FULL_STORE" --recipe official --seed 0 --out runs/full-xm-s0
CUDA_VISIBLE_DEVICES="" .venv/bin/mplay score-run runs/full-xm-s0 --python "$MN" \
  --store "$FULL_STORE" --stage quick --select last --workers 4 --batch 8
```

Use seed 0 for calibration, then seeds 1–3 for paired comparisons. Keep `official` and `budget30` runs distinct. The systematic 4,096-clip screen and its smaller prefixes are development measurements. Full nominal coverage needs all 323,439 clips. Final evaluation runs all three profiles for 970,317 rollouts.

## Compare the Official trackers

The first comparison is designed for the last eligible saves at formal
seeds 1–3 of XMimic, MimicNow and PartyMimic. Compare each tracker at
its Official stopping point. The training times can differ. Use XMimic
as the reference throughout successive releases because it is the first
method with all three nominal results. This choice fixes the direction
of the paired checks. Every complete method pair is available under
**Robustness**. BONES retains its separate reference, PartyMimic.

A nominal replay establishes coverage for that policy. A ranked result
also requires the same policy under 20 ms delay and randomized dynamics,
and a single-core latency measurement. Here we use two guarded latency
trials per policy and rank on the first trial. For the nine-policy
comparison this design covers 8,732,853 policy, motion and condition
combinations. The nominal run contributes once. Use the original nominal
batches to finish a policy without repeating that work.

```bash
.venv/bin/mplay queue add "$Q" "$RUN" --python "$EXPORT_PY" \
  --xml "$XML" --store "$FULL_STORE" --stage final --select last \
  --batch 96 --reuse-nominal
```

Supply any adapter-specific arguments needed by the exporter.
Follow the [queue guide](queue.md#check-capacity-before-dispatch)
to choose CPU and memory limits. Add a policy to the report only
after validating all conditions. Use `report --paired-conditions`
and one `--latency-pair` per policy. For each release check the
[previous results](results.md#check-an-expanded-leaderboard) before
publishing additional rows.

Report nominal failures over the entire library, then compare mean
local MPJPE and horizontal drift over the same motions completed by
every policy in all three conditions. State the size of this shared
set. It can shrink as more policies join. Also report each policy's
full-library averages, which include the observed portions of failures.
The [nine-policy nominal comparison](shared-failures.md) uses a
different denominator. The [two stress tests](stress-overlap.md)
are also compared directly on nominal successes.

## Diagnose source weighting

Use the validated replay directory containing `summary.json` and `clips.jsonl`. The tool prints aggregates and excludes per-motion data.

```bash
.venv/bin/python tools/full_breakdown.py "$REPLAY" --store "$FULL_STORE"
```

For each profile, `by_subset` reports the usual clip-weighted metrics. `observed_subset_macro` gives equal weight to each represented subset. The 32-clip quick check contains 13 BONES-SEED and 19 Motion Decode clips. The 512- and 4,096-clip screens contain 6 and 48 100STYLE clips, respectively. Use those larger screens for a diagnostic covering all sources.

Two additional means apply only to the retargeted extension. `extension_source_macro` groups windows by exact source path. `extension_qpos_macro` groups byte-identical 30 Hz qpos trajectories. Each mean first averages measurements within a group, including failed clips up to termination, and then gives every observed group equal weight. These diagnostics do not modify the benchmark scores.

The [failure timing study](failure-timing.md) compares exposure in simulated
hours and counts failures at fixed horizons using the original reference
duration. It includes the commands and the aggregate format.

## Did the larger library change tracking on BONES?

The two libraries share 129,514 BONES motions. For each one, the clip ID,
control rows and corrected starting joint positions agree. The two
`initial[:129514]` arrays in the pinned evaluation fixtures have the
same shape (129,514 × 29), float32 type and SHA-256 digest
`5597643bef0dd8040fe6ac7fcaa1c5deeb1218f6efcd4ee0e0476f429d711882`
in C order. Randomized dynamics use the same global clip ID for the
random seed.

Use two published final policies with the same method, formal seed,
recipe and upstream revision. Pass their private `final` replay folders
in training-library order, BONES first. Both must have completed the
entire training library under all three conditions.

```bash
.venv/bin/mplay library-pair "$BONES_FINAL" "$FULL_FINAL" \
  --bones "$BONES_REPORT" --full "$FULL_REPORT" --method xmimic --seed 1 \
  --out runs/library-xm-official-s1.json
```

The report checks both simulator records and the two final policy
digests. It pairs successes and failures by motion ID. A loss is a
BONES motion completed only by the policy trained on BONES. A recovery
goes the other way. Paired errors use motions both policies completed.
The separate source table includes every motion through its last
executed step. Its three failure counts sum to the Full-323K total,
and its clip-weighted mean must reproduce the published local MPJPE.

Put the aggregate under `benchmarks/g1_library_pairs_v1/` and rebuild
the [explorer](results.md#rebuild-the-published-explorer). Select
either final save and expand **BONES → Full-323K**. The panel flags
different training implementations, including changes to data loaders.
Save times, data composition and dataset size can all change. This
diagnostic measures tracking on shared training motions. Each policy
keeps its own ranking and full-library denominator.

### Does a change on the original motions repeat across seeds?

The [transfer study](../benchmarks/scaling_g1_v1/) found lower average
pose error on the held-out sample with a larger training set. A separate
question is what happens to the motions both policies trained on. We
specified this analysis after the held-out study and the first full
nominal XMimic run, before the three final replays were available.

Pair the six official XMimic final policies by seeds 1, 2 and 3.
Use the identical BONES block described above. The primary comparison
is the change in nominal local MPJPE on the motions **all six** finish.
Calculate the mean over these motions for each seed, then average the
three paired changes with equal weights. A negative change favors
training on Full-323K. Report every seed, both directions of the
coverage change and horizontal root error on the same motions.

Also count the motions where both errors favor training on the same
library in every seed, where the two errors favor different libraries,
and where ties or reversals prevent a consistent direction. Keep these
strict comparisons separate from the size of the mean change. With
20 ms delay or randomized dynamics, compute the intersection again
within that condition. Keep the three groups separate.

Count failures over **all** motions for each source inside Full-323K,
including those outside the six-policy intersection. A failure on
every seed means all three policies trained on Full-323K failed the
same motion under the same condition. Check the per-source counts
against the [single-seed pairs](#did-the-larger-library-change-tracking-on-bones)
and the aggregate pattern across all three sources against the Full
condition report. Apply the same procedure to other complete cohorts.
The training data, compute time and sometimes implementation change
together. This comparison cannot separate their effects.

Run the three individual `library-pair` comparisons first. Both report
directories must include `conditions.json` from `report --paired-conditions`.
Pass the private final replay directories in seed order, alternating
the two training sets. Each directory must contain a complete three-condition
replay. No extra simulation is needed.

```bash
.venv/bin/mplay library-consistency \
  "$BONES_FINAL_1" "$FULL_FINAL_1" "$BONES_FINAL_2" "$FULL_FINAL_2" \
  "$BONES_FINAL_3" "$FULL_FINAL_3" --method xmimic \
  --bones "$BONES_REPORT" --full "$FULL_REPORT" --out runs/library-cohort.json
.venv/bin/mplay dashboard "$BONES_REPORT" "$FULL_REPORT" \
  --library-pairs runs/library-xm-official-s{1,2,3}.json \
  --library-consistency runs/library-cohort.json --out runs/library.html
```

For a combined release put the six-policy JSON in
`benchmarks/g1_library_pairs_v1/consistency/`. Open **BONES → Full-323K**
on a final checkpoint. **BONES across three seeds** shows how many
distinct motions were lost or recovered in at least one seed. These
sets can overlap. Change the replay condition to recompute the view.

In `overlap.failures`, the row index encodes failure after BONES
training and the column after Full training. The three low bits of
each index represent seeds 1, 2 and 3 in order. Cell [0][0] counts
shared successes. In `overlap.directions` the rows represent local
MPJPE and the columns horizontal drift. Index 0 favors BONES on every
seed, 1 is mixed or tied and 2 favors Full on every seed. The
`sources` counts use the failure index of the three Full policies.

## Separate held-out check

The original hold-out manifest supplies 296 candidate G1 clips outside the training extension. There is no observed overlap with the extension by source path, normalized recording label or exact qpos. The separate [window audit](../benchmarks/scaling_g1_v1/overlap.json) searched every training clip, including the unchanged BONES-SEED prefix. It found zero exact copies of a complete held-out 50 Hz joint sequence, even inside longer clips. The audit ignores the root transform and all velocities. It can miss partial copies, time shifts from resampling, new retargets and other near duplicates. This is a small test of transfer to the reserved sources. It never certifies training coverage.

| Subset | IDs | Clips | Unique qpos | 50 Hz frames |
|---|---|---:|---:|---:|
| 100STYLE | 0–48 | 49 | 45 | 44,707 |
| Motion Decode | 49–295 | 247 | 245 | 225,072 |
| Total | 0–295 | 296 | 290 | 269,779 |

Sort by the tuple `(subset, source_motion, src_frame_start, src_frame_end)`. The last two values come from the native retargeting record. Encode each sorted key as a compact UTF-8 JSON array with non-ASCII characters retained. Join the strings with a newline and no trailing newline. The SHA-256 digest is `0de70974864b7e896b9e0c1c2e0ec6ab065446a5c98392c2cf814d61bb2e54b7`. Cross-robot comparisons should verify this digest and compare source keys before matching by ID.

Six pairs of clip IDs have identical qpos and resampled rows. They are (2, 45), (26, 46), (35, 47), (40, 48), (175, 176) and (180, 181). The private library records both inclusive frame ranges for each pair. `--unique` keeps the lower ID in each pair, preserving the original randomization seeds. The resulting 290 references contain 264,005 control frames.

```bash
HELD=$PWD/data/g1-heldout296-v1
CUDA_VISIBLE_DEVICES="" "$MN" tools/full_heldout.py build --raw "$G1_RAW" --full "$FULL_STORE" --out "$HELD"
.venv/bin/python tools/full_heldout.py audit --full "$FULL_STORE" --store "$HELD"
.venv/bin/python tools/full_heldout.py evaluate "$ONNX" --store "$HELD" \
  --out runs/heldout-all --profiles nominal --workers 4 --batch 24 --resume
.venv/bin/python tools/full_heldout.py evaluate "$ONNX" --store "$HELD" \
  --out runs/heldout-unique --profiles nominal --workers 4 --batch 24 --resume --unique
.venv/bin/python tools/full_breakdown.py runs/heldout-all --store "$HELD"
```

The held-out tool uses the same CPU MuJoCo evaluator and 1 cm initialization rule. It uses its own `full323k-heldout-g1-v1` protocol, corpus checksums and replay directories. Supply the exported ONNX policy and its adjacent parity-check archive. For comparisons, keep the policy, model, split and profile identities explicit. Report seen and held-out results separately.

The audit first verifies both stores. For each potential match it uses the first two joint coordinates of the held-out midpoint to identify candidate alignments. It then compares all 29 joints at every tick, requiring the complete sequence to lie inside one training clip. Search blocks can split a match without affecting the result.

For two policies measured on the same held-out split, compare the intersection of successful clips.

```bash
.venv/bin/python tools/full_breakdown.py "$CANDIDATE" --store "$HELD" --baseline "$BASELINE"
```

The paired report counts recoveries, losses and shared failures over all selected IDs. It computes errors on common successes and foot slide on clips with measured contact for both policies. It also shows how the shared-success errors change when each source path or each distinct trajectory has equal weight. These groups can lose members when a policy fails. Read the coverage counts alongside the error means.

The [G1 training-set scaling results](../benchmarks/scaling_g1_v1/) include per-seed measurements and aggregates over the common successes of six policies.
