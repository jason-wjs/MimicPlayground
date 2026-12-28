# BONES-129K official results

Use the [offline explorer](../index.html) to switch between calibration
and comparison, filter by seed and inspect each policy. These results
use one H100 per run and the full 129,514-motion library. Training ends
at each method's official stopping point or the 1,800-second cap.
Each ranked policy has independent CPU MuJoCo evidence for nominal,
20 ms command delay and randomized dynamics, plus a single-core latency trace.

| Cohort | Checkpoint and screening data | Run provenance | Matched outcomes |
|---|---|---|---|
| Seed 0 | [Calibration](calibration.json) | [Manifest](calibration/dataset_manifest.json) | [Pairs](calibration/paired.json) |
| Seeds under comparison | [Results](comparison.json) | [Manifest](comparison/dataset_manifest.json) | [Pairs](comparison/paired.json) |

The [fixed-budget CSV](comparison/fixed_budget.csv) records the last eligible
save. The [speedrun CSV](comparison/speedrun.csv) distinguishes the first
certified pass from an observed pass with earlier checkpoints still unresolved.
The [frontier](comparison/pareto.json) requires complete nominal coverage.
PartyMimic is the reference for the paired improvement checks. Each pair
uses the motions completed by both policies for its error comparison.
Only matched seeds 1, 2 and 3 together can support an algorithm recommendation.

In seed 1, XMimic first completed the entire library at 52.11 seconds.
Its final checkpoint reached 100% nominal coverage, including 131 clips
that PartyMimic failed. On the 129,383 motions both completed, local MPJPE
was 15.46 mm for XMimic and 12.99 mm for PartyMimic. That increase exceeded
the [predeclared regression limit](../../configs/protocols/boneseed_g1_h100_v1.yaml).
Full coverage and accuracy measure different properties.

In seed 2, MimicNow first completed the library at 893.25 seconds.
XMimic failed one motion after passing all 512 development clips.
Both policies recovered all 267 motions missed by PartyMimic. The one
XMimic failure was a motion that PartyMimic completed. On the 129,246
motions they both completed, XMimic reduced mean root drift from 15.48
to 5.33 cm while local MPJPE increased from 12.62 to 15.73 mm.

The two seed results put XMimic from seed 1 and MimicNow from seed 2 on
the current Pareto frontier. The frontier describes individual saved
policies. A recommendation requires the complete three-seed comparison
and the checks above.

## What changed under delay?

The [paired conditions](comparison/conditions.json) report links each
nominal rollout to its delayed and randomized counterparts. PartyMimic
seed 1 failed 131 motions without delay and 130 with delay. Looking at
the individual outcomes reveals that 82 successes turned into failures
and 83 failures turned into successes. In seed 2, 75 successes were lost
and 190 failures recovered. The smaller total with delay does not imply
that delay helps on every motion.

The **Robustness** panel also compares error on the 128,763 motions
completed by all six current comparison policies in all three conditions.
For XMimic seed 1, mean local MPJPE on this set rose from 15.32 to
17.65 mm under delay. The membership of this set can change when more
policies are included. The full-library table retains every motion.

## Rebuild the explorer from aggregates

Run this Bash command from the repository root after installing the CPU
dependencies. The paired and provenance files are loaded from the directory
next to each JSON file. Raw policies and motion data are unnecessary.

```bash
.venv/bin/mplay dashboard benchmarks/official_g1_v1/{comparison,calibration}.json \
  --scaling benchmarks/scaling_g1_v1/summary.json \
  --cohorts benchmarks/scaling_g1_v1/cohorts/*.json \
  --diagnostics benchmarks/g1_dev_v1/{bones129k,full323k}.json \
  --out runs/official-results.html
```

See [publication and verification](../../docs/results.md) to produce an
independent release from authorized training and replay artifacts.
