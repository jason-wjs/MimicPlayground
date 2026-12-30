# G1 at 30 minutes

**XMimic was the only method whose last save passed all 129,514 motions in all three seeds.** Median time to the first zero-failure save was 87.70 seconds for XMimic and 750.84 seconds for MimicNow. Continuing XMimic training to the deadline reduced median local MPJPE from 15.37 to 12.81 mm on the same complete library.

[Offline report](comparison/report.html) · [Speedrun](comparison/speedrun.csv) · [Fixed budget](comparison/fixed_budget.csv) · [Paired results](comparison/paired.json) · [Pareto frontier](comparison/pareto.json) · [Manifest](comparison/dataset_manifest.json)

## Last save within 1,800 seconds

Each cell with three counts lists failures in seed order 1 / 2 / 3. The remaining columns are medians. Errors include the executed prefixes of failed motions. Use the paired results below for accuracy comparisons.

| Method | Nominal | 20 ms delay | Combined DR | Local MPJPE, mm | XY drift, cm | Last save, s |
|---|---:|---:|---:|---:|---:|---:|
| XMimic | 0 / 0 / 0 | 18 / 7 / 22 | 7 / 4 / 7 | 12.81 | 3.30 | 1,793.75 |
| MimicNow | 0 / 0 / 3 | 14 / 32 / 14 | 3 / 6 / 5 | 19.77 | 5.43 | 1,792.89 |
| PartyMimic | 217 / 108 / 168 | 193 / 106 / 203 | 182 / 112 / 168 | 12.60 | 15.04 | 1,782.23 |

**Keep PartyMimic as the reference for local accuracy.** On motions completed by both policies in a matched seed, XMimic reduced drift by 77.8–78.7% and foot sliding by 15.7–16.6%. Its mean local error increased by 1.57–2.67%, within the 3% limit. Its P95 increased by 13.41–14.67%, above the 5% limit in all three seeds. MimicNow exceeded both limits. Neither challenger cleared every [regression check](../../configs/protocols/boneseed_g1_h100_v1.yaml).

For each XMimic seed, take the union of failed motion IDs across the three conditions. Those sets contain 24, 10 and 28 motions. Across seeds, 43 distinct motions failed at least once and three failed in every seed. These are useful targets for robustness work. The identities stay private.

## First pass and final quality

| First certified pass, s | Seed 1 | Seed 2 | Seed 3 |
|---|---:|---:|---:|
| XMimic | 61.11 | 112.98 | 87.70 |
| MimicNow | 861.52 | 750.84 | 750.51 |
| PartyMimic | Never | Never | Never |

MimicNow seed 3 passed every motion at 750.51 s, then lost three by the deadline. All 194 PartyMimic saves had at least one observed failure. Times refer to durable saves. The exact crossing between consecutive saves is unknown.

The [first-pass records](comparison/first_passes.json) link each certified nominal result to the saved weights and ONNX export. A full pass requires 47,204,016 control steps. One witnessed failure rules out an earlier save. XMimic seed 3 passed the 403-motion tail set at 61.07 s but failed one motion in the full replay. It reached zero at its next save. The interval between those saves was 26.63 s.

Only the nine last saves have all three conditions in this experiment. Earlier nominal passes enter the speedrun only. Blank times for lower coverage thresholds in the CSV indicate missing proof of the earliest qualifying save or a target never reached. Check the status column.

## Reproduce

Follow the [run instructions](../../docs/running.md) with `--recipe budget30`. Use the v003 hashes in the manifest, one H100 80 GB per run and seeds 1, 2 and 3. All runs started from scratch with warm caches. Extending the trainer limits can change the schedule and save cadence. Keep this comparison separate from the [official recipes](../official_g1_v1/).

Training and final replays used [5be0bb1](https://github.com/jason-wjs/MimicPlayground/tree/5be0bb1efa1689d3bb116a18fc7c781e08113823). Start with the 403-motion tail set from the public PartyMimic policy and run `--stage nominal --certify 100`. [c1007ed](https://github.com/jason-wjs/MimicPlayground/tree/c1007ede049c9781cfa56dc03ec1565fbdd5ecee) added optional `--fail-fast` for this step. The last pending candidate, MimicNow seed 2, passed every batch, so no truncated replay contributed to these results.

The host was shared, so timing is exploratory. We measured all nine final policies twice on the same pinned CPU core. P99 ranged from 2.97 to 18.89 ms in the first series and 1.70 to 6.48 ms in the complete repeat used for the table in the offline report. Some first-series P99.9 values exceeded 20 ms. Neither series establishes a hardware deadline guarantee.

The nine runs produced 582 eligible saves. The nine final three-condition evaluations total 1,274,215,479 control cycles. Running `mplay report` with `--baseline partymimic` independently on the local SSD and persistent copies produced byte-identical reports. Training and evaluation used the same fixed library. The results cover CPU MuJoCo simulation only.
