# BONES-SEED on one H100

**XMimic reached zero nominal failures in 51.23 s and 52.11 s in two independent runs.** The third run never reached zero. Only one of the three final XMimic policies retained full coverage. MimicNow reached zero once, at 893.25 s. PartyMimic had the smallest local pose errors on the paired successful motions.

[Offline report](comparison/report.html) · [Speedrun](comparison/speedrun.csv) · [Fixed budget](comparison/fixed_budget.csv) · [Pareto frontier](comparison/pareto.json) · [Paired results](comparison/paired.json) · [Manifest](comparison/dataset_manifest.json)

## Official stopping points

Each controller trained from scratch on one H100 80 GB. All controllers used the same 129,514 G1 motions for training and evaluation. This measures mastery of a fixed library. It does not measure generalization or physical deployment.

Failure counts below are in seed order 1 / 2 / 3. Each condition starts from the first frame on each motion. Save time and single-core P99 are medians over seeds.

| Method | Last save, s | Nominal failures | 20 ms delay | Combined DR | P99, ms |
|---|---:|---:|---:|---:|---:|
| XMimic | 62.50 | 0 / 1 / 1 | 56 / 36 / 66 | 23 / 17 / 25 | 2.69 |
| MimicNow | 893.19 | 3 / 0 / 1 | 37 / 26 / 39 | 31 / 9 / 13 | 1.41 |
| PartyMimic | 1,506.93 | 131 / 267 / 171 | 130 / 152 / 172 | 126 / 162 / 156 | 1.35 |

Compare local MPJPE only on motions completed by both policies in a matched seed. Relative to PartyMimic, mean local MPJPE increased by 19.0–24.6% for XMimic and 64.0–71.3% for MimicNow. Both improved coverage and root drift. Both exceeded the [mean and P95 error limits](../../configs/protocols/boneseed_g1_h100_v1.yaml) in all three seeds. Neither qualifies as a general replacement for the baseline.

## What a final checkpoint can miss

Each point on the [frontier](comparison/pareto.json) has complete three-condition evidence. For each first pass, every earlier save had at least one observed failure. The two earlier XMimic policies repeated their nominal results exactly on all 129,514 motions when evaluated again with the other conditions.

| XMimic | Save, s | Nominal failures | 20 ms delay | Combined DR | Local MPJPE, mm |
|---|---:|---:|---:|---:|---:|
| Seed 1, first pass | 52.11 | 0 | 28 | 23 | 16.02 |
| Seed 1, last save | 61.64 | 0 | 56 | 23 | 15.49 |
| Seed 3, first pass | 51.23 | 0 | 85 | 21 | 16.38 |
| Seed 3, last save | 63.16 | 1 | 66 | 25 | 15.81 |

For seed 3 the error comparison uses the 129,513 shared successes. Its last save tracked local poses more closely but lost one motion. Under delay, seed 1 regained 19 motions and lost 47. The net change alone hides that turnover. The [earlier policy records](comparison/first_passes.json) include the timed weight and ONNX digests.

## Transfer check

These are the same final weights evaluated along two paths. Each cell counts failed motions in seed order. The intersection counts motions that failed in both simulators for the same seed.

| Upstream path | Matched clips per seed | Upstream | CPU MuJoCo | Intersection |
|---|---:|---:|---:|---:|
| PartyMimic MJLab | 512 | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 0 / 0 |
| MimicNow Newton | 129,514 | 2 / 0 / 1 | 3 / 0 / 1 | 2 / 0 / 0 |
| XMimic actor bridge to Newton | 129,514 | 0 / 0 / 2 | 0 / 1 / 1 | 0 / 0 / 0 |

PartyMimic allocates one environment per motion, so its upstream check uses the development set. XMimic uses the authors' Newton evaluation bridge. Direct transfer from NablaEngine remains unmeasured.

For XMimic seed 2, batched ONNX, single-sample ONNX and the PyTorch actor all failed at step 130 in CPU MuJoCo. The height error was 0.250302 m against a 0.25 m limit. On a different motion in MimicNow seed 1, the ONNX rollout failed at step 266 and PyTorch finished all 435 steps. Identical-input action differences stayed below 0.000005, but contact counts diverged at step 31. The benchmark scores the ONNX deployment path.

## Reproduce

Use the [frozen code](https://github.com/jason-wjs/MimicPlayground/tree/5be0bb1efa1689d3bb116a18fc7c781e08113823), [commands](../../docs/running.md) and [protocol](../../docs/protocol.md). The local v003 build has 47,333,530 reference frames. Compare its hashes before training. The [seed 0 calibration](calibration/report.html) used earlier adapter revisions recorded in its [manifest](calibration/dataset_manifest.json) and stays outside the comparison.

The clock includes startup, loading, training and durable saves. Warmup is separate. The final SSD priming jobs took 169 s for PartyMimic, 614 s for MimicNow and 86 s for XMimic. They ran different workloads and include training. A repeated XMimic control took 62.04 s alongside other jobs and 61.73 s alone.

The nine formal runs produced 255 eligible saves. Start with the 403 failures of the public PartyMimic policy as the tail set. Use the full nominal stage to certify any possible first pass. For seeds 1 and 3 of XMimic, additionally run the final and latency stages on `ckpt_000950.npz` and `ckpt_000900.npz`, respectively. The 11 three-condition runs executed 1,557,385,281 control cycles. Independent report generation from local SSD and persistent copies produced byte-identical outputs. Blank milestone times indicate that the earliest save is unresolved or the target was never reached. The status column distinguishes the two.
