# Read the benchmark

Open [the explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html) to filter results.
For the numbers behind a chart, start with the question below. Each
report links to its aggregates and explains how the motions were selected.
The [first release audit](../docs/initial-results.md) checks which results
carried over when the comparison expanded to four trackers.

## Choose a controller

| Question | Report | Motions counted |
| --- | --- | --- |
| How soon did a saved policy finish every motion? | [Official recipes](official_g1_v1/) · [Speedrun CSV](official_g1_v1/comparison/speedrun.csv) | All 129,514 BONES motions for a pass. One counterexample rules out a perfect score. |
| Which final policies meet my time, error and failure limits? | [Budget30](budget30_g1_v1/) · [Fixed-budget CSV](budget30_g1_v1/comparison/fixed_budget.csv) | All 129,514 motions per condition, using the last eligible save by 1,800 seconds |
| How do the original recipes scale to a larger library? | [Full-323K Official](full323k_official_g1_v1/) · [Final policies](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/full323k/official/comparison/trade) | Count failures over 323,439 motions. Compare errors on the 317,227 that every final policy completed in all three conditions. |
| How did tracking on BONES change after training on Full-323K? | [Paired results](g1_library_pairs_v1/) · [Protocol](../docs/full323k.md#did-the-larger-library-change-tracking-on-bones) | Match policies by tracker and seed. Compare errors on the motions all six policies of one tracker completed in the selected condition. |
| What improved after the first complete pass? | [Budget30 example](budget30_g1_v1/#what-did-xmimic-gain-after-full-coverage) · [Training gains](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/gains) · [Protocol](../docs/after-coverage.md) | First certified pass and last save in the same run. Count new failures on all motions and compare nominal errors on shared successes. |
| Do the same motions improve for two trackers? | [Joint counts](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/sharedGains) · [Analysis](../docs/after-coverage.md#do-the-same-motions-improve-for-two-trackers) | Match XMimic and MimicNow on motions completed by all twelve policies. Require the selected change in each of the three seeds. |
| Did training longer recover the same motions it lost? | [Official and Budget30 pairs](g1_recipe_pairs_v1/) | One method and seed at a time. Errors use motions both policies finish. |
| Which changes repeat across seeds? | [Six-policy comparison](g1_recipe_pairs_v1/#do-the-same-motions-improve-each-time) | Motions completed by both recipes in all three seeds, with separate counts for lost and recovered motions |
| Do XMimic regressions repeat with new perturbations? | [Dynamics study](../docs/recipe-dynamics.md#results) | Six policies on 1,075 matched pairs, with one repeated draw and three new draws |
| Which randomized failures does a fixed delay miss? | [Official](official_g1_v1/#which-failures-would-a-fixed-delay-test-miss) · [Budget30](budget30_g1_v1/#which-failures-would-a-fixed-delay-test-miss) · [Counting rules](../docs/stress-overlap.md) | Nominal successes tested under both perturbations, counted per policy or per distinct motion |
| Does the same method track both pose and root more closely? | [Official](official_g1_v1/#when-do-pose-and-root-accuracy-disagree) · [Budget30](budget30_g1_v1/#two-methods-at-the-same-budget) | The same motions completed by both methods at all three seeds, for one replay condition at a time |
| How much would low-start errors have to fall to meet the P95 limit? | [Sensitivity study](../docs/pose-target.md#results) · [Try a reduction](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/robust/poseTarget) | All shared XMimic and PartyMimic nominal completions in each seed separately. Hypothetical changes leave the scores unchanged. |
| Does a larger training set help on unseen recordings? | [Motion scaling](scaling_g1_v1/) · [Explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#scaling) | The same 296 held-out motions across training sets |
| How does the robot change the outcome? | [G1, H2 and A3](../docs/paired304k.md) · [Explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#morph) | 296 matched intervals at each robot’s retargeted duration and at G1 duration |

Use seed 0 for calibration. Compare methods on matched seeds 1–3 under
one protocol. A blank first-pass time can mean earlier saves still need
testing. Check the status and the observed pass separately. The
[ranking rules](../docs/protocol.md#ranking-and-recommendation) explain
how a checkpoint can reach the frontier without establishing a method
recommendation.

## Diagnose an experiment

| Question | Start here |
| --- | --- |
| Does fast flat-ground training transfer to slopes and stairs? | [Five blind G1 trackers](terrain_g1_dev_v1/) · [Contact sensitivity](terrain_g1_dev_v1/#what-stops-the-robot-on-stairs) · [Terrain protocol](../docs/terrain.md) |
| How did FlashMimic perform on one H100? | [Five trackers](https://jason-wjs.github.io/MimicPlayground/study.html) · [Full BONES comparison](flashmimic_g1_v1/) · [Training adapter](../docs/adapters.md#flashmimic-on-bones-129k) |
| Does the same controller fail on the same motions on CPU and GPU? | [Paired MJWarp replays](mjwarp_g1/) · [Run a comparison](../docs/running.md#experimental-mjwarp-replay) |
| How does a 30-minute budget change Full-323K tracking? | [Official and Budget30 on GPU](mjwarp_g1/#how-do-the-two-recipes-compare-on-full-323k) · [54 replays](mjwarp_g1/full.csv) |
| Where are failures already known? | [Development replays](g1_dev_v1/) · [BONES Budget30 coverage](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/audit) · [Full-323K Budget30 coverage](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/full323k/budget30/comparison/nominal/failed/audit) |
| How often would a random check miss every failure? | [Sample sizes](g1_dev_v1/#how-often-would-a-random-sample-catch-a-failure) · [Random checks](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/sampling) |
| Which Full-323K Budget30 saves could still pass every motion? | [Screening costs and unresolved saves](cpu_replay_v1/#what-remains-after-screening-all-nine-full-budget30-runs) · [How to nominate motions](../docs/queue.md#test-slow-low-starts-from-motion-decode) |
| Did XMimic gain coverage and accuracy on Full-323K with a longer budget? | [Seed 3 comparison](../docs/after-coverage.md#full-323k-results-for-xmimic-seed-3) · [Both final policies](g1_curves_v1/nominal/xm-full-recipes.json) |
| Does NablaMimic track motions from earlier shards more reliably? | [Working sets and paired outcomes](../docs/nabla-access.md) · [Aggregates](g1_nabla_access_v1/) |
| When did tracking change during training? | [Checkpoint history](g1_curves_v1/) · [Explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#history) |
| What changed with more updates, smaller motion buffers or a new reward? | [Training studies](g1_studies_v1/) · [XMimic experiments](g1_research_v1/) · [Explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#studies) |
| Does the same seed reproduce across H100s? | [Six repeated XMimic runs and 18 pairs of exports](g1_research_v1/#repeat-the-same-training-on-a-second-h100) |
| Are low starts harder for the same recording? | [Start-height study](../docs/start-height.md) · [Official](g1_starts_v1/official.json) · [Budget30](g1_starts_v1/budget30.json) |
| Which early failures would a paired test miss? | [All Motion Decode starts](../docs/start-height.md#which-starts-do-the-pairs-miss) · [Counts by policy](g1_starts_v1/population/) |
| Do failures occur early or late in a motion? | [Full-323K timing](g1_failure_timing_v1/) · [Window definitions](../docs/failure-timing.md) |
| Which motions fail across training seeds? | [Three-seed overlap](g1_failure_timing_v1/#which-motions-fail-repeatedly) · [Joint timing histogram](g1_failure_timing_v1/xm-official-overlap.json) |
| Do the same motions defeat different trackers? | [Nine Official policies](../docs/shared-failures.md#results-for-the-nine-official-policies) · [Effect on BONES](../docs/shared-failures.md#changes-on-the-bones-block) |
| What did training cost and which weights were retained? | [Compute and archives](compute_v1/) · [Explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#compute) |
| What limits replay throughput and controller latency? | [CPU measurements](cpu_replay_v1/) · [Queue guide](../docs/queue.md) |

Each training set has its own 512-motion development sample. Use the
held-out set for comparisons across libraries. For a new tracker, start
with the [adapter tutorial](../docs/adapters.md), then [run the protocol](../docs/running.md)
and [verify the published files](../docs/results.md#verify-a-release-offline).
