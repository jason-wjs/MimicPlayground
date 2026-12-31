# Publish tracker results

Keep the run tree on authorized storage. Only aggregate reporting artifacts
belong under `benchmarks/`. Use the [hosted explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html) for sharing.
The local copy at `benchmarks/index.html` works offline without credentials.

## Link to an experiment

Select the experiment and panel, then use **Bookmark view**. The link
opens that dataset, recipe, seed cohort and panel with default filters.
For example, open the [Budget30 learning curves](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/curve)
or [Official trade-offs](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/official/comparison/trade).
To share a view across checkouts, append the part starting with
`#board/` to the recipient's own copy of the explorer. The link uses
names, so adding new experiments does not change its meaning. If a view
is missing in a release, the page displays a warning. Use **Download CSV**
to preserve a particular selection of policies and filters.

Under **Development results**, use **Bookmark selection** to preserve
the library, recipe, seed selection, condition and measure. The links
beside it open individual panels with the same five filters. For example,
[failure timing on Full-323K](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/full323k/official/comparison/nominal/failed/exposure)
opens all three formal seeds under nominal control. Filters inside a
panel, such as the time window, start at their defaults on a fresh page.

Under **Split failures at**, choose a cutoff to see failures through
that time and later in the same set of references. The table separates
failures on motions too short to reach the cutoff. Select **Whole motion**
for a single bar covering every motion in each source. The
[two-second example](../benchmarks/g1_failure_timing_v1/#would-a-two-second-replay-change-the-ordering)
shows why a short trial can favor a different policy.

Open [Random checks](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/official/comparison/nominal/failed/sampling)
to compare measured failure counts with three hypothetical sample
sizes. A policy appears only with evidence covering the entire library
under the selected condition. The [sampling calculation](../benchmarks/g1_dev_v1/#how-often-would-a-random-sample-catch-a-failure)
uses the number of failed motions. The fixed development set stays
unchanged. For direct comparisons of the same motions, place the
[`check-subset` reports](queue.md#do-the-same-motions-give-the-same-answers-in-different-batches)
for `dev` at the last save in `cpu_replay_v1/subsets/` or pass them to
`dashboard --subset-checks`. Include the corresponding dev records and
complete results. A final replay requires a matching leaderboard entry.
The explorer checks policy identities and reconciles each overlap table
against the two independent failure counts.

Under **Nominal coverage by checkpoint**, move the slider and use
**Bookmark save**. This link records the library, recipe, method, seed,
coverage target and one-based position in the run's checkpoint ledger.
The [fourth XMimic save](https://jason-wjs.github.io/MimicPlayground/explorer.html#coverage/bones129k/budget30/xmimic/2/100/4)
in Budget30 seed 2 took 112.98 s. Coverage evidence can change as new
replays arrive. To share either kind of link, copy its `#dev/` or
`#coverage/` fragment onto another copy of the same release.

## Verify a release offline

To reproduce a published comparison, check out its tag and verify
the corresponding checksum file before rebuilding the explorer.

| Comparison | Git tag | Verification command |
| --- | --- | --- |
| [BONES Official and Budget30](initial-results.md#four-tracker-snapshot) | [bones-g1-v1](https://github.com/jason-wjs/MimicPlayground/tree/bones-g1-v1) | `sha256sum --check --strict benchmarks/bones-g1-v1.sha256` |
| [Full-323K Official](../benchmarks/full323k_official_g1_v1/) | [full323k-g1-v1](https://github.com/jason-wjs/MimicPlayground/tree/full323k-g1-v1) | `sha256sum --check --strict benchmarks/full323k-g1-v1.sha256` |

After `uv sync --locked --python 3.12`, run the check from the repository root.

```bash
.venv/bin/mplay verify-results benchmarks
```

The command regenerates the CSV downloads and explorer in a temporary
directory and compares their bytes with the published files. It also
checks the manifest and protocol, paired motion totals, recommendation
thresholds, and Pareto dominance among the visible policies. For
Full-323K and its local v003 BONES block, it checks the pinned state,
fixture, selection and ordered-name digests. The public BONES archive
uses a separate revision with the same selection and ordered names.
Its state and fixture digests must be well formed and require the private
store for independent verification. For runs
with a matching nominal history, it recomputes all four coverage
milestones and the time between the first certified pass and the prior
save. A missing or inconsistent download or a stale page fails the check.
The command leaves the release untouched.

The JSON output counts groups, final policies (`runs`), frontier points,
matched histories (`verified_traces`) and baseline comparisons
(`seed_pairs`). It includes the SHA-256 of the rebuilt explorer.
The `replay_snapshots` count covers the final policies with a matching
[private replay inventory](execution.md#verify-a-cohort-of-replay-snapshots).
The public check compares policy identities and inventory totals.
Run `audit-replays --expect` on private storage to check the file contents.
Compare `verified_traces` with `runs` to see how many histories were
available. A release may omit the optional development reports.

This checks consistency across the published files. Verifying the actual
trajectories, looking for omitted checkpoints and reproducing per-motion
statistics still require the private evidence.

### Rebuild a report with fewer reads

If comparing the same final replays across many method pairs dominates
the build, use `mplay report --final-readers 1` with the original
report options. This retains columns of verified final measurements
in memory. Choose a larger limit only with spare cores and memory.
The [reproduction guide](execution.md#read-each-final-replay-once)
shows how to compare the results byte for byte and measure the cost.
This option affects reporting after simulation.

### Check an expanded leaderboard

When adding a method, adding seeds or finishing earlier replays, check
the same cohort in both releases. Keep each JSON file together with its
directory of tables. You can compare two snapshots without a training
checkout, simulator or weights.

```bash
.venv/bin/mplay check-extension \
  "$PREVIOUS/benchmarks/official_g1_v1/comparison.json" \
  benchmarks/official_g1_v1/comparison.json
```

Both cohorts must pass the report and download checks. The command
checks the protocol and hardware, retains each original fixed-budget
row and its provenance, and checks previously published paired
outcomes. It accepts additional coverage evidence. A certified time
must stay fixed, and a previously observed pass still bounds the
first pass. An older Pareto point may leave the frontier only when
a surviving point dominates it. The output names these points and
lists new runs and changes in coverage.

The shared motion set can shrink as the cohort grows. The output gives
both counts and the largest absolute change in nominal mean local MPJPE
on that set among the retained policies. For example, adding the first
NablaMimic Official seed reduced the common set from 128,533 to 123,361
motions. PartyMimic seed 1 changed from 12.76 to 12.31 mm on the shared
set. All nine existing full-library rows and all four frontier points
stayed identical. Adding the other two NablaMimic seeds then reduced
the set to 118,260 motions. The largest shift among the ten existing
policies was 1.07 mm, for NablaMimic seed 1. Its full-library error
remained 28.82 mm.

To reproduce this comparison from the repository history, run

```bash
dir=$(mktemp -d)
cohort=benchmarks/official_g1_v1
for revision in c96ba84 7dce873; do
  mkdir "$dir/$revision"
  git archive "$revision" "$cohort/comparison.json" "$cohort/comparison" \
    | tar -x -C "$dir/$revision"
done
.venv/bin/mplay check-extension \
  "$dir/c96ba84/$cohort/comparison.json" "$dir/7dce873/$cohort/comparison.json"
```

The check compares two aggregate reports. It cannot reconstruct the
shared IDs or prove which individual motions left the set. Run
`verify-results` on the full release as well to check checkpoint
histories, linked studies and the rendered page.

## Rebuild the README chart

Both sizes of the four-tracker figure use the same BONES tables as the offline
explorer. They show nominal failures by seed and withhold the median
training time and position error until all three formal seeds are
available. Each bar starts at zero and both recipes use the same scales.
The last eligible save can differ from an earlier speedrun record.

After replacing either BONES comparison, regenerate both sizes and
check every label and bar against the released CSV files.

```sh
.venv/bin/python tools/readme_chart.py benchmarks
.venv/bin/pytest -q tests/test_readme_chart.py
```

The five-tracker delay figure uses the [CPU study table](../benchmarks/flashmimic_g1_v1/cpu_budget30.csv).
The nominal and delayed bars use the same scales. Failure counts include
every motion and use a log scale of one plus the count so zero stays visible
as a label. Local MPJPE uses a linear scale and the same shared successes
for both conditions.

```sh
.venv/bin/python -m tools.study_chart benchmarks
.venv/bin/pytest -q tests/test_replay_study_page.py
```

## Rebuild the published explorer

Run the following command in a checkout with the CPU environment
installed. It reads the public aggregates directly. No training store,
GPU, upstream checkout or export environment is needed.

```bash
.venv/bin/mplay dashboard --benchmarks benchmarks --out runs/results.html
cmp runs/results.html benchmarks/index.html
```

Use a fresh output path. `--benchmarks` reads comparison and calibration
reports in `*_g1_v1` release directories. Official reports appear first,
with formal seeds before calibration. The command includes the scaling
summary and cohorts, G1 development results, training studies, research
comparisons and paired robot results when present. Keep drafts outside
the public directories. Files under `cpu_replay_v1/latency-*.json` add
cross-core timing checks for the same policies in the development panel.
The [NablaMimic working-set study](nabla-full.md) has a separate input.
Place its verified report at `scaling_g1_v1/nabla_fast.json` under the
benchmark directory, or pass `--fast-study` with individual inputs. The
panel only appears when complete BONES and Full pairs are available.
Use `scaling_g1_v1/long3600.json` for [one-hour library
pairs](../benchmarks/scaling_g1_v1/long3600.py), or pass `--long-study`
with individual reports. Add the corresponding
[`long_curve.json`](../benchmarks/scaling_g1_v1/long_curve.py) in the same
directory or pass `--long-curve` to include earlier checkpoints. Add
`mimicnow_clock.json` or pass `--long-clock` for the corresponding
[training costs](execution.md#where-mimicnow-spends-the-hour). This
study has its own panel and stays outside all leaderboard calculations.
To select specific inputs, use the individual options below in place
of `--benchmarks`.

In **Trade-offs**, **Robustness** or **Pareto frontier**, expand
**Checkpoint limits** to filter by training seconds, local MPJPE, root
drift, controller P99 and failure counts under any of the three conditions.
A time limit here
filters saved policies. To find the first successful save, use **Speedrun**.
Limits apply together to unrounded measurements. A missing measurement
cannot satisfy a limit. Changing a limit leaves the original Pareto set,
method summaries and readiness for recommendation unchanged.

Choose **Download CSV** above the table to save the displayed rows
in their current sort order. The download works offline. It carries
the protocol, library, recipe and seed cohort, with unrounded values
and empty cells for missing measurements.

- **Trade-offs**, **Robustness** and **Pareto frontier** export all 15
  selectable measurements. `saturation` is a fraction. The table shows
  its percentage. `on_frontier` is evaluated against the original group.
- **Speedrun** exports the selected success target, evidence status,
  certified time, observed time and the available save interval.
- **Learning curves** exports one row per 4,096-motion screening save.
  These rows carry no full-library certificate.

### How soon did one checkpoint meet my quality limits?

Select **Speedrun** and then **100% + my limits**. This option appears
when the explorer has a checkpoint history for every listed run. Try
a local MPJPE limit of 16 mm and a randomized-dynamics (DR) failure limit
of 40. These example bounds were chosen after the experiments. Every
limit must hold at the same save, alongside zero nominal failures and
three complete replays. A single witnessed nominal failure disqualifies
a save. Published measurements that already exceed a limit can also
rule it out. Missing measurements cannot establish a pass.
For example, if a complete nominal replay already exceeds the MPJPE
limit, a [quality replay job](queue.md#budget-one-stage-toward-a-quality-target)
can skip the two stress tests. A subset mean cannot justify that exclusion.

[XMimic official seed 1](../benchmarks/official_g1_v1/comparison.json)
first finished the library at 52.11 s with a local MPJPE of 16.015 mm.
At 61.64 s it achieved 15.492 mm. Both saves had 23 DR failures. With
the 16 mm limit, 61.64 s is the observed upper bound. The first save
that still needs evidence is at 54.37 s. Moving the limit to 16.1 mm
certifies the earlier 52.11 s save for this exploratory query.
The filter never changes the official thresholds or ranking.

For a planned comparison, [set the gates when publishing](running.md#quality-limits).
Choose **100% + report limits** to inspect that decision. The CSV
download distinguishes report limits from exploratory ones and includes
the active bounds. Saturation uses a fraction from zero to one.

| Evidence | What the time means |
|---|---|
| Certified | This save passed and every earlier save was ruled out. |
| Unresolved | An earlier save needs evidence, or no pass is known and at least one save is still in contention. |
| Not reached | Every save failed coverage or missed a limit. |

The explorer uses the final saves, earlier frontier saves and published
checkpoint checks. It leaves a save unresolved when a private replay
has no corresponding public measurements. The next nominal check in
the coverage history can differ from the first pending quality check.

### What changed after the first pass?

In **Speedrun**, select the 100% threshold and a run that achieved it
before its last save. **After full coverage** shows additional training
time and any motions lost by the final policy. A lower mean error can
hide deterioration on individual motions. Read the lower and higher
counts and the 95th percentile change on the same shared successes.
The [measurement protocol](after-coverage.md) explains why a
nominal-only first pass can support this comparison. The panel is
absent for incomplete certificates and reports without paired evidence.

To follow the same motions through intermediate saves, open
[checkpoint gains](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/gains)
and select a study with a [failure history](after-coverage.md#when-did-the-motions-lost-at-the-deadline-start-failing).
Drag the save control or use the arrow keys. The counts cover the
motions selected at the reference seed's last save. A zero in a
selected batch cannot certify a full pass.

To compare XMimic and MimicNow, open [Gains across trackers](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/budget30/comparison/nominal/failed/sharedGains).
Select an error change of 1, 2 or 5 mm and choose improvements or
regressions. Each motion must meet the threshold in all three seeds
of a tracker. The highlighted row and column together show motions
meeting it for either tracker. Their intersection counts motions
meeting it for both. The table below uses the same motions completed
by all twelve policies for every error change. See the [counting
rules](after-coverage.md#do-the-same-motions-improve-for-two-trackers).
Choose **Group motions by** to recalculate the expected count within
the selected height or duration bands. The [grouped comparison](gain-strata.md)
shows how the answer changes when both are used.

### Inspect a Pareto decision

Select a point in **Trade-offs**, **Pareto frontier** or **Robustness**
and open **Why this result?** beneath the chart. For a fully covered save
the selector lists other frontier saves in that experiment. A dominating
save is selected first when available. Compare the seven criteria with
delay failures, root drift and P99 control time. A policy can be better
on any of these last three measures while missing the frontier.

For example, choose **Budget30** and click XMimic seed 3. Seed 1 matches
its seven failures with randomized dynamics and has lower values on
the other six criteria. Seed 3 still has a lower P99. The differences
use the unrounded measurements, including when the displayed values
round to the same number. The comparison spans the complete experiment
even if the other seed is hidden. Check **Robustness** to compare errors
on motions that every final policy completed.

For a question about training consistency, select a comparison group
in **Trade-offs** or **Robustness**. Check **Require all three seeds to
meet the limits**. Each method must have a final eligible save for each
of seeds 1, 2 and 3. The table shows missing saves and unmet limits for
each seed. Choosing one seed for the chart leaves all three in this check.
Earlier Pareto points and calibration results do not substitute for a
missing final policy.

For example, in [BONES official](../benchmarks/official_g1_v1/) set the
save time to 900 seconds and nominal failures to 1. XMimic meets both
limits on all three final policies. MimicNow seed 1 missed the failure
limit. Tightening the nominal limit to zero rules out both methods
despite individual seeds with complete coverage. This filter does not
test paired regressions or replace the [recommendation criteria](protocol.md#ranking-and-recommendation).

With Playwright for Python and Firefox already installed, run
`python tools/check_explorer.py runs/results.html` to test the generated
file offline at phone and desktop widths. It checks the embedded cohorts
and display filters and rejects requests for external resources.

In **Training studies**, select a measure, a checkpoint comparison and
a control condition. When a single study contains the same comparison
for seeds 1, 2 and 3, **Does the change repeat?** shows all three
differences and their median. Click a seed to check which policy
recovered or lost more motions. Differences subtract the first column
from the second. Saturation uses percentage points. Missing values
leave the median blank. A smaller error on one seed may apply to a
different set of shared successes than on another.

The panel matches time cuts for duration experiments and update counts
for fixed-update experiments. Final saves in a time-limited precision
study can have different update counts. Seed 0 stays separate.

For [XMimic research runs](../benchmarks/g1_research_v1/), the
**Per-motion changes** strip counts shared successes with lower,
unchanged and higher local position error. The median is taken after
subtracting the two measurements for each motion. A lower P95 can
coexist with higher error on most motions. To check this, select
**Difficult motions** at 72,000 updates and switch between local
MPJPE and P95.

Under delay and randomized dynamics, the panel also shows how much
each policy's mean error changes from nominal on motions completed
by both policies in both conditions. The last difference subtracts
the baseline change from the candidate change. A negative value
means the candidate added less error under the perturbation. Check
the two absolute errors as well, since a less accurate nominal
policy can still have a smaller increase.

To align a native training trace with policy replays, pass the output of
`tools/nabla_transition.py` to `dashboard --nabla-traces` alongside
`--curves` with its matching [update history](../benchmarks/g1_curves_v1/).
The `--benchmarks` mode finds these traces in `g1_curves_v1/traces/`.
The trace panel follows the selected seed. It aligns the plots when
the horizontal axis shows training updates. No CPU score is inferred
between saved policies.

## Pair the two recipes on the full library

Use two completed three-condition replays for the last eligible saves
of one method and formal seed. Pass the private `final` directories in
the same order as the reports, official first. For example, after
generating both releases, set `OFFICIAL_FINAL` and `BUDGET30_FINAL` to
the corresponding directories beneath `eval/<checkpoint>/`.

```bash
.venv/bin/mplay recipe-pair "$OFFICIAL_FINAL" "$BUDGET30_FINAL" \
  --official benchmarks/official_g1_v1/comparison.json \
  --budget30 benchmarks/budget30_g1_v1/comparison.json \
  --method xmimic --seed 1 --out runs/xm-s1.json
```

The command recomputes both summaries, aligns full-library IDs and
checks the simulator, data, training implementation, hardware class and
ONNX policies against the two reports. The digest in each aggregate
binds both sets of weights, policies and save times. Adding a seed or
changing frontier membership leaves existing comparisons usable.

Place the [aggregate](../benchmarks/g1_recipe_pairs_v1/) in
`benchmarks/g1_recipe_pairs_v1/` for automatic inclusion, or give
`dashboard` both reports and `--recipe-pairs runs/xm-s1.json`. Select
a final save in either group and switch conditions in **Official →
Budget30**. The comparison always uses that direction. An earlier
frontier save instead shows changes within its own training run.

Two final scores can both be valid and have different training code,
hardware, data or simulation settings. When the manifests document
such a difference, the inspector identifies the category. The
`recipe-pair` command lists the exact fields that differ. A missing
run or unpublished pairing alone does not imply a mismatch. Preserve
the independent reports and repeat the experiment with matched settings
to measure the effect of a recipe change.

### Check whether the same motions improve across seeds

Generate the three individual recipe comparisons first. For a method
with all three matched seeds, supply the six private `final` directories
in seed order. Within each pair the official policy comes first.

```bash
.venv/bin/mplay recipe-consistency "$O1" "$B1" "$O2" "$B2" "$O3" "$B3" \
  --official benchmarks/official_g1_v1/comparison.json \
  --budget30 benchmarks/budget30_g1_v1/comparison.json \
  --method xmimic --out runs/xm-consistency.json
```

The command validates each replay against its policy and counts outcomes
for every motion in each condition. Put the aggregate in
`g1_recipe_pairs_v1/consistency/` under the benchmark directory, or pass
`--recipe-consistency` together with the three `--recipe-pairs` inputs.
The explorer checks the pattern counts against all three individual
comparisons and both recipes' failure patterns. Select any of the six
final saves and open **Do changes repeat across seeds?**. Changing the
condition recomputes the common set. Choosing one seed for the chart
still leaves all six policies in this comparison.

The [outcome counts](../benchmarks/g1_recipe_pairs_v1/consistency/)
use one letter for each seed in order. On shared successes, B, T and
W mean lower, equal and higher local MPJPE under Budget30. L means
Budget30 lost an official success, R means it recovered a failure and
F means both policies failed. For example, a motion counted under
`LRB` failed only under Budget30 in seed 1, only under the official
recipe in seed 2, and had a lower error under Budget30 in seed 3.
It contributes once to each of the loss and recovery totals. It stays
outside the six-policy error comparison.

The `minimum_mm` entries count motions with an improvement or a
deterioration of at least the stated size in **every** seed. Each
entry lists the number with lower error first and higher error second.
Changes of 3, 2 and 0.8 mm in the same direction would miss the 1 mm
cutoff. The thresholds are descriptive and leave leaderboard eligibility
unchanged.

To check whether large changes cluster by duration or starting height,
add `--store "$BONES"` to the `recipe-consistency` command. The store
must match the policies' states, fixture and library revision. The
published `duration_height` table uses 50 Hz control intervals and
the first frame's pelvis height. Each cell lists four counts in order.

1. All motions in the duration and height group.
2. Motions completed by all six policies under this condition.
3. Motions with at least 5 mm lower MPJPE in every seed.
4. Motions with at least 5 mm higher MPJPE in every seed.

The last two counts use only the common successes. Group sizes must
match across conditions and across studies of the same state array.
In **Do changes repeat across seeds?** switch between **5 mm by
starting height** and **5 mm by motion length** to see rates within
each group. The JSON preserves their joint counts.

To test whether those changes persist under different perturbations,
see the [matched dynamics experiment](recipe-dynamics.md). It compares
three new random draws and keeps the original benchmark scores intact.

## Compare BONES and Full after one hour

Choose **One-hour scaling**, a training method, a replay condition and
a seed. Each pair uses the [same physical GPU and initial compiler
cache](execution.md) with the same streaming loader. Both clocks start
before process initialization. The bars compare mean local MPJPE on the
reserved motions both policies completed. Read the failure counts and
actual update counts alongside the bars. The last save can precede the
hour, especially with a periodic checkpoint schedule.

The panel shows each method as soon as a complete seed pair is available.
Its three-seed mean and sample standard deviation use the intersection
of six controllers for that method and condition. Changing methods can
change the intersection. Moving from BONES to Full changes both training
duration in motion hours and the distribution of motions. A single
pair cannot separate the effects of those changes.

**How the gap changes during training** uses the last checkpoint observed
by 15, 30, 45 and 60 minutes. The table gives the actual times and the
update counts available from the logs. Failures always count all 296
motions. To compare local MPJPE and horizontal root drift over time, the
plot holds the motions fixed across all eight controllers for a seed or
all 24 for the three-seed mean. The table includes the sample standard
deviation for that mean. A motion that fails early can still enter the
final pair above the plot, so the two 60-minute values may differ.
Earlier replays can arrive later. The plot appears for a seed only after
both histories match the two final checkpoints and policies.

## Compare working-set coverage with control quality

For tracking on the training library, [compare NablaMimic by shard
order](nabla-access.md). The analysis uses the final BONES score of
every formal seed. It appears under **Robustness** when the release
includes verified shard counts.

**NablaMimic working sets** plots the time of the last saved actor.
The tick on each bar marks the first save after the trainer could
use every shard. The actor saved during an exchange still reflects
the preceding working set. A missing tick means the last actor lacked
access to part of the library. The counts track availability. They give
no guarantee that the sampler visited a particular motion.

Select a condition and a seed. Each row uses all 296 reserved motions
to count failures, losses and recoveries. Its errors use only the
motions both controllers completed. When all three pairs are available,
the summary below the table uses one intersection across all six
controllers. The study stays outside the official and Budget30 rankings.

## Compare saved policies along a training run

Open **Checkpoint history** and choose a seed, metric and condition.
Select any saved point to inspect changes from the preceding save.
Switch between save time and update number when both are available.
The [published histories](../benchmarks/g1_curves_v1/) use the same
512-motion selection as the development table. The **Learning curves**
tab in the ranked panel uses a separate 4,096-motion nominal screen.

Use `mplay learning-curve` with completed G1 runs of the same method,
implementation, recipe, dataset and budget. Each requested save needs
its own three-condition `dev` replay. Keep the weights, ONNX files,
parity checks, clock ledger and per-motion logs in the run directory.

```bash
.venv/bin/mplay learning-curve "$RUN" --store "$BONES" \
  --updates 43000 43500 43750 44000 44500 --out runs/by-update.json

.venv/bin/mplay learning-curve "$RUN1" "$RUN2" --store "$BONES" \
  --before 1800 10800 21600 --out runs/by-clock.json

.venv/bin/mplay learning-curve "$NATIVE_RUN" --store "$BONES" \
  --trainer-before 1800 10800 21600 --out runs/by-trainer.json
```

The first example selects exact updates from a long NablaMimic run.
The second compares two seeds using the last durable save at or before
each observer time in seconds. Each cutoff must select a distinct save.
For native six-hour runs the output also records the trainer time just
before each save. Setup and checkpoint I/O can separate the two clocks.
The last example uses that internal time to select the checkpoints.
It requires a verified native timeline and may select a policy saved
after the corresponding wall-clock cutoff. Changing the horizontal
axis in the explorer only redraws the same selected policies.

The experiment selector lists the first and last requested times or
updates. For a tracker with frequent early failures, include a second
history that starts later. The longer history shows when failures
declined. The shorter one can retain a much larger set of common
motions for measuring accuracy. The dashboard cross-checks the two
histories against each other. It rejects conflicting policy hashes,
clocks or failure counts, a transition with two different outcomes,
and a cutoff that skipped a known save. Compare errors within a single
history because changing the time window changes the motion set.

Failures, newly lost motions and recoveries use all 512 dev motions.
Transitions refer to the previous selected checkpoint in the same seed
and condition. The common set includes only motions completed at every
selected checkpoint, seed and condition. Each successful replay of the
same motion must have the same length. Error and actuator metrics give
each common motion equal weight. When none qualify the measurements are
null. Adding a seed can change this set and every displayed error.

Select **See this save in checkpoint history** on a ranked policy to
open the matching seed, save and condition. If more than one history
contains that save, the link uses the largest common set. This includes
earlier frontier points when their own checkpoint and ONNX digests
match. The **Full library** block counts all motions and includes the
executed part of failed motions in its error. The dev curve above uses
shared successes. The two averages have different denominators.

These aggregates are diagnostics and cannot certify a leaderboard result.
Add them to the explorer with `--curves` or put them under
`benchmarks/g1_curves_v1/` before the next `--benchmarks` build.

## Check development results while full replays run

First score the final checkpoint of each run on the development split, either
directly or through the [CPU queue](queue.md). Use the corresponding export
environment and add `--adapter` for an external trainer.

```bash
.venv/bin/mplay score-run "$RUN" --stage dev --store "$BONES" --python "$EXPORT_PY" \
  --workers 8 --resume
.venv/bin/mplay diagnostics "$RUN" --store "$BONES" --out runs/dev-bones.json
```

Pass multiple completed run directories to `diagnostics` for one dataset.
The command validates the store, the timed checkpoint and its ONNX export.
It re-reads each 512-clip evidence file, verifies the exact clip IDs and
all three conditions, recomputes the aggregates and checks the training log.
Comparisons require the same G1 model and runtime versions. Within a recipe,
each built-in method must use the same upstream revision, motion representation
and method-specific loader across seeds. The output includes
the number of durable saves, the final checkpoint time and the last logged
update. Those times and update numbers can refer to different events.

Use [`--expect`](execution.md#check-selected-training-histories-in-a-mixed-release)
in place of `--out` to verify those runs in an existing publication.

The development table adds **Full failures** and **Full MPJPE** when a
published final replay matches the selected checkpoint, ONNX policy,
adapter, upstream revision, save time, protocol, fixture, robot XML and
runtime versions. Change the condition to compare standard, delayed and
randomized control. Highlighted counts flag policies that passed all 512
motions but failed during full replay. A dash means there is no matching
release. The bars and other error metrics still use the 512 motions.

To check early terminations at different start heights, select
**Full-323K**, **Nominal** and a comparison seed. Open **Paired starts**
if a cohort is available for the selected recipe. This separate diagnostic
uses matched segments from each source recording. Select the time horizon
and check how often just one side of a pair fails. The view for seeds
1–3 also shows the number of recordings with a failure in all three
seeds. See the [pair construction and exclusions](start-height.md).
The builder reads `g1_starts_v1/*.json` or explicit `--start-studies`
files with the matching `--diagnostics`. It rejects missing seeds,
different policy digests or inconsistent failure counts.

For policies with complete nominal replays, **Which starts do the
pairs miss?** compares the share of low, slow starts with their share
of failures. Change the horizon to update both the pairs and the whole
population. The first bar counts clips and the second counts failures.
To include this follow-up, pass the `g1_starts_v1/population/*.json`
files alongside the paired reports and include the matching
`--failure-timing` reports. The builder checks clip and failure totals
against the timing report, and the paired counts against both replays.

For runs on the same host and within the same reservation, pass the
[timestamped GPU log](execution.md#check-utilization-across-a-reservation)
to attach device measurements to the verified final checkpoint.

```bash
.venv/bin/mplay diagnostics "$RUN" --store "$BONES" --gpu-log runs/reservation.csv \
  --gpu-period 15 --out runs/dev-with-gpu.json
```

The training manifest supplies the UTC launch time. The environment
must record one physical device index in `CUDA_VISIBLE_DEVICES`. Check
that the index maps to the same host GPU in the monitor process before
combining logs. Samples before launch, at or after checkpoint durability,
or on another device are excluded. If the device trace does not span
both endpoints or contains no reading inside the interval, the row has
no device measurements. The explorer displays a dash in that case.
All raw logs, clock origins and machine identifiers stay private.

### Inspect earlier saves

In **Speedrun**, pick a coverage target and a run. Use **Inspect coverage
by save** in the detail panel to open the matching checkpoint history.
The link is available when the policy and replay settings match and the
two reports agree on the selected milestone. The slider starts on the
first save that still needs evidence, the certified pass if there is one,
or the last save if the target was ruled out. **First pending save**
returns to the earliest unresolved checkpoint after you move the slider.
With the private run available, [queue a single nominal replay](queue.md#budget-one-full-nominal-replay)
to evaluate that checkpoint.

For example, the BONES Budget30 XMimic seed 1 save at 1,793.75 s
completed all motions. Earlier evidence moved the [certified time](../benchmarks/budget30_g1_v1/#what-did-xmimic-gain-after-full-coverage)
to 61.11 s. A regression check found nine failures at 30.87 s. A
[second screen](../benchmarks/cpu_replay_v1/#can-a-larger-screen-rule-out-9999)
found 16, enough to exceed the 12 failures allowed at 99.99%.
Both thresholds now have the same first certified save in seed 1.

Use `--coverage-from` to audit selected runs against their original
checkpoints. Each source must contain the complete set of saved weights.
For example, to audit the same run used for the development replay, run

```bash
.venv/bin/mplay diagnostics "$RUN" --store "$BONES" --coverage-from "$RUN" \
  --out runs/dev-with-coverage.json
```

The development replay may live in a separate copy containing just the
last weight. The run identity, training revision, adapter, launch time and
entire checkpoint ledger must match the original. Each source can match
only one row. The audit checks every weight digest and verifies the
recorded nominal evidence against the development runtime. Rebuild the
aggregate after additional CPU results finish.

Add `--coverage-costs` when the original source also contains the same
final development replay. This checks the source summary against the
development run and reads the saved weights once for both the cost audit
and the nominal trace. Source verification also reads subset results that
have since been superseded by full replays. Without this option a separate
development copy is sufficient.

In **Nominal coverage by checkpoint**, select a target and a run, then
expand **How much work did the subset checks take?**. The table counts
all measured subset work, even if several checks found the same failure.
Each unique exclusion is attributed to exactly one type of check. If a
second type independently rules out the same save, neither takes credit.
Only saves before the first observed pass can contribute. The recorded
time is a sum of replay intervals, which can overlap. It does not measure
the full queue duration or CPU core-hours. See the [cost
definitions](queue.md#measure-which-checks-helped) before comparing runs.

For each checkpoint, `nominal_trace` stores only the observer time, a
lower bound on nominal failures and a flag indicating whether all motions
have been replayed. A zero lower bound is also possible when nothing has
been tested. A complete nominal replay fixes the exact count. Overlapping
subsets contribute the largest individual count. A completed development
replay on the last weight can raise that lower bound, even if it was run
on a separate copy.

The explorer recalculates each threshold using integer failure allowances
for the selected library. The first observed pass gives an upper bound on
the time to target until every earlier save has been ruled out. A run
shows **Not reached** only if every saved checkpoint exceeded the allowed
failure count. The audit never adds a run to the ranked groups. Use the
[CPU queue](queue.md#filter-a-queue-at-dispatch-time) to resolve missing
evidence before rebuilding the leaderboard.

Download the public aggregates for [BONES](../benchmarks/g1_dev_v1/bones129k.json)
and [Full](../benchmarks/g1_dev_v1/full323k.json). Each file identifies the
evaluated policies and the fixed selection. Missing seeds or methods have
no observation in that release. The files can be combined with the public
scaling summary using the example below.

These data appear only in the **Development results** section. The section
shows complete and failed motions with equal clip weight, including the
executed portion of any interrupted motion. A lower average error can reflect
earlier failures. Review the failure count, completed steps and average
progress before comparing tracking metrics. For a paired accuracy claim use
only the shared successful motions. BONES and Full have independent selections.

To review the [paired latency measurements](../benchmarks/cpu_replay_v1/),
select BONES and Budget30, then open **Controller latency on two CPU cores**.
Each pair uses the same final checkpoint and policy as its development row.
The timings come from independent nominal replays on 32 motions. Changing
the development condition leaves these measurements fixed. Compare the
median, P95, P99, P99.9 and maximum with the 20 ms reference. The number
of overruns counts every measured call on both cores. The explorer rejects
unmatched policies. Pass `--latency-studies` alongside `--diagnostics` to
include these checks manually.

### Estimate the effect of faster CPU replay

For a breakdown of CPU costs, add `--cpu-profiles` and the JSON paths
saved by [the single-thread probe](queue.md#measure-time-spent-inside-a-rollout).
The automatic build uses `cpu_replay_v1/components/*.json`. Supply
matching `--diagnostics` inputs when building from individual files.
The reader checks each policy, motion selection, XML, runtime, condition,
step count and failure count. It also checks that component times add
up to thread CPU time and that every control interval ran four physics
steps. Profiles are optional and do not affect ranking.

Under **Compute**, choose a component and a hypothetical speedup.
For a measured share `f` and speed multiplier `k`, the estimated total
speedup is `1 / (1 - f + f / k)`. The chart keeps the measured shares
visible while the estimate changes. The throughput column uses actual
wall time without component timers. This model assumes serial work
with unchanged step counts and all other costs fixed.

## Release a cohort

For the ranked sections, each final checkpoint needs a complete three-profile
replay and an isolated latency measurement. Use one dataset, recipe and seed
cohort per report. Seed 0 calibrates the protocol. Seeds 1, 2 and 3 support
paired comparisons. For example, in Bash with `OFFICIAL` pointing to the run
directory for a single dataset, use the following commands after full replay.

```bash
mkdir -p runs/reports
.venv/bin/mplay report "$OFFICIAL"/{xm,mn,party}-s{1,2,3} --baseline xmimic --paired-conditions \
  --out runs/reports/official > runs/reports/official.json
.venv/bin/mplay dashboard runs/reports/official.json \
  --scaling benchmarks/scaling_g1_v1/summary.json \
  --scaling-sources benchmarks/scaling_g1_v1/sources.json \
  --scaling-recipes benchmarks/scaling_g1_v1/recipes.json \
  --cohorts benchmarks/scaling_g1_v1/cohorts/*.json \
  --nabla-recipes benchmarks/scaling_g1_v1/nabla_recipes.json \
  --diagnostics benchmarks/g1_dev_v1/{bones129k,full323k}.json \
  --latency-studies benchmarks/cpu_replay_v1/latency-*.json \
  --start-studies benchmarks/g1_starts_v1/{,population/}*.json \
  --failure-timing benchmarks/g1_failure_timing_v1/*.json \
  --studies benchmarks/g1_studies_v1/*.json \
  --curves benchmarks/g1_curves_v1/*.json \
  --paired benchmarks/paired304k_v1/{data,stage1,standing_pd}.json \
  --out runs/tracker-results.html
```

Omit `--baseline` to skip the independent comparisons in `paired.json`.
A named baseline needs a result for every presented seed. The
`--paired-conditions` option can still compare any two methods with all
three formal seeds. To compare separate protocols in the
explorer, supply multiple report JSON files or current release directories.
An older release that predates the embedded data needs its original report
JSON. Use fresh output paths. Pass one development file per dataset after
`--diagnostics`. Omit any optional panels without data.

Use `--nabla-recipes` with both four-method BONES cohorts. Choose either
cohort under **Tracking unseen motions** and change the condition or seed.
The additional table holds the set of motions fixed across six NablaMimic
policies. Its overlap differs from the twelve-policy chart. The launcher
and trainer revisions differ between schedules, so this diagnostic stays
outside the ranked comparison.

### Use one timing core across a cohort

When individual runs used different CPU cores, choose one primary
physical core and one repeat core for the whole cohort **before** the
timing run. Follow the [guarded repeat procedure](queue.md#check-whether-latency-holds-on-a-second-core)
for each final export. Use separate private directories if the original
run already has a latency measurement. Keep each original training
directory for the complete replay and the speedrun history.

```bash
.venv/bin/mplay report "$RUN_A" "$RUN_B" --paired-conditions \
  --latency-store "$STORE" \
  --latency-pair "$PRIMARY_A" "$REPEAT_A" \
  --latency-pair "$PRIMARY_B" "$REPEAT_B" \
  --out runs/reports/aligned > runs/reports/aligned.json
```

Supply exactly one pair for every final policy. The command binds both
trials to the original training ledger, export and quick-split trajectories.
It checks the CPU isolation guards, separate physical cores and raw timing
arrays. The first core supplies the P99 and sample count, even when the
repeat is faster. The second measurement never changes eligibility.
The manifest records both P99 values and the digests of both timing
arrays and guards. Include the matching `--latency-studies` aggregates
in the explorer to check both measurements against their distributions.
Any timed earlier save must use the primary core as well.

### Trace earlier Pareto checkpoints

An earlier save can reach full coverage and trade some accuracy for
training time. Run a complete three-condition replay for that save
before including it on the frontier. To attach its own P99, also run
`score-run --stage latency --select "$CHECKPOINT"` using the same
pinned CPU as the final policy. Use the same run, store, interpreter
and model paths as the final latency check. Earlier saves without a
latency measurement retain a blank value in filters and tables.

The run entry in `dataset_manifest.json` describes the final policy.
If an earlier policy also appears on the frontier, `earlier_frontier`
records its exact save time, weight and ONNX digests, replay duration
and any independently verified timing measurements. The fixed-budget
table and paired recommendations always use the final eligible policy.

When using `--paired-conditions`, select an earlier **Pareto frontier**
row and choose the replay condition under **After … more seconds**.
The inspector follows the same training run to the last eligible save,
even if it lost nominal coverage and dropped off the frontier. Lost
motions passed at the earlier save and failed at the last save.
Recoveries went the other way. The error comparison uses only motions
completed at both saves under the selected condition. Each pair has its
own denominator. The two failure totals still include every motion.

These comparisons appear under `earlier` in version 2 of
`conditions.json`. The builder checks the run and saved time against
the manifest and validates both sets of failure counts. Earlier releases
without this section still load. The **Robustness** panel continues to
use the intersection across the final policies and all conditions.

### Compare each tracker across control conditions

Add `--paired-conditions` with `--out` to generate `conditions.json`.
It works with a single policy and does not require a baseline method.
The command reads the final per-motion evidence one policy at a time.
The explorer checks its link to the complete dataset manifest when rebuilding.

In **Robustness**, choose the fixed 20 ms delay or randomized dynamics.
The bars count motions lost and recovered relative to the nominal condition.
Subtract recoveries from losses to obtain the change in total failures.
Even when totals match, the sets of failed motions may differ.

The lower table measures accuracy on one set of motions that every policy
in the release completed under all three conditions. Each motion has equal
weight. Mean change subtracts nominal MPJPE from the selected condition.
P95 change takes the percentile after subtraction for each motion. The
percentage with a higher error counts any strictly positive change.
With no common completions the table leaves these measurements blank.
Adding a new run can change the shared set. Display filters leave it fixed.
This comparison does not change the frontier, scores or recommendation rules.

### Would a fixed delay test catch failures under randomized dynamics?

In **Robustness**, select [Overlap of stress tests](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/official/comparison/robust/stress).
Use the links below the view tabs to jump to any available analysis.
Copy a link to send someone directly to that part of the report.
Following it within the current view keeps visible filters. Opening it
in a fresh browser uses the defaults.

Each bar shows the share of new failures under
randomized dynamics that still passed with 20 ms delay. A short bar
indicates substantial overlap. Check the counts next to it to see how
many observations support that estimate. A dash marks an empty denominator.

Choose **Policy and motion** to count each nominal success once per
policy. The pooled view combines all three seeds for each visible
method. The by-seed view uses the selected policies. Choose **Motion**
to require nominal success in all three seeds and count each motion
once. Specify how many seeds must fail each test. These views use the
[joint counts](stress-overlap.md) in newer reports with complete trios.

### Check whether failures repeat across seeds

In **Robustness**, scroll to **Do the same motions fail across seeds?**
and choose one replay condition. An entry appears once all three final
policies of a method have full replays. A method with only one visible
seed still uses all three in this comparison. Earlier frontier points
and calibration policies are excluded.

For each method, sum the first three counts to get the number of distinct
motions that failed at least once. Weight the counts by 1, 2 and 3 to
recover the total number of failed rollouts. Equal totals can hide very
different sets of difficult motions. For motions completed by all three
policies, the explorer also shows the median and P95 of the per-motion
range of local MPJPE. A small range describes consistency. Check the
absolute error separately.

The report command computes these values while reading the same data
for `--paired-conditions`. Version 3 of `conditions.json` stores eight
counts per profile in `repeatability`. Each bin index encodes the seeds
that failed, with weights 1, 2 and 4 in the order of the three run names.
For example, bin 5 counts motions that failed for seeds 1 and 3 only.
The builder checks every seed's failure total against the fixed-budget
table and verifies the full motion count. Versions 1 and 2 still load
without this panel.

### Do high pose errors recur?

Open [High pose error](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/robust/poseTail)
to compare XMimic with PartyMimic on shared nominal completions.
The seed selector leaves this three-seed diagnosis intact. Both
methods must be visible. Switch between the paired reference and
a fixed 25 mm cutoff, then group motions by starting height or duration.
The first table measures repetition among motions above the reference
at least once in each category. The second uses all shared completions
in a group as its denominator.

The optional `comparison-pose-tail.json` next to `comparison.json`
must match all six final policies, the paired P95 results and the
shared completion counts. See the [study and reproduction command](pose-tail.md).

The [P95 limit](https://jason-wjs.github.io/MimicPlayground/explorer.html#board/bones129k/budget30/comparison/robust/poseTarget)
view changes the errors in one starting-height range while holding
each seed's shared completions fixed. Select a reduction to see which
seeds would meet the 5% allowance. The lower table gives separate
minimum counts and uniform reductions. The optional
`comparison-pose-target.json` requires the matching tail study.
These [hypothetical changes](pose-target.md#results) do not affect rankings.

### Compare two methods on six final policies

In **Robustness**, choose a method pair and a replay condition under
**Does the same method track both pose and root more closely?** Both
methods need full final results for seeds 1, 2 and 3 under the same
recipe. A method hidden by the filters leaves the selector. Choosing a
single seed leaves the comparison on all three paired seeds.

The first count is the number of motions all six policies completed
under the selected condition. This set stays fixed for the pair when a
third method joins the report. It can change with the condition. The
remaining counts split every excluded motion according to which method
had at least one failed seed. Both methods can fail on the same motion
at different seeds.

Read the grid by row for local MPJPE and by column for mean horizontal
root position error. The upper right counts motions with lower MPJPE
for the first method and lower root error for the second method in all
three paired seeds. A tie in even one seed or a change in direction puts
that metric in the middle category. Counts ignore the size of a difference.
Use the means below the grid to see the scale. All six means per metric
give equal weight to the same successful motions.

Run `mplay report` with `--paired-conditions` to produce version 5 of
`conditions.json` when at least two methods qualify. Each entry in
`method_pairs` gives the method names in row and column order for the
8 × 8 failure table. The row and column sums must reproduce both
methods' independent seed patterns. The top-left count must equal the
number of motions in the 3 × 3 direction grid. The two mean arrays
use method order first, then seed order. A zero intersection leaves
the means null. The comparison reuses the verified replays already read
for the report. The direction grid has no effect on recommendations or
frontier membership. Reports using version 4 retain the six-policy grid.

### Check a recommendation in either direction

Under **Robustness**, select the methods and choose a **Candidate**.
The other method becomes the reference. The panel evaluates the
[protocol checks](protocol.md#ranking-and-recommendation) on all three
formal seeds, even if the chart shows just one. A candidate must have
zero nominal failures in all three runs. Every seed must pass the latency
and regression checks. At least two seeds must show a material improvement
on the same objective. A speed win needs certified first-pass times,
at least a 10% reduction and a gain larger than both save intervals.

For each seed, the protocol measures nominal error on motions both
policies completed at that seed. Foot slide requires contact measurements
in both replays. Each failure rate uses the entire library. Changing the
replay condition above the six-policy grid leaves these checks unchanged.
Relative thresholds use the reference value, so reversing the comparison
requires recomputing the tests.

The version 5 `decision_inputs` array stores paired nominal means, P95
MPJPE, sample sizes and steps. Its method order matches `method_pairs`.
Failure counts come from the same eight-by-eight tables as the grid.
The explorer builder computes both decisions from those aggregates,
the fixed costs and the certified timing evidence. With a named baseline,
the paired observations and decisions must agree with `paired.json`.
These checks neither replace a release’s chosen baseline nor change
the Pareto frontier. See the [Budget30 example](../benchmarks/budget30_g1_v1/#does-xmimic-qualify-against-mimicnow).

### Other views

The main explorer displays fixed-budget points, robustness, screened learning
curves and the [seven-objective frontier](protocol.md). The speedrun panel
distinguishes a full pass from a certified earliest pass. Unresolved earlier
saves can still change a speed record. The scaling panel shows only the matched
three-seed comparisons in [the 296-motion transfer study](../benchmarks/scaling_g1_v1/).

In **Motion scaling**, choose a method, recipe and replay condition.
Open **Which source recordings benefit?** to see the difference between
Full-323K and BONES-SEED on the shared clips. Each source recording
gets equal weight after averaging its segments. For each recording the
bar uses the sign of the mean change across seeds. The text also counts
recordings where all three seeds agree. The range obtained by dropping
one recording at a time measures sensitivity to individual recordings.
It is not a confidence interval.

The second expandable table compares **Official** with **Budget30**
on Full-323K for that tracker and condition, regardless of the recipe
selected above. Error means use the clips completed by all six Full
policies. The training-set comparison instead requires three BONES
and three Full policies trained with the selected recipe. These two
intersections can differ. For example, nominal MimicNow uses 296 clips
for the recipe comparison and 295 for the official training-set comparison.
The builder loads both optional reports alongside `--scaling` and checks
that their counts, policy checkpoints and paired measurements agree.

The **Tracking unseen motions** panel compares methods trained on the
same dataset with one recipe. Choose a group and condition, then inspect
seeds 1–3 together or separately. The error calculation uses motions
completed by every policy in that group under the same condition. Three
methods require nine policies. Adding NablaMimic to the BONES comparison
requires twelve and can change the intersection. The set stays fixed
when switching seeds. Each failure still counts against the full 296
motions per seed. For a three-seed row the denominator is 888.
The default **Time, pose and drift** view compares the median time to
the final eligible save with the mean local pose error and the mean
horizontal root error across those seeds. Each chart starts at zero and
has its own scale. Subtracting the root position before measuring local
pose removes whole-body displacement. Read the drift chart alongside it.

The **Training studies** panel uses [paired development
replays](execution.md#compare-training-studies) for each seed and condition.
Compare a clock cut to a later save from the same run, or compare two
PartyMimic velocity layouts at a fixed update and at their last saves.
The four possible motion outcomes always add up to 512. Errors use only
shared successes. P95 MPJPE is the 95th percentile of those motions'
mean local pose errors. Each motion contributes one value regardless of
length. A dash means the percentile was unavailable. Device memory comes
from sampled high-water marks and can miss short peaks. Training studies
stay out of all rankings.

Use `--research` with one or more public [XMimic research
comparisons](research.md) to add experiments to this panel. Each comparison
uses the same seeds under both settings. Check the selected update and
actual save time. Changing a training reward can change the throughput
as well as the errors. A comparison at the same update does not fix the
elapsed time.

The **Motion scaling** panel compares two training libraries within
each method. Its six-policy intersection can differ from one method
to another. Use the unseen motions panel for cross-method comparisons.
The [overlap audit](../benchmarks/scaling_g1_v1/overlap.json) checks
exact matches of entire held-out joint sequences, including matches
inside longer training clips. It cannot rule out near duplicates.

The **Cross-robot transfer** panel has its own [Sparse5
protocol](paired304k.md). Pass the paired data audit first, then each
controller cohort from the release tool. The standing PD control holds the
starting pose. Stage 1 uses a separate policy per robot. Inspect native
and G1 playback duration on the same source intervals. Target counts include
one command per pose. Library hours use transitions between poses. Error
measures appear only when there are motions completed by every policy in
both conditions. Switching seeds within a cohort preserves that intersection.

Before publication, check the experiment provenance, data permissions and the
versioned protocol. Preserve the full-precision CSV and JSON exports. Keep
private policies, motion names, device IDs, per-clip metrics and host paths
out of the release.

## Update GitHub Pages

After verifying the public release and rebuilding `benchmarks/index.html`,
build the website from the same checkout. The homepage reads the three
formal Budget30 seeds embedded in that explorer. The hosted explorer
adds navigation and keeps the same deep links. Both explorers start with the
BONES Budget30 comparison when available. An explicit bookmark takes priority. Offline users can still
open `benchmarks/index.html` directly.

The [five-tracker study](https://jason-wjs.github.io/MimicPlayground/study.html)
is a separate view. Its [CPU reference table](../benchmarks/flashmimic_g1_v1/cpu_budget30.csv)
uses 118,262 shared successes. **Compare with MJWarp** switches both engines
to the 117,593 successes common to all 90 replays.
The builder pairs the final CPU and GPU scores by policy,
seed and condition, then matches each curve endpoint to the nominal GPU replay.
The study tests check each returning policy against the frozen CPU manifests
and scores. Run them alongside the checks on the public study tables.
The release verifier covers the frozen explorer cohorts.

```bash
.venv/bin/python -m tools.build_site
.venv/bin/pytest -q tests/test_site.py tests/test_replay_study_page.py tests/test_mjwarp_results.py
```

Open `build/pages/index.html` locally and check the leaderboard,
explorer and five-tracker study. Publish only
the generated files to the dedicated Pages branch. Use a fresh directory
for each release and push without force.

```bash
publish=$(mktemp -d)
git clone --single-branch --branch gh-pages https://github.com/jason-wjs/MimicPlayground.git "$publish"
cp build/pages/{.nojekyll,index.html,explorer.html,study.html,style.css,g1.webp,icon.svg,icon.png,social.jpg,UNITREE-LICENSE.txt} "$publish/"
git -C "$publish" add .nojekyll index.html explorer.html study.html style.css g1.webp icon.svg icon.png social.jpg UNITREE-LICENSE.txt
git -C "$publish" commit -m "Publish leaderboard for $(git rev-parse --short HEAD)"
git -C "$publish" push origin gh-pages
```

The G1 sequence shows a CPU MuJoCo replay of XMimic Budget30 seed 3 at
its first certified pass (87.70 s). The five poses are 0.2 s apart.
The rendering uses the
[Unitree visual meshes](https://github.com/wangyenjen/MimicNow/tree/5b88138e0ceebb16f29b692da0d216090c216c86/data/g1_description)
with a lit faceplate. Keep the motion data credit on all three pages.
Keep the [model license](../site/UNITREE-LICENSE.txt) with the illustration.
