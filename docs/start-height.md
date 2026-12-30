# Paired starts on Full-323K

This exploratory test asks whether three trained G1 trackers are more
likely to terminate early from a low initial pelvis position. It uses
training motions. Report it separately from held-out transfer, speedrun
and full-library scores.

## Design before replay

Eight of the 16 privately nominated motions failed on the final official
XMimic policy in each of seeds 1, 2 and 3. Seven of those eight terminated
within the first second for all three policies. Their initial poses
motivated the following test. The thresholds below were chosen after
inspecting those examples and the distribution of reference poses.

1. Use only the Motion Decode block of the validated Full-323K G1 store.
   Exclude every recording represented in the discovery list, including
   other segments of the same recording.
2. Require at least 110 control frames and a starting root linear speed
   of at most 0.05 m/s. Define low as a starting pelvis height below
   0.55 m and reference height as 0.75 through 0.85 m inclusive.
3. Within each recording, find all low and reference segments with
   nonoverlapping source intervals. Require a strict gap between their
   endpoints. Keep the pair with the smallest absolute difference in
   starting speeds, breaking ties by ascending low then reference clip
   index. Use every eligible recording once. This gives 733 pairs in
   the initial selection check.
4. Evaluate the last eligible official save from each of XMimic, MimicNow
   and PartyMimic for seeds 1, 2 and 3. Use the shared nominal CPU MuJoCo
   replay, corrected initial states and the standard termination rule.
   Keep the first 110 frames. The first 100 control decisions see the
   original future goals, including the last decision's ten-frame lookahead.
5. For each policy report terminations by step 100 (2 seconds) as the
   primary outcome, with step 25 and step 50 as secondary checks. Count
   pairs where only the low start fails, only the reference start fails,
   both fail or neither fails. Compare the three seeds separately and
   report how many recordings fail consistently across seeds.

Motion content, contact geometry and retargeting can differ even within
one recording. An association does not identify its cause. The test
cannot distinguish missing external support from a controller weakness
on its own. Do not remove motions from the benchmark based on this test.

## Official results

All nine controllers reached two seconds on every reference-height
start. Each cell below gives the number of low starts that terminated
by the indicated step, in seed order 1, 2, 3. Every seed used the same
733 pairs. The last column counts recordings where the low start
terminated in all three seeds by two seconds.

| Tracker | 0.5 s | 1 s | 2 s | All three seeds |
|---|---|---|---|---:|
| MimicNow | 0, 0, 1 | 0, 0, 1 | 1, 0, 1 | 0 |
| PartyMimic | 0, 0, 0 | 0, 0, 0 | 0, 1, 0 | 0 |
| XMimic | 1, 1, 1 | 1, 1, 1 | 1, 1, 1 | 1 |

The [verified counts](../benchmarks/g1_starts_v1/official.json) show that
the same low start failed within half a second for all three XMimic
seeds. The other 732 low starts reached two seconds for all three.
Failures were rare in the selected pairs. This test leaves recordings
without a partner, later failures and faster starts unmeasured.

## Budget30 results

The [nine 30-minute policies](../benchmarks/g1_starts_v1/budget30.json)
used the same 733 recording pairs, replay runtime and horizons as the
official group. Every reference-height start reached two seconds.

| Tracker | 0.5 s | 1 s | 2 s | All three seeds |
|---|---|---|---|---:|
| MimicNow | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0 |
| PartyMimic | 0, 0, 0 | 0, 0, 0 | 0, 1, 1 | 0 |
| XMimic | 1, 1, 0 | 1, 1, 0 | 1, 1, 0 | 0 |

Four of the 6,597 low starts terminated by two seconds. No recording
failed across all three seeds for any tracker. A recording can occur
nine times in that denominator, so these trials are dependent. The
small counts do not determine whether the longer recipe changed the
underlying risk.

## Follow the full population

The paired test requires a second usable segment of the same recording.
It can therefore miss some kinds of starts. The first full nominal
XMimic replay found 32 Motion Decode failures by two seconds. We
specified this follow-up after seeing that total and the paired study,
before inspecting how the failures fall into the groups below.

Use the complete Motion Decode block for the last Official XMimic
checkpoint at each formal seed. Retain the same 110-frame minimum,
speed and height definitions. For the primary comparison, omit every
recording in the original discovery file and count failures through
step 100 among slow starts. Report low and reference-height starts
separately. Count clips and distinct recordings, including the number
with any early failure. A source can contribute to both groups.

To see what this comparison leaves out, account for every other motion.
Separate short clips first, then the discovery recordings. For all
remaining clips cross slow or faster starts with the low, reference
or other height bands. Count terminations through steps 25, 50 and
100 and through the end of the motion. Reconcile the full totals with
the [timing study](failure-timing.md). Report how many failures by
two seconds the slow, low-height criterion selects outside discovery,
alongside the total number of clips it selects.

Also compare the original 733 pairs with their full-length replays
at each horizon, allowing for different batch neighbours. Any
disagreement must be reported. The full-length results remain the
benchmark evidence. This follow-up uses the same training library and
policies as the first study. It measures how the selection changes
the observed rates and provides no independent test of a cause.

### Which starts do the pairs miss?

The [first XMimic policy](../benchmarks/g1_starts_v1/population/xm-official-s1.json)
failed on 32 of the 190,165 Motion Decode motions that last at least
two seconds. Seventeen of these failures came from recordings used to
design the study. Seven short motions did not reach this window.

After both exclusions, **4,044 of 190,050 starts (2.13%)** were slow
and low. They accounted for **12 of 15 failures (80%)** by two seconds.
All 12 occurred in the first half second and came from 10 of the 1,197
recordings with such a start. The policy completed 4,032 of these clips.
The height and speed thresholds can help order a search for failures,
but most motions they select still succeed.

| Start group, seed 1 | Clips | Recordings | Failed by 0.5 s | By 1 s | By 2 s | Recordings with a failure by 2 s | Failed by end |
|---|---:|---:|---:|---:|---:|---:|---:|
| Short | 7 | 7 | 0 | 0 | — | — | 0 |
| Discovery recording | 115 | 14 | 15 | 17 | 17 | 10 | 20 |
| Slow, low | 4,044 | 1,197 | 12 | 12 | 12 | 10 | 12 |
| Slow, reference | 111,273 | 82,183 | 0 | 0 | 0 | 0 | 12 |
| Slow, other | 1,658 | 714 | 0 | 0 | 0 | 0 | 0 |
| Faster, low | 599 | 508 | 1 | 1 | 1 | 1 | 2 |
| Faster, reference | 69,591 | 23,230 | 0 | 0 | 0 | 0 | 0 |
| Faster, other | 2,885 | 2,550 | 0 | 0 | 2 | 2 | 3 |

Each clip appears once. Recordings may appear in multiple groups.
The 12 failures of slow reference-height starts all occurred **after**
two seconds. This difference would disappear if we only compared the
end-of-motion counts for the two slow height bands.

Among the 733 paired low starts, one failed by two seconds. The other
3,311 slow, low starts contributed 11 failures. The two replay lengths
agreed for all 1,466 paired clips at all three horizons. Here the
selection changed which failures were visible, even though the measured
outcomes for the shared starts agreed. Open [Paired starts](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/full323k/official/comparison/nominal/failed/starts)
to change the time window and inspect each policy.

### Does the low-start pattern repeat?

The [second XMimic policy](../benchmarks/g1_starts_v1/population/xm-official-s2.json)
failed on 44 Motion Decode clips by two seconds. Excluding the same 14
discovery recordings removed 16 of these failures. Among the remaining
190,050 starts, the slow, low group accounted for **13 of 28 failures
(46%)**. All 13 occurred within half a second, across 11 recordings.
The paired sample included only one of the 13. The short and full
replays still agreed at every horizon on all 1,466 paired motions.

| Seed | Slow, low by 0.5 s | Slow, low by 2 s | Slow, reference by 0.5 s | Slow, reference by 2 s | All eligible by 2 s |
|---|---:|---:|---:|---:|---:|
| 1 | 12 | 12 | 0 | 0 | 15 |
| 2 | 13 | 13 | 1 | 14 | 28 |
| 3 | 12 | 12 | 0 | 2 | 17 |

The [third XMimic policy](../benchmarks/g1_starts_v1/population/xm-official-s3.json)
failed on 32 clips by two seconds, including 15 from discovery
recordings. Of the remaining 17, 12 were slow, low starts from ten
recordings. All 12 failed within half a second. One was in the paired
sample. Short and full replays again agreed on every paired clip.
The [joint timing table](../benchmarks/g1_failure_timing_v1/#which-motions-fail-repeatedly)
counts shared failures across all start types, including the discovery
recordings.

The slow, low count changed by one. The larger difference came from
the 111,273 slow starts at reference height, where the second policy
failed on 14 clips from six recordings by two seconds. A search that
only checks the 4,044 slow, low starts would miss every one of them.

### Do the paired starts capture early failures of other trackers?

We extended the same diagnostic to the last Official MimicNow and
PartyMimic policies. At this point we knew the paired results, all
three XMimic population tables and the total of 90 nominal failures
on Full-323K for MimicNow seed 1. This exploratory comparison keeps
the original discovery exclusions and thresholds.

For each seed, count failures through two seconds among the 4,044
slow, low starts and the 111,273 slow starts at reference height.
Show the number of recordings with a failure for both groups. Report
failures among all 190,050 eligible starts, including the other speed
and height bands. Compare each of the original 1,466 shorter replays
with its complete replay at all three horizons. Report differences in
both directions. A paired sample can miss failures even if every one
of its outcomes repeats exactly.

| Method | Seed | Slow, low | Slow, reference | All eligible | Paired disagreements |
|---|---:|---:|---:|---:|---:|
| [MimicNow](../benchmarks/g1_starts_v1/population/mn-official-s1.json) | 1 | 2 clips, 2 recordings | 0 | 4 | 0 |
| [MimicNow](../benchmarks/g1_starts_v1/population/mn-official-s2.json) | 2 | 5 clips, 3 recordings | 3 clips, 3 recordings | 11 | 0 |
| [MimicNow](../benchmarks/g1_starts_v1/population/mn-official-s3.json) | 3 | 13 clips, 11 recordings | 2 clips, 2 recordings | 23 | 0 |
| [PartyMimic](../benchmarks/g1_starts_v1/population/party-official-s1.json) | 1 | 0 | 7 clips, 3 recordings | 24 | 0 |
| [PartyMimic](../benchmarks/g1_starts_v1/population/party-official-s2.json) | 2 | 2 clips, 2 recordings | 5 clips, 3 recordings | 20 | 0 |
| [PartyMimic](../benchmarks/g1_starts_v1/population/party-official-s3.json) | 3 | 3 clips, 3 recordings | 3 clips, 2 recordings | 22 | 0 |

The [first MimicNow replay](../benchmarks/g1_failure_timing_v1/#mimicnow-official)
had five Motion Decode failures by two seconds. One belonged to a
discovery recording. Two started low and slowly. The other two
started faster and outside both height bands. Only one of the four
eligible failures appeared in the paired sample. Every shorter run
agreed with its full replay through the tested horizons.

The other two MimicNow seeds lost 11 and 23 eligible clips by two
seconds. The pairs caught zero and one of these failures, respectively.
Across all three seeds the short and full replays agreed on every
paired start at every horizon. Even so, the paired set included just
**2 of 38** failed policy and motion combinations. The pairs were
selected to compare two start heights at similar speeds. Using them
alone to find failing clips would miss most of the observed cases.

For [PartyMimic seed 1](../benchmarks/g1_failure_timing_v1/#partymimic-official),
two of the 26 early Motion Decode failures came from discovery recordings.
Of the other 24, seven started slowly at reference height and 17 started
faster. All 1,466 matched starts completed the first two seconds in both
replays. Exact agreement on that sample therefore missed all 24 failures.

In seeds 2 and 3 the paired starts captured one of 20 and zero of 22
eligible failures. The single failure was a slow, low start. Across the
three PartyMimic seeds, the pairs captured **1 of 66** failed policy
and motion combinations. Short and full replays agreed on all 1,466
paired motions per seed at every horizon. This sample can reproduce the
outcomes for its own motions while missing most early failures elsewhere.

## Use low starts to check a saved policy

The first complete policy suggests a way to test the remaining Full
Budget30 saves at lower cost. We specified this check after examining
the seed 1 results, before replaying the new list. It aims to find a
counterexample to perfect coverage. It cannot estimate the failure rate
of another policy, certify a pass or establish an effect of training.

Use the 4,044 slow, low starts outside the original discovery recordings.
Keep at least 110 frames as before. Remove motions already included in
the common witness lists, including the extra candidates nominated by
the three-condition development replays. Start with the 256 shortest
remaining clips, in order of duration and then library ID. Use the rest
on any saves still unresolved. If other common lists become available
between rounds, omit their motions too. Each selected clip gets its full
reference and a fresh nominal replay. Record the number of saves tested,
new exclusions, motions attempted, control steps and worker time in the
[screening audit](../benchmarks/cpu_replay_v1/#what-remains-after-screening-all-nine-full-budget30-runs).
See the [queue example](queue.md#test-slow-low-starts-from-motion-decode)
to reproduce the nomination and submit one policy.
Full nominal replay remains necessary for any claim of perfect coverage.

Of the 4,044 eligible starts, 12 were already in the first 108 common
motions. The 256 shortest remaining clips ruled out none of the eight
open saves. Another nomination covered one more eligible start before
we replayed the last 3,775 on all eight saves.

Those 30,200 replays found **one failure**. The final MimicNow seed 2
policy failed at step 909 of 998, or 18.18 seconds into a 19.96-second
motion. A two-second check would have missed it. This rules out perfect
coverage for all 180 MimicNow Budget30 saves across seeds 1–3. The
timing gives no evidence that the starting height caused this failure.
All seven XMimic saves finished these 3,775 motions.

## Reproduce a cohort

Start with the [validated store](full323k.md), the final development
replays of all nine runs in the chosen recipe and the private
[discovery file](queue.md#use-failures-found-during-an-ongoing-full-replay).
The file freezes the exclusions. Choosing a different discovery snapshot
can change the cohort even if all the trained policies are identical.
Check the pair count and selection digest before comparing results.

```bash
umask 077
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m mimicplayground.start_probe \
  --store "$FULL_STORE" --xml "$XML" --exclude "$DISCOVERY" \
  --work "$PRIVATE/starts" --out "$PRIVATE/official.json" --recipe official \
  "$TRAIN"/{mn,party,xm}-official-s{1,2,3}
```

For the second group, change the recipe and training names to
`budget30`, set `--out "$PRIVATE/budget30.json"` and keep the same
discovery file. Use a fresh output file. The private working directory contains
resumable 96-clip batches from a single CPU worker. The tool checks the
training ledger, final checkpoint and exported policy, hashes the store
and compares the evaluation runtime across trials. It reads the same
IDs and initial states for every method. The public summary omits file
paths, motion identifiers and per-motion outcomes.

`low_only` means that only the low start terminated by the given
horizon. `reference_only` counts the reverse outcome. Each per-seed
table adds up to the number of pairs. Under `consistent`, a count for
one side requires termination on that side for all three seeds. The
exclusive counts additionally require success on the other side in
all three seeds. These consistency measures overlap.

### Compare short and full replays

Run the paired study first. Set `FULL_REPLAY` to the matching
[nominal or three-condition replay](queue.md) of all 323,439 motions.
Use the same store, XML and discovery file. Run from the checkout.

```bash
.venv/bin/python -m mimicplayground.start_population \
  --store "$FULL_STORE" --xml "$XML" --exclude "$DISCOVERY" \
  --prefix "$PRIVATE/starts/official/xmimic-s1" --replay "$FULL_REPLAY" \
  --out "$PRIVATE/xm-official-s1.json"
```

Repeat with the corresponding prefix, replay and output for each seed.
The command checks the original pairs, both sets of per-motion records,
the policy and export check, simulator, runtime and evaluation code.
In `prefix_vs_full` each 2 × 2 table has the short result on the rows
and the full result on the columns. Index 0 means no failure through
that horizon and index 1 means failure. The two off-diagonal cells
count disagreements in opposite directions. In `groups` the duration
test uses the planned number of control steps, including for motions
that terminate early. Only the counts and public study identifiers
leave the private replay directory.
