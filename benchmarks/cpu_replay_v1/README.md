# CPU MuJoCo replay measurements

These measurements use an Intel Xeon Platinum 8468 on a shared host
running training and other CPU jobs. All use corrected initial states.
The timing, batch and physics probes below use one pinned thread per
trial. The timing audits cover both libraries. The batch and physics
probes match the [BONES development replays](../g1_dev_v1/bones129k.json).

The [checkpoint explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev) reports the work consumed
by each subset on both libraries. Pick a run and a coverage target under
**Nominal coverage by checkpoint**. A batch of 512 development motions
under three conditions counts as 1,536 clip replays. An independent repeat
on a second copy of a run does not contribute to the original run's cost.
The eleven repeated BONES Budget30 development checks across MimicNow,
PartyMimic and XMimic matched the original per-motion records after sorting
by motion ID. The cost table uses the original replays.

Durations use the recorded elapsed seconds for each replay. They exclude
training and policy export. Parallel replays can overlap, so adding the
numbers across policies gives neither reservation wall time nor CPU hours.

## Does the offline controller reproduce the evaluator?

We checked the same four seed 1 exports used in the development report
above. We stepped two MuJoCo states side by side, reversing the order of
all 29 joints at the controller interface and restoring it at the output.
The [controller checks](../../docs/adapters.md) compared every input,
policy output and joint target, then all clip metrics and terminations.

| Method | Recipe | Synthetic steps | BONES quick steps | Quick failures, nominal / delay / randomized |
|---|---|---:|---:|---:|
| XMimic | Official | [1,200](controller/xmimic-official-s1-smoke.json) | [28,239](controller/xmimic-official-s1-quick.json) | 0 / 0 / 0 |
| MimicNow | Official | [1,200](controller/mimicnow-official-s1-smoke.json) | [28,239](controller/mimicnow-official-s1-quick.json) | 0 / 0 / 0 |
| PartyMimic | Official | [1,200](controller/partymimic-official-s1-smoke.json) | [28,239](controller/partymimic-official-s1-quick.json) | 0 / 0 / 0 |
| NablaMimic | Budget30 | [1,200](controller/nablamimic-budget30-s1-smoke.json) | [28,071](controller/nablamimic-budget30-s1-quick.json) | 0 / 1 / 1 |

Both paths agreed on all 117,588 steps, including the two interrupted
replays. Each path saw four synthetic and 32 BONES motions per policy in
each of three conditions. These checks cover both the standard and
residual interfaces. They do not establish real-time performance or
physical safety.

## Should two workers split two policies?

The [queue experiment](queue-pair.json) used the final NablaMimic
Budget30 policies for seeds 1 and 2. Every pass covered 512 development
motions per seed, all three conditions and 1,109,687 control steps. With
batch size fixed at 96, every per-motion value matched the two archived
replays in all four trials.

| Order | Jobs at once | Workers per job | Queue wall s | Scoring s | Outside scoring s |
|---|---:|---:|---:|---:|---:|
| First pair, first trial | 2 | 1 | 456.91 | 445.80 | 11.11 |
| First pair, second trial | 1 | 2 | 504.19 | 453.46 | 50.73 |
| Second pair, first trial | 1 | 2 | 449.89 | 449.36 | 0.53 |
| Second pair, second trial | 2 | 1 | 451.21 | 436.64 | 14.57 |

Running both jobs at once saved 47.29 seconds in the first pair, then
took 1.32 seconds longer when we reversed the order. The largest part of
the first difference came from outside the scoring intervals. Scoring
itself took 1.7% and 2.8% less time with split workers. These measurements
on a busy training host give no stable end-to-end advantage for this
two-worker workload. We retain one job at a time as the default.

Queue wall time spans a single dispatcher invocation with two ready
jobs. Scoring time covers the union of both jobs' start-to-finish
intervals, including input checks. The remainder includes process
startup, admission and shutdown. These records cannot attribute it to a
specific cause. We excluded an earlier attempt interrupted by the memory
guard. The four measurements used the same 12 GiB reserve and completed
without retries or reused batches.

To repeat this comparison, pin two CPUs and use the verified private
development runs, including the original exports at update 2,880.
Choose a new working directory. The [runner](queue_pair.sh) stages
fresh copies and the [audit](queue_pair.py) checks the order, worker
allocation, replay evidence and per-motion equality before writing the
aggregate. When repeating the timings, keep the queue trees together
with their original absolute paths.

```bash
taskset -c "$CPU_PAIR" nice -n 10 bash benchmarks/cpu_replay_v1/queue_pair.sh \
  "$WORK" "$BONES_STORE" "$XML" "$NABLA_BUDGET30_S1" "$NABLA_BUDGET30_S2"
```

## Finding counterexamples on BONES-129K

The final official NablaMimic policies missed 10, 13 and 8 motions on
the 512-motion development set. We replayed each seed's missed motions
on every earlier save of that seed. All 31 earlier saves failed at
least one, ruling out perfect coverage for every saved policy across
the three runs. The initial round used
320 single-worker rollouts, 83,189 control steps and 146.79
seconds of replay. These checks alone cannot settle the 99.99% target,
which allows 12 failures on BONES.

We then [selected 576 motions](../../docs/nabla.md#can-any-earlier-policy-reach-999-on-bones)
using nominal failures across six final NablaMimic policies. On this
list the 31 earlier Official saves failed 358–562 motions apiece. Each
result alone exceeds the 129 failures allowed at 99.9%. The new check
used 17,856 replays and 3,338,903 control steps. Replaying the entire
library at each of those saves would schedule 1,463,324,496 steps
before early termination. This comparison describes the work scheduled
for complete motions. Failed trajectories can end much sooner.
The [development audit](../g1_dev_v1/bones129k.json) charges both
rounds and uses the larger failure count at each save.

We applied the same list to all 131 earlier Budget30 saves.
The fewest observed failures on a single save was 349. Across the
two recipes, testing these 576 motions at every earlier save took
**93,312 replays**, 16,660,811 control steps and 12,799.59 recorded
seconds on one worker. This settled 99.9% and 99.99% for all 162
earlier saves. Full replays would schedule 7,647,050,592 steps before
early termination. The check gives a lower bound on the number of
failures. It cannot estimate full-library accuracy.

For XMimic the same idea had a different outcome. We took 24 distinct
motions that failed under at least one condition across the six final
official and Budget30 policies. We reran them under **nominal** control
on all 199 earlier Budget30 saves still eligible for perfect coverage
(67, 66 and 66 by seed). All 4,776 replays finished, so the screen
eliminated **zero** saves. It cost 980,871 control steps and 1,813.61
recorded seconds on one worker. A failure under perturbation alone
cannot rule out a nominal pass. Only full nominal replays can close
the gap between a possible pass and a certified speed record.

### Can a larger screen rule out 99.99%?

For this [follow-up](../../docs/after-coverage.md#follow-up-on-the-9999-milestone)
we selected four XMimic Budget30 saves with one to 12 known failures.
These saves were outside the 199 candidates for perfect coverage.
We combined failures under all three conditions from 20 policies
across XMimic, MimicNow and PartyMimic. Each save got a fresh nominal
replay of the same **1,370 distinct motions**.

| Seed | Update | Original failures | Failures on 1,370 | Control steps | Single-worker replay seconds |
|---|---:|---:|---:|---:|---:|
| 1 | 600 | 9 | 16 | 532,876 | 1,068.60 |
| 2 | 1,200 | 1 | 0 | 535,430 | 975.77 |
| 2 | 1,800 | 2 | 2 | 535,405 | 1,199.85 |
| 3 | 600 | 6 | 16 | 533,578 | 742.02 |

The two saves at update 600 exceeded the allowance of 12 failures.
The larger screen missed the known failure at seed 2, update 1,200.
The two lists can overlap. We use the larger failure count as a lower
bound and never add them. These 5,480 rollouts cost 2,137,289 control
steps and 3,986.24 recorded seconds. The [development audit](../g1_dev_v1/bones129k.json)
includes both rounds. A full replay can resolve a threshold even if
neither screen rules it out.

The full follow-up at update 1,200 in seed 2 found exactly one
failure in 129,514 motions. This took 47,203,889 control steps and
18,575.77 seconds with two workers. It certified 99.99% at 61.65
seconds of training. The previous save already had at least 15
failures. See the [matched update](../budget30_g1_v1/#what-if-all-three-runs-stop-at-update-1200)
for all three seeds.

Matching motion IDs after the test shows why the distinction matters.
The old tail and the 1,370-motion list shared 130 motions, and the two
replays agreed on all 130 outcomes at each save. The numbers of failures
on both lists were 7, 0, 2 and 5 in table order. At update 600, the two
policies each failed 16 of the 1,370 motions but shared just **4 of the
28 distinct failures**. Equal failure counts can hide different errors.
These overlaps describe the selected motions only.

### Recovering a duplicate CPU replay

Two CPU jobs working on separate copies of the same XMimic Budget30
seed 1 run began evaluating update 1,200. We paused one job after
168 batches. Once the other job finished, we [checked the
interrupted copy](../../docs/queue.md#recover-from-another-copy-of-the-same-run).
All 16,128 sealed motions agreed exactly with the complete replay.
The training ledger, weight, export and shared evaluator identities
matched. The older report lacked the NumPy version and hashes of the
evaluator source and parity fixture. We retained the entire original
report. The interrupted queue validated the cached result and scored
zero new motions. Its partial journal was preserved.

The [first complete pass](../budget30_g1_v1/#what-did-xmimic-gain-after-full-coverage)
uses all 129,514 original measurements. A [shared CPU pool](../../docs/queue.md#share-one-capacity-budget-across-queues)
can prevent concurrent duplicate replays among participating queues.
The [work estimate](../../docs/queue.md#budget-cpu-hours-across-queues)
also flags possible overlap before dispatch.

## Finding counterexamples on Full-323K

Did any official XMimic save track every motion? We checked 23 saves per
seed. The 32-clip quick test ruled out eight of the 69 saves. We used
946 sealed batches from three ongoing full nominal replays to nominate
16 distinct motions. We then replayed those motions from the first frame
on each of the remaining 61 saves. Every save failed at least one motion.
This rules out a perfect run for the three seeds. The 99.99% target
allows 32 failures and remains unresolved by this check.

| Seed | Saves ruled out by quick | Additional saves ruled out by witnesses | Witness clip replays | Witness control steps | Witness replay seconds |
|---|---:|---:|---:|---:|---:|
| [1](screening/full-xm-official-s1.json) | 3 | 20 | 320 | 94,002 | 192.35 |
| [2](screening/full-xm-official-s2.json) | 2 | 21 | 336 | 122,436 | 218.90 |
| [3](screening/full-xm-official-s3.json) | 3 | 20 | 320 | 111,546 | 207.94 |

The single-worker witness stage took 619.19 seconds of recorded replay
time. This excludes the original full replays, the quick tests, candidate
selection, store verification and policy export. The source policies also
appear in the test set. This adaptive selection can refute a coverage
claim but cannot measure the fraction of the library a policy can track.
All full-library scores require separate complete replays.

These [cost audits](../../docs/queue.md#measure-which-checks-helped) record
the evidence available before the full replays completed. A subsequent
audit can credit fewer exclusions to witnesses once complete results
supersede the subsets.

### Did any of the 258 official saves achieve perfect coverage?

Every saved policy across the nine official runs at seeds 1–3 has at
least one observed nominal failure. This covers 69 XMimic, 24 MimicNow
and 165 PartyMimic saves. The [checkpoint histories](../g1_dev_v1/full323k.json)
record a lower bound on failures for each save. The counts cannot
establish a ranking or rule out 99.99% coverage for all saves.

PartyMimic had 20 saves left after development and the first checks.
The 16 motions from XMimic were disjoint from the motions already tested
on each of those saves. We replayed them on all 20 policies. The 320
additional rollouts found at least one failure on every remaining save.

| PartyMimic seed | Saves still to check | Newly ruled out | Additional control steps | Single-worker replay seconds |
|---|---:|---:|---:|---:|
| 1 | 15 | 15 | 195,211 | 280.21 |
| 2 | 2 | 2 | 33,452 | 29.96 |
| 3 | 3 | 3 | 40,681 | 38.64 |

### Did XMimic reach 99.99% on Full?

All 66 earlier Official saves across seeds 1–3 failed more than the
32 motions allowed at 99.99% on Full. To check the 22 earlier saves
per seed, we froze 81 distinct reference motions from 19 policies,
including the completed first seed and 2,732 sealed batches from the
two other nominal replays. We replayed each earlier policy on all 81
motions. The table gives the range of observed failure counts per
save and the cost of these additional rollouts.

| Official seed | Failures per earlier save | Rollouts | Control steps | Single-worker replay seconds |
|---|---:|---:|---:|---:|
| 1 | 35–80 | 1,782 | 627,806 | 1,961.56 |
| 2 | 40–80 | 1,782 | 562,814 | 1,892.65 |
| 3 | 34–80 | 1,782 | 630,089 | 1,962.07 |

The last saves also missed the target, with
[55, 75 and 64 full replay failures](../g1_failure_timing_v1/) in
seeds 1, 2 and 3. All three passed 99.9% by their last save. Open
[the full audit](../g1_dev_v1/full323k.json) for the lower bound at
each save. The first pass at 99.9% remains unresolved.

### Does changing the batch ever change a failure decision?

**Yes.** The [16-motion and 81-motion screens](witness-pairs/full-xm-official.json)
above tested 58 of the same XMimic Official saves on Full-323K.
Each larger screen contained all 16 original motions. The same
checkpoint and policy were used for each pair. Both screens ran
with one worker. The effective batches contained 16 and 81 motions.

| Seed | Paired saves | Repeated outcomes | Changed measurements | Changed step counts | Changed failure flags |
|---|---:|---:|---:|---:|---:|
| 1 | 19 | 304 | 54 | 9 | 3 |
| 2 | 20 | 320 | 55 | 3 | 0 |
| 3 | 19 | 304 | 52 | 2 | 0 |
| Total | 58 | 928 | 161 | 14 | 3 |

One motion accounts for all three disagreements. It ran for 1,156
control steps on success. At saves 8 and 12 of seed 1 it failed only
in the smaller batch, after 907 and 875 steps. At save 11 it failed
only in the larger batch, after 892 steps. Across all pairs the largest
absolute difference was 10.07 mm in local MPJPE and 39.18 cm in
horizontal root error. The maxima can refer to different motions.

Excluding all three disputed results leaves **48, 49 and 51**
observed failures in the larger screen at those saves. All exceed
the limit of 32 at 99.99%. Even the smallest count among the 58
paired saves remains 34. Each pair has at least nine failures common
to the two screens. These counts describe the actual screens.
Batch-dependent outcomes limit how precisely a screen can predict
the full replay. The selected motions are unusually hard and the
928 observations are not independent.

The [audit command](../../docs/queue.md#did-a-larger-screen-change-the-outcomes-of-the-original-motions)
requires the same saved policy in both checks. Two BONES selections
of 24 and 1,370 motions also have nested IDs but were used on disjoint
sets of XMimic checkpoints. They supply no paired outcomes.

#### Checks with the full-library batch order

After finding the three flips, we specified the following independent
checks. They use the original simulator and ONNX policies. Sort the
entire library by decreasing duration as in the evaluator, preserve
the original order for ties and split at 96 motions. Replay selected
batches from their first frame, keeping all neighboring motions until
they individually finish or fail. No batch supplies a full score.

1. Repeat both original screens at each of the three affected saves.
   Compare every recorded value. For the disputed motion, also run
   the complete batch it would occupy in the library. Record the
   stopping step and which previous decision it matches.
2. On Full-323K, check every earlier XMimic Official save with a failure
   count within four of the 99.99% limit in the 81-motion screen.
   All five such saves had 34–36 failures. Run the library batches
   containing **all** those failures. Count how many of the original
   failures recur. At least 33 are needed to confirm the exclusion.
3. On BONES, check the subset exclusions preceding each certified
   first 100% pass of XMimic or MimicNow. Leave earlier complete replays
   intact. At each earlier subset-only save, take the union of nominal
   failure IDs solely to select batches. Run batches in increasing
   planned control steps, breaking ties by batch index. Stop after a
   previously failing motion fails again. Ignore failures on neighbors.
   Report any exclusion that this check cannot confirm.

The last two checks address sensitivity to batch composition at
specific thresholds. They leave the scoring protocol and the
original experimental records unchanged.

#### Which original screen agreed with the full-library batch?

The [three replayed batches](batch-context/full-xm-flips.json) agreed
with the 81-motion screen on all three disputed decisions. All metrics
on the original 16 and 81 motions reproduced exactly at these saves.
The three new batches used 288 rollouts and 332,664 control steps.

| Seed 1 save | 16-motion screen | 81-motion screen | Full-library batch of 96 |
|---|---:|---:|---:|
| 8 | Failed at 907 | Completed 1,156 | Completed 1,156 |
| 11 | Completed 1,156 | Failed at 892 | Failed at 892 |
| 12 | Failed at 875 | Completed 1,156 | Completed 1,156 |

The disagreement went in both directions. These tests changed batch
size and membership together. They cannot isolate the source of the
numerical change or establish a preferred batch size for other policies.
See the [replay commands](../../docs/queue.md#check-a-counterexample-in-its-full-library-batch).

#### Did the five closest Full-323K exclusions survive?

**All five still exceeded the limit of 32 failures.** The
[batch records](batch-context/full-xm-near.json) cover all 174
previously failing motion and policy pairs. Every one failed again
in the batch it would occupy in the full replay. The counts below
exclude neighboring motions even if they also failed.

| Official seed | Save | Failures on the 81-motion screen | Repeated failures | Batches of 96 | Control steps |
|---|---:|---:|---:|---:|---:|
| 1 | 17 | 35 | 35 | 32 | 2,678,328 |
| 3 | 19 | 36 | 36 | 30 | 2,317,441 |
| 3 | 20 | 34 | 34 | 29 | 2,181,858 |
| 3 | 21 | 35 | 35 | 29 | 2,215,086 |
| 3 | 22 | 34 | 34 | 28 | 2,147,620 |

No save of seed 2 fell in the specified range. The 148 complete
batches used 14,208 motion replays and 11,540,333 control steps.
Repeated failures establish lower bounds on the full failure counts.
They give no estimate of how often other motions fail. The other
early saves were outside this check.

#### Did each early exclusion before a BONES pass hold up?

For nine certified passes, **all 120 earlier subset exclusions
reproduced**. The [first seven checks](batch-context/bones-before.json)
are joined by MimicNow Budget30 [seed 2](batch-context/bones-mn-s2.json)
and [seed 3](batch-context/bones-mn-s3.json). The first selected
batch at each save contained at least one previously failing motion
that failed again. Seven saves had just one such candidate. Three
earlier saves already had complete nominal replays when checked.

| Recipe | Policy | First passing save | Subset saves checked | Failure candidates | Tested | Failed again | Control steps |
|---|---|---:|---:|---:|---:|---:|---:|
| Official | XMimic 1 | 19 | 18 | 1,092 | 29 | 29 | 320,169 |
| Official | XMimic 3 | 18 | 17 | 1,045 | 25 | 25 | 336,226 |
| Official | MimicNow 2 | 8 | 7 | 1,855 | 8 | 8 | 64,353 |
| Budget30 | XMimic 1 | 2 | 1 | 18 | 1 | 1 | 16,796 |
| Budget30 | XMimic 2 | 4 | 2 | 17 | 4 | 4 | 46,141 |
| Budget30 | XMimic 3 | 3 | 1 | 17 | 2 | 2 | 22,004 |
| Budget30 | MimicNow 1 | 28 | 27 | 2,822 | 29 | 29 | 441,986 |
| Budget30 | MimicNow 2 | 25 | 23 | 2,731 | 31 | 31 | 305,198 |
| Budget30 | MimicNow 3 | 25 | 24 | 2,922 | 29 | 29 | 318,964 |

A candidate is one previously failed motion at one save. We repeated
158 of the 12,519 candidates. The other 12,361 were outside the
selected batches. Including neighbors, the check used 11,520
rollouts and 1,871,837 control steps. All 120 saves had at least one
older evidence file without evaluator hashes or a NumPy version.
The new runs record the evaluator hashes. They independently verify
exclusions at **100%** only. These counts cannot establish the full
failure totals or a general rate of agreement.

#### Does a witness with the original neighbors reproduce a full replay?

**All 1,632 measurements matched** when we repeated each selected batch
of 96. This includes the 17 targeted failures, two failures among their
neighbors and 1,613 successful motions. Replaying the 17 targets alone
preserved every failure and stopping step, but changed seven measurement
records. The largest absolute change in local MPJPE was 0.0000122 mm.

| Nominal replay | Policy and motion pairs | Failed | Changed decision | Changed stop | Any field changed |
|---|---:|---:|---:|---:|---:|
| Shortest failure alone | 17 | 17 | 0 | 0 | 7 |
| Same target with neighbors | 17 | 17 | 0 | 0 | 0 |
| Entire batches including targets | 1,632 | 19 | 0 | 0 | 0 |

The [per-policy results](batch-context/bones-neighbors.json) include
all 24 final policies. Six changed measurements came from NablaMimic
and one from XMimic. Eleven of the 17 reference summaries lack the
export check digest, implementation hashes and NumPy version. We can
compare their measurements, but cannot confirm an identical software
environment for those runs. The shortest failures are a selected sample.
The [earlier disagreements](#does-changing-the-batch-ever-change-a-failure-decision)
show why isolated replays can still change other failure decisions.

We specified a separate test of the
[library batch option](../../docs/queue.md#keep-the-original-neighbors-in-a-new-witness-replay)
after observing the earlier disagreements. Start with all 24 BONES
final policies from both recipes. Among the 17 with a nominal failure,
choose the shortest failed reference for each policy. Break ties by
global motion ID. The other seven policies have no target for this test.

Replay each selected motion alone, then replay its entire original
batch, using the same policy, store, XML and nominal controller. Compare
the failure decision, stopping step and every decoded measurement to
the archived full replay. Report the target separately from the other
batch members. Preserve discrepancies even if the original failure
decision repeats. Use isolated copies of the evaluation directories
so the new replays cannot change published scores or costs.

Run the check from a checkout with all final weights, exports and
three-condition evidence available. Give each training run once.

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m tools.check_neighbors "${official[@]}" "${budget30[@]}" \
  --store "$STORE" --xml "$XML" > runs/check-neighbors.json
```

### Do failures from the official recipe transfer to longer runs?

We kept the same 16 motions from the official XMimic runs and replayed
all 200 saved Budget30 policies. The development check had found zero
nominal failures on the final save of each run. This first witness round
ruled out perfect coverage for 181 saves. Seed 3 still had 19 unresolved
saves, starting at 1,215.61 seconds.

| Seed | Saved policies | Ruled out | Unresolved | Witness control steps | Witness replay seconds |
|---|---:|---:|---:|---:|---:|
| [1](screening/full-xm-budget30-s1.json) | 67 | 67 | 0 | 737,402 | 1,057.44 |
| [2](screening/full-xm-budget30-s2.json) | 67 | 67 | 0 | 831,017 | 1,142.99 |
| [3](screening/full-xm-budget30-s3.json) | 66 | 47 | 19 | 992,408 | 1,195.00 |

The single worker executed 3,200 motion replays in 3,395.44 seconds,
excluding export and input checks. Totals use the original measurements
before rounding. A policy that passed these 16 motions could still fail
elsewhere. This snapshot cannot resolve 99.99% coverage for any of the
200 saves. The [last seed 3 save](https://jason-wjs.github.io/MimicPlayground/explorer.html#coverage/full323k/budget30/xmimic/3/100/66)
shows the latest evidence in the explorer.

A [second round for seed 3](screening/full-xm-budget30-s3-round2.json)
combined the updated full replay batches with eight complete development
replays from the official MimicNow and PartyMimic runs. Excluding the
original 16 motions yielded seven new candidates. The 19 remaining
policies completed all 133 new rollouts, leaving the same saves
unresolved. These additional 94,848 control steps took 184.86 seconds.
Scheduling only new motions avoided repeating 304 earlier rollouts.

### What remains after screening all nine Full Budget30 runs?

For MimicNow and PartyMimic, three live XMimic nominal replays supplied
1,157 sealed batches. We added all eight development replays from the
official MimicNow and PartyMimic runs, including calibration. This gave
22 distinct motions. All 365 unresolved saves were replayed on these same
motions. The three final PartyMimic policies had already failed at least
one development motion. We skipped those saves.

| Method and seed | Saved | Ruled out by development | Additional saves ruled out by witnesses | Unresolved | Witness steps | Witness seconds |
|---|---:|---:|---:|---:|---:|---:|
| [MimicNow 1](screening/full-mn-budget30-s1.json) | 60 | 0 | 56 | 4 | 763,051 | 867.08 |
| [MimicNow 2](screening/full-mn-budget30-s2.json) | 60 | 0 | 52 | 8 | 742,200 | 857.32 |
| [MimicNow 3](screening/full-mn-budget30-s3.json) | 60 | 0 | 52 | 8 | 833,780 | 930.85 |
| [PartyMimic 1](screening/full-party-budget30-s1.json) | 63 | 1 | 62 | 0 | 869,689 | 852.63 |
| [PartyMimic 2](screening/full-party-budget30-s2.json) | 62 | 1 | 61 | 0 | 748,296 | 810.13 |
| [PartyMimic 3](screening/full-party-budget30-s3.json) | 63 | 1 | 62 | 0 | 876,595 | 858.82 |

These 8,030 motion replays used 5,176.83 seconds on one worker. They
ruled out 345 more saves for perfect coverage. Including the development
failures and the XMimic rounds above, 529 of 568 timed saves had at least
one known failure. The 39 remaining candidates need further verification.
At 99.99% coverage all 568 remained unresolved, since none of the checks
found more than 32 failures on one save. Each method had its own choice
of witnesses. These counts cannot rank policy quality.

We aligned all 39 remaining saves on 27 motions. The original two
selections shared 22 motions. All 39 saves needed four new motions
and the 20 MimicNow candidates needed one more to match XMimic.
We then tested each new set on every save with no known failure.
A single nominal failure rules a save out of the 100% speedrun.

| Common motions | Saves tested | Newly excluded | Still open | Additional rollouts | Control steps | Replay seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 27 | 39 | 0 | 39 | 176 | 182,590 | 398.83 |
| 32 | 39 | 0 | 39 | 195 | 195,312 | 338.34 |
| 38 | 39 | 8 | 31 | 234 | 206,299 | 356.45 |
| 40 | 31 | 2 | 29 | 62 | 54,503 | 153.03 |
| 45 | 29 | 1 | 28 | 145 | 120,920 | 401.18 |
| 54 | 28 | 12 | 16 | 252 | 202,480 | 760.69 |
| 69 | 16 | 3 | 13 | 240 | 109,989 | 246.28 |
| 76 | 13 | 0 | 13 | 91 | 26,039 | 92.32 |
| 81 | 13 | 0 | 13 | 65 | 41,444 | 178.59 |
| 88 | 13 | 5 | 8 | 91 | 66,963 | 233.47 |
| 108 | 8 | 0 | 8 | 160 | 83,832 | 180.36 |
| 364 | 8 | 0 | 8 | 2,048 | 763,736 | 876.31 |
| 384 | 8 | 0 | 8 | 160 | 87,552 | 98.79 |
| 4,159 | 8 | 1 | 7 | 30,200 | 29,463,135 | 14,722.60 |
| 4,181 | 7 | 0 | 7 | 154 | 40,943 | 89.94 |
| 4,359 | 7 | 0 | 7 | 1,246 | 1,472,345 | 2,720.71 |
| 4,467 | 7 | 0 | 7 | 756 | 909,951 | 853.13 |
| 4,598 | 7 | 0 | 7 | 917 | 844,557 | 633.19 |

Each row gives incremental cost and the resulting common set. The
initial alignment took two passes. Each replay used one worker except
the round ending at 4,159, which used two. Across all nine runs, the
initial selections and these rounds together used 48,555 rollouts,
42,361,876 steps and 32,091.35 seconds summed across replays. This
sum measures elapsed time per replay, including periods of contention.

- From 32 to 76 motions, nominations used 16 development policies and
  three XMimic Official nominal replays. The three journals had 2,005,
  2,372, 2,556, 3,144, 3,969, 4,594 and 5,455 sealed batches at these
  rounds. At 54 motions the last three MimicNow seed 1 candidates
  failed, along with nine XMimic seed 3 saves.
- With XMimic seed 1 complete, seeds 2 and 3 contributed 2,649 then
  3,207 sealed batches to the next two rounds. The seven additions
  at 88 motions eliminated all five remaining MimicNow seed 3 saves.
- At 108 motions we included failures under any development condition
  across 38 final policies. The next 256 were the shortest
  [slow, low starts](../../docs/start-height.md#use-low-starts-to-check-a-saved-policy)
  still eligible. At 384, the three XMimic Official nominal replays
  supplied another 20 motions, using 4,682 sealed batches from seeds
  2 and 3 alongside the complete first seed.
- At 4,159 we finished checking the remaining 3,775 slow, low starts.
  The last MimicNow seed 2 save failed on one of them, at step 909 of
  998. All 180 MimicNow and 188 PartyMimic saves now have at least one
  confirmed failure.
- At 4,181 all three XMimic Official nominal replays were complete.
  Of the 126 motions that failed at least once, 104 had already been
  screened. All seven remaining saves finished the other 22 motions.
- At 4,359 we used 1,868 sealed batches from the three
  ongoing Official XMimic stress replays. We found 199 motions that
  failed under delay or randomized dynamics. Of these, 21 had already
  been screened. The other 178 produced no nominal failures. Only the
  fresh nominal replays count toward exclusion.
- At 4,467 we used 3,239 sealed nominal batches from all three
  MimicNow Official seeds and PartyMimic Official seed 1. Of 189
  motions failed by at least one of these policies, 81 were already
  in the list. All seven candidates finished the other 108.
- At 4,598 the three XMimic Official stress replays had 3,993
  sealed batches. The 351 motions with a failure under delay or
  randomized dynamics included 220 already tested. All seven saves
  passed the other 131 motions under nominal control.

The [development audit](../g1_dev_v1/full323k.json) records the
accumulated costs. Screening found at least one nominal failure on
**561 of 568** Budget30 saves across seeds 1–3. Seven XMimic seed 3
saves passed all the checks on subsets. The largest failure count
found by screening was 22, below the 32 allowed at 99.99%.

The [complete nominal replay](../g1_failure_timing_v1/xm-budget30-s3.json)
at 1,777.93 seconds found one failure on BONES. That leaves **six saves
unresolved for 100%** at 1,215.61, 1,317.99, 1,624.58, 1,650.20,
1,675.83 and 1,726.83 seconds. The last save meets 99.99%. Earlier
saves have incomplete evidence, so the time of the first pass at
99.99% is still unknown. See the
[matched Official and Budget30 replays](../../docs/after-coverage.md#full-323k-results-for-xmimic-seed-3)
for gains and losses on the same motions.

## Repeat a 50 Hz controller on two physical cores

The [paired timing audit](latency-bones-budget30.json) covers every
formal BONES Budget30 policy. On the same 32 quick motions, each policy
produced identical per-motion results on both cores. There were 225,546
timed calls in total. None took 20 ms or longer. A fall shortens the
measured rollout, so sample counts can differ by policy.

| Method | Seed | Calls per trial | A P99 ms | B P99 ms | Largest call across trials ms |
|---|---:|---:|---:|---:|---:|
| MimicNow | 1 | 9,413 | 2.383 | 3.003 | 12.696 |
| MimicNow | 2 | 9,413 | 2.434 | 2.928 | 10.109 |
| MimicNow | 3 | 9,413 | 2.354 | 2.760 | 7.617 |
| NablaMimic | 1 | 9,413 | 2.207 | 2.636 | 6.516 |
| NablaMimic | 2 | 9,413 | 2.191 | 2.412 | 12.321 |
| NablaMimic | 3 | 9,230 | 2.173 | 2.292 | 10.649 |
| PartyMimic | 1 | 9,413 | 2.258 | 2.428 | 7.615 |
| PartyMimic | 2 | 9,413 | 2.180 | 2.517 | 7.075 |
| PartyMimic | 3 | 9,413 | 2.100 | 2.431 | 10.735 |
| XMimic | 1 | 9,413 | 4.685 | 9.368 | 15.242 |
| XMimic | 2 | 9,413 | 4.443 | 6.725 | 15.430 |
| XMimic | 3 | 9,413 | 4.446 | 5.959 | 15.071 |

Each call times observation construction, ONNX inference and the joint
target calculation. Simulation and hardware communication are excluded.
Trial B used a different physical core and reversed the order of policies.
All twelve P99 measurements increased in B. The core, timing and host load
changed together. The experiment cannot identify which caused the increase.
Use the interval against the control period, and avoid ranking methods by
small latency differences. Two trials cannot establish a worst-case bound.

Both trials required the [physical-core guard](../../docs/queue.md#check-whether-latency-holds-on-a-second-core).
The largest measured share of other activity was 5.42%. The largest
fraction of time off CPU was 6.61%. An earlier measurement attempt shared
a core with another task and was excluded before this paired experiment.
The first trial supplies the Budget30 table's P99. The second is a
repeatability check.

### BONES official policies

The [official audit](latency-bones-official.json) repeats each timed
controller on a second physical core. The table covers the last eligible
saves of four methods at seeds 1–3. Both trials reproduced the same
motion outcomes. No call reached the 20 ms period in 225,624 observations.

| Method | Seed | Calls per trial | A P99 ms | B P99 ms | Largest call across trials ms |
|---|---:|---:|---:|---:|---:|
| MimicNow | 1 | 9,413 | 3.149 | 2.505 | 9.941 |
| MimicNow | 2 | 9,413 | 3.335 | 3.209 | 12.155 |
| MimicNow | 3 | 9,413 | 2.809 | 3.442 | 10.958 |
| NablaMimic | 1 | 9,338 | 2.476 | 2.932 | 11.268 |
| NablaMimic | 2 | 9,344 | 3.313 | 2.565 | 12.728 |
| NablaMimic | 3 | 9,413 | 2.410 | 6.183 | 11.663 |
| PartyMimic | 1 | 9,413 | 2.996 | 2.340 | 7.576 |
| PartyMimic | 2 | 9,413 | 2.803 | 3.400 | 8.127 |
| PartyMimic | 3 | 9,413 | 3.314 | 3.866 | 11.744 |
| XMimic | 1 | 9,413 | 6.114 | 4.852 | 13.356 |
| XMimic | 2 | 9,413 | 6.794 | 7.582 | 11.749 |
| XMimic | 3 | 9,413 | 7.986 | 5.256 | 13.795 |

Trial B reversed the order within each set of controllers, the first
nine policies and the three NablaMimic policies. The largest shares
of other CPU activity and time off CPU were 8.37% and 9.63%.
Both limits were 10%. We repeated trials that exceeded either limit.
The two [earlier frontier saves](../official_g1_v1/#earlier-passes-on-the-frontier)
retain their own single-core trials.

### Full-323K official policies

The [Full-323K audit](latency-full-official.json) matches the nine final
policies in the [development report](../g1_dev_v1/full323k.json). Its 32
nominal motions include 13 BONES-SEED and 19 Motion Decode clips. No
100STYLE clip appears in this timing sample. Both trials used the same
inputs and produced the same per-motion outcomes for each policy.

| Method | Seed | Calls per trial | A P99 ms | B P99 ms | Largest call across trials ms |
|---|---:|---:|---:|---:|---:|
| MimicNow | 1 | 21,310 | 2.756 | 3.238 | 10.458 |
| MimicNow | 2 | 21,310 | 2.839 | 3.642 | 11.392 |
| MimicNow | 3 | 21,310 | 3.852 | 3.477 | 19.057 |
| PartyMimic | 1 | 21,310 | 2.508 | 2.587 | 9.375 |
| PartyMimic | 2 | 21,310 | 2.748 | 2.863 | 18.854 |
| PartyMimic | 3 | 21,310 | 3.095 | 3.285 | 14.404 |
| XMimic | 1 | 21,310 | 6.037 | 5.399 | 14.634 |
| XMimic | 2 | 21,310 | 6.000 | 4.819 | 13.051 |
| XMimic | 3 | 21,310 | 5.660 | 4.948 | 15.779 |

All 383,580 calls finished below 20 ms. The largest observed call took
19.057 ms, leaving less than 1 ms for any additional work at 50 Hz.
Other work occupied at most 3.90% of the reserved core. The largest share
of replay time off CPU was 6.62%. We discarded interrupted attempts and
reran the entire timing trial on the same assigned core. These host
measurements exclude the robot's sensors, communication and actuators.

## Do failures repeat on the same motions?

We matched the 512 development motions to their individual records
in every complete BONES replay. The 24 final policies across both
recipes produced 36,864 pairs of observations under three conditions.
**Every failure decision and every step count agreed.** Of those pairs,
211 failed in both replays. The full replays recorded a further
58,265 failures outside the sample. These are policy, condition and
motion combinations. The same motion can contribute many times.

Each row below compares 6,144 pairs. The last two columns give the
largest absolute differences between the two measurements of a motion.
Any difference in any recorded value counts in the third column.

| Recipe | Condition | Pairs with a difference | Failed twice | Failures outside sample | Max MPJPE Δ, mm | Max root Δ, cm |
|---|---|---:|---:|---:|---:|---:|
| Official | Nominal | 186 | 32 | 7,096 | 0.0273 | 0.0628 |
| Official | Delay | 195 | 48 | 12,581 | 0.4883 | 0.0189 |
| Official | Randomized | 208 | 43 | 10,876 | 0.1535 | 0.3860 |
| Budget30 | Nominal | 181 | 21 | 6,327 | 0.0286 | 0.1599 |
| Budget30 | Delay | 190 | 38 | 11,538 | 0.0488 | 0.0236 |
| Budget30 | Randomized | 177 | 29 | 9,847 | 0.0924 | 0.3407 |

Across [Official](subsets/bones-official.json) and
[Budget30](subsets/bones-budget30.json), 819 of the 1,137 differences
came from NablaMimic. Both of its replays used batches of 96. The
remaining 318 came from XMimic. XMimic, MimicNow and PartyMimic used
batches of 48 on the development set and 96 on the full library. These
18 older pairs of reports lack one or more evaluator details. Changing
the motion set can change which trajectories share a batch even at a
fixed batch size. This audit cannot separate the causes of the numerical
changes. Keep the original batch composition when resuming a replay.

To reproduce the comparison, use [`mplay check-subset`](../../docs/queue.md#do-the-same-motions-give-the-same-answers-in-different-batches)
on the 12 formal runs of each recipe. The [explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#dev/bones129k/official/comparison/nominal/failed/sampling)
lets you select a seed and a condition. Its random draws are hypothetical.
The pair counts above use the actual fixed development set.

### Full-323K under nominal control

The 512 development motions gave **7 failures in 4,608 replays** across
the nine final policies. Both passes agreed on the outcome and number of
executed steps for every one of these pairs. Replaying the rest of the
library found **4,185 more failures**. Each count describes a policy and
motion pair. The [same motion can fail at several seeds](../g1_failure_timing_v1/).

| Official tracker | Paired replays | Any numerical difference | Failed in both | Failed outside the 512 |
|---|---:|---:|---:|---:|
| [XMimic](subsets/full-xm-official.json) | 1,536 | 45 | 0 | 194 |
| [MimicNow](subsets/full-mn-official.json) | 1,536 | 0 | 0 | 357 |
| [PartyMimic](subsets/full-party-official.json) | 1,536 | 0 | 7 | 3,634 |

Both passes used batches of 96. The largest absolute change in
XMimic local MPJPE was below 0.000001 mm. Its earlier replays lack
a shared record of the evaluator fingerprint, parity fixture hash
and NumPy version. For MimicNow and PartyMimic all three fields
matched and all 3,072 paired records agreed exactly.
Use `--reference nominal` for this check.

## Batch size

The throughput studies below use all 512 BONES-SEED development motions.
The reference batches executed the same number of control steps as the
published development results.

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

## How long does a report take?

For each recipe we rebuilt the published comparison from the same
twelve private run snapshots in their original order. All six builds
matched the public result JSON and its six companion files byte for
byte. The timings cover the report command, including verification,
latency evidence and table generation. They exclude the independent
file comparison, snapshot creation, training and CPU simulation.

| Recipe | Final readers | Wall time (s) | CPU time (s) | Sampled peak RSS (MiB) |
|---|---:|---:|---:|---:|
| [Official](report/official-readers-0.json) | 0 | 603.3 | 314.0 | 942 |
| [Official](report/official-readers-1.json) | 1 | 477.6 | 139.9 | 929 |
| [Official](report/official-readers-3.json) | 3 | 308.5 | 125.2 | 1,901 |
| [Budget30](report/budget30-readers-0.json) | 0 | 1005.0 | 401.2 | 941 |
| [Budget30](report/budget30-readers-1.json) | 1 | 868.8 | 181.3 | 836 |
| [Budget30](report/budget30-readers-3.json) | 3 | 714.3 | 174.6 | 1,992 |

Zero uses the standard path. One retains the verified final metrics
as columns without spawning a pool. Three allows up to three concurrent
readers. In these runs, moving from the standard reader to three
cut wall time by factors of 1.96× and 1.41× for Official and Budget30
respectively. The ratios of process CPU times were 2.51× and 2.30×.
The lower CPU costs reflect reuse of the same measurements in multiple
comparisons. With one reader the compact representation avoids most
of the additional memory observed with three readers.

We ran one trial per setting in the order 3, 0, 1 for each recipe
on a shared Xeon Platinum 8468 host. Each had the same four logical
CPUs available alongside running replay workers. Trials had no
exclusive CPU, storage or file cache reservation. CPU time sums
user and system time across the report and its children. Resident
memory was sampled about twice a second across that process tree.
It can count shared pages more than once and miss short peaks.
These single observations do not predict speedups on another host.
Use the [timing procedure](../../docs/execution.md#read-each-final-replay-once)
with a separate output path for each measurement.

## Where does a single replay thread spend its time?

The [component explorer](https://jason-wjs.github.io/MimicPlayground/explorer.html#compute) shows time measured by
the thread CPU clock for the 512-motion nominal development replay.
We used batch 96 and alternated two plain and two instrumented passes in
the order plain, measured, measured, plain. Per-motion results had to
match between passes. The time shares pool the two measured passes.
Timer Δ compares total thread time with and without instrumentation.

| Policy, seed 1 | Control steps | MuJoCo integration | ONNX inference | Other control work | Timer Δ |
|---|---:|---:|---:|---:|---:|
| [MimicNow Official](components/mimicnow-official-s1-nominal.json) | 186,072 | 44.3% | 44.4% | 7.7% | +0.2% |
| [NablaMimic Budget30](components/nablamimic-budget30-s1-nominal.json) | 185,637 | 55.2% | 31.3% | 9.3% | +6.6% |
| [PartyMimic Official](components/partymimic-official-s1-nominal.json) | 186,072 | 56.4% | 30.4% | 9.0% | +1.6% |
| [XMimic Official](components/xmimic-official-s1-nominal.json) | 186,072 | 43.7% | 44.9% | 7.6% | +1.0% |

Integration measures the four MuJoCo steps within one control interval.
Inference includes output validation. The omitted fraction covers setup,
observations and reference conversion, metrics, batching and dispatch.
Each policy made 6,980 batched predictions. NablaMimic stopped early on
three motions. These are single-worker development measurements on a
shared host. Clock reads and changes in host load can affect the shares.

For a component taking a fraction `f` of the time and a proposed speedup
`s`, the explorer estimates total speedup as `1 / (1 - f + f / s)`.
For example, doubling the speed of inference alone would give about
1.18× for PartyMimic and 1.29× for XMimic, assuming all other costs
stay constant. These are projections. The measurements below test an
actual change in how the control interval is executed.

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
