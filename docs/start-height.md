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
Failures were rare outside the discovery recordings. Height alone gives
little guidance about which motions to prioritize for replay. The test
leaves later failures and starts above the speed limit unmeasured.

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
