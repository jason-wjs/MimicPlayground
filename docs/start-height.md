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
