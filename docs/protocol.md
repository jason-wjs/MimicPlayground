# BONES-SEED · G1 · single H100

Protocol `boneseed-g1-h100-v1` evaluates one policy on its entire training library. It has no held-out split. See [running.md](running.md) for setup and commands.

## What is fixed

The MimicNow paper index selects 129,514 of 142,220 G1 clips. Source data at 120 Hz becomes 47,333,530 frames at 50 Hz. The local v003 CSV build and the v004 archive have separate identities. Matching clip counts alone cannot establish equivalence. Every comparison binds the revision, motion hash, initialization fixture, MJCF, MuJoCo and ONNX Runtime versions.

Seed 0 calibrates the protocol. Formal comparisons pair independent training runs with seeds 1, 2 and 3. Each run starts from scratch on one H100 80 GB. Cache compilation and prepare the common motion store beforehand. Record warmup time separately. Carry over no policy, dynamics model, replay buffer or learned curriculum.

The external timer starts immediately before launching the trainer. It includes imports, motion loading, startup, remaining compilation, curriculum and screening work, training and saving. The observer polls every 50 ms and syncs each published checkpoint and its directory. Saves observed after 1,800 s are ineligible. Export and offline replay have separate clocks. Keep the official schedule and the experimental extended schedule in separate reports.

## One rollout

1. Use the pinned G1 MJCF with ground plane, self-collision, per-joint armature, force-limited position actuators and implicit-fast integration. The [joint order and motor parameters](../src/mimicplayground/g1.py) apply to every controller.
2. Start with the first reference pose and velocity. MimicNow's 1 cm leg separator adjusts only the initial joint positions. It changes 305 starts in the v003 build. Leave all target frames intact. The raw start is available for diagnosis.
3. Repeat the initial observation to fill ten history slots. Supply ten future reference goals, clamped at the last frame of this clip. An adapter may compute additional features from the shared current pose and goal.
4. Apply one 50 Hz control command per four 200 Hz physics steps. Compare the post-step pelvis to the matching next reference. Stop permanently at absolute height error above 0.25 m or absolute difference in rotation entry Rzz above 0.8. A final-step failure still counts. Invalid actions, integration warnings or non-finite results invalidate the run.
5. Replay nominal dynamics, a fixed 20 ms command delay and combined domain randomization. DR multiplies each joint's PD gains by a factor in [0.85, 1.15], samples friction in [0.4, 1.2] per clip and delays commands by 1–4 physics steps per cycle. The generator uses `[42, global_clip_id]` across methods, workers and subsets.

## Evidence

| Stage | Clips | Use |
|---|---:|---|
| Smoke | 4 synthetic | Interface checks only |
| Quick | 32 | Nominal checks and separate pinned-core latency |
| Dev | 512 | Three-profile regression |
| Screen | 4,096 | Nominal learning curve |
| Witness | Variable | Replay selected motions from frame zero under nominal control |
| Tail | Variable | Recheck the nominal failures of a specified full baseline |
| Nominal | 129,514 | Coverage certification |
| Final | 129,514 | All three profiles, 388,542 rollouts |

Witness motions can come from a verified Quick, Dev or Screen replay
or a [frozen list](queue.md#use-failures-found-during-an-ongoing-full-replay).
An unfinished replay or a failure under perturbation can help choose
motions. Only a fresh nominal failure on the candidate counts toward
its exclusion. A successful subset never certifies a full-library pass.

An exclusion records a failure in the test that was run. Different
batch membership can change the outcome of a marginal rollout, even
with the same policy and initial state. See the
[paired screens](../benchmarks/cpu_replay_v1/#does-changing-the-batch-ever-change-a-failure-decision)
on Full-323K. Use complete replay results whenever available and
preserve their batch composition during resumption.

The nested real subsets use systematic sampling across category, duration, height excursion and angular speed. Preserve global clip IDs. A complete zero-failure pass executes 47,204,016 control cycles. The latency check uses batch size one on a single pinned CPU. Time observation construction, ONNX inference and joint-target calculation together, excluding physics. Report P99 over all measured cycles.

### Reference checks for the public weights

Replay the upstream weights on v003 with MuJoCo 3.7.0 and ONNX Runtime 1.32.0. These checks exercise the evaluator independently of training. They have no measured training time in this benchmark.

| Public policy | Full nominal failures | Dev failures, nominal / delay / DR | Common-success MPJPE | Common-success drift |
|---|---:|---:|---:|---:|
| PartyMimic G1 MLP | 403 | 1 / 4 / 3 | 12.37 mm | 14.36 cm |
| MimicNow seed 0 | 0 | 0 / 0 / 0 | 20.42 mm | 6.20 cm |

Both policies completed 129,111 of the same motions. The first tracked local poses more closely on that intersection while drifting farther in world coordinates. MimicNow also passed all 305 adjusted starts under both raw and corrected initialization. Mean MPJPE on those starts changed from 63.56 mm to 62.88 mm.

## Accuracy and control

Compute per-motion metrics over executed steps, then give each motion equal weight. P95 is a percentile of motion means. Report the failed count, step count and mean fraction completed alongside all accuracy figures. Compare accuracy on the intersection of successful motions. Preserve the shared, recovered and newly lost failures privately.

- Local MPJPE measures 14 body origins, including the pelvis, after removing each pose's pelvis translation and yaw. End-effector error uses the two ankles and two wrists. Both use millimetres.
- Joint MAE measures all 29 angles in degrees. Horizontal pelvis drift uses the world frame in centimetres.
- Target rate is the RMS of successive commanded position changes divided by 20 ms. Saturation is the fraction of joint physics steps at the torque limit.
- Foot sliding measures the horizontal speed of eight 5 mm foot spheres when their centers are at most 5 mm above ground on consecutive samples. Sample at the last force evaluation in each control interval. Omit clips without contact pairs and report the contact denominator. Paired comparisons require contact in both rollouts.

## Ranking and recommendation

The [threshold file](../configs/protocols/boneseed_g1_h100_v1.yaml) fixes the allowed failures for 99%, 99.9%, 99.99% and 100%. A full pass supplies an observed upper bound. To certify the first pass, every previous save must have enough witnessed failures to rule it out. A missing witness leaves the time unresolved. Never assume monotonic learning. Optional quality bounds must hold together at the same fully evaluated checkpoint.

A [first-failure replay](queue.md#stop-a-perfect-coverage-check-after-a-failure)
can only exclude 100% coverage. The first failing batch contributes
exactly one failure to the lower bound. This also applies to
[archived BONES runs](queue.md#read-legacy-first-failure-replays).
All passing claims require a complete replay.

Rank the last eligible saves by nominal failures, then MPJPE. Pareto dominance requires no worse time, MPJPE, joint MAE, randomized failures, randomized MPJPE, saturation or target rate, with a strict improvement on at least one. Only fully covered three-profile checkpoints enter this frontier.

A recommendation requires zero nominal failures, no paired regressions, P99 below 20 ms and a material improvement on the same objective in a majority of paired seeds. For speed, the gain must exceed both methods' local save intervals. Check FP32 parity at `atol=1e-4, rtol=1e-5`. Keep unsuccessful candidates visible. Three seeds describe repeatability and do not establish statistical significance.
