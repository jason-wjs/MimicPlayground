# Blind transfer to uneven terrain

Can a flat-ground G1 policy follow the same motion over steps, ramps and platforms? The terrain evaluator replays a flat reference in a different physical scene. The policy gets its usual proprioception and reference features. Only the evaluator can see the terrain.

`g1-terrain-blind-dev-v1` is a development protocol. It uses training-library motions, hand-specified terrain instances and nominal dynamics. Its results describe transfer to these courses. They cannot establish unseen-motion generalization, hardware readiness or an official coverage milestone. The [flat protocol](protocol.md) still uses the full library.

The [five-tracker study](../benchmarks/terrain_g1_dev_v1/) compares the 10, 20 and 30 minute checkpoints. To inspect the [results offline](../benchmarks/terrain_g1_dev_v1/#verify-and-explore), you only need the checked-in aggregate and a CPU installation.

## Reproduce the experiment

Use the [CPU installation](../README.md#start-on-cpu), the pinned G1 checkout and the [BONES store and evaluation fixture](running.md). The experiment needs private, completed Budget30 run directories. A run must have its training record, timed checkpoint ledger, ONNX exports with parity fixtures and the final full flat replay summary. No training framework, GPU or new training is needed for replay.

1. **Freeze without reading policies.** Put outputs and the reservation pool on private local storage. The command reads the full store, checks its digest, writes an assignment for every source, and tests all 3,328 selected starts against the compiled collision models.

```bash
source .venv/bin/activate
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
P=runs/terrain
mkdir -p "$P/pool"
mplay terrain freeze --store runs/store/bones --out "$P/bundle"
```

2. **Enroll all runs before evaluating the first seed.** Supply one run directory per line in `runs/budget30-paths.txt`. For the matched comparison include XMimic, MimicNow, PartyMimic, NablaMimic and FlashMimic Sprint-88 with seeds 1, 2 and 3. A single eligible run also works for a private sweep and audit.

```bash
mapfile -t runs < runs/budget30-paths.txt
common=(--bundle "$P/bundle" --runs "${runs[@]}" --workers 6
        --pool "$P/pool" --pool-cpus 8 --pool-mib 16384 --floor-mib 65536)
mplay terrain sweep "${common[@]}" --seeds 1 --out "$P/sweep-1800"
mplay terrain compare --bundle "$P/bundle" --sweeps "$P/sweep-1800" \
  --seeds 1 --out "$P/pilot"
```

The pilot contains 11,520 primary trials including flat controls and 5,120 supplementary trials. The sweep driver checks eligibility, checkpoint and export hashes, parity inputs, the final BONES summary and the compiled models. Use the last observed save at or before each time limit. It must fall within that limit's own ten-minute window, open on the left and closed on the right. A stale or reused final export fails admission. All runs are enrolled in `cohort.json` even when `--seeds` restricts execution. A changed cohort requires a new output. Use seed 0 in a separate calibration cohort.

3. **Replicate and add time slices.** Keep the same inputs, including the run list. For the optional learning curves, use the last eligible 600 and 1,200 second saves of those same 1,800 second runs. The final flat summary identifies the run. It does not certify the earlier checkpoints.

```bash
mplay terrain sweep "${common[@]}" --seeds 2 3 --out "$P/sweep-1800"
for t in 600 1200; do
  mplay terrain sweep "${common[@]}" --cutoff-s "$t" --out "$P/sweep-$t"
done
mplay terrain compare --bundle "$P/bundle" \
  --sweeps "$P/sweep-600" "$P/sweep-1200" "$P/sweep-1800" --out "$P/comparison"
```

To repeat only the final comparison, give `compare` just the 1,800 second sweep. It requires all five methods and either seed 1 or seeds 1 through 3. It checks bound inputs and recomputes the reported measurements from the private traces. The three-slice comparison also verifies that the ledger, run, policy interface and final policy match across cuts.

Open `comparison/index.html` offline. With just the aggregate `summary.json` you can check arithmetic and regenerate the dashboard without any private motion data.

```bash
mplay terrain verify "$P/comparison"
mplay terrain dashboard "$P/comparison" --out "$P/report-copy.html"
```

4. **Investigate a trial locally.** The inspector defaults to the first terrain failure whose paired flat control passed. If no such pair exists it uses the first failure. Filter by `--reason fall_after_goal` or another primary outcome, or add `--motion ID` for a specific selected motion. The inspector links to the first obstacle load, first gate crossing and other recorded events. The height and tilt readings show why a termination guard fired.

```bash
run="$P/sweep-1800/xmimic-s1"
mplay terrain audit --bundle "$P/bundle" --replay "$run"
mplay terrain inspect --bundle "$P/bundle" --replay "$run" \
  --scene up-2 --out "$P/up-2.html"
```

Open the private HTML file offline. Scrub the time bar or click the force plot. The side view uses forward kinematics from stored G1 joint states. The ground silhouette follows the course centreline. Look at the foot heights for lateral variation. The top view shows the corridor and the actual path against the reference.

## Which motions qualify?

The [selection code](../src/mimicplayground/terrain/freeze.py) checks the full 129,514-motion BONES store. Every source retains its full, original flat interval in `roster.jsonl`. Its terrain entry is either eligible for every course or carries the first reason it missed the following tests. A flat assignment is an inventory entry. Only selected windows get replayed here.

- Start at frame zero and take at most 200 control steps (four seconds). Require at least 100 steps, 2.5 m net horizontal displacement and mean displacement speed at most 2.2 m/s.
- Keep pelvis height between 0.57 and 1.00 m. Require the pelvis up-axis projection on world up to be at least 0.65 throughout and 0.70 over the last 15 frames.
- Translate the horizontal origin to the start. Rotate position, orientation and both world velocity vectors to put net travel on +X. Leave reference height, joint angles and joint rates unchanged. Limit lateral deviation to 0.40 m and retreat from prior maximum X to 0.15 m. Require the tenth percentile of the forward-axis projection onto +X to be at least 0.60.
- The reference must stay at or beyond 2.10 m for the last 15 frames. Check all rotation matrices against the scalar controller's tolerance.
- Start with the existing `p_init` joint correction. Reject penetration deeper than 0.1 mm, recording self-contact separately. Require both foot footprints on the approach and a nearest sole gap at most 10 mm. Recheck all selected starts on every physical course. A bad start stops the freeze.

Collapse mirror suffixes and numbered takes sharing an action stem and actor suffix. Pick a deterministic representative per group, divide the groups into four net-speed quartiles and take 64 per quartile, rotating among actor suffixes. The selected 256 windows do not depend on any policy output. Suffixes are proxies for related recordings. They cannot establish subject independence.

## Collision courses

[Scene definitions](../src/mimicplayground/terrain/scenes.py) use the original 29-DoF model, actuators and infinite floor. Each extra collider spans 2.4 m across the route. The first change is at x = 0.85 m. The exit is at 1.81 m. Raised decks extend to 20 m. The 4 s and 2.2 m/s caps bound net reference travel to 8.8 m.

| Course | Level 1 | Level 2 | Required obstacle support |
| --- | --- | --- | --- |
| Flat | One paired control | Same control | No obstacle |
| Slope | 5° | 12° | Inclined box over 0.96 m |
| Up | Three 4 cm risers | Three 10 cm risers | Either intermediate tread, 32 cm deep |
| Down | Three 4 cm drops | Three 10 cm drops | Either intermediate tread |
| Platform | 7.5 cm step | 15 cm step | Raised platform |
| Rough | 3 cm relief | 7 cm relief | Fixed 11 × 5 height field at 24 cm spacing |
| Boxes | 4 and 6 cm | 8 and 12 cm | Either box, separated by 32 cm |

The primary score averages the eight nonflat slope, stair and platform trials equally. This gives four equal family weights. Flat controls are paired once per window. Rough and boxes form a separate four-trial panel. Every geometry specification and compiled MuJoCo model has a digest.

## From contacts to a pass

The blind controller runs one policy stream per robot at 50 Hz with four 5 ms MuJoCo steps. It supports the standard, extra-pose and residual interfaces. The downhill start shifts the physical robot up by the deck height. The policy keeps the flat reference height, including the absolute height in NablaMimic's reference input. Model friction stays nominal. Every flat window also goes through the scalar v1 evaluator on the **same reoriented window**. Termination step and status must agree. Local MPJPE, joint error and horizontal position error must match within 1e-12 in their reported units.

The [physics recorder](../src/mimicplayground/terrain/physics.py) samples the last force solve of each control interval, 5 ms before the pose sample. It uses the solver's contact pairs and normal force, excluding self-contact. A normal with upward component below 0.70 contributes to wall force. Each foot has four 5 mm collision spheres. At 20 N of support-facing normal force, a foot is loaded. The current height is the normal-force-weighted surface height across loaded feet. The last loaded height carries through flight. Only the actual collider ID can establish support on a tread.

The [scorer](../src/mimicplayground/terrain/metrics.py) records separate outcomes. A pass requires all of the following.

- Complete the entire window. Stop when pelvis height relative to support differs from the local reference by more than 0.25 m, or the difference in up-axis projection exceeds 0.80. Fall labels denote these guards. A solver warning aborts the replay.
- Keep the sum of external normal forces on colliders outside the eight sole spheres below 20 N. Keep the pelvis within 0.65 m of the route centre at every control sample.
- Reach x = 2.05 m and finish at or beyond 80% of the reference distance. A nonflat trial must load an obstacle with the same foot for at least three consecutive samples.
- Stay beyond the target gate with up-axis projection at least 0.70 for the last 15 samples. One foot must carry at least 20 N on the exit surface beyond x = 1.81 m for three consecutive samples in that interval. This tests a stable moving finish. Stopping is optional.
- Keep horizontal root path RMSE at or below 0.45 m.

Primary failure reasons follow the order in the scorer. Terminal guards take precedence, split by whether the pelvis previously reached the gate. A `body_contact` can be a shin or ankle-pitch collision against a step while the controller stays upright. It counts external contact on any robot collider outside the eight sole spheres. The separate `wall_hit` flag records force against steep faces through those spheres. Other outcomes remain available separately. Route progress clamps final pelvis X divided by 2.05 m to [0, 1].

### Foot support and tracking quality

A stance is a continuous run of at least three loaded samples on one foot. At peak load, at least 12 of 15 bilinear sole samples must be within 1 cm of the collision surface to count as supported. This geometric proxy and its complement describe possible edge exposure. Real load is measured at the four collision spheres. A solid midsole would require a different robot model. Report the stance denominator alongside the fraction. With no stances, the fraction is undefined.

Sliding uses contact-point tangential speed relative to static terrain at the pre-integration force solve. It is weighted by normal force over loaded foot samples. The flat leaderboard's foot-centre displacement proxy has different semantics.

### How often is body contact the only failed condition?

After inspecting the three-seed results, we added a sensitivity check on the 30-minute saves. With a checkout of the repository and the private replay files, run the following from the repository root.

```bash
python -m tools.terrain_contacts --bundle "$P/bundle" --sweep "$P/sweep-1800" \
  --study "$P/comparison" --out "$P/contact-sensitivity.csv"
```

The [analysis](../tools/terrain_contacts.py) audits every final replay against the study hashes. For trials with `body_contact` as the primary failure, it sets the recorded non-sole force to zero on a copy in memory and reapplies the same scorer. Only these trials can become passes. Termination checks take priority over body contact, and all lower-priority failures already cleared that check.

The `body_only` column counts trials that meet every other condition. Adding it to `passed` gives `pass_without_body_gate`. This checks how a scoring rule affects counts on the same trajectories. It cannot predict how the robot would move if the collision were removed from the simulation. The original pass rate remains the headline metric.

### Pairing and uncertainty

Each method has paired counts for success on both, flat only, terrain only and neither. Net loss divides flat-only minus terrain-only by all matched trials. Conditional loss divides flat-only by all paired flat successes. Reuse the same 2,000 bootstrap draws of actor-suffix groups for every method, scene and seed. The percentile intervals describe variation over these proxies given the measured seeds and terrain instances.

An exploratory comparison matches each pair of methods on the same seed index, scene and motion. Count passes exclusive to each method on the eight core scenes. Divide the difference by all matched attempts to get the pass-rate gap. Subtract the paired flat gap to describe how that gap changes on terrain. Resample each difference directly, keeping the flat control with all eight scenes. Seed indices identify repeats, with no assumption that different trainers consume the same random streams. The intervals are descriptive and unadjusted for multiple comparisons. They cannot identify a causal effect of training speed.

Compare pose errors on the intersection of successful flat and terrain trials across all included methods and seeds at each time cut. Report the number of common motion IDs for each scene. The union over scenes only describes coverage. Suppress a group's cross-method means if any scene has fewer than 20 common motion IDs. Otherwise average within each scene and weight the scene means equally. Local MPJPE includes the pelvis and 13 tracked links. Lower-body error uses six leg links. Upper-body error uses the torso and six arm links.

## Storage and recovery

Each policy writes about 482 MiB of private trace data plus a small trial table. Reserve 1,536 MiB of growth per running policy for the trace, temporary journal and metadata. The [shared CPU and disk pools](queue.md) coordinate jobs on one host. Use the same pool and limits for concurrent sweeps. Admission reserves 2,304 MiB per worker and keeps 4,096 MiB of memory headroom. The disk floor is an additional margin. Operating system pressure and unrelated writers can still halt work. Optional training locks and cgroup limits are available in `mplay terrain sweep --help`.

Rerun the same sweep after interruption. The journal verifies and reuses completed groups of eight scalar trials. Worker count may change. A private staging directory limits partial output to one dense trace per policy. The completed directory appears atomically. A changed implementation, runtime, cohort or geometry requires fresh outputs. Keep the matching checkout and runtime for offline rescoring. Hashes detect accidental changes within trusted local storage.

The optional `--max-anon-shmem-slab-mib` ceiling must leave at least 6,400 MiB above the cgroup's current anonymous, shared and slab memory usage to admit one worker. A ceiling below 6,400 MiB fails before enrollment.

The memory guard allows a 15-second transient shortage. For a shared host, `sweep --memory-retry-seconds 1200` permits one extra attempt per policy. On memory pressure the job releases its workers, local model caches and reservations, then waits up to 20 minutes for the 4,096 MiB margin plus one worker. It checks for an existing result and recalculates capacity before resuming. A second shortage stops the sweep. Disk, lock and evidence errors still stop it immediately. The default is zero extra attempts.

Long sequential sweeps can fill a memory-limited cgroup with recently scanned trace pages. On a private local volume, add `--release-trace-cache` to `sweep` and `compare` to request `POSIX_FADV_DONTNEED` on each finished or verified `trace.npy`. This opt-in hint keeps every file and leaves the memory guard unchanged. It skips symlinked traces, hard links and files owned by another user. The OS can ignore the hint and later audits may need to read the files from disk again.

Keep the frozen bundle, cohort, exports, ledgers and private replays together for reproduction. The inspector HTML also contains derived motion data. Share only reviewed aggregate results. The flat leaderboard and its v1 replay cache remain separate.

The dashboard embeds the entire aggregate. Both `verify` and `dashboard` reject extra fields in `summary.json`, including nested notes or per-motion records. Keep such annotations in a separate private file. Verification checks the public fields and arithmetic. Reproducing the scoring and bootstrap draws requires the private evidence and `compare`.

## Proposed perception experiment

This is a design for a subsequent experiment. The current evaluator accepts only the three [blind policy interfaces](adapters.md). It provides no map and makes no disturbance-recovery or planned-contact claim.

| Arm | Training | Actor input | Comparison |
|---|---|---|---|
| B0 | Flat | Existing blind signature | Baseline on both flat and terrain |
| B1 | Terrain | Same blind signature | Benefit of terrain exposure over B0 |
| B2 | Same as B1 | Blind inputs plus a height grid, validity mask and frame age | Benefit of seeing terrain over B1 |
| B3 | Same as B2 with terrain and contact gradients enabled | Same as B2 | Benefit of those gradients over B2 |

Use one trainer and hold the robot, motion schedule, seed allocation, forward simulation, network capacity, reward and critic inputs fixed where applicable. For B2 and B3 keep the exact same forward values and stop only the selected gradient paths in B2. Log any privileged critic input. Record a from-scratch run and a fine-tune as separate treatments, including time to obtain the starting weights.

### Suggested interface and checks

- **Inputs.** Version a separate ONNX signature extending the chosen blind family. Use float32 arrays `terrain_height[B,H,W]`, `terrain_valid[B,H,W]` and `terrain_age_s[B,1]`. Grid rows advance along heading and columns to the left, with origin and spacing in metres. Heights are relative to the pelvis at capture time. A missing cell has zero height and a zero mask. Measured zero height has a one mask. Preserve all existing controller history, action and residual conventions.
- **Clock.** Sample before action at the capture pose and deliver only observations whose release time has passed. Record capture and delivery indices. Before the first delivery use an empty mask. Reset the queue between trials. Replay perfect, delayed and noisy maps as separate conditions. Include preprocessing in single-core control latency and report frame age separately.
- **Evidence.** Freeze disjoint training, calibration and evaluation geometry before training. Exclude these development instances from the new test set. Store the sensor transform, grid, update period, latency, dropout, noise model and seed in the replay key alongside policy and scene hashes. Keep the original flat reference in every arm. Scorer-only quantities such as solved contact forces, future progress and landing flags never enter observations.
- **Acceptance.** Check agreement between the trainer and CPU sensor on a known step, including rotation and vertical translation. Inject delayed frames, missing cells and a reset. Check identical B2/B3 forward outputs with gradients disabled. Then measure matched terrain crossings, full-library BONES flat retention and training time. Keep scene-paired references and goal-only navigation in separate protocols.
