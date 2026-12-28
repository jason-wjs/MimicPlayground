# XMimic research on G1

These studies train on all 129,514 BONES-SEED motions. The same 512 development
motions are replayed on CPU MuJoCo under nominal conditions, a fixed 20 ms
action delay and randomized dynamics. They measure tracking on a subset of the
training library. Success on all 512 motions cannot establish full coverage,
generalization to unseen motions or performance on a physical robot.

The [research guide](../../docs/research.md) explains how to reproduce the
experiments and regenerate the reports from the private checkpoints and replays.
The training protocol is `research-fixed-updates-v1`. These reports are
ineligible for the [timed leaderboard](../official_g1_v1/).

## Read a report

Each JSON file records one contrast. Each entry in `pairs` holds one training
seed and two checkpoints. A duration comparison uses two saves from the same
run. A training intervention compares the same update on two runs, with one
training setting changed. The published records keep the policy, checkpoint,
configuration, source and evaluation hashes needed to trace the comparison.

- `checkpoint_s` measures elapsed time from launching training to observing the
  completed save. It includes startup and compilation. `compile_s` records
  XMimic’s compilation timer. Cache reuse can make the first save much faster.
- `common_success`, `common_failed`, `lost` and `recovered` partition all 512
  motions for each condition. A lost motion succeeded only on the baseline.
  A recovered motion succeeded only on the candidate.
- `paired` contains errors on motions both policies completed in that condition.
  Foot sliding also requires foot contact on both policies.
- Compare changes within each seed, then take their median across seeds.
  A negative MPJPE change means lower tracking error. Count new failures
  separately before interpreting any improvement in tracking.
