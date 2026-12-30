# How the first BONES results carry into the four-tracker comparison

The [first release](https://github.com/jason-wjs/MimicPlayground/tree/9e75ea76a0aa2ef6a4c2e90f20f73906439b9fb0)
recorded XMimic, MimicNow and PartyMimic. The current [Official](../benchmarks/official_g1_v1/)
and [Budget30](../benchmarks/budget30_g1_v1/) reports use those training
runs and add NablaMimic. The former reports remain available at their
original revision. A strict comparison of the complete report files
would conflate new evidence with changes to the original measurements.

| Matched group | Final policies | Earlier full passes recorded separately | Results retained |
|---|---:|---:|---|
| Official calibration | 3 | 0 | All fixed-budget values including latency |
| Official comparison | 9 | 2 | All fixed-budget values except controller P99 |
| Budget30 comparison | 9 | 6 | All fixed-budget values except controller P99 |

We compared the training and ONNX digests, paired results against
PartyMimic, all three CPU MuJoCo conditions and the 100% coverage
status, time and resolution. They agree. For the eight earlier
passes, the save time, training and ONNX digests, nominal MPJPE
and horizontal root error agree as well. The Official final policy
that first passed at its last save is already counted in the final
comparison.

## What changed

* The eighteen formal final policies use the first of [two controlled
  timing trials](../benchmarks/cpu_replay_v1/#repeat-a-50-hz-controller-on-two-physical-cores).
  Each manifest keeps both P99 values, trace digests and guard
  digests. Trial A supplies the ranking even when trial B was faster.
  An older P99 should be read with its own report.
* More nominal replays can resolve a previously open threshold.
  For example, the three XMimic Budget30 runs now have [certified
  99.99% times](../benchmarks/budget30_g1_v1/#what-if-all-three-runs-stop-at-update-1200).
  Their original 100% results are unchanged.
* The current format binds earlier full passes to the main manifest.
  It separates those policies from the final scores and from policies
  with sufficient stress and latency evidence for the frontier.
  Restricting the comparison to all-policy successes now includes
  NablaMimic and can change the common population. The original
  two-method comparisons still use their own shared successes.
* The original `--certify 100 --fail-fast` option is available on
  both libraries. [New negative results](queue.md#stop-a-perfect-coverage-check-after-a-failure)
  preserve the original batch order, even with concurrent workers,
  and keep verified batches for later full replays. The legacy
  reader continues to accept the original completion order.

The [P95 comparison](pose-tail.md) gives an example of a remaining
quality gap. A perfect nominal replay alone cannot establish a
recommendation over PartyMimic.

## Verify the transfer

The [regression check](../tests/test_initial_release.py) selects the
three original methods by run and seed and hashes a canonical JSON
projection of the public records. It pins the original inputs,
fixed-budget columns, 100% results, paired decisions and earlier
passes. It omits the replaced P99 values, new metadata and the
coverage milestones below 100%. The test also checks which timing
trial supplied each new P99.

```bash
.venv/bin/pytest -q tests/test_initial_release.py
.venv/bin/mplay verify-results benchmarks
```

To recompute the reference digests independently in a checkout that
contains the historical commit, use a fresh directory.

```bash
initial=$(mktemp -d)
git archive 9e75ea76a0aa2ef6a4c2e90f20f73906439b9fb0 benchmarks | tar -x -C "$initial"
.venv/bin/python tests/test_initial_release.py "$initial/benchmarks"
.venv/bin/python tests/test_initial_release.py benchmarks
```

Each pair of printed digests should match by recipe and group.
These comparisons require only public aggregates. For a reconstruction
from original evidence see the [private replay procedure](execution.md#reproduce-a-published-cohort-from-the-private-snapshots).
