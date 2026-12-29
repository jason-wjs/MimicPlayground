"""One-process diagnostic measuring which parts of a CPU rollout consume thread time."""

from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
from functools import wraps
from time import perf_counter_ns, thread_time_ns
from unittest.mock import patch

from . import sim


@contextmanager
def _instrument(policy):
    """Only wrap the stock functions inside this isolated benchmark process."""
    calls, ticks = Counter(), Counter()

    def measure_function(original, key):
        @wraps(original)
        def timed(*args, **kwargs):
            start = thread_time_ns()
            value = original(*args, **kwargs)
            ticks[key] += thread_time_ns() - start
            calls[key] += 1
            return value

        return timed

    targets = (
        (sim.Episode, "__init__", "setup"),
        (sim.Episode, "observe", "observe"),
        (sim, "reference" if getattr(policy, "residual", False) else "goal", "reference"),
        (policy, "predict", "predict"),
        (sim.Episode, "step", "control"),
        (sim.mj, "mj_step", "integrate"),
        (sim.Episode, "metrics", "metrics"),
    )
    with ExitStack() as stack:
        for owner, attr, name in targets:
            stack.enter_context(patch.object(owner, attr, measure_function(getattr(owner, attr), name)))
        yield calls, ticks


def _breakdown(calls, ticks, elapsed, clips, steps):
    if (
        calls["setup"] != clips
        or calls["metrics"] != clips
        or calls["observe"] != steps
        or calls["control"] != steps
        or calls["integrate"] != 4 * steps
        or not 0 < calls["predict"] == calls["reference"] <= steps
    ):
        raise ValueError("Unexpected component calls for the 50 Hz G1 rollout")
    # mj_step is nested inside Episode.step. Subtract this exact interval
    # before assigning any unmeasured batching and dispatch time to the rest.
    ticks["control"] -= ticks["integrate"]
    ticks["other"] = elapsed - sum(ticks.values())
    if min(ticks.values()) < 0:
        raise ValueError("Overlapping CPU component measurements")
    return {"calls": dict(calls), "components_s": {k: t / 1e9 for k, t in ticks.items()}}


def measure(model, policy, clips, profile, batch, repeats):
    """Run the same batches repeatedly. Accept timing evidence only with exact outcome parity."""
    if type(batch) is not int or not 1 <= batch <= len(clips) or type(repeats) is not int or repeats < 1:
        raise ValueError("Expected a valid batch size and at least one repeat")

    def run():
        results = {}
        for start in range(0, len(clips), batch):
            results.update(sim.rollouts(model, policy, clips[start : start + batch], profile))
        return results

    reference = run()
    if len(reference) != len(clips) or reference.keys() != {r[0] for r in clips}:
        raise ValueError("Incomplete or duplicate motion sample")
    steps = sum(r["steps"] for r in reference.values())
    trials = []
    for i in range(repeats):
        for instrumented in (bool(i % 2), not i % 2):
            with _instrument(policy) if instrumented else nullcontext() as stats:
                wall = perf_counter_ns()
                cpu = thread_time_ns()
                rows = run()
                cpu = thread_time_ns() - cpu
                wall = perf_counter_ns() - wall
            if rows != reference:
                raise ValueError("Replay results differ from the untimed reference")
            trial = {"instrumented": instrumented, "cpu_s": cpu / 1e9, "wall_s": wall / 1e9}
            if stats is not None:
                trial.update(_breakdown(*stats, cpu, len(clips), steps))
            trials.append(trial)
    return {
        "batch": batch,
        "clips": len(clips),
        "steps": steps,
        "failed": sum(row["failed"] for row in reference.values()),
        "passes": trials,
    }
