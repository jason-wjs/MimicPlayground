"""Measure one CPU worker and detect numerical changes when batching G1 rollouts."""

import os
import resource
import time
from pathlib import Path
from statistics import median

import mujoco
import numpy as np
import onnxruntime

from .data import examples, sha
from .evaluate import save, selection
from .sim import PROFILES, Episode, Policy, build_model, rollouts


def synthetic(count):
    motions = [x for _, x in examples()]
    if count < len(motions) or count % len(motions):
        raise ValueError("Use a positive multiple of four synthetic trajectories")
    return [(i, x, x[0, 18:47]) for i, x in enumerate(motions * (count // len(motions)))]


def difference(base, other):
    if not base or base.keys() != other.keys():
        raise ValueError("Benchmark clip identities differ")
    pairs = [(v, other[i]) for i, v in base.items()]
    return {
        "different_clips": sum(a != b for a, b in pairs),
        "different_terminations": sum(a["failed"] != b["failed"] for a, b in pairs),
        "max_step_difference": max(abs(a["steps"] - b["steps"]) for a, b in pairs),
        "max_mpjpe_difference_mm": float(max(abs(a["mpjpe_mm"] - b["mpjpe_mm"]) for a, b in pairs)),
    }


def buffered_predict(policy, capacity):
    """Experimental ONNX CPU output reuse, confined to a single diagnostic worker."""
    # Keep the previous action alive through the next call to Episode.observe.
    buffers = [[np.empty((capacity, 29), np.float32) for _ in policy.outputs] for _ in range(2)]
    binding = policy.session.io_binding()
    slot = 0

    def predict(inputs):
        nonlocal slot
        n = len(inputs["history"])
        if not 0 < n <= capacity:
            raise ValueError("Invalid diagnostic batch")
        binding.clear_binding_inputs()
        binding.clear_binding_outputs()
        for name, x in inputs.items():
            binding.bind_cpu_input(name, x)
        outputs = [a[:n] for a in buffers[slot]]
        slot = 1 - slot
        for name, output in zip(policy.outputs, outputs, strict=True):
            binding.bind_ortvalue_output(name, onnxruntime.OrtValue.ortvalue_from_numpy(output))
        policy.session.run_with_iobinding(binding)
        if not all(np.isfinite(a).all() for a in outputs):
            raise ValueError("Invalid buffered policy output")
        return outputs

    return predict


def sweep(model, policy, clips, profile, batches, repeats, *, kernel=None, buffered=False):
    """Warm all shapes and rotate trial order. Use the first batch size as the reference."""
    if buffered and kernel is None:
        raise ValueError("Buffered diagnostics require a paired kernel")
    if (
        not batches
        or len(set(batches)) != len(batches)
        or not 1 <= min(batches) <= max(batches) <= len(clips)
        or repeats < 1
    ):
        raise ValueError("Provide distinct positive batch sizes up to the clip count and positive repeats")

    def trial(batch):
        result = {}
        for start in range(0, len(clips), batch):
            result.update(rollouts(model, policy, clips[start : start + batch], profile))
        if len(result) != len(clips):
            raise ValueError("Incomplete or duplicate rollout")
        return result

    variants = batches
    if kernel is not None:
        if len(batches) != 1:
            raise ValueError("Use one identical batch size for both stepping implementations")
        variants = ["reference", "compiled_step"]
        if buffered:
            variants.append("compiled_buffered")
            predict = buffered_predict(policy, batches[0])

    def measured(key):
        if kernel is None:
            return trial(key)
        if key == "reference":
            return trial(batches[0])
        # The process is a single-threaded diagnostic. The production replay code
        # and its frozen identity never select this alternative implementation.
        from unittest.mock import patch

        with patch.object(Episode, "step", kernel):
            if key == "compiled_buffered":
                with patch.object(policy, "predict", predict):
                    return trial(batches[0])
            return trial(batches[0])

    reference = {key: measured(key) for key in variants}
    base = reference[variants[0]]
    if kernel is not None and any(base != reference[k] for k in variants[1:]):
        raise ValueError("Compiled step differs from the reference replay")
    clock = {key: [] for key in variants}
    for i in range(repeats):
        shift = i % len(variants)
        for key in variants[shift:] + variants[:shift]:
            t = time.perf_counter()
            result = measured(key)
            clock[key].append(time.perf_counter() - t)
            if reference[key] != result:
                raise ValueError("Identical batch and policy did not repeat exactly")
    rows = []
    for key in variants:
        output = reference[key]
        steps = sum(row["steps"] for row in output.values())
        speed = steps / median(clock[key])
        rows.append(
            {
                **({"engine": key} if kernel is not None else {}),
                "batch": batches[0] if kernel is not None else key,
                "seconds": clock[key],
                "steps": steps,
                "steps_per_s": speed,
                "relative_throughput": speed / rows[0]["steps_per_s"] if rows else 1.0,
                "failed": sum(row["failed"] for row in output.values()),
                **difference(base, output),
            }
        )
    return rows


def benchmark(a):
    full = getattr(a, "full", False)
    if full and (not a.store or a.step_probe is None):
        raise ValueError("--full requires --store and --step-probe")
    buffered = getattr(a, "buffered", False)
    if buffered and a.step_probe is None:
        raise ValueError("--buffered requires --step-probe")
    allowed = os.sched_getaffinity(0)
    if a.cpu not in allowed:
        raise ValueError("Choose an available CPU")
    try:
        os.sched_setaffinity(0, {a.cpu})
        policy = Policy(a.policy)
        model = build_model(a.xml)
        if a.store:
            split = "full" if full else "dev"
            identity, bounds = selection(a.store, split, False)
            arr = np.load(a.store / "states.npy", mmap_mode="r", allow_pickle=False)
            bounds.sort(key=lambda x: x[1] - x[2])
            clips = [(i, arr[lo:hi], initial) for i, lo, hi, initial in bounds]
            key = {"selection": split, "protocol": identity["protocol"], "ids_sha256": identity["ids_sha256"]}
            if full:
                key["inputs"] = identity
        else:
            clips = synthetic(a.synthetic)
            key = {"selection": "synthetic-v1"}
        kernel = None
        batches = a.batches
        if a.step_probe is not None:
            from . import step_probe

            kernel = step_probe.compile_kernel()
            batches = [a.step_probe]
            key.update(
                step_sha256=sha(Path(step_probe.__file__).with_suffix(".c")),
                binding_sha256=sha(step_probe.__file__),
                reference_sha256=sha(Path(__file__).with_name("sim.py")),
            )
        if getattr(a, "breakdown", None) is not None:
            from . import replay_profile

            result = replay_profile.measure(model, policy, clips, a.profile, a.breakdown, a.repeats)
            schema = "g1-cpu-breakdown-v1"
            key.update(
                timing_sha256=sha(Path(replay_profile.__file__)),
                reference_sha256=sha(Path(__file__).with_name("sim.py")),
            )
        else:
            schema = "g1-cpu-step-v1" if kernel else "g1-cpu-batch-v1"
            if buffered:
                schema = "g1-cpu-buffer-v1"
                key.update(probe_sha256=sha(__file__))
            result = {
                "trials": sweep(
                    model, policy, clips, a.profile, batches, a.repeats, kernel=kernel, buffered=buffered
                )
            }
        return {
            "schema": schema,
            "diagnostic_only": True,
            **key,
            "profile": a.profile,
            "clips": len(clips),
            "mujoco": mujoco.__version__,
            "ort": onnxruntime.__version__,
            "numpy": np.__version__,
            "policy_sha256": sha(a.policy),
            "xml_sha256": sha(a.xml),
            "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            **result,
        }
    finally:
        os.sched_setaffinity(0, allowed)


def configure(sub, default_xml):
    p = sub.add_parser("replay-bench", help=__doc__)
    p.add_argument("policy", type=Path)
    p.add_argument("--xml", type=Path, default=default_xml)
    p.add_argument("--cpu", type=int, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--store", type=Path)
    source.add_argument("--synthetic", type=int, metavar="N")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--batches", type=int, nargs="+", default=[96, 32, 192])
    mode.add_argument(
        "--breakdown",
        type=int,
        metavar="BATCH",
        help="Measure rollout components on one CPU thread and verify against uninstrumented passes",
    )
    mode.add_argument(
        "--step-probe",
        type=int,
        metavar="BATCH",
        help="Compile a diagnostic stepping loop and check it against the standard replay",
    )
    p.add_argument("--full", action="store_true", help="Use the complete library for a paired step probe")
    p.add_argument("--buffered", action="store_true", help="Include ONNX output reuse with --step-probe")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--profile", choices=PROFILES, default="nominal")
    p.add_argument("--out", type=Path, required=True)


def run(a):
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result = benchmark(a)
    save(a.out, result)
    return result
