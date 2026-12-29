"""Check whether a second H100 reproduces a fixed-seed run and its BONES motion scores."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from . import research_publish, research_view, study_cache, xmimic_arrays
from .compare import read, replay
from .evaluate import SIZES, save
from .research_cohort import _device
from .sim import PROFILES


def _profile(a, b, name):
    """Align attempts by motion, including prefixes of interrupted clips in the equality check."""
    left = {i for i, row in a.items() if not row[name]["failed"]}
    right = {i for i, row in b.items() if not row[name]["failed"]}
    shared = left & right
    delta = [abs(a[i][name]["mpjpe_mm"] - b[i][name]["mpjpe_mm"]) for i in shared]
    return {
        "shared": len(shared),
        "lost": len(left - right),
        "recovered": len(right - left),
        "changed_rows": sum(a[i][name] != b[i][name] for i in a),
        "mean_abs_delta_mm": math.fsum(delta) / len(shared) if shared else None,
        "max_abs_delta_mm": max(delta, default=None),
    }


def _runtime(run):
    env = read(run / "environment.json")
    if not all(env.get(k) for k in ("python", "packages", "platform", "driver")):
        raise ValueError("Missing recorded runtime")
    # The two runs have distinct allocations and private copies of one initial cache.
    for variable in ("CUDA_VISIBLE_DEVICES", "XDG_CACHE_HOME"):
        if not env["variables"].pop(variable, None):
            raise ValueError("Incomplete training environment")
    return env, study_cache._checked(run / "cache-start.json", "xmimic")


def audit(store, original, repeat):
    """Require equal recorded inputs and two distinct physical cards of one model."""
    a, b = (read(run / "run.json") for run in (original, repeat))
    (device, left), (other, right) = (_device(info["gpu"]) for info in (a, b))
    fields = ("seed", "commit", "recipe", "adapter_sha256", "monitor_sha256", "iterations", "overrides")
    if (
        device != other
        or left == right
        or any(a[k] != b[k] for k in fields)
        or type(a["seed"]) is not int
        or a["seed"] < 0
        or not research_view._hex(a["commit"], 40)
        or not research_view._hex(a["monitor_sha256"], 64)
    ):
        raise ValueError("Expected one seed and recipe on two distinct matching H100s")
    runtime, cache = _runtime(original)
    if (runtime, cache) != _runtime(repeat):
        raise ValueError("Different compiler cache or runtime")
    stop = a["iterations"]
    interval = read(original / "weights/args.json")["ckpt_every"]
    if type(interval) is not int or type(stop) is not int or min(interval, stop) < 1 or stop % interval:
        raise ValueError("Invalid update schedule")
    files = [f"ckpt_{i:06d}.npz" for i in range(interval, stop + 1, interval)]
    for run in (original, repeat):
        if [r["file"] for r in read(run / "checkpoints.json")] != files:
            raise ValueError("Expected every scheduled checkpoint")
    identity, targets = research_publish.selection(store, "dev", False)
    if identity["protocol"] != research_view.HEADER["protocol"]:
        raise ValueError("Expected BONES training data")
    lengths = {i: end - start - 1 for i, start, end, _ in targets}
    if len(lengths) != SIZES["dev"]:
        raise ValueError("Incomplete development set")
    common, rows = {}, []
    for file in files:
        points, motions = [], []
        for run in (original, repeat):
            path = run / "eval" / file / "dev"
            _, point = research_publish._point(path, identity, common, lengths, device_per_seed=True)
            research_view._point(point, stop)
            _, samples = replay(path)
            if samples.keys() != lengths.keys() or set(next(iter(samples.values()))) != set(PROFILES):
                raise ValueError("Expected every development motion in every condition")
            points.append(point)
            motions.append(samples)
        x, y = points
        if x["configuration_sha256"] != y["configuration_sha256"]:
            raise ValueError("Different training configuration")
        rows.append(
            {
                "update": x["update"],
                "points": points,
                "same_weights": x["checkpoint_sha256"] == y["checkpoint_sha256"],
                "same_policy": x["policy_sha256"] == y["policy_sha256"],
                "actor": xmimic_arrays.compare(original, repeat, file, x["update"], identity["states"]),
                "profiles": {p: _profile(*motions, p) for p in PROFILES},
            }
        )
    if not research_view._hex(common["xml_sha256"], 64):
        raise ValueError("Invalid simulator digest")
    return {
        **research_view.HEADER,
        "schema": "g1-research-repeat-v1",
        "seed": a["seed"],
        "variant": rows[0]["points"][0]["variant"],
        "gpu_model": device[0],
        "memory_mib": device[1],
        "cache_sha256": cache["sha256"],
        "states_sha256": identity["states"],
        "ids_sha256": identity["ids_sha256"],
        "fixture_sha256": identity["fixture_sha256"],
        "commit": common["commit"],
        "monitor_sha256": common["monitor_sha256"],
        "xml_sha256": common["xml_sha256"],
        "revision": identity["revision"],
        "ort": common["ort"],
        "mujoco": common["mujoco"],
        "runtime_sha256": hashlib.sha256(json.dumps(runtime, sort_keys=True).encode()).hexdigest(),
        "checkpoints": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = audit(args.store, args.original, args.repeat)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    save(args.out, result)


if __name__ == "__main__":
    main()
