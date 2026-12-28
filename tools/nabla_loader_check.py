"""Compare the CPU prefetch path against the pinned upstream working-set loader."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from nabla_train import WorkingSets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mimicplayground.g1 import Q0


def fingerprint(lib, features, keys):
    def digest(x):
        return {
            "dtype": x.dtype.str,
            "shape": x.shape,
            "sha256": hashlib.sha256(memoryview(np.ascontiguousarray(x)).cast("B")).hexdigest(),
        }

    return {
        **{key: digest(getattr(lib, key)) for key in (*keys, "starts", "last")},
        "goal": digest(features),
        "names_sha256": hashlib.sha256(json.dumps(lib.names, ensure_ascii=False).encode()).hexdigest(),
        "fps": lib.fps,
        "bodies": lib.bodies,
    }


def check(library, keys, goals, seed, count):
    width = 8
    n = len(library.shards)
    if n < width or not 1 <= count <= (n + width - 1) // width:
        raise ValueError("Specify one or more working sets up to the first pass through the shards")
    order = [library.shards[i] for i in np.random.RandomState(seed).permutation(n)]
    requests = [[order[(i * width + j) % n] for j in range(width)] for i in range(count)]
    capacity = library.capacity(width)
    expected = []
    # Release the full upstream arrays before allocating any prefetched sets.
    for shards in requests:
        lib = library.working_set(shards, capacity)
        expected.append(fingerprint(lib, goals(lib, Q0), keys))
        del lib

    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=1) as pool:
        args = SimpleNamespace(seed=seed, ws_shards=width, ws_swap=320, iters=(count - 1) * 320, out=tmp)
        sets = WorkingSets(args, pool, goals)
        for i, shards in enumerate(requests):
            lib = sets.load(library, shards, capacity)
            actual = fingerprint(lib, sets.goals(lib, Q0), keys)
            del lib
            changed = [k for k in expected[i] if actual[k] != expected[i][k]]
            if changed:
                raise ValueError(f"Working set {i} differs from upstream in {changed}")
    return {"seed": seed, "capacity": capacity, "shards": requests, "verified": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sets", type=int, default=2)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    from nablamimic.env import TrackingEnv
    from nablamimic.motion_lib import KEYS, ShardedLibrary

    result = check(ShardedLibrary(args.cache), KEYS, TrackingEnv._goal_features, args.seed, args.sets)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
