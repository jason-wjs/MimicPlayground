"""Run the pinned BONES recipe and publish portable actor checkpoints for mplay."""

import json
import os
import pickle
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def working_set(library, shards, capacity):
    """Load an unfiltered cache once per array, with identical padding to ShardedLibrary."""
    from nablamimic.motion_lib import KEYS, MotionLibrary

    arrays, starts, names = {}, [], []
    last = np.empty(capacity, np.int64)
    offset = 0
    for shard in shards:
        with np.load(library.root / f"{shard}.npz", allow_pickle=False) as data:
            local = 0
            for name, start, length in zip(
                data["names"].tolist(), data["starts"], data["lengths"], strict=True
            ):
                expected = {"shard": shard, "offset": local, "length": length}
                if start != local or library.clips.get(name) != expected:
                    raise ValueError("Expected an unfiltered mplay shard")
                starts.append(offset + local)
                names.append(name)
                local += int(length)
                last[starts[-1] : offset + local] = offset + local - 1
            for key in KEYS:
                values = data[key]
                if values.dtype != np.float32 or len(values) != local:
                    raise ValueError(f"Invalid {key} in {shard}")
                if key not in arrays:
                    arrays[key] = np.empty((capacity, *values.shape[1:]), dtype=np.float32)
                arrays[key][offset : offset + local] = values
            offset += local
    last[offset:] = np.arange(offset, capacity)
    for arr in arrays.values():
        arr[offset:] = arr[offset - 1]
    return MotionLibrary(
        **arrays, names=names, starts=np.array(starts), last=last, fps=library.fps, bodies=library.bodies
    )


class WorkingSets:
    """One CPU lookahead following the upstream seed permutation, checked at each handoff."""

    def __init__(self, args, pool, goal_features):
        self.args, self.pool, self.goal_features = args, pool, goal_features
        self.index = 0
        self.pending = self.features = None

    def _prepare(self, library, shards, capacity, q0):
        start = time.monotonic()
        lib = working_set(library, shards, capacity)
        features = self.goal_features(lib, q0) if q0 is not None else None
        return lib, features, time.monotonic() - start

    def load(self, library, shards, capacity):
        start = time.monotonic()
        if self.pending is None:
            lib, self.features, elapsed = self._prepare(library, shards, capacity, None)
            permutation = np.random.RandomState(self.args.seed).permutation(len(library.shards))
            self.order = [library.shards[i] for i in permutation]
            if self.order[: len(shards)] != shards:
                raise ValueError("Upstream shard order changed")
        else:
            if self.next_request != (library, shards, capacity):
                raise ValueError("Upstream shard order or capacity changed")
            lib, self.features, elapsed = self.pending.result()
            self.pending = None
        self.index += len(shards)
        following = [self.order[(self.index + j) % len(self.order)] for j in range(len(shards))]
        self.next_request = library, following, capacity
        counts = Counter(library.clips[name]["shard"] for name in lib.names)
        with (Path(self.args.out) / "working_sets.jsonl").open("a") as f:
            row = {
                "loaded_utc": time.time(),
                "prepare_s": elapsed,
                "wait_s": time.monotonic() - start,
                "shards": counts,
            }
            f.write(json.dumps(row) + "\n")
        return lib

    def goals(self, lib, q0):
        features, self.features = self.features, None
        if features is None:
            features = self.goal_features(lib, q0)
        if self.index // self.args.ws_shards * self.args.ws_swap <= self.args.iters:
            self.pending = self.pool.submit(self._prepare, *self.next_request, q0)
        return features


class Checkpoints:
    """Observe the upstream save call in-process. Never deserialize a training pickle."""

    def __init__(self, model, kp):
        effort = model.jnt_actfrcrange[model.actuator_trnid[:, 0], 1]
        self.scale = (0.25 * effort / kp).astype(np.float32)
        self.limits = model.actuator_ctrlrange.astype(np.float32)

    def dump(self, state, stream):
        pickle.dump(state, stream)
        path = Path(stream.name)
        if path.parent.name != "ckpt" or state["iter"] == 0:
            return
        actor = state["actor"]
        if (
            set(actor) != {"enc", "dec", "anchor_dec"}
            or actor["anchor_dec"].shape != (6,)
            or "actor_ema" in state
        ):
            raise ValueError("Expected NablaMimic's BONES encoder, decoder and 6D anchor")
        arrays = {"action_scale": self.scale, "ctrlrange": self.limits}
        for net in ("enc", "dec"):
            for i, (w, b) in enumerate(actor[net]):
                arrays[f"{net}_{i}_weight"] = w
                arrays[f"{net}_{i}_bias"] = b
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("Invalid NablaMimic actor parameters")
        dest = path.parent.parent / f"ckpt_{state['iter']:06d}.npz"
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, **arrays)
        # The upstream clock is sampled before serialization. Only the common
        # observer can certify that the file was durable inside a time budget.
        stamp = {"updates": state["iter"], "trainer_s": state["wall_s"], "env_steps": state["env_steps"]}
        with (dest.parent / "checkpoint_clocks.jsonl").open("a") as log:
            log.write(json.dumps(stamp, allow_nan=False) + "\n")
        tmp.replace(dest)


def main():
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    from nablamimic import motion_lib, train
    from nablamimic.env import EnvConfig, build_model

    if Path(train.__file__).resolve().parents[2] != Path.cwd().resolve():
        raise ValueError("Run from the same NablaMimic checkout as the editable install")
    argv, _ = train.resolve_params(sys.argv[1:])
    args = train.build_parser().parse_args(argv)
    if not args.motion_lib or not args.residual_action or not args.anchor_to_decoder or args.resume:
        raise ValueError("Expected the BONES recipe and a fresh run")

    class AuditedLibrary(motion_lib.ShardedLibrary):
        def working_set(self, shards, capacity):
            return sets.load(self, shards, capacity)

    class PrefetchedEnv(train.TrackingEnv):
        def _goal_features(self, lib, q0):
            return sets.goals(lib, q0)

    # Keep all hooks local to the trainer process. The upstream checkout stays unchanged.
    motion_lib.ShardedLibrary = AuditedLibrary
    train.pickle = Checkpoints(*build_model(EnvConfig(residual_action=True)))
    with ThreadPoolExecutor(max_workers=1) as pool:
        sets = WorkingSets(args, pool, train.TrackingEnv._goal_features)
        train.TrackingEnv = PrefetchedEnv
        train.main()


if __name__ == "__main__":
    main()
