"""Build NablaMimic's training shards from the common 50 Hz G1 motion store."""

import argparse
import json
import multiprocessing
from pathlib import Path

import mujoco as mj
import numpy as np

from . import g1, nabla, shared_cache
from .data import CLIPS, FRAMES, library, sha
from .g1 import JOINTS, TRACKED
from .nabla import shards


def kinematics(model, frames):
    """Keep the store's poses, floor alignment, frame boundaries and velocities intact."""
    if [model.joint(i).name for i in range(1, model.njnt)] != JOINTS:
        raise ValueError("NablaMimic requires G1 SDK joint order")
    if not np.isfinite(frames).all():
        raise ValueError("Nonfinite source motion")

    n, nb = len(frames), len(TRACKED)
    body_ids = np.array([model.body(name).id for name in TRACKED])
    d = mj.MjData(model)
    rot = frames[:, 3:12].reshape(-1, 3, 3)
    # MuJoCo's free joint uses world linear but local angular velocity.
    omega = np.einsum("bji,bj->bi", rot, frames[:, 15:18])
    vel = np.concatenate((frames[:, 12:15], omega, frames[:, 47:]), axis=1)
    pos = np.empty((n, model.nq), np.float32)
    pos[:, :3], pos[:, 7:] = frames[:, :3], frames[:, 18:47]
    xyz = np.empty((n, nb, 3), np.float32)
    quat = np.empty((n, nb, 4), np.float32)
    lin, ang = np.empty_like(xyz), np.empty_like(xyz)
    q, v = np.empty(4), np.empty(6)
    # Match nablamimic.motion.process_clip, including MuJoCo's body velocity convention.
    for t, mat in enumerate(frames[:, 3:12].astype(np.float64)):
        mj.mju_mat2Quat(q, mat)
        pos[t, 3:7] = q
        d.qpos[:], d.qvel[:] = pos[t], vel[t]
        mj.mj_kinematics(model, d)
        mj.mj_comPos(model, d)
        mj.mj_comVel(model, d)
        xyz[t], quat[t] = d.xpos[body_ids], d.xquat[body_ids]
        for k, body_id in enumerate(body_ids):
            mj.mj_objectVelocity(model, d, mj.mjtObj.mjOBJ_BODY, body_id, v, 0)
            ang[t, k], lin[t, k] = v[:3], v[3:]
    return {
        "qpos": pos,
        "qvel": vel,
        "body_pos": xyz,
        "body_quat": quat,
        "body_lin_vel": lin,
        "body_ang_vel": ang,
    }


def _write_shard(job):
    scene, store, path, clips = job
    states = np.load(store / "states.npy", mmap_mode="r", allow_pickle=False)
    lengths = np.array([c["resampled_frames"] for c in clips])
    starts = np.cumsum(np.r_[0, lengths[:-1]])
    names = np.array([c["name"] for c in clips])
    frames = np.concatenate([states[c["start"] : c["end_inclusive"] + 1] for c in clips])
    arrays = kinematics(mj.MjModel.from_xml_path(str(scene)), frames)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, names=names, lengths=lengths, starts=starts, **arrays)
    tmp.replace(path)
    entries = {
        name: {"shard": path.stem, "offset": int(start), "length": int(length)}
        for name, start, length in zip(names.tolist(), starts, lengths, strict=True)
    }
    return path.name, sha(path), entries


def cache_identity(store, scene, meta):
    return {
        "builder": shared_cache.builder_digest(kinematics, _write_shard, _prepare, shards),
        "shard_size": nabla.SHARD_SIZE,
        "g1": sha(g1.__file__),
        "model": shared_cache.model_digest(mj.MjModel.from_xml_path(str(scene))),
        "library": sha(store / "library.json"),
        "states": meta["states_sha256"],
        "mujoco": mj.__version__,
        "numpy": np.__version__,
    }


def prepare(store, scene, cache, workers):
    meta, _ = library(store)
    clips = meta["motions"]
    if len(clips) != CLIPS or meta["num_frames"] != FRAMES:
        raise ValueError("NablaMimic requires the BONES-129514 store")
    identity = cache_identity(store, scene, meta)
    return shared_cache.build(
        cache,
        identity,
        lambda stage: _prepare(store, scene, stage, workers, meta),
        lambda stage: nabla.validate_cache(store, stage),
    )


def _prepare(store, scene, cache, workers, meta):
    clips = meta["motions"]
    jobs = [(scene, store, cache / f"{s}.npz", items) for s, items in shards(clips)]
    index, hashes = {}, {}
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        for name, digest, entries in pool.imap(_write_shard, jobs):
            index.update(entries)
            hashes[name] = digest
            print(f"{name} {len(index)}/{len(clips)}", flush=True)
    if len(index) != len(clips) or sum(c["length"] for c in index.values()) != meta["num_frames"]:
        raise ValueError("Incomplete or duplicate clips")
    manifest = {
        "fps": 50.0,
        "bodies": TRACKED,
        "clips": index,
        "skipped": {},
        "frames": meta["num_frames"],
        "states_sha256": meta["states_sha256"],
        "sha256": hashes,
    }
    tmp = cache / "index.tmp"
    tmp.write_text(json.dumps(manifest))
    tmp.replace(cache / "index.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=Path("external/NablaMimic"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    scene = args.repo / "third_party/mujoco_menagerie/unitree_g1/scene_mjx.xml"
    prepare(args.store, scene, args.cache, args.workers)


if __name__ == "__main__":
    main()
