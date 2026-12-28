"""Check every selected raw trajectory and optionally pack validated S0 training shards."""

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import sha
from .evaluate import save
from .paired import HELDOUT_SHA, TRAIN_SHA, digest_keys
from .robots import robot

BATCH = 256


def verify_trajectory(payload, row, model):
    with np.load(io.BytesIO(payload), allow_pickle=False) as f:
        q, names, rate = f["qpos"], f["joint_names"].tolist(), float(f["fps"].item())
        info = json.loads(f["s0_meta"].item())
    expected = {
        "binding_sha256": model.binding_sha256,
        "rel_path": row["motion"],
        "subset": row["subset"],
        "source_motion": row["source_motion"],
        "start_frame": row["src_frame_start"],
        "end_frame": row["src_frame_end"],
    }
    if any(info.get(k) != v for k, v in expected.items()) or rate != row["fps"] or rate != 30:
        raise ValueError("Trajectory metadata does not match the source interval or the robot binding")
    if (
        q.dtype != np.float32
        or q.shape != (row["frames"], 7 + 29 + len(model.locked))
        or len(q) < 2
        or not np.isfinite(q).all()
    ):
        raise ValueError("Unexpected trajectory state shape or non-finite values")
    error = float(np.max(np.abs(np.linalg.norm(q[:, 3:7], axis=1) - 1)))
    if error > 1e-3:
        raise ValueError("Non-unit root quaternion")
    pose = model.project(q, names)
    return pose, {
        "file_sha256": hashlib.sha256(payload).hexdigest(),
        "pose_sha256": hashlib.sha256(pose.tobytes()).hexdigest(),
        "quat_norm_error": error,
    }


def leakage(train, held):
    seen = {r["pose_sha256"] for r in train}
    reserved = {r["pose_sha256"] for r in held}
    overlap = seen & reserved
    if overlap:
        raise ValueError(f"Training and held-out trajectories overlap on {len(overlap)} distinct arrays")
    return {"unique_train": len(seen), "unique_heldout": len(reserved), "overlap": 0}


def _batch(task):
    model, rows, folder, first, token, pack = task
    path = folder / f"{first:06d}.json"
    data = path.with_suffix(".npz")
    if path.exists():
        prior = json.loads(path.read_text())
        if prior["token"] != token or prior["first"] != first or len(prior["rows"]) != len(rows):
            raise ValueError("Incompatible validation shard")
        if not pack or data.is_file() and sha(data) == prior["sha256"]:
            return len(rows)
    if pack:
        from s0_train.engines.partymimic.motion import _resample_clip_np

    audit = []
    parts = []
    for i, row in enumerate(rows, first):
        with Path(row["path"]).open("rb") as f:
            payload = f.read()
            st = os.fstat(f.fileno())
        try:
            pose, record = verify_trajectory(payload, row, model)
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError(f"Invalid {model.alias} trajectory at index {i}: {exc}") from exc
        record.update(bytes=st.st_size, mtime_ns=st.st_mtime_ns)
        if pack:
            resampled = _resample_clip_np(pose[:, :3], pose[:, 3:7], pose[:, 7:], row["fps"])
            length = len(resampled[0])
            if length != int(((len(pose) - 1) / row["fps"]) / 0.02) + 1 or any(
                len(a) != length or not np.isfinite(a).all() for a in resampled
            ):
                raise ValueError(f"Invalid resampling at index {i}")
            record["frames"] = length
            parts.append(resampled)
        audit.append(record)
    if pack:
        temp = data.with_suffix(".pending.npz")
        np.savez(
            temp,
            **{
                k: np.concatenate(columns)
                for k, columns in zip(("root_p", "root_quat", "q"), zip(*parts, strict=True), strict=True)
            },
        )
        temp.replace(data)
    save(path, {"first": first, "token": token, "rows": audit, "sha256": sha(data) if pack else None})
    return len(audit)


def manifest(directory, model, name):
    path = directory / model.alias / f"{name}.json"
    summary = json.loads((directory / "audit.json").read_text())["robots"][model.alias]
    if sha(path) != summary[name]["manifest_sha256"]:
        raise ValueError("Paired manifest checksum mismatch")
    with path.open() as f:
        doc = json.load(f)
    expected = TRAIN_SHA if name == "train" else HELDOUT_SHA
    rows = doc["clips"]
    keys = [(c["subset"], c["source_motion"], c["src_frame_start"], c["src_frame_end"]) for c in rows]
    if (
        doc["protocol"] != model.protocol
        or doc["robot"] != model.name
        or doc["split"] != ("train" if name == "train" else "eval")
        or doc["selection_sha256"] != expected
        or digest_keys(keys) != expected
        or keys != sorted(set(keys))
    ):
        raise ValueError("Unexpected cross-robot selection")
    for c in rows:
        p = Path(c["motion"])
        if p.is_absolute() or ".." in p.parts or Path(c["path"]) != Path(doc["data_root"]) / p:
            raise ValueError("Invalid trajectory path")
    return rows, summary[name]["manifest_sha256"]


def _scan(directory, model, out, name, workers, pack):
    rows, checksum = manifest(directory, model, name)
    tag = {
        "manifest": checksum,
        "spec": model.spec_sha256,
        "batch": BATCH,
        "pack": pack,
        "code": sha(__file__),
    }
    if pack:
        from s0_train.engines.partymimic import motion

        tag["resampler"] = sha(motion.__file__)
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    starts = range(0, len(rows), BATCH)
    tasks = ((model, rows[s : s + BATCH], folder, s, tag, pack) for s in starts)
    begin = time.monotonic()
    done = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for i, n in enumerate(pool.map(_batch, tasks), 1):
            done += n
            if i == 1 or i % 20 == 0 or done == len(rows):
                print(
                    f"{model.alias} {name} {done}/{len(rows)} in {time.monotonic() - begin:.1f}s", flush=True
                )
    audit = []
    for s in starts:
        part = json.loads((folder / f"{s:06d}.json").read_text())
        audit.extend(part["rows"])
    if len(audit) != len(rows):
        raise ValueError("Incomplete validation")
    return audit, tag


def verify(directory, model, out, workers, pack=False):
    if workers < 1:
        raise ValueError("Expected positive worker count")
    held, ht = _scan(directory, model, out, "heldout", workers, False)
    train, tt = _scan(directory, model, out, "train", workers, pack)
    result = {
        "protocol": model.protocol,
        "train_clips": len(train),
        "heldout_clips": len(held),
        "train": tt,
        "heldout": ht,
        **leakage(train, held),
        "max_quat_norm_error": max(r["quat_norm_error"] for r in train + held),
        "training_files_sha256": hashlib.sha256(
            "".join(r["file_sha256"] for r in train).encode()
        ).hexdigest(),
        "heldout_files_sha256": hashlib.sha256("".join(r["file_sha256"] for r in held).encode()).hexdigest(),
    }
    if pack:
        result["packed_frames"] = sum(r["frames"] for r in train)
    save(out / "verification.json", result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--robot", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--pack", action="store_true", help="Use S0's CPU resampler to produce private FP32 shards"
    )
    a = p.parse_args()
    print(json.dumps(verify(a.index, robot(a.robot), a.out, a.workers, a.pack), indent=2))


if __name__ == "__main__":
    main()
