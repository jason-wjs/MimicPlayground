"""MimicNow library reader. Synthetic data never receives a paper selection identity."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .catalog import BONES, FULL
from .g1 import Q0

V003_META_SHA = "71d09422034946d17dbb0db027d569408c486545bdb12f7979d55e6ffd9bbc39"
CLIPS = BONES.clips
FRAMES = BONES.frames
INDEX_SHA = "afd768012cddc6dfddbe5b0128e81906b166ff0e9b097aa749d502fb851eabbb"
NAMES_SHA = "40b301ba24d1343e24b06fdf1e7ae5c8dffe5462ac29ceb837988ed2b2246ced"
ARCHIVE_SHA = "52580ea8bced72ea9e2ff1e7b68f01c51c7f1099581e9a46b7c87e1dec106d8a"
REVISION = BONES.revision


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_index(path):
    if sha(path) != INDEX_SHA:
        raise ValueError("Expected the unmodified MimicNow paper index")
    ids = [int(i) for i in Path(path).read_text().splitlines() if i and not i.startswith("#")]
    if len(ids) != CLIPS or ids != sorted(set(ids)) or ids[0] < 0 or ids[-1] >= 142220:
        raise ValueError("Invalid BONES-SEED selection")
    return {"clips": len(ids), "sha256": INDEX_SHA}


def library(root, *, verify=True):
    root = Path(root)
    meta = json.loads((root / "library.json").read_text())
    if meta.get("dataset") == FULL.dataset:
        from .full import library as full_library

        del meta
        return full_library(root, verify=verify)
    official = meta.get("revision") == REVISION and meta.get("raw_archive_sha256") == ARCHIVE_SHA
    local = (
        meta.get("revision") == "local-v003"
        and meta.get("metadata_sha256") == V003_META_SHA
        and meta.get("mask_sha256") == INDEX_SHA
    )
    if not (official or local) or (
        meta.get("dataset"),
        meta.get("control_fps"),
        meta.get("motion_count"),
        meta.get("num_frames"),
    ) != ("bones-studio/seed", 50, CLIPS, FRAMES):
        raise ValueError("Expected the full pinned 129514-clip store")
    clips = meta["motions"]
    names = hashlib.sha256("\n".join(c["name"] for c in clips).encode()).hexdigest()
    if len(clips) != CLIPS or names != NAMES_SHA:
        raise ValueError("Unexpected clip identities/order")
    offset = 0
    for c in clips:
        n = c["resampled_frames"]
        if (
            n < 2
            or c["start"] != offset
            or c["end_inclusive"] != offset + n - 1
            or n != int(((c["source_frames"] - 1) / 120) / 0.02) + 1
        ):
            raise ValueError(f"Bad clip boundaries at {offset}")
        offset += n
    path = root / "states.npy"
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if offset != FRAMES or arr.shape != (FRAMES, 76) or arr.dtype != np.float32:
        raise ValueError("Invalid motion array")
    if verify and sha(path) != meta["states_sha256"]:
        raise ValueError("Motion checksum mismatch")
    return meta, arr


def examples():
    """Small synthetic references with no external motion data."""
    for i, name in enumerate(("stand", "reach", "bend", "torso_yaw")):
        x = np.zeros((101, 76), np.float32)
        x[:, 2] = 0.76
        x[:, 3:12] = np.eye(3).reshape(-1)
        x[:, 18:47] = Q0
        phase = np.sin(np.linspace(0, np.pi, len(x))) ** 2
        if i == 1:
            x[:, 18 + 15] -= 0.65 * phase
            x[:, 18 + 18] += 0.32 * phase
        if i == 2:
            x[:, 2] -= 0.035 * phase
            for j in (18, 24):
                x[:, [j, j + 3, j + 4]] += phase[:, None] * np.array([-0.14, 0.28, -0.14])
        if i == 3:
            x[:, 18 + 12] = 0.35 * phase
        x[:, 12:15] = np.gradient(x[:, :3], 0.02, axis=0)
        x[:, 47:] = np.gradient(x[:, 18:47], 0.02, axis=0)
        yield name, x


def smoke_store(root):
    root.mkdir(parents=True, exist_ok=False)
    clips = []
    rows = []
    offset = 0
    for name, x in examples():
        clips.append(
            {"name": name, "start": offset, "resampled_frames": len(x), "end_inclusive": offset + len(x) - 1}
        )
        rows.append(x)
        offset += len(x)
    np.save(root / "states.npy", np.concatenate(rows))
    (root / "library.json").write_text(
        json.dumps({"dataset": "synthetic", "motions": clips, "num_frames": offset})
    )
