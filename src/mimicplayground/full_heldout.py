"""Stand-alone held-out G1 references. The coverage leaderboard never accepts this protocol."""

import hashlib
import json
from pathlib import Path

import numpy as np

from . import data, full

SCOPE = "g1-heldout296"
PROTOCOL = "full323k-heldout-g1-v1"
REVISION = "g1-heldout296-v1"
CLIPS = 296
UNIQUE = 290
FRAMES = 269779
SELECTION_SHA = "0de70974864b7e896b9e0c1c2e0ec6ab065446a5c98392c2cf814d61bb2e54b7"
LIBRARY_SHA = "5eceff59afa508a88403ffd680e429ade93a59c8621197ecbbe8f91bd53e8932"
STATES_SHA = "e4cee179ca0c4ff54789c26672b04dc41268651411d8589ffc4a547fa8fe8592"
FIXTURE_SHA = "088d190a0371309a1c879d138fe7c5063fb2ae194e1fc7b5d3f1b3927b472edf"
XML_SHA = "a9922c0d522d0a3feb23699d32d3e92ce5e831c0bfb917f985cb8a9d21518737"


def key_text(key):
    return json.dumps(key, separators=(",", ":"), ensure_ascii=False)


def selection_sha(keys):
    return full.digest("\n".join(key_text(key) for key in sorted(keys)))


def references(rows):
    """Group exact native-rate qpos arrays and keep the first source key as representative."""
    seen, copies = {}, []
    for i, row in enumerate(rows):
        first = seen.setdefault(row["qpos_sha256"], i)
        if first != i:
            copies.append(
                {
                    "id": i,
                    "same_as": first,
                    "frames_inclusive": [row["start"], row["end_inclusive"]],
                    "original_frames_inclusive": [rows[first]["start"], rows[first]["end_inclusive"]],
                }
            )
    return np.asarray(list(seen.values()), dtype="<i8"), copies


def validate(rows, states):
    keys = [tuple(c["source_key"]) for c in rows]
    if len(rows) != CLIPS or keys != sorted(set(keys)) or selection_sha(keys) != SELECTION_SHA:
        raise ValueError("Incorrect held-out source keys or order")
    offset = 0
    for c in rows:
        subset, source, first, last = c["source_key"]
        n = full.control_frames(c["source_frames"])
        if (
            subset not in full.SUBSETS
            or c["subset"] != subset
            or c["source_sha256"] != full.digest(source)
            or [first, last] != c["source_interval"]
            or not 0 <= first < last
            or n < 2
            or c["resampled_frames"] != n
            or c["start"] != offset
            or c["end_inclusive"] != offset + n - 1
        ):
            raise ValueError("Invalid held-out clip boundaries")
        offset += n
    if (
        offset != FRAMES
        or states.shape != (FRAMES, 76)
        or states.dtype != np.float32
        or not np.isfinite(states).all()
    ):
        raise ValueError("Invalid held-out state array")
    unique, duplicates = references(rows)
    if (
        len(unique) != UNIQUE
        or full.digest("\n".join(sorted(r["qpos_sha256"] for r in rows))) != full.HELD_QPOS_SHA
    ):
        raise ValueError("Held-out native references differ")
    for copy in duplicates:
        a, b = copy["frames_inclusive"]
        c, d = copy["original_frames_inclusive"]
        if not np.array_equal(states[a : b + 1], states[c : d + 1]):
            raise ValueError("Identical qpos produced different control frames")
    return unique, duplicates


def library(root):
    root = Path(root)
    for name, checksum in (
        ("library.json", LIBRARY_SHA),
        ("states.npy", STATES_SHA),
        ("evaluation.npz", FIXTURE_SHA),
    ):
        if data.sha(root / name) != checksum:
            raise ValueError(f"Incorrect G1 held-out {name} checksum")
    meta = json.loads((root / "library.json").read_bytes())
    if (
        meta["selection_sha256"] != SELECTION_SHA
        or meta["states_sha256"] != STATES_SHA
        or meta["training_index_sha256"] != full.INDEX_SHA
        or meta["revision"] != REVISION
    ):
        raise ValueError("Invalid held-out data identity")
    states = np.load(root / "states.npy", mmap_mode="r", allow_pickle=False)
    unique, duplicates = validate(meta["motions"], states)
    if duplicates != meta["duplicates"]:
        raise ValueError("Incorrect held-out duplicate boundaries")
    with np.load(root / "evaluation.npz", allow_pickle=False) as z:
        initial = z["initial"]
        if (
            str(z["states"]) != STATES_SHA
            or not np.array_equal(z["unique_ids"], unique)
            or initial.shape != (CLIPS, 29)
            or initial.dtype != np.float32
            or not np.isfinite(initial).all()
        ):
            raise ValueError("Invalid held-out initialization fixture")
    return meta, states, initial, unique


def selection(root, unique=False):
    meta, _, initial, representatives = library(root)
    ids = representatives if unique else np.arange(CLIPS, dtype="<i8")
    bounds = []
    for i in ids.tolist():
        c = meta["motions"][i]
        bounds.append((i, c["start"], c["end_inclusive"] + 1, initial[i]))
    identity = {
        "scope": SCOPE,
        "protocol": PROTOCOL,
        "revision": REVISION,
        "init": "p_init",
        "split": "unique290" if unique else "all296",
        "selection_sha256": SELECTION_SHA,
        "ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "states": STATES_SHA,
        "fixture_sha256": FIXTURE_SHA,
        "training_index_sha256": full.INDEX_SHA,
    }
    return identity, bounds


def _anchor_keys(states):
    # A pair of float32 joint positions is a cheap necessary condition for an exact match.
    values = states[:, 18:20].copy(order="C")
    values[values == 0] = 0  # Match signed zeros as np.array_equal does.
    return values.view("<u8").ravel()


def joint_windows(train, train_ends, probe, clips, block=262144):
    """Find complete held-out joint trajectories anywhere inside a single training clip.

    Each probe's midpoint maps to exactly one training frame for every possible alignment.
    Only the search for this midpoint is chunked. The final check covers all frames and joints.
    """
    midpoints = [c["start"] + c["resampled_frames"] // 2 for c in clips]
    by_key = {}
    for i, key in enumerate(_anchor_keys(probe[midpoints])):
        by_key.setdefault(int(key), []).append(i)
    keys = np.asarray(sorted(by_key), dtype="<u8")
    for base in range(0, len(train), block):
        starts = _anchor_keys(train[base : base + block])
        indices = np.searchsorted(keys, starts)
        candidates = np.flatnonzero(keys[np.minimum(indices, len(keys) - 1)] == starts)
        for offset in candidates.tolist():
            for i in by_key[int(starts[offset])]:
                c = clips[i]
                length = c["resampled_frames"]
                begin = base + offset - length // 2
                end = begin + length
                if begin < 0 or end > len(train):
                    continue
                train_id = int(np.searchsorted(train_ends, begin, side="right"))
                if end > train_ends[train_id]:
                    continue
                reference = probe[c["start"] : c["end_inclusive"] + 1, 18:47]
                if np.array_equal(train[begin:end, 18:47], reference):
                    yield i, train_id, begin


def audit(full_store, heldout_store):
    """Expose aggregate overlap counts only. Ignore root translation, heading and velocity."""
    main, train = full.library(full_store)
    reserved, probe, _, _ = library(heldout_store)
    ends = np.array([c["end_inclusive"] + 1 for c in main["motions"]], dtype=np.int64)
    matched, windows = set(), dict.fromkeys(("bones_seed", *full.SUBSETS), 0)
    for i, train_id, _ in joint_windows(train, ends, probe, reserved["motions"]):
        matched.add(i)
        windows[main["motions"][train_id].get("subset", "bones_seed")] += 1
    return {
        "protocol": PROTOCOL,
        "selection_sha256": SELECTION_SHA,
        "training_states_sha256": full.STATES_SHA,
        "heldout_states_sha256": STATES_SHA,
        "training_clips": len(ends),
        "training_frames": len(train),
        "heldout_clips": len(reserved["motions"]),
        "heldout_clips_matched": len(matched),
        "exact_joint_windows": windows,
    }
