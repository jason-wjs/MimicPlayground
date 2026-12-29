"""Full-323K G1 motion store. The BONES prefix retains its original control ticks."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from . import data
from .catalog import BONES, FULL
from .g1 import JOINTS

SCOPE, PROTOCOL = FULL.scope, FULL.protocol
DATASET, REVISION = FULL.dataset, FULL.revision
CLIPS, FRAMES = FULL.clips, FULL.frames
PREFIX_RECORDS_SHA = "63f6180354199861d8c58ce0832547a74dd282139a3e63cee04ff67206c9f8d0"
PREFIX_ROWS_SHA = "9daccc31141cde0a4115fa62b27e4244fde56ead7fa920eaa2dfb9ba843c5c7d"
HELD_QPOS_SHA = "4c5adafc4c6c635ca7ac21f60e12626bef78d40633feb86382b1a962542507b3"
INDEX_SHA = "15900f71db0177c85227448421c908d654d4b7e8d37c27b78c246a5619bc2385"
STATES_SHA = "24d629c21033ccf3b0fb464771e1b233b3c233c4b94eb290a34d1470aefe6f9a"
LIBRARY_SHA = "3b1d86f03531d29e4ffe4658eae035c07facda152d248bd4fac86543c1010480"
TAXONOMY_SHA = "b043ead84bc6d18801eb79abce81f9422ad76468e97ffbed2c88c4ec4d7afe6f"
SELECTION_SHA = "b9bdfedef5f1d675f34afa391cac62ed1e67881362006190e059bd3892821fe8"
FIXTURE_SHA = "c6a90cbcfd8dfee76665f4d978ba6d180ae23634155ac18605df35f08a0e429e"
INTERVALS = 4437566
NAMES_SHA = "b12526bd202a6436ae5ad2dc8e9174d2691529af6e16cc10262c69521b3b7d05"
PREFIX_SHA = "00e11a6bb42b1dc381a184518b6c3e74d8495bd6091920d237bd417eb4af31d2"
PREFIX_STATES_SHA = "088d5caaa935ca1fad9c6f09d0145fad12af1a97f2d5437b592a95cd5a5098ce"
PREFIX_FIXTURE_SHA = "1499ee5644dd5ef9854a6175ed4df85b56b3389f27df34b14a38d910814230b2"
PREFIX_GROUPS_SHA = "cf9d6426b2b405663124f459ab6738e0c7fb61e16fd227f6353b3c7976639f4e"
TRAIN_SHA = "e7c22052e781174142b6f265655505368687acef5ab37e86b46d350d140e1c70"
HOLDOUT_SHA = "61c451c532b2e0e98bc585140a11a30f4f49cc2801928e3055eb1abeec4439ba"
BINDING_SHA = "b3fe481e20d6ff5e8c346ad726dfe227aa6e34d37f137eec2e5f13cb933fcf4f"
TAXONOMY = "curricula/bones_seed_categories.json"
SUBSETS = {
    "motion_decode": (190172, 165640458, "3a5165a174b3ea962823a2169a2aaa1f5151838acf4d57f9a867b897c8080132"),
    "100style": (3753, 3532894, "6fccb1ec96432edc276d1af3c4d76e31238d17d007d7ad916a66c16bcac3517b"),
}


def manifest_fields(spec):
    """The Full-323K release and the exact local-v003 build embedded in it."""
    if spec.scope not in (BONES.scope, FULL.scope):
        raise ValueError("Unknown G1 library")
    larger = spec.scope == FULL.scope
    return {
        "protocol": spec.protocol,
        "scope": spec.scope,
        "revision": spec.revision if larger else "local-v003",
        "clips": spec.clips,
        "frames": spec.frames,
        "init": "p_init",
        "index_sha256": INDEX_SHA if larger else data.INDEX_SHA,
        "ordered_names_sha256": NAMES_SHA if larger else data.NAMES_SHA,
        "states": STATES_SHA if larger else PREFIX_STATES_SHA,
        "fixture_sha256": FIXTURE_SHA if larger else PREFIX_FIXTURE_SHA,
    }


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def names_sha(rows):
    return digest("\n".join(c["name"] for c in rows))


def control_frames(frames):
    """Count exact 50 Hz ticks within a 30 Hz clip, including t=0."""
    return (frames - 1) * 5 // 3 + 1


def _rotations(q, left, alpha):
    """Shortest-arc SLERP, including coincident and antipodal wxyz pairs."""
    q0, q1 = q[left], q[left + 1]
    dot = (q0 * q1).sum(axis=1, keepdims=True)
    q1[dot[:, 0] < 0] *= -1
    theta = np.arccos(np.minimum(np.abs(dot), 1.0))
    # sinc factors share a denominator which cancels on normalization.
    beta = 1 - alpha
    u = q0 * (beta * np.sinc(beta * theta / np.pi)) + q1 * (alpha * np.sinc(alpha * theta / np.pi))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w, x, y, z = u.T
    matrix = np.column_stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        )
    )
    # q(after) * conj(q(before)) is a world-frame increment. One-sided at clip boundaries.
    steps = np.arange(len(u))
    first, last = np.maximum(steps - 1, 0), np.minimum(steps + 1, len(u) - 1)
    a, b = u[first], u[last]
    real = (a * b).sum(axis=1, keepdims=True)
    imag = a[:, :1] * b[:, 1:] - b[:, :1] * a[:, 1:] + np.cross(a[:, 1:], b[:, 1:])
    imag[real[:, 0] < 0] *= -1
    length = np.linalg.norm(imag, axis=1, keepdims=True)
    scale = 2 * np.arctan2(length, np.abs(real)) / np.maximum(length, 1e-30)
    return matrix, imag * scale * (50 / (last - first))[:, None]


def resample(qpos):
    """G1 qpos at 30 Hz to 76-column references with world-frame root velocities."""
    if qpos.ndim != 2 or qpos.shape[1] != 36 or len(qpos) < 2 or not np.isfinite(qpos).all():
        raise ValueError("Expected finite G1 qpos with shape (n >= 2, 36)")
    qpos = qpos.astype(np.float64)
    q = qpos[:, 3:7]
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if np.max(np.abs(norm - 1)) > 1e-3:
        raise ValueError("G1 root quaternion must have unit norm")
    ticks = np.arange(control_frames(len(q))) * 3
    left = np.minimum(ticks // 5, len(q) - 2)
    alpha = ((ticks - 5 * left) / 5)[:, None]
    matrix, omega = _rotations(q / norm, left, alpha)
    values = np.column_stack((qpos[:, :3], qpos[:, 7:]))
    position = values[left] * (1 - alpha) + values[left + 1] * alpha
    velocity = np.gradient(position, 0.02, axis=0)
    states = np.column_stack(
        (position[:, :3], matrix, velocity[:, :3], omega, position[:, 3:], velocity[:, 3:])
    ).astype("<f4")
    if not np.isfinite(states).all() or np.abs(states[:, 3:]).max() > np.finfo(np.float16).max:
        raise ValueError("Reference outside compact training range")
    return states


def convert(payload, row):
    """Validate the input binding and preserve clip-level source and segment identity."""
    with np.load(io.BytesIO(payload), allow_pickle=False) as z:
        qpos = z["qpos"]
        if qpos.dtype != np.float32 or qpos.shape != (row["frames"], 36) or z["fps"].item() != 30:
            raise ValueError("Unexpected retargeted qpos dtype, frame count or rate")
        if z["joint_names"].tolist() != ["floating_base_joint", *JOINTS]:
            raise ValueError("Expected G1 root and 29 SDK joints in order")
        info = json.loads(z["s0_meta"].item())
    expected = {
        "binding_sha256": BINDING_SHA,
        "robot": "unitree_g1",
        "subset": row["subset"],
        "source_motion": row["source_motion"],
        "rel_path": row["motion"],
    }
    if any(info.get(k) != v for k, v in expected.items()):
        raise ValueError("Retargeting metadata differs from manifest or G1 binding")
    begin, end = info["start_frame"], info["end_frame"]
    if not (0 <= begin < end):
        raise ValueError("Invalid source interval")
    return resample(qpos), {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "qpos_sha256": hashlib.sha256(qpos.tobytes()).hexdigest(),
        "source_sha256": digest(row["source_motion"]),
        "source_interval": [begin, end],
    }


def records_sha(rows):
    return digest(json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False))


def check_clips(clips):
    """Recompute source/clip identities, every boundary and the compact reset bin count."""
    if len(clips) != CLIPS or names_sha(clips) != NAMES_SHA:
        raise ValueError("Unexpected Full-323K names or clip count")
    prefix = clips[: data.CLIPS]
    if names_sha(prefix) != data.NAMES_SHA or records_sha(prefix) != PREFIX_RECORDS_SHA:
        raise ValueError("BONES prefix metadata changed")
    offset, intervals = 0, 0
    for i, c in enumerate(clips):
        n = c["resampled_frames"]
        expected = (
            int(((c["source_frames"] - 1) / 120) / 0.02) + 1
            if i < data.CLIPS
            else control_frames(c["source_frames"])
        )
        if (
            type(n) is not int
            or n < 2
            or n != expected
            or c["start"] != offset
            or c["end_inclusive"] != offset + n - 1
        ):
            raise ValueError(f"Invalid Full-323K boundary at clip {i}")
        offset += n
        intervals += (n + 48) // 50
    if (offset, intervals, prefix[-1]["end_inclusive"] + 1) != (FRAMES, INTERVALS, data.FRAMES):
        raise ValueError("Incorrect frame, bin or prefix counts")
    segments = set()
    start = data.CLIPS
    for subset, (count, frames, checksum) in SUBSETS.items():
        chunk = clips[start : start + count]
        filenames = [c["filename"] for c in chunk]
        if (
            names_sha(chunk) != checksum
            or filenames != sorted(set(filenames))
            or sum(c["resampled_frames"] for c in chunk) != frames
        ):
            raise ValueError(f"Invalid subset order or frame count: {subset}")
        for c in chunk:
            if c["subset"] != subset or c["name"] != subset + "_" + digest(c["filename"]):
                raise ValueError("Invalid subset clip identity")
            segment = (c["source_sha256"], *c["source_interval"])
            if segment in segments:
                raise ValueError("Duplicate source interval")
            segments.add(segment)
        start += count


def verify_fixture(path):
    if data.sha(path) != FIXTURE_SHA:
        raise ValueError("Unexpected Full-323K evaluation fixture")
    with np.load(path, allow_pickle=False) as z:
        ids = z["ids"]
        initial = z["initial"]
        changed = z["changed"]
        if (
            str(z["states"]) != STATES_SHA
            or ids.shape != (4096,)
            or ids.dtype.kind not in "iu"
            or len(np.unique(ids)) != 4096
            or ids.min() < 0
            or ids.max() >= CLIPS
            or initial.shape != (CLIPS, 29)
            or initial.dtype != np.float32
            or not np.isfinite(initial).all()
            or changed.ndim != 1
            or changed.dtype.kind not in "iu"
            or np.any(changed < 0)
            or np.any(changed >= CLIPS)
            or not np.array_equal(changed, np.unique(changed))
        ):
            raise ValueError("Invalid Full-323K evaluation schema")


def check_manifests(root, library_file="library.json"):
    for name, checksum in (
        (library_file, LIBRARY_SHA),
        ("selection.json", SELECTION_SHA),
        ("index.json", INDEX_SHA),
        (TAXONOMY, TAXONOMY_SHA),
    ):
        if data.sha(root / name) != checksum:
            raise ValueError(f"Unexpected Full-323K {name} digest")


def library(root, *, verify=True):
    """Read the immutable Full store, allowing fixture preparation before the first replay."""
    root = Path(root)
    check_manifests(root)
    meta = json.loads((root / "library.json").read_bytes())
    expected = {
        "dataset": DATASET,
        "revision": REVISION,
        "control_fps": 50,
        "motion_count": CLIPS,
        "num_frames": FRAMES,
        "state_width": 76,
        "dtype": "float32",
        "names_sha256": NAMES_SHA,
        "states_sha256": STATES_SHA,
        "index_sha256": INDEX_SHA,
    }
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("Incorrect Full-323K metadata or identity")
    check_clips(meta["motions"])
    path = root / "states.npy"
    states = np.load(path, mmap_mode="r", allow_pickle=False)
    if (
        states.shape != (FRAMES, 76)
        or states.dtype != np.dtype("<f4")
        or not states.flags.c_contiguous
        or path.stat().st_size != states.offset + states.nbytes
    ):
        raise ValueError("Incorrect Full-323K array schema")
    if verify and data.sha(path) != STATES_SHA:
        raise ValueError("Full-323K states checksum mismatch")
    fixture = root / "evaluation.npz"
    if fixture.exists():
        verify_fixture(fixture)
    return meta, states


COMPACT_SHA = "a46edcfb81bb6d4585a0f243883f2ba68bc7b574ac0ec453c514907a4d7ab975"
COMPACT_FILES = (
    "kinds.npy",
    "tip_speed.npy",
    "arm_speed.npy",
    "compact/meta.json",
    "compact/clip_start.npy",
    "compact/clip_end.npy",
    "compact/clip_id.npy",
    "compact/frame_bin.npy",
    "compact/bin_start.npy",
    "compact/bin_clip.npy",
    "compact/root_p.npy",
    "compact/rest_fp16.npy",
    "compact/moments.npy",
    "compact/postures.npy",
)


def verify_compact(root):
    """Check all packed arrays, including the tables read by the training curriculum."""
    root = Path(root)
    manifest = root / "compact.json"
    if data.sha(manifest) != COMPACT_SHA:
        raise ValueError("Incorrect Full-323K compact manifest")
    checksums = json.loads(manifest.read_bytes())
    if set(checksums) != set(COMPACT_FILES):
        raise ValueError("Incomplete Full-323K compact cache")
    for name in COMPACT_FILES:
        if data.sha(root / name) != checksums[name]:
            raise ValueError(f"Full-323K compact checksum mismatch: {name}")
    cache = root / "compact"
    meta = json.loads((cache / "meta.json").read_bytes())
    if (
        meta["library_sha256"] != STATES_SHA
        or (meta["num_frames"], meta["num_bins"], meta["num_joints"]) != (FRAMES, INTERVALS, 29)
        or not meta["is_compact"]
        or len(meta["names"]) != CLIPS
        or digest("\n".join(meta["names"])) != NAMES_SHA
    ):
        raise ValueError("Incorrect Full-323K compact metadata")
    for name, size, dtype in (
        ("clip_start", (CLIPS,), "<i4"),
        ("clip_end", (CLIPS,), "<i4"),
        ("bin_clip", (INTERVALS,), "<i4"),
        ("bin_start", (INTERVALS,), "<i4"),
        ("clip_id", (FRAMES,), "<i4"),
        ("frame_bin", (FRAMES,), "<i4"),
        ("root_p", (FRAMES, 3), "<f4"),
        ("rest_fp16", (FRAMES, 73), "<f2"),
    ):
        array = np.load(cache / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if array.shape != size or array.dtype != np.dtype(dtype) or not array.flags.c_contiguous:
            raise ValueError(f"Incorrect Full-323K compact array schema: {name}")
