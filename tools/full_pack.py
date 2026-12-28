"""Stream Full-323K into XMimic's compact layout on CPU, using bounded frame batches."""

import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mimicplayground import data, full


def compact_indices(clips):
    """One bin per 50 valid starts. The final tick belongs to its clip's last bin."""
    lengths = np.array([c["resampled_frames"] for c in clips], dtype="<i4")
    if np.any(lengths < 2) or lengths.sum() > np.iinfo(np.int32).max:
        raise ValueError("Compact motion requires at least two frames per clip and int32 frame offsets")
    end = np.cumsum(lengths, dtype="<i4") - 1
    start = end - lengths + 1
    count = (lengths + 48) // 50
    last_bin = np.cumsum(count, dtype="<i4") - 1
    bin_clip = np.repeat(np.arange(len(lengths), dtype="<i4"), count)
    offsets = np.arange(len(bin_clip), dtype="<i4") - np.repeat(last_bin - count + 1, count)
    return {
        "clip_start": start,
        "clip_end": end,
        "bin_clip": bin_clip,
        "bin_start": start[bin_clip] + 50 * offsets,
    }


def stream_arrays(directory, states, index, batch):
    n = len(states)
    if index["clip_end"][-1] != n - 1:
        raise ValueError("Compact frame and clip counts disagree")
    with ExitStack() as files:
        streams = {}
        for name, shape, dtype in (
            ("root_p", (n, 3), "<f4"),
            ("rest_fp16", (n, 73), "<f2"),
            ("clip_id", (n,), "<i4"),
            ("frame_bin", (n,), "<i4"),
        ):
            f = files.enter_context((directory / f"{name}.npy").open("xb"))
            np.lib.format.write_array_header_1_0(f, {"descr": dtype, "fortran_order": False, "shape": shape})
            streams[name] = f
        for i in range(0, n, batch):
            x = states[i : i + batch]
            rest = np.ascontiguousarray(x[:, 3:], dtype="<f2")
            if not np.isfinite(rest).all() or not np.isfinite(x[:, :3]).all():
                raise ValueError("Non-finite compact state")
            streams["root_p"].write(np.ascontiguousarray(x[:, :3], dtype="<f4"))
            streams["rest_fp16"].write(rest)
            frames = np.arange(i, i + len(x), dtype="<i4")
            for name, key in (("clip_id", "clip_start"), ("frame_bin", "bin_start")):
                ids = np.searchsorted(index[key], frames, side="right") - 1
                streams[name].write(ids.astype("<i4"))


def write_compact(directory, meta, states, batch=131072):
    clips = meta["motions"]
    index = compact_indices(clips)
    for key, arr in index.items():
        np.save(directory / f"{key}.npy", arr, allow_pickle=False)
    stream_arrays(directory, states, index, batch)
    packed = {
        "names": [c["name"] for c in clips],
        "num_frames": len(states),
        "num_bins": len(index["bin_start"]),
        "num_joints": 29,
        "library_sha256": meta["states_sha256"],
        "is_compact": True,
    }
    (directory / "meta.json").write_text(json.dumps(packed) + "\n")


def pack(store, xmimic, workers):
    os.environ.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    sys.path[:0] = [str(xmimic), str(xmimic / "tools")]
    import pass_tables
    from xmimic import moment_kinds, postures

    store = store.resolve()
    if (store / "compact").exists():
        raise FileExistsError("Choose a store without a compact cache")
    meta, states = full.library(store, verify=False)
    print("Verifying source and streaming compact motion", flush=True)
    with tempfile.TemporaryDirectory(dir=store) as temp:
        stage = Path(temp)
        compact = stage / "compact"
        compact.mkdir()
        with ThreadPoolExecutor(max_workers=1) as reader:
            digest = reader.submit(data.sha, store / "states.npy")
            write_compact(compact, meta, states)
            if digest.result() != full.STATES_SHA:
                raise ValueError("Full-323K states checksum mismatch")
        del meta, states
        (stage / "selection.json").write_bytes((store / "selection.json").read_bytes())
        print("Preparing XMimic moment, posture and speed tables", flush=True)
        moment_kinds.main(str(stage), clips_at_once=256, processes=workers)
        postures.main(str(stage))
        for name, array in pass_tables.tables(stage):
            pass_tables.save(stage / name, array)
        checksums = {path: data.sha(stage / path) for path in full.COMPACT_FILES}
        index = stage / "compact.json"
        index.write_text(json.dumps(checksums, sort_keys=True) + "\n")
        if data.sha(index) != full.COMPACT_SHA:
            raise ValueError("Generated compact cache differs from Full-323K v1")
        print(json.dumps({"compact_sha256": full.COMPACT_SHA}), flush=True)
        for name in ("kinds.npy", "tip_speed.npy", "arm_speed.npy", "compact.json"):
            (stage / name).replace(store / name)
        compact.rename(store / "compact")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("--xmimic", type=Path, default=ROOT / "external/xmimic")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be between 1 and 32")
    pack(args.store, args.xmimic.resolve(), args.workers)


if __name__ == "__main__":
    main()
