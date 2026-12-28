"""Build the local v003 store from extracted CSVs using MimicNow's conversion math."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MN = ROOT / "external/MimicNow"
sys.path[:0] = [str(ROOT / "src"), str(MN / "tools")]
from prepare_bones_seed import decode_csv, resample_state, select_by_number
from prepare_curricula import categories

from mimicplayground import data
from mimicplayground.g1 import JOINTS


def init_worker(raw, packed):
    global source, states
    source = raw
    states = np.load(packed, mmap_mode="r+")


def convert(clip):
    payload = (source / clip["filename"]).read_bytes()
    decoded = decode_csv(payload, JOINTS)
    if len(decoded[0]) != clip["source_frames"]:
        raise ValueError(f"Unexpected CSV length at {clip['start']}")
    x = resample_state(*decoded, 120.0)
    if x.shape != (clip["resampled_frames"], 76) or not np.isfinite(x).all():
        raise ValueError(f"Invalid resampled data at {clip['start']}")
    states[clip["start"] : clip["end_inclusive"] + 1] = x
    return hashlib.sha256(payload).hexdigest()


def build(raw, dest, workers):
    metadata = raw / "metadata/seed_metadata_v003.csv"
    index = MN / "configs/bones_seed_paper_129514_indices.txt"
    data.check_index(index)
    if data.sha(metadata) != data.V003_META_SHA:
        raise ValueError("Expected the pinned v003 CSV metadata")
    with metadata.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_path = {row["move_g1_path"]: row for row in rows}
    paths = select_by_number(index, sorted(by_path))
    clips = []
    offset = 0
    for path in paths:
        frames = int(by_path[path]["move_duration_frames"])
        n = int(((frames - 1) / 120.0) / 0.02) + 1
        clips.append(
            {
                "name": Path(path).stem,
                "filename": path,
                "source_frames": frames,
                "resampled_frames": n,
                "start": offset,
                "end_inclusive": offset + n - 1,
            }
        )
        offset += n
    if (len(clips), offset) != (data.CLIPS, data.FRAMES):
        raise ValueError("Wrong selection or frame count")
    packed = dest / "states.npy"
    arr = np.lib.format.open_memmap(packed, mode="w+", dtype=np.float32, shape=(offset, 76))
    with mp.get_context("spawn").Pool(workers, init_worker, (raw, packed)) as pool:
        for count, digest in enumerate(pool.imap(convert, clips, chunksize=16), 1):
            clips[count - 1]["sha256"] = digest
            if count % 5000 == 0 or count == len(clips):
                print(f"{count}/{len(clips)}", flush=True)
    arr.flush()
    selection = {
        "revision": "local-v003",
        "metadata_sha256": data.V003_META_SHA,
        "mask_sha256": data.INDEX_SHA,
        "states_sha256": data.sha(packed),
    }
    meta = dict(
        dataset="bones-studio/seed",
        source_fps=120,
        control_fps=50,
        num_frames=offset,
        motion_count=len(clips),
        state_width=76,
        dtype="float32",
        motions=clips,
        **selection,
    )
    library = dest / "library.json"
    library.write_text(json.dumps(meta) + "\n")
    data.library(dest, verify=False)
    taxonomy = categories([c["name"] for c in clips], rows, data.sha(library), data.V003_META_SHA)
    (dest / "curricula").mkdir()
    (dest / "curricula/bones_seed_categories.json").write_text(json.dumps(taxonomy) + "\n")
    selection.update(
        library_sha256=data.sha(library),
        ordered_names_sha256=data.NAMES_SHA,
        clips=len(clips),
        frames=offset,
        intervals=sum((c["resampled_frames"] + 48) // 50 for c in clips),
    )
    (dest / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(selection))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        store = Path(tmp) / "store"
        store.mkdir()
        build(args.raw, store, args.workers)
        store.rename(args.out)
