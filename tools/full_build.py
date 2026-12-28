"""Build the pinned Full-323K G1 store from a local-v003 prefix and private retargeted data."""

import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mimicplayground import data, full

BLOCK = 256


def save_json(path, value):
    temp = path.with_suffix(".partial")
    with temp.open("w") as f:
        json.dump(value, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    temp.replace(path)


def checked_json(path, checksum):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError(f"Pinned input checksum mismatch: {path.name}")
    return json.loads(payload)


def recording(row):
    """Conservatively group cleaned segments and 100STYLE windows by recording name."""
    source = Path(row["source_motion"])
    if row["subset"] == "motion_decode":
        label = source.stem.split("__seg", 1)[0]
    else:
        label = re.sub(r"__\d+_\d+$", "", source.parent.name)
    return row["subset"], label


def inputs(raw, prefix):
    base = checked_json(prefix / "library.json", full.PREFIX_SHA)
    holdout = checked_json(raw / "heldout_manifest_full.json", full.HOLDOUT_SHA)["clips"]
    train = checked_json(raw / "train_manifest_s2_v6_super_plus.json", full.TRAIN_SHA)["clips"]
    held = {i["source_motion"] for i in holdout}
    extra = []
    for subset, (count, frames, checksum) in full.SUBSETS.items():
        rows = sorted((c for c in train if c["subset"] == subset), key=lambda r: r["motion"])
        for row in rows:
            p = Path(row["motion"])
            if (
                p.is_absolute()
                or ".." in p.parts
                or p.parts[0] != subset
                or row["format"] != "roto_npz"
                or row["fps"] != 30
                or row["source_motion"] in held
            ):
                raise ValueError("Unexpected input format, unsafe path or held-out source")
            row["name"] = subset + "_" + full.digest(row["motion"])
        if (len(rows), sum(full.control_frames(c["frames"]) for c in rows), full.names_sha(rows)) != (
            count,
            frames,
            checksum,
        ):
            raise ValueError(f"Unexpected {subset} clip identities or frames")
        extra.extend(rows)
    if len({r["motion"] for r in extra}) != len(extra):
        raise ValueError("Duplicate source path")
    recordings = {recording(r) for r in extra}
    reserved = {recording(r) for r in holdout if r["subset"] in full.SUBSETS}
    if recordings & reserved:
        raise ValueError("Held-out recording shares a parent with a training segment")
    files = {"/".join(Path(c["filename"]).parts[-2:]).removesuffix(".csv") for c in base["motions"]}
    collisions = [
        c
        for c in holdout
        if c["subset"] == "bones_seed"
        and "/".join(Path(c["source_motion"]).parts[-2:]).removesuffix(".motion.npz") in files
    ]
    audit = {
        "bones_prefix_heldout_clips": len(collisions),
        "bones_prefix_heldout_sources": len({r["source_motion"] for r in collisions}),
        "extra_heldout_clips": sum(c["subset"] in full.SUBSETS for c in holdout),
        "extra_heldout_source_overlap": 0,
        "extra_recording_labels": len(recordings),
        "extra_heldout_recording_labels": len(reserved),
        "extra_heldout_recording_overlap": 0,
        "extra_train_sources": len({c["source_motion"] for c in extra}),
    }
    return base, extra, audit


def convert_block(args):
    raw, directory, index, rows = args
    path = directory / f"{index:05d}.npy"
    receipt = path.with_suffix(".json")
    fingerprint = full.digest(full.REVISION + "\n" + full.names_sha(rows))
    if path.exists() and receipt.exists():
        try:
            record = json.loads(receipt.read_bytes())
            if (
                record["fingerprint"] == fingerprint
                and len(record["clips"]) == len(rows)
                and record["digest"] == data.sha(path)
            ):
                return
        except (KeyError, ValueError, TypeError):
            pass  # Partial receipts cannot authorize reuse.
    dest = path.with_suffix(".partial.npy")
    frames = sum(full.control_frames(c["frames"]) for c in rows)
    out = np.lib.format.open_memmap(dest, mode="w+", shape=(frames, 76), dtype="<f4")
    offset, clips = 0, []
    for row in rows:
        path_in = raw / row["motion"]
        try:
            values, info = full.convert(path_in.read_bytes(), row)
        except Exception as error:
            raise ValueError(f"Cannot convert block {index}, clip {row['name']}") from error
        out[offset : offset + len(values)] = values
        offset += len(values)
        clips.append(info)
    if offset != frames:
        raise ValueError("Block frame count changed")
    out.flush()
    del out
    dest.replace(path)
    save_json(receipt, {"fingerprint": fingerprint, "digest": data.sha(path), "clips": clips})


def prepare(raw, directory, rows, workers):
    directory.mkdir(parents=True, exist_ok=True)
    blocks = [(raw, directory, i // BLOCK, rows[i : i + BLOCK]) for i in range(0, len(rows), BLOCK)]
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(convert_block, blocks), 1):
            if i <= 4 or i % 10 == 0 or i == len(blocks):
                print(f"{i}/{len(blocks)} blocks in {time.monotonic() - start:.1f}s", flush=True)


def scan_holdout(raw, signatures):
    """Report source-independent content matches. Never count these as unseen."""
    held = checked_json(raw / "heldout_manifest_full.json", full.HOLDOUT_SHA)["clips"]
    seen, overlap = [], []
    for row in held:
        if row["subset"] not in full.SUBSETS:
            continue
        with np.load(raw / row["motion"], allow_pickle=False) as archive:
            digest = hashlib.sha256(archive["qpos"].tobytes()).hexdigest()
        seen.append(digest)
        if digest in signatures:
            overlap.append(full.digest(row["motion"]))
    if full.digest("\n".join(sorted(seen))) != full.HELD_QPOS_SHA:
        raise ValueError("Held-out references changed")
    return {
        "extra_heldout_unique_qpos": len(set(seen)),
        "extra_heldout_content_matches": len(overlap),
        "excluded_heldout_path_sha256": sorted(overlap),
        "extra_heldout_unseen_unique_qpos": len(set(seen).difference(signatures)),
    }


def append_states(dest, source, frames, checksum):
    """Copy raw float32 rows exactly, checking the NPY header and bytes in the same pass."""
    array = np.load(source, mmap_mode="r", allow_pickle=False)
    if array.shape != (frames, 76) or array.dtype != np.dtype("<f4") or not array.flags.c_contiguous:
        raise ValueError(f"Invalid state block shape or type: {source.name}")
    h = hashlib.sha256()
    with source.open("rb") as f:
        h.update(f.read(array.offset))
        copied = 0
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
            dest.write(chunk)
            copied += len(chunk)
    if copied != array.nbytes or h.hexdigest() != checksum:
        raise ValueError(f"State block digest mismatch: {source.name}")


def assemble_states(store, work, prefix, base, rows, wait_seconds=0):
    temp = store / "states.partial.npy"
    offset = data.FRAMES
    clips = base["motions"].copy()
    deadline = time.monotonic() + wait_seconds
    with temp.open("wb") as f:
        np.lib.format.write_array_header_1_0(
            f, {"descr": "<f4", "fortran_order": False, "shape": (full.FRAMES, 76)}
        )
        append_states(f, prefix / "states.npy", data.FRAMES, full.PREFIX_STATES_SHA)
        for i in range(0, len(rows), BLOCK):
            block = work / f"{i // BLOCK:05d}.npy"
            marker = block.with_suffix(".json")
            while not marker.is_file() and time.monotonic() < deadline:
                time.sleep(1)
            receipt = json.loads(marker.read_bytes())
            chunk = rows[i : i + BLOCK]
            if receipt["fingerprint"] != full.digest(full.REVISION + "\n" + full.names_sha(chunk)):
                raise ValueError("Block input identity mismatch")
            start = offset
            for row, info in zip(chunk, receipt["clips"], strict=True):
                n = full.control_frames(row["frames"])
                clips.append(
                    info
                    | {
                        "name": row["name"],
                        "filename": row["motion"],
                        "subset": row["subset"],
                        "source_frames": row["frames"],
                        "resampled_frames": n,
                        "start": offset,
                        "end_inclusive": offset + n - 1,
                    }
                )
                offset += n
            append_states(f, block, offset - start, receipt["digest"])
            if i % (BLOCK * 100) == 0:
                print(f"Appended {len(clips)} clips", flush=True)
    full.check_clips(clips)
    states = np.load(temp, mmap_mode="r", allow_pickle=False)
    if hashlib.sha256(states[: data.FRAMES]).hexdigest() != full.PREFIX_ROWS_SHA:
        raise ValueError("BONES prefix rows changed during assembly")
    print("Checking assembled states", flush=True)
    digest = data.sha(temp)
    temp.replace(store / "states.npy")
    return clips, digest


def extend_taxonomy(groups, clips, library_sha, index_sha):
    """Preserve BONES IDs. Each extra source is a family within its subset."""
    by_subset = {}
    by_source = {}
    for c in clips[data.CLIPS :]:
        subset = c["subset"]
        if subset not in by_subset:
            group = by_subset[subset] = len(groups["groups"])
            groups["groups"].append({"id": group, "package": subset, "category": subset})
        group = by_subset[subset]
        key = (group, c["source_sha256"])
        if key not in by_source:
            family = by_source[key] = len(groups["families"])
            groups["families"].append({"id": family, "group_id": group, "content_name": key[1]})
        groups["clip_family_ids"].append(by_source[key])
        groups["clip_group_ids"].append(group)
    groups.update(
        motion_count=len(clips),
        library_sha256=library_sha,
        metadata_sha256=index_sha,
        motion_names_sha256=full.digest(json.dumps([c["name"] for c in clips], separators=(",", ":"))),
        family_preprocessing="BONES: author content_name without terminal _M. Extras: source motion by subset.",
    )
    return groups


def assemble(store, work, prefix, base, rows, audit, raw, wait_seconds=0):
    groups = checked_json(prefix / full.TAXONOMY, full.PREFIX_GROUPS_SHA)
    clips, states_sha = assemble_states(store, work, prefix, base, rows, wait_seconds)
    extras = clips[data.CLIPS :]
    signatures = {c["qpos_sha256"] for c in extras}
    audit.update(extra_unique_qpos=len(signatures), extra_repeated_qpos=len(extras) - len(signatures))
    audit.update(scan_holdout(raw, signatures))
    index = {
        "revision": full.REVISION,
        "control_fps": 50,
        "prefix_library_sha256": full.PREFIX_SHA,
        "prefix_states_sha256": full.PREFIX_STATES_SHA,
        "train_manifest_sha256": full.TRAIN_SHA,
        "heldout_manifest_sha256": full.HOLDOUT_SHA,
        "g1_binding_sha256": full.BINDING_SHA,
        "suffix_order": list(full.SUBSETS),
        "subsets": full.SUBSETS,
        "ordered_names_sha256": full.NAMES_SHA,
        "suffix_metadata_sha256": full.records_sha(extras),
        "audit": audit,
    }
    save_json(store / "index.json", index)
    index_sha = data.sha(store / "index.json")
    meta = {
        "dataset": full.DATASET,
        "revision": full.REVISION,
        "control_fps": 50,
        "source_fps_by_subset": {"bones_seed": 120, **{s: 30 for s in full.SUBSETS}},
        "motion_count": full.CLIPS,
        "num_frames": full.FRAMES,
        "state_width": 76,
        "dtype": "float32",
        "states_sha256": states_sha,
        "index_sha256": index_sha,
        "names_sha256": full.NAMES_SHA,
        "motions": clips,
    }
    publish = store / "library.pending"
    save_json(publish, meta)
    library_sha = data.sha(publish)
    taxonomy = store / full.TAXONOMY
    taxonomy.parent.mkdir(exist_ok=True)
    save_json(taxonomy, extend_taxonomy(groups, clips, library_sha, index_sha))
    selection = {
        "library": full.SCOPE,
        "revision": full.REVISION,
        "states_sha256": states_sha,
        "index_sha256": index_sha,
        "ordered_names_sha256": full.NAMES_SHA,
        "library_sha256": library_sha,
        "clips": full.CLIPS,
        "frames": full.FRAMES,
        "intervals": full.INTERVALS,
        "taxonomy_sha256": data.sha(taxonomy),
    }
    save_json(store / "selection.json", selection)
    print(
        json.dumps(
            {"selection": selection, "audit": audit, "selection_sha256": data.sha(store / "selection.json")}
        ),
        flush=True,
    )
    full.check_manifests(store, publish.name)
    publish.replace(store / "library.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stage", choices=("convert", "assemble", "all"), default="all")
    parser.add_argument(
        "--wait-seconds",
        type=int,
        default=0,
        help="Maximum time from assembly start to wait for concurrently produced blocks",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be between 1 and 32")
    store = args.store
    store.mkdir(parents=True, exist_ok=True)
    if (store / "library.json").exists():
        parser.error("Choose a new destination. Published motion libraries are immutable.")
    base, rows, audit = inputs(args.raw, args.prefix)
    print(json.dumps(audit), flush=True)
    work = store / ".blocks"
    if args.stage in ("convert", "all"):
        prepare(args.raw, work, rows, args.workers)
    if args.stage in ("assemble", "all"):
        assemble(store, work, args.prefix, base, rows, audit, args.raw, args.wait_seconds)


if __name__ == "__main__":
    main()
