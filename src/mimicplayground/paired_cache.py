"""Create an S0 MotionLib generation from the fully validated Paired-304K shards."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import sha
from .evaluate import save
from .paired_verify import manifest
from .robots import robot

COLUMNS = {"root_p": 3, "root_quat": 4, "q": 29}


def _read(path):
    with path.open() as f:
        return json.load(f)


def _start_key(model, count):
    spec = f"v=2|dt=0.02|robot={model.name}|J={list(model.joints)}|n={count}\n"
    return hashlib.sha256(spec.encode())


def live_key(model, rows, workers):
    """Overlap network metadata lookups. Reduce in manifest order, exactly as S0 v2."""
    if not 1 <= workers <= 32:
        raise ValueError("Choose between 1 and 32 concurrent file lookups")
    fp = _start_key(model, len(rows))

    def token(row):
        st = os.stat(row["path"])
        return f"{row['path']}|{row['format']}|{st.st_size}|{st.st_mtime_ns}|sha256:\n".encode()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(rows), 1024):
            # Bound the number of pending futures, even on large manifests.
            for line in pool.map(token, rows[start : start + 1024]):
                fp.update(line)
    return fp.hexdigest()


def verify_generation(folder, meta):
    """S0 checks sizes on open. Independently read back and check every byte before use."""
    audit = _read(folder / "audit.json")
    if (
        _read(folder / "meta.json") != meta
        or audit["fingerprint"] != meta["fingerprint"]
        or set(audit["sha256"]) != set(COLUMNS)
    ):
        raise ValueError("Unexpected S0 generation metadata")
    for k, width in COLUMNS.items():
        f = folder / f"{k}.f32"
        if f.stat().st_size != 4 * width * meta["num_frames"] or sha(f) != audit["sha256"][k]:
            raise ValueError(f"Paired cache checksum error for {k}")
    return audit


def assemble(verified, cache, model, rows, proof, *, expected=None):
    """Stream a shard at a time, checking the original stat tokens against the live S0 key."""
    tag = proof["train"]
    if not tag["pack"] or tag["batch"] < 1 or proof["train_clips"] != len(rows) or not rows:
        raise ValueError("Expected a completed validation with packed training data")
    fp = _start_key(model, len(rows))
    source_hash = hashlib.sha256()
    data_hashes = {k: hashlib.sha256() for k in COLUMNS}
    lens = []
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=cache) as temp:
        folder = Path(temp) / "ready"
        folder.mkdir()
        with ExitStack() as stack:
            writers = {k: stack.enter_context((folder / f"{k}.f32").open("xb")) for k in COLUMNS}
            for first in range(0, len(rows), tag["batch"]):
                data = verified / f"{first:06d}.npz"
                block = _read(data.with_suffix(".json"))
                entries = rows[first : first + tag["batch"]]
                if (
                    block["token"] != tag
                    or block["first"] != first
                    or len(block["rows"]) != len(entries)
                    or sha(data) != block["sha256"]
                ):
                    raise ValueError(f"Unverified data shard at {first}")
                count = 0
                for row, rec in zip(entries, block["rows"], strict=True):
                    length = int(((row["frames"] - 1) / row["fps"]) / 0.02) + 1
                    if row["format"] != "roto_npz" or rec["frames"] != length or length < 2:
                        raise ValueError("Unexpected resampling or format in paired data")
                    line = f"{row['path']}|roto_npz|{rec['bytes']}|{rec['mtime_ns']}|sha256:\n"
                    fp.update(line.encode())
                    source_hash.update(rec["file_sha256"].encode())
                    count += length
                    lens.append(length)
                with np.load(data, allow_pickle=False) as arrays:
                    for k, width in COLUMNS.items():
                        a = arrays[k]
                        if a.dtype != np.float32 or a.shape != (count, width) or not np.isfinite(a).all():
                            raise ValueError(f"Bad packed values or dimensions for {k}")
                        raw = memoryview(np.ascontiguousarray(a)).cast("B")
                        data_hashes[k].update(raw)
                        writers[k].write(raw)
        key = fp.hexdigest()
        if expected is not None and expected != key:
            raise ValueError("Source files or S0 fingerprint changed since validation")
        if sum(lens) != proof["packed_frames"] or source_hash.hexdigest() != proof["training_files_sha256"]:
            raise ValueError("Validated files or frame count changed")
        meta = {
            "version": 2,
            "fingerprint": key,
            "num_frames": sum(lens),
            "num_joints": COLUMNS["q"],
            "lens": lens,
            "names": [r.get("name", Path(r["path"]).stem) for r in rows],
            "subsets": [r["subset"] for r in rows],
        }
        save(folder / "meta.json", meta)
        save(
            folder / "audit.json",
            {
                "protocol": model.protocol,
                "num_frames": sum(lens),
                "num_clips": len(rows),
                "fingerprint": key,
                "train": tag,
                "source_sha256": source_hash.hexdigest(),
                "sha256": {k: h.hexdigest() for k, h in data_hashes.items()},
            },
        )
        verify_generation(folder, meta)
        dest = cache / key[:16]
        if dest.exists():
            if _read(dest / "audit.json") != _read(folder / "audit.json"):
                raise ValueError("An incompatible cache already exists")
            verify_generation(dest, meta)
        else:
            folder.rename(dest)
    return meta


def build(index, verified, cache, model, *, stat_workers=1):
    from s0_train.engines.partymimic import motion

    rows, manifest_sha = manifest(index, model, "train")
    proof = _read(verified / "verification.json")
    tag = proof["train"]
    if (
        proof["protocol"] != model.protocol
        or proof["overlap"]
        or tag["manifest"] != manifest_sha
        or tag["spec"] != model.spec_sha256
        or tag["resampler"] != sha(motion.__file__)
        or motion.CACHE_VERSION != 2
        or motion.CONTROL_DT != 0.02
    ):
        raise ValueError("Paired verification or S0 runtime mismatch")
    entries = motion.parse_manifest(index / model.alias / "train.json", split="train")
    for row, entry in zip(rows, entries, strict=True):
        if (
            any(row[k] != entry[k] for k in ("path", "format", "subset"))
            or entry.get("sha256")
            or entry["weight"] != 1.0
        ):
            raise ValueError("Engine resolved a different trajectory, format or weighting")
        row["name"] = entry["name"]
    del entries
    if stat_workers == 1:
        expected = motion._cache_fingerprint(
            [r["path"] for r in rows], [r["format"] for r in rows], model.name, model.joints
        )
    else:
        expected = live_key(model, rows, stat_workers)
    meta = assemble(verified / "train", cache, model, rows, proof, expected=expected)
    found = motion._resolve_existing_cache_gen(cache, expected)
    if found is None or found[1] != meta:
        raise ValueError("Engine could not open the verified cache")
    return _read(found[0] / "audit.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True, type=Path)
    p.add_argument("--robot", required=True)
    p.add_argument("--verified", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--stat-workers", type=int, default=1, help="Parallel path checks on network storage")
    a = p.parse_args()
    result = build(a.index, a.verified, a.cache, robot(a.robot), stat_workers=a.stat_workers)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
