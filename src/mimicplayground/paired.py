"""Build a private Paired-304K index from source recording intervals, before resampling."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import V003_META_SHA, sha
from .evaluate import save
from .robots import ROBOTS

SOURCES = {"bones_seed", "motion_decode", "100style"}
COUNTS = {"bones_seed": 126803, "motion_decode": 173266, "100style": 3720}
HELDOUT = {"motion_decode": 247, "100style": 49}
TRAIN_SHA = "e9dc7580455b64161f29fb5c667ca9da53162593d215eee11c4ad476c93afc68"
HELDOUT_SHA = "0de70974864b7e896b9e0c1c2e0ec6ab065446a5c98392c2cf814d61bb2e54b7"
INPUTS = {
    "g1": (
        "train_manifest_s2_v6_super_plus.json",
        322329,
        "e7c22052e781174142b6f265655505368687acef5ab37e86b46d350d140e1c70",
        "61c451c532b2e0e98bc585140a11a30f4f49cc2801928e3055eb1abeec4439ba",
    ),
    "h2": (
        "train_manifest_s2_v4.json",
        313660,
        "fcf1f437ce8e21bd7a2160c9c99707740af85f39c57bde06a8821c7a77964c83",
        "6f5276947154bf7ba3b23cd2a8b1e2080cbeebe3b5646dd6b868e878043c3b79",
    ),
    "a3": (
        "train_manifest_s2_v4.json",
        323608,
        "522a5e959ca007b6cd01ee40796a78db9f8c881171f4755687fd9dbf28b78d65",
        "529bfae6adac432e3694f19aeaf11014ea1a1ff726e9e9c2e64bb5a033007888",
    ),
}


def digest_keys(keys):
    return hashlib.sha256(
        "\n".join(json.dumps(k, separators=(",", ":"), ensure_ascii=False) for k in sorted(keys)).encode()
    ).hexdigest()


def index(clips, records, binding, *, audit=None):
    lookup = {}
    for c in clips:
        if c["subset"] not in SOURCES:
            continue
        if c["motion"] in lookup or c["fps"] != 30 or c["format"] != "roto_npz" or c["frames"] < 2:
            raise ValueError("Duplicate path or unsupported trajectory format")
        lookup[c["motion"]] = c
    seen = {}
    result = {}
    for rec in records:
        name = rec.get("rel_path")
        c = lookup.get(name)
        if c is None:
            continue
        start, end = rec["src_frame_start"], rec["src_frame_end"]
        if (
            rec["binding_sha256"] != binding
            or rec["subset"] != c["subset"]
            or rec["source_motion"] != c["source_motion"]
            or type(start) is not int
            or type(end) is not int
            or not 0 <= start < end
        ):
            raise ValueError("Source, interval or binding differs from the retarget manifest")
        key = (c["subset"], c["source_motion"], start, end)
        if key in result and result[key]["motion"] != name or name in seen and seen[name] != key:
            raise ValueError("Ambiguous source interval")
        seen[name] = key
        # A failed retry does not supersede a complete output for the same interval.
        # Every selected path must still have an independently verified success.
        if rec["status"] == "error" and rec.get("frames") is None:
            if audit is not None:
                audit["failed_retries"] += 1
            continue
        if rec["status"] != "ok" or rec["frames"] != c["frames"]:
            raise ValueError("Incomplete retargeted trajectory")
        if audit is not None and key in result:
            audit["repeated_successes"] += 1
        result[key] = c
    if len(result) != len(lookup):
        raise ValueError(f"Missing interval metadata for {len(lookup) - len(result)} clips")
    return result


def intersect(mappings, *, excluded=None):
    shared = set.intersection(*(set(m) for m in mappings))
    if excluded and any(k[:2] in excluded for k in shared):
        raise ValueError("Train and evaluation sources overlap")
    return sorted(shared)


def _recording(key):
    label = Path(key[1])
    if key[0] == "motion_decode":
        return key[0], label.stem.split("__seg", 1)[0]
    if key[0] == "100style":
        return key[0], re.sub(r"__\d+_\d+$", "", label.parent.name)
    return key[:2]


def _read(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Unexpected {path.name} checksum")
    with path.open() as f:
        return json.load(f)


def _records(directory):
    for i in range(10):
        with (directory / f"summary_shard_{i:03}_of_010.jsonl").open() as f:
            for line in f:
                yield json.loads(line)


def sources(directory, robot, audit):
    filename, count, train_sha, eval_sha = INPUTS[robot.alias]
    train = _read(directory / filename, train_sha)["clips"]
    held = _read(directory / "heldout_manifest_full.json", eval_sha)["clips"]
    held_paths = {c["motion"] for c in held}
    all_rows = index(train + held, _records(directory), robot.binding_sha256, audit=audit)
    selected = {k: v for k, v in all_rows.items() if v["motion"] not in held_paths}
    reserved = {k: v for k, v in all_rows.items() if v["motion"] in held_paths}
    if len(selected) != count or len(reserved) != 401:
        raise ValueError(f"Unexpected {robot.alias} training or evaluation size")
    return selected, reserved


def save_manifest(path, robot, root, keys, mapping, split):
    """The public return value contains no motion, source, filename or host identifiers."""
    root = root.resolve()
    selected = []
    for k in keys:
        c = mapping[k]
        rel = Path(c["motion"])
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise ValueError("Unsafe relative motion path")
        selected.append({**c, "path": str(root / rel), "src_frame_start": k[2], "src_frame_end": k[3]})
    digest = digest_keys(keys)
    doc = {
        "version": 1,
        "robot": robot.name,
        "split": split,
        "protocol": robot.protocol,
        "data_root": str(root),
        "selection_sha256": digest,
        "clips": selected,
    }
    with path.open("x") as f:
        json.dump(doc, f, separators=(",", ":"), allow_nan=False)
    return {
        "selection_sha256": digest,
        "clips": len(keys),
        "manifest_sha256": sha(path),
        "frames_30hz": sum(c["frames"] for c in selected),
        "control_steps_50hz": sum(int(((c["frames"] - 1) / c["fps"]) / 0.02) for c in selected),
    }


def exclude_seen_bones(held, bones):
    from .data import library

    meta, _ = library(bones, verify=False)
    if meta.get("metadata_sha256") != V003_META_SHA:
        raise ValueError("The leakage audit requires the pinned local-v003 names")
    names = {(Path(c["filename"]).parent.name, Path(c["filename"]).stem) for c in meta["motions"]}
    banned = [
        k
        for k in held
        if k[0] == "bones_seed"
        and (Path(k[1]).parent.name, Path(k[1]).name.removesuffix(".motion.npz")) in names
    ]
    if len(banned) != 105 or len({k[1] for k in banned}) != 101:
        raise ValueError("Unexpected BONES training overlap")
    return sorted(set(held) - set(banned))


def build(root, bones, assets, out):
    if out.exists():
        raise FileExistsError(out)
    train, held = [], []
    duplicates = {r.alias: Counter() for r in ROBOTS}
    for robot in ROBOTS:
        robot.verify(assets)
        a, b = sources(root / robot.name, robot, duplicates[robot.alias])
        train.append(a)
        held.append(b)
        print(f"{robot.name} {len(a)} training clips, {len(b)} reserved", flush=True)
    keys = intersect(train)
    training_sources = {k[:2] for m in train for k in m}
    held_keys = exclude_seen_bones(intersect(held, excluded=training_sources), bones)
    if (
        Counter(k[0] for k in keys) != COUNTS
        or digest_keys(keys) != TRAIN_SHA
        or Counter(k[0] for k in held_keys) != HELDOUT
        or digest_keys(held_keys) != HELDOUT_SHA
    ):
        raise ValueError("Unexpected shared training or held-out selection")
    reserved = {_recording(k) for k in held_keys}
    if any(_recording(k) in reserved for m in train for k in m if k[0] != "bones_seed"):
        raise ValueError("Training recording overlaps the reserved set")
    out.parent.mkdir(parents=True, exist_ok=True)
    audit = {
        "version": "paired304k-v1",
        "train": COUNTS,
        "heldout": HELDOUT,
        "training_sources": len({k[:2] for k in keys}),
        "heldout_recordings": len(reserved),
        "excluded_seen_bones": 105,
        "excluded_seen_bones_sources": 101,
        "selection_sha256": digest_keys(keys),
        "heldout_sha256": digest_keys(held_keys),
        "robots": {},
    }
    with TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / "data"
        dest.mkdir()
        for robot, m, n in zip(ROBOTS, train, held, strict=True):
            d = dest / robot.alias
            d.mkdir()
            source = root / robot.name
            audit["robots"][robot.alias] = {
                "source_clips": len(m),
                "duplicate_records": dict(duplicates[robot.alias]),
                "spec_sha256": robot.spec_sha256,
                "binding_sha256": robot.binding_sha256,
                "train": save_manifest(d / "train.json", robot, source, keys, m, "train"),
                "heldout": save_manifest(d / "heldout.json", robot, source, held_keys, n, "eval"),
            }
        save(dest / "audit.json", audit)
        dest.rename(out)
    return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "bones", "assets", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(build(args.root, args.bones, args.assets, args.out), indent=2))


if __name__ == "__main__":
    main()
