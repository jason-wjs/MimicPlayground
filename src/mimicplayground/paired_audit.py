"""Reconcile the three private Paired-304K audits and release counts and durations only."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .evaluate import save
from .paired import COUNTS, HELDOUT, HELDOUT_SHA, TRAIN_SHA, _recording
from .paired_goals import load
from .paired_verify import manifest
from .robots import ROBOTS


def timing(values, g1):
    """Use frame intervals for elapsed time. Include the last pose only in storage counts."""
    if values.shape != g1.shape or values.ndim != 1 or not len(values) or min(values.min(), g1.min()) < 1:
        raise ValueError("Expected aligned, positive control lengths")
    steps = int(values.sum())
    ratios = values / g1
    return {
        "steps": steps,
        "hours": steps / (50 * 3600),
        "same_steps_as_g1": int((values == g1).sum()),
        "relative_to_g1": steps / int(g1.sum()),
        "median_clip_ratio": float(np.median(ratios)),
        "p10_clip_ratio": float(np.percentile(ratios, 10)),
        "p90_clip_ratio": float(np.percentile(ratios, 90)),
    }


def unique_ids(signatures):
    """Count a duplicated interval once only when all three projected poses are identical."""
    if set(signatures) != {r.alias for r in ROBOTS}:
        raise ValueError("All Paired robots are required")
    first = {}
    for i, key in enumerate(zip(*signatures.values(), strict=True)):
        first.setdefault(key, i)
    return list(first.values())


def poses(verified, r, proof, split, checksum, steps):
    tag = proof[split]
    pack = split == "train"
    if (
        tag["spec"] != r.spec_sha256
        or tag["manifest"] != checksum
        or tag["batch"] < 1
        or tag["pack"] is not pack
    ):
        raise ValueError("Inconsistent verification protocol")
    digests = []
    files = hashlib.sha256()
    for start in range(0, len(steps), tag["batch"]):
        part = json.loads((verified / split / f"{start:06d}.json").read_bytes())
        if part["first"] != start or part["token"] != tag:
            raise ValueError("Changed Paired validation shard")
        for item, n in zip(part["rows"], steps[start : start + tag["batch"]], strict=True):
            if (
                not all(re.fullmatch("[0-9a-f]{64}", item[k]) for k in ("pose_sha256", "file_sha256"))
                or not math.isfinite(item["quat_norm_error"])
                or (pack and item["frames"] != n + 1)
            ):
                raise ValueError("Unexpected pose, file digest or packed length")
            digests.append(item["pose_sha256"])
            files.update(item["file_sha256"].encode())
    key = "training_files_sha256" if pack else "heldout_files_sha256"
    if len(set(digests)) != proof["unique_" + split] or files.hexdigest() != proof[key]:
        raise ValueError("Changed duplicate counts or source data")
    return digests


def summarize(work):
    index = work / "paired"
    source = json.loads((index / "audit.json").read_bytes())
    if (
        source["version"] != "paired304k-v1"
        or source["selection_sha256"] != TRAIN_SHA
        or source["heldout_sha256"] != HELDOUT_SHA
        or source["excluded_seen_bones"] != 105
        or source["excluded_seen_bones_sources"] != 101
    ):
        raise ValueError("Unexpected training or held-out selection")
    result = {
        "version": "paired304k-v1",
        "selection_sha256": TRAIN_SHA,
        "heldout_sha256": HELDOUT_SHA,
        "excluded_seen_bones": 105,
        "excluded_seen_bones_sources": 101,
        "control_hz": 50,
        "robots": {},
    }
    train_hashes, seen = {}, set()
    for split, counts in (("train", COUNTS), ("heldout", HELDOUT)):
        sizes, hashes = {}, {}
        for r in ROBOTS:
            folder = work / f"{r.alias}-verified"
            proof = json.loads((folder / "verification.json").read_bytes())
            rows, checksum = manifest(index, r, split)
            if (
                proof["protocol"] != r.protocol
                or proof[split + "_clips"] != len(rows)
                or proof["overlap"]
                or Counter(row["subset"] for row in rows) != counts
                or any(row["fps"] != 30 or row["frames"] < 2 for row in rows)
            ):
                raise ValueError("Mismatched robot, split or coverage")
            steps = np.array([int(((c["frames"] - 1) / c["fps"]) / 0.02) for c in rows])
            check = source["robots"][r.alias][split]
            if (
                check["clips"] != len(rows)
                or check["frames_30hz"] != sum(c["frames"] for c in rows)
                or check["control_steps_50hz"] != steps.sum()
            ):
                raise ValueError("Inconsistent aggregate lengths")
            sizes[r.alias] = steps
            hashes[r.alias] = poses(folder, r, proof, split, checksum, steps)
            if split == "train":
                if proof["packed_frames"] != int(steps.sum()) + len(rows):
                    raise ValueError("Unexpected training frame count")
                train_hashes[r.alias] = set(hashes[r.alias])
            else:
                goals, _, offsets, _ = load(work / f"{r.alias}-goals", r)
                if (
                    goals["manifest_sha256"] != checksum
                    or goals["raw_sha256"] != proof["heldout_files_sha256"]
                    or not np.array_equal(np.diff(offsets), steps + 1)
                    or train_hashes[r.alias].intersection(hashes[r.alias])
                ):
                    raise ValueError("Held-out motion leak or inconsistent FK references")
            record = result["robots"].setdefault(
                r.alias, {"robot": r.name, "protocol": r.protocol, "closed_chain": r.closed_chain}
            )
            record[split] = {
                "clips": len(rows),
                "distinct_poses": proof["unique_" + split],
                "frames_30hz": check["frames_30hz"],
                "frames_50hz": int(steps.sum()) + len(rows),
            }
            if r.alias == "g1":
                sources = [(c["subset"], c["source_motion"]) for c in rows]
                recordings = {_recording(s) for s in sources}
                if seen.intersection(recordings):
                    raise ValueError("A training recording occurs in the held-out set")
                seen.update(recordings)
                subsets = np.asarray([c["subset"] for c in rows])
                result[split] = {"subsets": counts, "clips": len(rows), "recordings": len(recordings)}
            del rows
        result[split]["distinct_joint_trajectories"] = len(unique_ids(hashes))
        for alias, lengths in sizes.items():
            summary = result["robots"][alias][split]
            summary.update(timing(lengths, sizes["g1"]))
            summary["subsets"] = {k: timing(lengths[subsets == k], sizes["g1"][subsets == k]) for k in counts}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    summary = summarize(a.work)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(a.out, summary)
    print(json.dumps({k: summary[k] for k in ("train", "heldout")}, indent=2))


if __name__ == "__main__":
    main()
