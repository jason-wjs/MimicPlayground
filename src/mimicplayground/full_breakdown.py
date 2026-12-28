"""Private replay diagnostics by data source, with separate source and trajectory weights."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import compare, full
from . import full_heldout as held
from .evaluate import SIZES, aggregate
from .sim import PROFILES

METRICS = ("success", "mpjpe_mm", "root_xy_cm", "joint_mae_deg")


def group_mean(ids, rows, profile, key):
    """Average repeated clips within each key, then give each observed key equal weight."""
    groups = {}
    inverse = np.fromiter((groups.setdefault(key(i), len(groups)) for i in ids), dtype=np.int64)
    counts = np.bincount(inverse)
    out = {"groups": len(groups), "clips": len(ids)}
    for metric in METRICS:
        if metric == "success":
            values = (not rows[i][profile]["failed"] for i in ids)
        else:
            values = (rows[i][profile][metric] for i in ids)
        sums = np.bincount(inverse, weights=np.fromiter(values, dtype=np.float64))
        out[metric] = float((sums / counts).mean())
    return out


def summarize(motions, rows, profile):
    """All means include failed clips up to their terminal step, as in the shared evaluator."""
    subsets = defaultdict(list)
    extra = []
    for i in sorted(rows):
        clip = motions[i]
        subset = clip.get("subset", "bones_seed")
        subsets[subset].append(i)
        if subset in full.SUBSETS:
            extra.append(i)
    results = {
        subset: {"clips": len(ids), **aggregate([rows[i][profile] for i in ids])}
        for subset, ids in subsets.items()
    }
    out = {
        "by_subset": results,
        "observed_subset_macro": group_mean(
            list(rows), rows, profile, lambda i: motions[i].get("subset", "bones_seed")
        ),
    }
    if extra:
        for group, field in (
            ("extension_source_macro", "source_sha256"),
            ("extension_qpos_macro", "qpos_sha256"),
        ):
            out[group] = group_mean(extra, rows, profile, lambda i, field=field: motions[i][field])
    return out


def heldout_rows(folder, summary, ids):
    """Validate held-out evidence locally. It deliberately has no leaderboard scope."""
    rows = {}
    with (folder / "clips.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            i = row.pop("id")
            if type(i) is not int or i in rows or set(row) != set(summary["profiles"]):
                raise ValueError("Bad held-out replay IDs or profiles")
            for m in row.values():
                if (
                    type(m["failed"]) is not bool
                    or type(m["steps"]) is not int
                    or m["steps"] < 1
                    or not 0 < m["progress"] <= 1
                    or not m["failed"]
                    and m["progress"] != 1
                    or not 0 <= m["saturation"] <= 1
                    or type(m["contact_pairs"]) is not int
                    or m["contact_pairs"] < 0
                    or (m["contact_pairs"] == 0) != (m["foot_slide_cm_s"] is None)
                    or any(v is not None and not math.isfinite(v) for v in m.values())
                ):
                    raise ValueError("Bad held-out replay measurements")
            rows[i] = row
    if set(rows) != set(ids) or summary["count"] != len(rows):
        raise ValueError("Incomplete held-out replay")
    for p, reported in summary["profiles"].items():
        actual = aggregate([rows[i][p] for i in sorted(rows)])
        if actual != reported:
            raise ValueError("Held-out aggregate does not match the recorded clips")
    return rows


def evidence(store, folder):
    store, folder = Path(store), Path(folder)
    summary = compare.read(folder / "summary.json")
    if summary["protocol"] == held.PROTOCOL:
        meta, _, _, unique = held.library(store)
        split = summary["split"]
        if split not in ("all296", "unique290"):
            raise ValueError("Unrecognized held-out split")
        ids = unique if split == "unique290" else np.arange(held.CLIPS, dtype="<i8")
        required = {
            "states": held.STATES_SHA,
            "selection_sha256": held.SELECTION_SHA,
            "revision": held.REVISION,
            "fixture_sha256": held.FIXTURE_SHA,
            "training_index_sha256": full.INDEX_SHA,
            "scope": held.SCOPE,
            "init": "p_init",
        }
        rows = heldout_rows(folder, summary, ids)
    else:
        summary, rows = compare.replay(folder)
        meta, _ = full.library(store, verify=False)
        required = {
            "states": full.STATES_SHA,
            "protocol": full.PROTOCOL,
            "revision": full.REVISION,
            "fixture_sha256": full.FIXTURE_SHA,
            "index_sha256": full.INDEX_SHA,
            "names_sha256": full.NAMES_SHA,
        }
        split = summary["split"]
        with np.load(store / "evaluation.npz", allow_pickle=False) as fixture:
            if split == "full":
                ids = np.arange(full.CLIPS, dtype="<i8")
            elif split in SIZES:
                ids = fixture["ids"][: SIZES[split]]
            elif split == "changed":
                ids = fixture["changed"]
            elif split == "tail":
                ids = np.array(sorted(rows), dtype="<i8")
            else:
                raise ValueError("Unrecognized Full-323K split")
    required["ids_sha256"] = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
    if any(summary.get(k) != v for k, v in required.items()) or set(rows) != set(ids.tolist()):
        raise ValueError("Replay does not match this motion selection")
    if not summary["profiles"] or not set(summary["profiles"]) <= set(PROFILES):
        raise ValueError("Expected known measured profiles")
    for i, measures in rows.items():
        valid = meta["motions"][i]["resampled_frames"] - 1
        if any(m["progress"] != m["steps"] / valid for m in measures.values()):
            raise ValueError("Replay steps do not match the clip length")
    return summary, meta["motions"], rows


def breakdown(store, folder):
    summary, motions, rows = evidence(store, folder)
    return {
        **{
            k: summary[k]
            for k in ("protocol", "split", "policy_sha256", "states", "ids_sha256", "count", "init")
        },
        "diagnostic_only": True,
        "profiles": {p: summarize(motions, rows, p) for p in summary["profiles"]},
    }


def paired_coverage(a, b, profile):
    """Keep the standard paired success and contact sets. Suppress private clip IDs."""
    result = compare.paired(a, b, profile)
    for key in ("common_failed", "recovered", "lost"):
        result[key] = len(result[key])
    return result


def paired_heldout(store, baseline, candidate):
    """Compare the same held-out IDs with the same simulator and initialization."""
    lhs, motions, a = evidence(store, baseline)
    rhs, _, b = evidence(store, candidate)
    keys = (*compare.IDENTITY, "scope", "split", "ids_sha256", "selection_sha256")
    if (
        lhs["protocol"] != held.PROTOCOL
        or any(lhs[k] != rhs[k] for k in keys)
        or a.keys() != b.keys()
        or lhs["profiles"].keys() != rhs["profiles"].keys()
    ):
        raise ValueError("Paired held-out diagnostics require identical splits, profiles and simulator")
    subsets = defaultdict(list)
    for i in sorted(a):
        subsets[motions[i]["subset"]].append(i)
    profiles = {}
    for p in lhs["profiles"]:
        result = paired_coverage(a, b, p)
        result["by_subset"] = {
            k: paired_coverage({i: a[i] for i in ids}, {i: b[i] for i in ids}, p)
            for k, ids in subsets.items()
        }
        common = [i for i in sorted(a) if not a[i][p]["failed"] and not b[i][p]["failed"]]
        if common:
            for group, field in (
                ("paired_source_macro", "source_sha256"),
                ("paired_qpos_macro", "qpos_sha256"),
            ):
                result[group] = {
                    name: group_mean(common, rows, p, lambda i, field=field: motions[i][field])
                    for name, rows in (("baseline", a), ("candidate", b))
                }
        profiles[p] = result
    return {
        **{k: lhs[k] for k in (*keys, "count")},
        "diagnostic_only": True,
        "baseline_sha256": lhs["policy_sha256"],
        "candidate_sha256": rhs["policy_sha256"],
        "profiles": profiles,
    }
