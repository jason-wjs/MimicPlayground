"""Compare nominal tracking on the BONES prefix across two training libraries."""

from collections import Counter

import numpy as np

from . import final_pairs, full, shared_errors
from .catalog import BONES
from .method_pairs import ERRORS


def _policies(ranked, methods, env):
    keys = [(BONES.scope, method, "official", seed) for method in methods for seed in (1, 2, 3)]
    policies, digest, setups = final_pairs.resolve(ranked or {}, keys)
    expected = full.manifest_fields(BONES) | {k: env[k] for k in ("xml_sha256", "mujoco", "ort")}
    if any(setup[k] != v for setup in setups for k, v in expected.items()):
        raise ValueError("Expected the original BONES block and the same replay runtime")
    exports = {source["policy_sha256"] for _, _, source in policies}
    if len(exports) != 9 or any(exports.intersection(group) for group in env["policies"]):
        raise ValueError("Expected eighteen distinct Official policies")
    return policies, digest


def collect(bones, methods, env, matrix, lengths, values):
    """Read one BONES replay at a time. The other nine are already in memory."""
    ranked, paths = bones
    policies, digest = _policies(ranked, methods, env)
    n = BONES.clips
    if len(paths) != 9 or (matrix[:n, 0] != 0).any() or (matrix[n:, 0] == 0).any():
        raise ValueError("Expected nine BONES replays matching the complete Full prefix")
    old = np.empty_like(values[:n])
    masks = np.zeros((n, 2), dtype=np.uint16)
    for i, (path, policy) in enumerate(zip(paths, policies, strict=True)):
        [(sample, failed)] = final_pairs.measure([path], [policy], planned=lengths[:n])
        old[:, i] = sample["nominal"]
        masks[:, 0] |= failed["nominal"].astype(np.uint16) << i
        masks[:, 1] |= (matrix[:n, 2 + i] >= 0).astype(np.uint16) << i
    complete = (masks == 0).all(axis=1)
    full_only = (masks[:, 0] != 0) & (masks[:, 1] == 0)
    patterns, counts = np.unique(masks, axis=0, return_counts=True)
    return {
        "bones_sha256": digest,
        "failures": [[*p, n] for p, n in zip(patterns.tolist(), counts.tolist(), strict=True)],
        "common": {
            "bones": shared_errors.means(old[complete]),
            "full": shared_errors.means(values[:n][complete]),
        },
        "bones_other": shared_errors.means(old[~complete]),
        "full_only": shared_errors.means(values[:n][full_only]),
    }


def _counts(rows, full_hist, policies):
    """Check both margins before deriving losses, recoveries and repeated failures."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing BONES failure counts")
    expected = Counter()
    for _, *intervals, n in full_hist:
        expected[sum(1 << i for i, t in enumerate(intervals) if t >= 0)] += n
    observed = Counter()
    bins = np.zeros((9, 2, 2), dtype=np.int64)
    previous = (-1, -1)
    common = 0
    for row in rows:
        if not isinstance(row, list) or len(row) != 3 or any(type(x) is not int for x in row):
            raise ValueError("Expected two failure masks and a count")
        a, b, n = row
        if not (0 <= a < 512 and 0 <= b < 512 and 0 < n <= BONES.clips and previous < (a, b)):
            raise ValueError("Invalid or duplicate failure masks")
        previous = a, b
        observed[b] += n
        if a == b == 0:
            common = n
        for j in range(9):
            bins[j, a >> j & 1, b >> j & 1] += n
    if observed != expected or sum(observed.values()) != BONES.clips:
        raise ValueError("Failure patterns differ from the Full-323K prefix")
    if bins[:, 1].sum(axis=1).tolist() != [r["failed"] for _, r, _ in policies]:
        raise ValueError("Failure totals differ from the BONES results")
    for j, (_, row, _) in enumerate(policies):
        if "library_pair" in row:
            profile = row["library_pair"]["profiles"]["nominal"]
            if (profile["lost"], profile["recovered"]) != (bins[j, 0, 1], bins[j, 1, 0]):
                raise ValueError("Outcome changes differ from the ranked library pair")
    return {
        "clips": BONES.clips,
        "common_clips": common,
        "lost": bins[:, 0, 1].tolist(),
        "recovered": bins[:, 1, 0].tolist(),
        "both_failed": bins[:, 1, 1].tolist(),
    }


def checked(info, methods, ranked, env, full_view):
    policies, digest = _policies(ranked, methods, env)
    if (
        not isinstance(info, dict)
        or info.keys() != {"bones_sha256", "failures", "common", "bones_other", "full_only"}
        or info["bones_sha256"] != digest
        or not isinstance(info["common"], dict)
        or info["common"].keys() != {"bones", "full"}
    ):
        raise ValueError("Missing or incompatible BONES comparison")
    counts = _counts(info["failures"], env["sources"]["bones_seed"], policies)
    n = counts["common_clips"]
    all_bones = {k: [row[k] for _, row, _ in policies] for k in ERRORS}
    # The entire BONES ranking and the nine-way Full success set are independently verified.
    for key, total, means, rest in (
        ("bones", BONES.clips, all_bones, "bones_other"),
        ("full", full_view["common_clips"], full_view["common"], "full_only"),
    ):
        shared = shared_errors.checked_array(info["common"][key], n)
        other = shared_errors.checked_array(info[rest], total - n)
        expected = shared_errors.checked_array(means, total)
        if not np.allclose(n * shared + (total - n) * other, total * expected, rtol=1e-10, atol=1e-12):
            raise ValueError("Shared errors contradict the original policy measurements")
    return counts | {
        "seconds": [row["seconds"] for _, row, _ in policies],
        "common": info["common"] if n else None,
        "all": {"bones": all_bones, "full": full_view["all"]},
    }
