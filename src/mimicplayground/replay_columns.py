"""One checked copy of each final policy's measurements for an offline report."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from operator import itemgetter

import numpy as np

from . import boards, pair_decisions
from .catalog import for_scope
from .compare import comparable, read, regression
from .nominations import selection_digest
from .replay_queue import capacity, limits
from .sim import PROFILES

PERCENTILES = ("mpjpe_mm", "end_effector_mm", "joint_mae_deg", "root_xy_cm")
MEASURES = tuple(sorted({"progress", *PERCENTILES, *pair_decisions.FIELDS}))
TYPES = [("failed", np.bool_), ("steps", np.int64), *((k, np.float64) for k in MEASURES)]
KEYS = [k for k, _ in TYPES]


def pack(rows):
    """The ordinary verifier already checked all IDs, flags, contact counts and metrics."""
    get = itemgetter(*KEYS)
    columns = {}
    expected = set(KEYS) | {"contact_pairs"}

    def ordered(profile):
        for i in range(len(rows)):
            trial = rows[i][profile]
            if trial.keys() != expected:
                raise ValueError("Unknown replay fields. Use the standard report reader.")
            yield get(trial)

    for profile in PROFILES:
        raw = np.fromiter(ordered(profile), dtype=TYPES, count=len(rows))
        fields = {k: raw[k].copy() for k in KEYS}
        if any(not np.isfinite(fields[k]).all() for k in MEASURES if k != "foot_slide_cm_s"):
            raise ValueError("Missing metric in a final replay")
        columns[profile] = fields
    return columns


def _means(fields, common, contact):
    # As in compare.paired, only foot slide requires contact from both sides.
    result = {"failed": 0, "success": 1.0, "steps": int(fields["steps"][common].sum())}
    for k in MEASURES:
        slide = k == "foot_slide_cm_s"
        values = fields[k][contact if slide else common]
        result[k] = float(values.mean()) if len(values) else None
        if slide:
            result["contact_clips"] = len(values)
        if k in PERCENTILES:
            result[f"p95_{k}"] = float(np.percentile(values, 95))
    return result


def paired(a, b):
    left, right = a["failed"], b["failed"]
    common = ~left & ~right
    contact = common & np.isfinite(a["foot_slide_cm_s"]) & np.isfinite(b["foot_slide_cm_s"])
    return {
        "common_success": int(common.sum()),
        "common_failed": np.flatnonzero(left & right).tolist(),
        "recovered": np.flatnonzero(left & ~right).tolist(),
        "lost": np.flatnonzero(~left & right).tolist(),
        "paired": {"baseline": _means(a, common, contact), "candidate": _means(b, common, contact)}
        if common.any()
        else {},
    }


def _stamp(path):
    base = path.parent
    root = base.parents[1]
    inputs = (
        root / "run.json",
        root / "checkpoints.json",
        root / "weights" / base.name,
        base / "policy.onnx",
        base / "policy.check.npz",
        base / "export.json",
        path / "summary.json",
        path / "clips.jsonl",
    )
    return tuple(
        (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns) for s in (p.stat() for p in inputs)
    )


@dataclass
class Final:
    summary: dict
    profiles: dict
    stamps: tuple

    def check(self, path):
        if _stamp(path) != self.stamps:
            raise ValueError("A final replay or its inputs changed during the report")
        return self.summary

    def match_first(self, first):
        if self.summary.get("ids_sha256") != selection_digest(range(len(first))):
            raise ValueError("First and last policies used a different selection")
        nominal = self.profiles["nominal"]
        steps = nominal["steps"]
        planned = first[:, 0]
        if (
            (steps > planned).any()
            or ((steps != planned) & ~nominal["failed"]).any()
            or not np.array_equal(nominal["progress"], steps / planned)
        ):
            raise ValueError("Invalid replay outcome")


def compare(a, b):
    n = a.summary["count"]
    comparable(a.summary, b.summary, n == b.summary["count"])
    profiles = {p: paired(a.profiles[p], b.profiles[p]) for p in PROFILES}
    return {"count": n, "profiles": profiles, "regressions": regression(profiles, n)}


def _load(root):
    info = read(root / "run.json")
    ck = boards.checkpoint_ledger(root, info["budget_s"])[-1]
    path = root / "eval" / ck["file"] / "final"
    before = _stamp(path)
    if read(root / "run.json") != info or boards.checkpoint_ledger(root, info["budget_s"])[-1] != ck:
        raise ValueError("Training record changed before opening a replay")
    summary, rows = boards.replay_evidence(path.parent, "final", ck, info)
    final = Final(summary, pack(rows), before)
    final.check(path)
    return path, final


def prepare(roots, readers):
    """Read completed G1 policies with a memory allowance for the raw dictionaries and retained columns."""
    if type(readers) is not int or readers < 1 or not roots or len(set(roots)) != len(roots):
        raise ValueError("Expected distinct runs and a positive number of final readers")
    counts = [for_scope(read(root / "run.json")["scope"]).clips for root in roots]
    # Allow two copies of the reduced columns while transferring to the parent,
    # plus 16 KiB per clip for parsed JSON, validation and temporary arrays.
    retained = sum(counts) * np.dtype(TYPES).itemsize * len(PROFILES)
    workers = capacity(
        limits(),
        workers=min(readers, len(roots)),
        reserve_cpus=1,
        reserve_mib=2048 + (2 * retained + 2**20 - 1) // 2**20,
        worker_mib=256 + (max(counts) + 63) // 64,
    )
    if workers == 1:
        return dict(map(_load, roots))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        return dict(pool.map(_load, roots))
