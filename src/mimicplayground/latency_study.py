"""Compare two pinned CPU measurements of the same policies, independently of the leaderboard."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .adapter import identify
from .boards import evidence
from .catalog import for_scope
from .compare import IDENTITY, RULES, read
from .data import sha
from .diagnostics import ledger
from .evaluate import SIZES, selection
from .score import verified_digest


@dataclass(frozen=True)
class ReleaseTiming:
    folder: Path
    repeat: Path
    latency: dict
    proof: dict

    def verify(self, row):
        if (
            self.latency["samples"] != row["latency_samples"]
            or self.latency["p99_ms"] != row["p99_ms"]
            or row["p99_ms"] != self.proof["p99_ms"][0]
            or any(
                sha(p / "latency/latency_ms.npy") != self.proof["trace_sha256"][i]
                or sha(p / "latency/isolation.json") != self.proof["guard_sha256"][i]
                for i, p in enumerate((self.folder, self.repeat))
            )
        ):
            raise ValueError("Latency evidence changed after the paired audit")


def release_sources(roots, pairs, store):
    """Bind a whole cohort to the first guarded core without moving any original evidence."""
    audit = collect(pairs, store)
    rows = {(r["method"], r["recipe"], r["seed"]): r for r in audit["runs"]}
    if not roots or len(roots) != len(rows):
        raise ValueError("Require exactly one guarded latency pair per final policy")

    def key(info):
        return info["method"], info["recipe"], info["seed"]

    sources = {key(read(first / "run.json")): (first, other) for first, other in pairs}
    result = {}
    for root in roots:
        info = read(root / "run.json")
        identity = key(info)
        if identity not in sources:
            raise ValueError("Unknown or duplicate release run in latency study")
        first, other = sources.pop(identity)
        saves = ledger(root, info["budget_s"])
        if info != read(first / "run.json") or saves != read(first / "checkpoints.json"):
            raise ValueError("Latency sources must have the original launch and checkpoint ledger")
        ck, row = saves[-1], rows[identity]
        original = root / "eval" / ck["file"]
        primary = first / "eval" / ck["file"]
        secondary = other / "eval" / ck["file"]
        if verified_digest(original, ck, info) != row["policy_sha256"] or sha(
            original / "policy.check.npz"
        ) != sha(primary / "policy.check.npz"):
            raise ValueError("Latency export differs from the original policy")
        summary = read(primary / "latency/summary.json")
        if (original / "latency/summary.json").exists() and original != primary:
            if sha(original / "latency/clips.jsonl") != sha(primary / "latency/clips.jsonl"):
                raise ValueError("Latency trajectories differ from the original run")
            prior = evidence(original, "latency", ck, info)
            if any(prior.get(k) != summary.get(k) for k in (*IDENTITY, "ids_sha256")):
                raise ValueError("Latency protocol differs from the original run")
        proof = {
            "schema": "guarded-latency-pair-v1",
            "trial": "first",
            "p99_ms": [p["p99_ms"] for p in row["trials"]],
            "trace_sha256": [sha(p / "latency/latency_ms.npy") for p in (primary, secondary)],
            "guard_sha256": [sha(p / "latency/isolation.json") for p in (primary, secondary)],
        }
        result[root] = ReleaseTiming(primary, secondary, summary["latency"], proof)
    return result


def _runtime(result):
    versions = {k: result[k] for k in ("mujoco", "ort", "numpy")}
    files, xml, cpu = result["implementation"], result["xml_sha256"], result["latency"]["cpu"]
    if (
        not all(re.fullmatch(r"\d+(?:\.\d+)+", v) for v in versions.values())
        or set(files) != {"g1.py", "sim.py", "evaluate.py", "shards.py", "nabla.py"}
        or not all(re.fullmatch("[a-f0-9]{64}", s) for s in [*files.values(), xml])
        or not re.fullmatch(r"[a-zA-Z0-9 (),.@+_-]{1,160}", cpu)
    ):
        raise ValueError("Unexpected CPU model, runtime versions or evaluation digests")
    return {**versions, "cpu": cpu, "xml_sha256": xml, "implementation": files}


def _trial(run, ck, info, identity, ids):
    folder = run / "eval" / ck["file"]
    trace = folder / "latency"
    if not (trace / "isolation.json").is_file():
        raise ValueError("Both timing trials require CPU isolation evidence")
    # Includes the integrity check of the guard, trajectories and raw timing array.
    result = evidence(folder, "latency", ck, info, expected_ids=ids)
    proof = read(trace / "isolation.json")
    if (
        any(result.get(k) != v for k, v in identity.items())
        or result["workers"] != 1
        or result["batch"] != 1
        or proof["max_other_pct"] > 10
        or proof["max_off_cpu_pct"] > 10
        or result["check_sha256"] != sha(folder / "policy.check.npz")
    ):
        raise ValueError("Expected isolated, single-environment latency on the same quick split")
    values = np.load(trace / "latency_ms.npy", allow_pickle=False)
    p50, p95, p99, p999 = np.percentile(values, [50, 95, 99, 99.9]).tolist()
    stats = {
        "samples": len(values),
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "p99_9_ms": p999,
        "max_ms": float(values.max()),
        "at_or_above_limit": int((values >= RULES["latency_limit_ms"]).sum()),
        "other_pct": proof["other_pct"],
        "off_cpu_pct": proof["off_cpu_pct"],
    }
    core = (proof["cpu"], tuple(proof["siblings"]))
    policy = (result["policy_sha256"], result["check_sha256"], sha(trace / "clips.jsonl"))
    return stats, _runtime(result), core, policy, sha(trace / "latency_ms.npy")


def collect(pairs, store):
    """Each side must reuse its own physical core throughout the comparison."""
    identity, bounds = selection(store, "quick", False)
    ids = {b[0] for b in bounds}
    if len(ids) != SIZES["quick"] or identity["init"] != "p_init" or not pairs:
        raise ValueError("Expected pairs of official quick-split replays")
    runtime = cores = group = None
    seen, methods, rows = set(), {}, []
    limit = RULES["latency_limit_ms"]
    for a, b in pairs:
        info = read(a / "run.json")
        spec = for_scope(info["scope"])
        method, seed, recipe = info["method"], info["seed"], info["recipe"]
        key = (recipe, seed == RULES["calibration_seed"])
        if (
            info != read(b / "run.json")
            or info["protocol"] != spec.protocol
            or spec.protocol != identity["protocol"]
            or info["status"] != "completed"
            or info["budget_s"] != RULES["budget_s"]
            or info.get("timing_eligible") is False
            or type(seed) is not int
            or seed < 0
            or group is not None
            and key != group
            or (method, seed) in seen
            or any((run / "pilot.txt").exists() for run in (a, b))
        ):
            raise ValueError("Expected matching, unique policies from one training cohort")
        identify(info, methods)
        seen.add((method, seed))
        group = key
        saves = ledger(a, info["budget_s"])
        if saves != ledger(b, info["budget_s"]):
            raise ValueError("Training ledgers differ")
        ck = saves[-1]
        first, second = (_trial(run, ck, info, identity, ids) for run in (a, b))
        left, config, core_a, policy, trace_a = first
        right, other, core_b, repeated, trace_b = second
        if (
            config != other
            or runtime is not None
            and runtime != config
            or not set(core_a[1]).isdisjoint(core_b[1])
            or cores is not None
            and cores != (core_a, core_b)
            or policy != repeated
            or trace_a == trace_b
        ):
            raise ValueError("Expected independent cores, identical rollouts and matching runtime versions")
        runtime, cores = config, (core_a, core_b)
        rows.append(
            {
                "method": method,
                "seed": seed,
                "recipe": recipe,
                "checkpoint_sha256": ck["sha256"],
                "policy_sha256": policy[0],
                "trials": [left, right],
                "both_below_limit": max(left["p99_ms"], right["p99_ms"]) < limit,
            }
        )
    return {
        "schema": "g1-latency-pair-v1",
        "diagnostic_only": True,
        "protocol": identity["protocol"],
        "clips": len(ids),
        "ids_sha256": identity["ids_sha256"],
        "fixture_sha256": identity["fixture_sha256"],
        "limit_ms": limit,
        **runtime,
        "runs": sorted(rows, key=lambda r: (r["method"], r["seed"])),
    }
