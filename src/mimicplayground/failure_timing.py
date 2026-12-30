"""Compare failures through the same scheduled horizons on Full-323K."""

import json
from bisect import bisect_left, bisect_right

from . import full
from .catalog import BONES, FULL
from .compare import read
from .full_breakdown import evidence
from .nominations import valid_digest
from .sim import PROFILES

HORIZONS = (50, 100, 250, 500, 1000, 2000)
SOURCES = {
    "bones_seed": (BONES.clips, BONES.frames - BONES.clips),
    **{name: (n, frames - n) for name, (n, frames, _) in full.SUBSETS.items()},
}
ENVIRONMENT = ("protocol", "fixture_sha256", "xml_sha256", "mujoco", "ort")
SCHEMA = "full323k-failure-timing-v1"


def _empty():
    # A motion scheduled for exactly T steps qualifies for the T-step
    # window. A failure on step T belongs to the window ending at T.
    return [{"clips": 0, "planned": 0, "steps": 0, "falls": [0] * (i + 1)} for i in range(len(HORIZONS) + 1)]


def duration_band(length):
    return bisect_right(HORIZONS, length)


def collect(store, replay, *, observations=None):
    return from_evidence(*evidence(store, replay), observations=observations)


def from_evidence(meta, motions, rows, *, observations=None):
    if (
        meta["scope"] != FULL.scope
        or meta["split"] != "full"
        or meta["init"] != "p_init"
        or meta["count"] != sum(n for n, _ in SOURCES.values())
    ):
        raise ValueError("Expected a complete standard Full-323K replay")
    tables = {p: {name: _empty() for name in SOURCES} for p in meta["profiles"]}
    for i, outcomes in rows.items():
        motion = motions[i]
        length = motion["resampled_frames"] - 1
        source = motion.get("subset", "bones_seed")
        group = duration_band(length)
        if observations is not None:
            # Preserve the exact private schedule until the policies have been aligned.
            observations[i] = source, length, {}
        for p, m in outcomes.items():
            b = tables[p][source][group]
            b["clips"] += 1
            b["planned"] += length
            b["steps"] += m["steps"]
            interval = bisect_left(HORIZONS, m["steps"]) if m["failed"] else -1
            if interval >= 0:
                b["falls"][interval] += 1
            if observations is not None:
                observations[i][2][p] = interval
    record = {
        "schema": SCHEMA,
        "diagnostic_only": True,
        **{k: meta[k] for k in (*ENVIRONMENT, "policy_sha256")},
        "horizon_steps": list(HORIZONS),
        "profiles": tables,
    }
    for p, blocks in checked(record).items():
        for metric in ("failed", "steps"):
            if sum(b[metric] for b in blocks.values()) != meta["profiles"][p][metric]:
                raise ValueError("Timing counts disagree with the complete replay")
    return record


def _check_bin(i, b):
    if not isinstance(b, dict) or b.keys() != {"clips", "planned", "steps", "falls"}:
        raise ValueError("Unexpected timing fields")
    n, total, actual, falls = b["clips"], b["planned"], b["steps"], b["falls"]
    if (
        not isinstance(falls, list)
        or len(falls) != i + 1
        or any(type(v) is not int or v < 0 for v in (n, total, actual, *falls))
        or sum(falls) > n
    ):
        raise ValueError("Invalid timing counts")
    # Check possible scheduled and executed totals given the time of
    # each termination. A successful clip uses its entire assigned length.
    lower = (1, *HORIZONS)[i]
    upper = (*HORIZONS, total + 1)[i] - 1
    complete = n - sum(falls)
    minimum = maximum = lost_min = lost_max = 0
    for j, count in enumerate(falls):
        start = (0, *HORIZONS)[j] + 1
        end = min((*HORIZONS, total)[j], upper)
        minimum += count * start
        maximum += count * end
        lost_min += count * max(0, lower - end)
        lost_max += count * (upper - start)
    if not (
        n * lower + (falls[-1] if i else 0) <= total <= n * upper
        and complete * lower + minimum <= actual <= complete * upper + maximum
        and lost_min <= total - actual <= lost_max
    ):
        raise ValueError("Impossible scheduled or simulated duration")


def _summarize(bins, sizes):
    if not isinstance(bins, list) or len(bins) != len(HORIZONS) + 1:
        raise ValueError("Incomplete duration bins")
    for i, b in enumerate(bins):
        _check_bin(i, b)
    clips, planned, steps = (sum(b[k] for b in bins) for k in ("clips", "planned", "steps"))
    if (clips, planned) != sizes:
        raise ValueError("Timing does not cover the full source")
    failed = sum(sum(b["falls"]) for b in bins)
    windows, later = [], []
    for k in range(1, len(bins)):
        eligible = sum(b["clips"] for b in bins[k:])
        early = sum(sum(b["falls"][:k]) for b in bins[k:])
        windows.append([eligible, early])
        # Exclude shorter references from both periods, including those that failed.
        later.append(sum(sum(b["falls"][k:]) for b in bins[k:]))
    return {
        "clips": clips,
        "steps": steps,
        "failed": failed,
        "failed_per_hour": failed * 50 * 3600 / steps,
        "windows": windows,
        "later": later,
    }


def checked(record):
    fields = {"schema", "diagnostic_only", *ENVIRONMENT, "policy_sha256", "horizon_steps", "profiles"}
    if (
        not isinstance(record, dict)
        or record.keys() != fields
        or record["schema"] != SCHEMA
        or record["diagnostic_only"] is not True
        or record["protocol"] != FULL.protocol
        or record["fixture_sha256"] != full.FIXTURE_SHA
        or any(not valid_digest(record[k]) for k in ("policy_sha256", "xml_sha256"))
        or any(not isinstance(record[k], str) or not record[k] for k in ("mujoco", "ort"))
        or record["horizon_steps"] != list(HORIZONS)
        or not isinstance(record["profiles"], dict)
        or set(record["profiles"]) not in ({"nominal"}, set(PROFILES))
    ):
        raise ValueError("Invalid Full-323K timing report")
    out, schedule = {}, {}
    for profile, table in record["profiles"].items():
        if not isinstance(table, dict) or table.keys() != SOURCES.keys():
            raise ValueError("Missing Full-323K source block")
        out[profile] = {}
        for name, bins in table.items():
            out[profile][name] = _summarize(bins, SOURCES[name])
            counts = [(b["clips"], b["planned"]) for b in bins]
            if schedule.setdefault(name, counts) != counts:
                raise ValueError("Condition changed the reference durations")
    return out


def publish(args):
    record = collect(args.store, args.replay)
    with args.out.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write("\n")
    return {"profiles": list(record["profiles"]), "out": str(args.out)}


def attach(paths, datasets, sources, ranked):
    """Only the policy with a matching complete nominal trace may display these counts."""
    from . import failure_overlap, shared_failures

    policies, cohorts, comparisons = {}, [], []
    for path in paths:
        data = read(path)
        if isinstance(data, dict) and data.get("schema") == shared_failures.SCHEMA:
            comparisons.append(data)
            continue
        if isinstance(data, dict) and data.get("schema") == failure_overlap.SCHEMA:
            cohorts.append(data)
            continue
        result = checked(data)
        source = sources.get(FULL.scope, {})
        if any(source.get(k) != data[k] for k in ENVIRONMENT):
            raise ValueError("Missing or different Full-323K evaluation")
        matches = [
            (raw, row)
            for raw, row in zip(source["runs"], datasets[FULL.scope]["runs"], strict=True)
            if raw["policy_sha256"] == data["policy_sha256"]
        ]
        if len(matches) != 1 or "failure_timing" in matches[0][1]:
            raise ValueError("Missing, ambiguous or duplicate policy timing")
        raw, row = matches[0]
        trace = raw.get("nominal_trace")
        if (
            not trace
            or not trace[-1]["full_nominal"]
            or trace[-1]["failure_floor"] != sum(v["failed"] for v in result["nominal"].values())
        ):
            raise ValueError("Expected the same complete nominal replay")
        key = FULL.scope, raw["method"], raw["recipe"], raw["seed"]
        if ranked and key in ranked:
            _, point = ranked[key]
            if "matched_full" not in row:
                raise ValueError("Timing policy differs from the ranked policy")
            for p, blocks in result.items():
                if row["matched_full"][p]["failed"] != sum(b["failed"] for b in blocks.values()):
                    raise ValueError("Different ranked failure count")
                if "library_pair" in point:
                    sources_by_name = point["library_pair"]["by_subset"][p]
                    if any(b["failed"] != sources_by_name[k]["failed"] for k, b in blocks.items()):
                        raise ValueError("Different failure counts in library comparison")
        row["failure_timing"] = result
        policies[data["policy_sha256"]] = data, row
    for cohort in cohorts:
        failure_overlap.attach(cohort, policies)
    for comparison in comparisons:
        shared_failures.attach(comparison, policies, cohorts, ranked=ranked)
