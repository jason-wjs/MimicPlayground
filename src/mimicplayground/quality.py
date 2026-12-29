"""Certify the first save meeting both zero nominal failures and a set of quality limits."""

import sys

METRICS = {"mpjpe_mm", "joint_deg", "dr_failed", "dr_mpjpe_mm", "saturation", "rate"}
NOMINAL = {
    "mpjpe_mm": "mpjpe_mm",
    "joint_deg": "joint_mae_deg",
    "saturation": "saturation",
    "rate": "target_rate_rad_s",
}


def _number(v):
    return type(v) in (int, float) and 0 <= v <= sys.float_info.max


def valid(gates):
    return (
        isinstance(gates, dict)
        and bool(gates)
        and gates.keys() <= METRICS
        and all(_number(x) for x in gates.values())
        and gates.get("saturation", 0) <= 1
        and gates.get("dr_failed", 0) % 1 == 0
    )


def verdict(row, gates):
    """After the coverage check, can we accept, reject or still need evidence?"""
    if not row.get("full", True):
        return None
    if not gates:
        return True
    if row.get("complete", True):
        return all(row[k] <= v for k, v in gates.items())
    known = row.get("nominal_metrics") or {}
    if any(k in NOMINAL and k in known and known[k] > cap for k, cap in gates.items()):
        return False
    return None


def target(rows, gates):
    """Identify one private replay that can still change the earliest passing time."""
    if not valid(gates):
        raise ValueError("Invalid quality gates")
    for row in rows:
        if row["failed"]:
            continue
        result = verdict(row, gates)
        if result is True:
            break
        if result is None:
            return row
    return None


def evidence(rows, gates):
    """Keep the nominal lower bound and the requested, measured full-library metrics."""
    from .boards import milestone

    mark = milestone(rows, 0, gates)
    pending = target(rows, gates)
    checks = []
    for r in rows:
        full = r.get("full", True)
        failed = r["failed"]
        check = {"seconds": r["seconds"], "failure_floor": failed, "full_nominal": full, "metrics": None}
        if not failed:
            if full and r.get("complete", True):
                check["metrics"] = {k: r[k] for k in gates}
            elif full and r.get("nominal_metrics") and NOMINAL.keys() & gates.keys():
                check["nominal_metrics"] = {k: r["nominal_metrics"][k] for k in gates if k in NOMINAL}
        checks.append(check)
    return mark | {"checks": checks, "next_save_s": pending["seconds"] if pending else None}


def match_trace(proof, trace):
    fields = ("seconds", "failure_floor", "full_nominal")
    nominal = [{k: r[k] for k in fields} for r in proof["checks"]]
    if nominal != trace:
        raise ValueError("Inconsistent nominal and quality histories")


def _row(check, gates, n):
    fields = {"seconds", "failure_floor", "full_nominal", "metrics"}
    if not isinstance(check, dict) or set(check) not in (fields, fields | {"nominal_metrics"}):
        raise ValueError("Unexpected quality checkpoint fields")
    full, failed, values = check["full_nominal"], check["failure_floor"], check["metrics"]
    if type(full) is not bool or type(failed) is not int or not 0 <= failed <= n:
        raise ValueError("Invalid quality checkpoint coverage")
    if "nominal_metrics" in check:
        partial = check["nominal_metrics"]
        if (
            not full
            or failed
            or values is not None
            or not valid(partial)
            or partial.keys() != (NOMINAL.keys() & gates.keys())
        ):
            raise ValueError("Invalid nominal quality measurements")
    if values is not None and (
        not full
        or failed
        or not isinstance(values, dict)
        or values.keys() != gates.keys()
        or not all(_number(x) for x in values.values())
        or "dr_failed" in values
        and (type(values["dr_failed"]) is not int or values["dr_failed"] > n)
        or values.get("saturation", 0) > 1
    ):
        raise ValueError("Invalid quality measurements")
    return {
        "seconds": check["seconds"],
        "full": full,
        "failed": failed,
        "complete": values is not None,
        "nominal_metrics": check.get("nominal_metrics"),
        **(values or {}),
    }


def verify(speed, gates, last, frontier, spec):
    """Replay the time decision, reconciling every visible ranked save."""
    from .boards import milestone

    proof = speed.get("quality")
    when = speed.get("time_to_quality_s")
    if not gates:
        if proof is not None or when is not None:
            raise ValueError("No quality bounds for the reported time")
        return
    if not valid(gates):
        raise ValueError("Invalid quality bounds")
    if proof is None:
        # Legacy reports predate the checkpoint proof. Keep them readable,
        # but never promote the old number to a verified milestone.
        if when is not None and (not _number(when) or not 0 < when <= last["seconds"]):
            raise ValueError("Invalid legacy quality time")
        return
    if (
        not isinstance(proof, dict)
        or not isinstance(proof.get("checks"), list)
        or not proof["checks"]
        or any(
            v is not None and not _number(v)
            for v in (when, proof.get("seconds"), proof.get("observed_s"), proof.get("next_save_s"))
        )
    ):
        raise ValueError("Invalid quality proof")
    ranked = {r["seconds"]: r for r in frontier if r["run"] == last["run"]}
    ranked[last["seconds"]] = last
    rows = []
    previous = 0
    for check in proof["checks"]:
        row = _row(check, gates, last["count"])
        t = row["seconds"]
        if not _number(t) or not previous < t <= last["seconds"]:
            raise ValueError("Out-of-order quality checkpoint")
        previous = t
        event = ranked.pop(t, None)
        if event is not None and (
            not row["full"]
            or event["failed"] != row["failed"]
            or not row["failed"]
            and (not row["complete"] or any(row[k] != event.get(k) for k in gates))
        ):
            raise ValueError("Ranked save and quality evidence differ")
        rows.append(row)
    levels = {key: milestone(rows, allowed) for key, allowed in spec.milestones.items()}
    first = levels["100"]["seconds"]
    before = max((row["seconds"] for row in rows if first and row["seconds"] < first), default=0)
    if (
        ranked
        or proof != evidence(rows, gates)
        or when != proof["seconds"]
        or levels != speed["milestones"]
        or speed.get("resolution_s") != (first - before if first else None)
    ):
        raise ValueError("Inconsistent time to quality")
    return proof
