"""Certify the first save meeting both zero nominal failures and a set of quality limits."""

import sys

METRICS = {"mpjpe_mm", "joint_deg", "dr_failed", "dr_mpjpe_mm", "saturation", "rate"}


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


def evidence(rows, gates):
    """Keep the nominal lower bound and only the requested metrics for complete passes."""
    from .boards import milestone

    mark = milestone(rows, 0, gates)
    checks, pending = [], None
    for r in rows:
        full = r.get("full", True)
        failed = r["failed"]
        values = None
        if not failed:
            if full and r.get("complete", True):
                values = {k: r[k] for k in gates}
            elif pending is None and (mark["observed_s"] is None or r["seconds"] < mark["observed_s"]):
                pending = r["seconds"]
        checks.append(
            {"seconds": r["seconds"], "failure_floor": failed, "full_nominal": full, "metrics": values}
        )
    return mark | {"checks": checks, "next_save_s": pending}


def match_trace(proof, trace):
    nominal = [{k: v for k, v in r.items() if k != "metrics"} for r in proof["checks"]]
    if nominal != trace:
        raise ValueError("Inconsistent nominal and quality histories")


def _row(check, gates, n):
    fields = {"seconds", "failure_floor", "full_nominal", "metrics"}
    if not isinstance(check, dict) or set(check) != fields:
        raise ValueError("Unexpected quality checkpoint fields")
    full, failed, values = check["full_nominal"], check["failure_floor"], check["metrics"]
    if type(full) is not bool or type(failed) is not int or not 0 <= failed <= n:
        raise ValueError("Invalid quality checkpoint coverage")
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
