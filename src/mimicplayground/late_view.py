"""Check the history of a fixed set of final failures against full nominal replays."""

from .failure_timing import ENVIRONMENT
from .nominations import valid_digest

SCHEMA = "g1-late-failures-v1"
COUNTS = ("failed", "lost", "recovered", "first_failure", "suffix_start")


def _check(ok):
    if not ok:
        raise ValueError("Inconsistent follow-up on final failures")


def _count(n):
    _check(type(n) is int and n >= 0)
    return n


def _timeline(run, trace, endpoints, start, targets):
    rows = run["timeline"]
    _check(isinstance(rows, list) and len(rows) == len(trace) - start + 1)
    previous = seen = suffix = recovery_events = failed_saves = max_recovered = 0
    result = []
    for pos, row in enumerate(rows, start):
        point = trace[pos - 1]
        _check(_count(row["save"]) == pos and row["seconds"] == point["seconds"])
        stage = row["stage"]
        _check(stage in ("nominal", "batch", "final") and (pos < len(trace) or stage == "final"))
        for key in ("checkpoint_sha256", "policy_sha256"):
            _check(valid_digest(row[key]))
            for endpoint in endpoints:
                if pos == endpoint["save"]:
                    _check(endpoint[key] == row[key])
        failed, lost, recovered, new, final = (_count(row[k]) for k in COUNTS)
        _check(failed <= targets)
        if point["full_nominal"]:
            _check(failed <= point["failure_floor"])
        else:
            _check(stage == "batch")
        if pos == start:
            _check(not lost and not recovered and new == failed and final <= failed)
        else:
            _check(failed == previous + lost - recovered)
            _check(lost <= targets - previous and recovered <= previous - suffix)
            _check(new <= lost <= new + seen - previous and final <= lost)
        seen += new
        suffix += final
        recovery_events += recovered
        max_recovered = max(max_recovered, recovered, seen - failed)
        failed_saves += failed
        _check(suffix <= failed <= seen <= targets)
        previous = failed
        result.append({k: row[k] for k in ("seconds", "stage", *COUNTS)})
    _check(suffix == previous and seen == _count(run["ever_failed"]))
    ever = _count(run["ever_recovered"])
    _check(max_recovered <= ever <= min(seen, recovery_events))
    counts = [_count(n) for n in run["failed_saves"]]
    _check(len(counts) == len(rows) + 1 and sum(counts) == targets and counts[0] == targets - seen)
    _check(sum(i * n for i, n in enumerate(counts)) == failed_saves)
    _check(counts[-1] == result[0]["suffix_start"] and ever <= seen - counts[-1])
    return {"timeline": result, "seed": run["seed"], "ever_failed": seen, "ever_recovered": ever}


def attach(data, studies):
    """Match the first-pass comparison, retaining only anonymous counts and save times."""
    _check(data["schema"] == SCHEMA and data["diagnostic_only"] is True)
    matches = [
        (study, pair, source)
        for study, pair, source in studies
        if all(study[k] == data[k] for k in ("method", "recipe"))
        and study["labels"] == ["First pass", "Last save"]
        and all(pair[k] == data[k] for k in ENVIRONMENT)
    ]
    _check(len(matches) == 1)
    study, pair, source = matches[0]
    start, stop = _count(data["first_pass"]), _count(data["last_save"])
    targets, seed = _count(data["targets"]), _count(data["reference_seed"])
    _check("late" not in study and 1 <= start < stop and targets > 0 and seed in study["seeds"])
    traces = {
        r["seed"]: r["nominal_trace"]
        for r in source["runs"]
        if all(r[k] == data[k] for k in ("method", "recipe"))
    }
    _check([_count(r["seed"]) for r in data["runs"]] == study["seeds"])
    runs = []
    for row, points in zip(data["runs"], pair["series"], strict=True):
        trial = row["seed"]
        trace = traces[trial]
        _check(len(trace) == stop and trace[-1]["full_nominal"])
        series = _timeline(row, trace, points, start, targets)
        if trial == seed:
            _check(
                points[0]["save"] == start and points[1]["policy_sha256"] == data["reference_policy_sha256"]
            )
            _check(trace[-1]["failure_floor"] == targets)
            _check(series["timeline"][0]["stage"] != "batch" and not series["timeline"][0]["failed"])
            _check(series["timeline"][-1]["failed"] == targets)
        runs.append(series)
    study["late"] = {"reference_seed": seed, "targets": targets, "first_pass": start, "runs": runs}
