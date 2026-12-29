"""Project aggregate checkpoint histories onto the offline explorer's public fields."""

import math
import re
from bisect import bisect_right
from collections import defaultdict

from . import nabla_trace
from .catalog import for_scope
from .compare import RULES, read
from .evaluate import SIZES
from .learning_curve import PUBLIC
from .nominations import valid_digest
from .sim import PROFILES
from .study import LAYOUTS


def _count(n, minimum=0):
    if type(n) is not int or n < minimum:
        raise ValueError("Invalid learning curve count")
    return n


def _value(x):
    if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
        raise ValueError("Invalid learning curve measurement")
    return x


def _outcome(data, prior, common, n):
    failed = _count(data["failed"])
    lost, recovered = data["lost"], data["recovered"]
    if prior is None:
        if lost is not None or recovered is not None:
            raise ValueError("Unexpected transition before the first checkpoint")
        union, added = failed, failed
    else:
        prior = prior["failed"]
        if _count(lost) > n - prior or _count(recovered) > prior or prior + lost - recovered != failed:
            raise ValueError("Inconsistent checkpoint transitions")
        union, added = prior + lost, lost
    if union > n - common or (data["shared"] is None) != (common == 0):
        raise ValueError("Shared successes contradict observed failures")
    shared = None
    if common:
        shared = {k: _value(data["shared"][k]) for k in PUBLIC}
        if shared["saturation"] > 1:
            raise ValueError("Invalid saturation fraction")
    return {"failed": failed, "lost": lost, "recovered": recovered, "shared": shared}, added


def _header(raw):
    spec = for_scope(raw["scope"])
    n = SIZES["dev"]
    method, recipe, layout = raw["method"], raw["recipe"], raw.get("training_reference")
    budget, limit = _count(raw["budget_s"], 60), _count(raw["observer_limit_s"], 60)
    native = recipe == "native6h" and method == "nablamimic" and (budget, limit) == (21600, 22800)
    benchmark = recipe in ("official", "budget30") and budget == limit == RULES["budget_s"]
    study = recipe == "study" and method in ("xmimic", "partymimic", "mimicnow") and budget == limit <= 86400
    common, steps = _count(raw["common_success"]), _count(raw["common_steps"])
    targets = [_count(t, 1) for t in raw["targets"]]
    axis = raw["axis"]
    if (
        raw["schema"] != "g1-learning-curve-v1"
        or raw["diagnostic_only"] is not True
        or raw["protocol"] != spec.protocol
        or raw["split"] != "dev"
        or raw["clips"] != n
        or not all(valid_digest(raw[k]) for k in ("fixture_sha256", "ids_sha256", "xml_sha256"))
        or not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", method)
        or not (native or benchmark or study)
        or layout not in (None, "stream", *LAYOUTS)
        or common > n
        or steps < common
        or bool(steps) != bool(common)
        or axis not in ("before", "updates", "trainer_before")
        or len(targets) < 2
        or sorted(set(targets)) != targets
        or (axis == "trainer_before" and (not native or targets[-1] > budget))
        or (axis == "before" and targets[-1] > limit)
        or not raw["runs"]
    ):
        raise ValueError("Inconsistent learning curve study")
    return {
        "title": spec.title,
        "scope": spec.scope,
        "method": method,
        "recipe": recipe,
        "budget_s": budget,
        "layout": layout,
        "axis": axis,
        "targets": targets,
        "clips": n,
        "common_success": common,
        "common_steps": steps,
    }


def _point(raw, previous, cut, prev_cut, header, limit):
    t = _value(raw["checkpoint_s"])
    update = _count(raw["update"], 1) if "update" in raw else None
    prev_t = previous["checkpoint_s"] if previous else 0
    prev_update = previous.get("update") if previous else None
    if (
        not prev_t < t <= limit
        or header["axis"] == "before"
        and not prev_cut < t <= cut
        or header["axis"] == "updates"
        and update != cut
        or update is not None
        and prev_update is not None
        and prev_update >= update
        or set(raw["profiles"]) != set(PROFILES)
        or not all(valid_digest(raw[k]) for k in ("checkpoint_sha256", "policy_sha256"))
    ):
        raise ValueError("Inconsistent saved checkpoint")
    _value(raw["onnx_max_abs_error"])
    point = {"checkpoint_s": t, "profiles": {}}
    if update is not None:
        point["update"] = update
    if header["recipe"] == "native6h":
        trainer = _value(raw["trainer_s"])
        if update is None or not (previous["trainer_s"] if previous else 0) < trainer <= t:
            raise ValueError("Invalid native clock")
        if header["axis"] == "trainer_before" and not prev_cut < trainer <= cut:
            raise ValueError("Inconsistent trainer cutoff")
        point["trainer_s"] = trainer
    elif "trainer_s" in raw:
        raise ValueError("Only native runs include trainer clocks")
    additions = 0
    for key in PROFILES:
        last = previous["profiles"][key] if previous else None
        point["profiles"][key], added = _outcome(
            raw["profiles"][key], last, header["common_success"], header["clips"]
        )
        additions += added
    return point, additions


def _match_dev(raw, run, ref):
    if ref is None:
        return
    dataset, final = ref
    if any(
        dataset[k] != raw[k]
        for k in ("protocol", "fixture_sha256", "ids_sha256", "xml_sha256", "mujoco", "ort")
    ) or any(
        raw["implementation"][k] != final[f]
        for k, f in (("commit", "upstream"), ("adapter_sha256", "adapter_sha256"))
    ):
        raise ValueError("Curve and development runs have different inputs")
    point = run["points"][-1]
    if point["checkpoint_s"] > final["checkpoint_s"]:
        raise ValueError("Curve extends past the last development save")
    if point["checkpoint_s"] == final["checkpoint_s"] and (
        any(point[k] != final[k] for k in ("policy_sha256", "checkpoint_sha256"))
        or any(point["profiles"][k]["failed"] != final["profiles"][k]["failed"] for k in PROFILES)
    ):
        raise ValueError("Last curve point differs from verified dev results")


def _check_windows(windows):
    """A run can have several histories with different success sets and cutoffs."""
    if len(windows) < 2:
        return
    inputs = ("implementation", "fixture_sha256", "ids_sha256", "xml_sha256", "mujoco", "ort")
    first = windows[0][0]
    saves, transitions = {}, {}
    for raw, record in windows:
        if any(raw[k] != first[k] for k in inputs):
            raise ValueError("Overlapping histories have different training or replay inputs")
        previous = None
        for point in record["points"]:
            t = point["checkpoint_s"]
            outcomes = [point["profiles"][k] for k in PROFILES]
            facts = {k: point.get(k) for k in ("update", "trainer_s", "checkpoint_sha256", "policy_sha256")}
            facts["failures"] = [row["failed"] for row in outcomes]
            if saves.setdefault(t, facts) != facts:
                raise ValueError("Overlapping histories disagree on a saved policy")
            if previous is not None:
                changes = [(row["lost"], row["recovered"]) for row in outcomes]
                if transitions.setdefault((previous, t), changes) != changes:
                    raise ValueError("Overlapping histories disagree on a transition")
            previous = t
    times = sorted(saves)
    updates = [saves[t]["update"] for t in times if saves[t]["update"] is not None]
    trainers = [saves[t]["trainer_s"] for t in times if saves[t]["trainer_s"] is not None]
    if updates != sorted(set(updates)) or trainers != sorted(set(trainers)):
        raise ValueError("Overlapping histories report conflicting clocks")
    for raw, record in windows:
        if raw["axis"] == "updates":
            continue
        clock = trainers if raw["axis"] == "trainer_before" else times
        for cut, point in zip(raw["targets"], record["points"], strict=True):
            if times[bisect_right(clock, cut) - 1] != point["checkpoint_s"]:
                raise ValueError("Overlapping histories reveal a skipped save before a cutoff")


def _link_windows(groups):
    """Dropping checkpoint constraints can only enlarge the shared set for the same seeds."""
    by_trial = defaultdict(list)
    for i, group in enumerate(groups):
        key = tuple(group[k] for k in ("scope", "method", "recipe", "budget_s", "layout", "axis"))
        seeds = tuple(run["seed"] for run in group["runs"])
        by_trial[key, seeds].append(i)
    for indices in by_trial.values():
        for i in indices:
            wider = groups[i]
            for j in indices:
                shorter = groups[j]
                if not set(shorter["targets"]) < set(wider["targets"]):
                    continue
                added = shorter["common_success"] - wider["common_success"]
                steps = shorter["common_steps"] - wider["common_steps"]
                if added < 0 or steps < added or (not added and steps):
                    raise ValueError("Inconsistent shared motion or step counts across nested windows")
                if not added:
                    # Equal counts imply identical membership for two nested sets.
                    for a, b in zip(wider["runs"], shorter["runs"], strict=True):
                        points = dict(zip(wider["targets"], a["points"], strict=True))
                        for cut, row in zip(shorter["targets"], b["points"], strict=True):
                            for k in PROFILES:
                                same = points[cut]["profiles"][k]
                                if row["profiles"][k]["shared"] != same["shared"]:
                                    raise ValueError("Inconsistent metrics on the same shared motions")
                wider.setdefault("other_windows", []).append(j)
                shorter.setdefault("other_windows", []).append(i)


def series(paths, diagnostics=(), *, traces=(), match=None):
    """Require feasible outcome transitions and exclude user-supplied labels, paths and digests."""
    pending = nabla_trace.index(traces)
    if not paths and not pending:
        return []
    refs = {}
    for path in diagnostics:
        dataset = read(path)
        for run in dataset["runs"]:
            refs[dataset["scope"], run["method"], run["recipe"], run["seed"]] = dataset, run
    groups, seen, histories = [], set(), defaultdict(list)
    for path in paths:
        raw = read(path)
        header = _header(raw)
        runs, possible_failures = [], 0
        for record in raw["runs"]:
            seed = _count(record["seed"])
            key = (raw["scope"], header["method"], header["recipe"], seed)
            run_key = (*key, header["layout"], header["budget_s"])
            identity = (*run_key, header["axis"], tuple(header["targets"]))
            if identity in seen:
                raise ValueError("Duplicate curve seed or report")
            seen.add(identity)
            points = []
            prior_cut = 0
            for cut, source in zip(header["targets"], record["points"], strict=True):
                point, added = _point(
                    source, points[-1] if points else None, cut, prior_cut, header, raw["observer_limit_s"]
                )
                if match is not None:
                    point.update(match(raw, seed, source))
                points.append(point)
                prior_cut = cut
                possible_failures += added
            _match_dev(raw, record, refs.get(key))
            histories[run_key].append((raw, record))
            run = {"seed": seed, "points": points}
            if (
                header["recipe"] == "native6h"
                and header["axis"] == "updates"
                and tuple(header["targets"]) == nabla_trace.UPDATES
                and seed in pending
            ):
                run["training"] = nabla_trace.checked(pending.pop(seed), raw, record)
            runs.append(run)
        if header["clips"] - header["common_success"] > possible_failures:
            raise ValueError("Shared set excludes more motions than could have failed")
        groups.append(header | {"runs": sorted(runs, key=lambda r: r["seed"])})
    for windows in histories.values():
        _check_windows(windows)
    _link_windows(groups)
    if pending:
        raise ValueError("Each native training trace needs the corresponding fixed-update learning curve")
    return groups
