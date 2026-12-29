"""Follow each motion through official and Budget30 training at all three formal seeds."""

from collections import Counter

import numpy as np

from . import final_pairs, recipe_strata
from .compare import RULES, read
from .recipe_pairs import RECIPES
from .sim import PROFILES

SCHEMA = "g1-recipe-consistency-v1"
SEEDS = RULES["formal_seeds"]
MINIMUM_MM = (1, 2, 5)


def _policies(ranked, scope, method):
    keys = [(scope, method, recipe, s) for s in SEEDS for recipe in RECIPES]
    policies, digest, setups = final_pairs.resolve(ranked, keys)
    if any(config != setups[0] for config in setups):
        raise ValueError("Different training or replay settings across recipe pairs")
    return policies, digest


def _outcomes(trials, profile):
    (official, before), (budget, after) = trials
    a, b = before[profile], after[profile]
    x, y = official[profile][:, 0], budget[profile][:, 0]
    # The first matching case wins. Compare errors only for two successes.
    codes = np.select([a & b, a, b, y < x, y > x], ["F", "R", "L", "B", "W"], default="T")
    return codes, np.where(a | b, 0, y - x)


def collect(ranked, groups, scope, method, paths, *, store=None):
    """Read each replay once. A motion must meet the same threshold at every seed."""
    policies, digest = _policies(ranked, scope, method)
    if len(paths) != len(policies):
        raise ValueError("Expected one official and one Budget30 replay per seed")
    indices = recipe_strata.groups(store, policies[0][0]) if store is not None else None
    cases = {p: [] for p in PROFILES}
    pairs = []
    for i in range(0, len(policies), 2):
        trials = final_pairs.measure(paths[i : i + 2], policies[i : i + 2])
        pairs.append(final_pairs.changes(trials))
        for p in PROFILES:
            cases[p].append(_outcomes(trials, p))
        del trials
    profiles = {}
    for p, cases_by_seed in cases.items():
        columns, deltas = zip(*cases_by_seed, strict=True)
        bins = Counter(map("".join, zip(*columns, strict=True)))
        largest, smallest = np.max(deltas, axis=0), np.min(deltas, axis=0)
        profiles[p] = {
            "patterns": dict(sorted(bins.items())),
            "minimum_mm": {
                str(k): [int(np.count_nonzero(largest <= -k)), int(np.count_nonzero(smallest >= k))]
                for k in MINIMUM_MM
            },
        }
        if indices is not None:
            shared = np.isin(columns, ["B", "T", "W"]).all(axis=0)
            profiles[p]["duration_height"] = recipe_strata.summarize(indices, shared, largest, smallest)
    _verify(profiles, pairs, groups, scope, method, policies[0][1]["count"])
    return {
        "schema": SCHEMA,
        "scope": scope,
        "method": method,
        "policies_sha256": digest,
        "profiles": profiles,
    }


def _shared(bins):
    return {k: n for k, n in bins.items() if not set(k) - set("BTW")}


def _verify(profiles, pairs, groups, scope, method, count):
    # A correct one-seed margin alone cannot show whether the same motions
    # failed in the other two seeds. Check both independent repeatability tables.
    repeats = {
        g["recipe"]: g.get("conditions", {}).get("repeatability", {}).get(method)
        for g in groups
        if g["scope"] == scope and g["cohort"] == "comparison"
    }
    if not all(repeats.get(k) for k in RECIPES):
        raise ValueError("Expected both recipe failure tables for the selected method")
    if not isinstance(profiles, dict) or set(profiles) != set(PROFILES):
        raise ValueError("Missing recipe conditions")
    fields = {"patterns", "minimum_mm"}
    if any(isinstance(row, dict) and "duration_height" in row for row in profiles.values()):
        fields.add("duration_height")
    sizes = set()
    for p, item in profiles.items():
        if not isinstance(item, dict) or set(item) != fields:
            if "duration_height" in fields:
                raise ValueError("Expected motion groups in all conditions")
            raise ValueError("Expected recipe outcomes and error thresholds")
        bins, bounds = item["patterns"], item["minimum_mm"]
        if (
            not isinstance(bins, dict)
            or any(
                len(k) != len(SEEDS) or set(k) - set("BTWLRF") or type(n) is not int or n <= 0
                for k, n in bins.items()
            )
            or sum(bins.values()) != count
        ):
            raise ValueError("Invalid recipe outcome counts")
        if not isinstance(bounds, dict) or set(bounds) != set(map(str, MINIMUM_MM)):
            raise ValueError("Missing recipe error threshold")
        limit = [bins.get("BBB", 0), bins.get("WWW", 0)]
        for k in MINIMUM_MM:
            values = bounds[str(k)]
            if (
                not isinstance(values, list)
                or len(values) != 2
                or any(type(v) is not int or not 0 <= v <= hi for v, hi in zip(values, limit, strict=True))
            ):
                raise ValueError("Inconsistent recipe error counts")
            limit = values
        for index, pair in enumerate(pairs):
            row = pair[p]
            margin = Counter()
            for pattern, n in bins.items():
                margin[pattern[index]] += n
            if [margin[k] for k in "BWLR"] != [
                row[k] for k in ("better", "worse", "lost", "recovered")
            ] or margin["B"] + margin["W"] + margin["T"] != row["common"]:
                raise ValueError("Outcomes disagree with a single-seed recipe pair")
        for recipe, failures in zip(RECIPES, ("RF", "LF"), strict=True):
            masks = [0] * (2 ** len(SEEDS))
            for pattern, n in bins.items():
                masks[sum(1 << i for i, code in enumerate(pattern) if code in failures)] += n
            if masks != repeats[recipe]["profiles"][p]["failure_patterns"]:
                raise ValueError("Recipe outcomes disagree with cross-seed failure counts")
        if "duration_height" in item:
            common = sum(_shared(bins).values())
            sizes.add(recipe_strata.verify(item["duration_height"], count, common, bounds["5"]))
    if len(sizes) > 1:
        raise ValueError("Different motion group sizes across conditions")
    return next(iter(sizes), None)


def _summary(item):
    bins = item["patterns"]
    shared = _shared(bins)
    return {
        "common": sum(shared.values()),
        "better_all": bins.get("BBB", 0),
        "worse_all": bins.get("WWW", 0),
        "mixed": sum(n for k, n in shared.items() if "B" in k and "W" in k),
        **({"groups": recipe_strata.margins(item["duration_height"])} if "duration_height" in item else {}),
        "minimum_mm": item["minimum_mm"],
        "lost_any": sum(n for k, n in bins.items() if "L" in k),
        "lost_all": bins.get("LLL", 0),
        "recovered_any": sum(n for k, n in bins.items() if "R" in k),
        "recovered_all": bins.get("RRR", 0),
        "reversed": sum(n for k, n in bins.items() if "L" in k and "R" in k),
    }


def attach(paths, ranked, groups):
    group_sizes = {}
    for path in paths:
        data = read(path)
        if (
            not isinstance(data, dict)
            or set(data) != {"schema", "policies_sha256", "scope", "method", "profiles"}
            or data["schema"] != SCHEMA
        ):
            raise ValueError("Expected a recipe consistency report")
        scope, method = data["scope"], data["method"]
        policies, digest = _policies(ranked, scope, method)
        if digest != data["policies_sha256"] or any("recipe_pair" not in row for _, row, _ in policies):
            raise ValueError("Missing or mismatched recipe pairs")
        pairs = [row["recipe_pair"] for _, row, _ in policies[::2]]
        if any("consistency" in pair for pair in pairs):
            raise ValueError("Duplicate recipe consistency report")
        sizes = _verify(
            data["profiles"],
            [pair["profiles"] for pair in pairs],
            groups,
            scope,
            method,
            policies[0][1]["count"],
        )
        dataset = scope, policies[0][0]["states"]
        if sizes and group_sizes.setdefault(dataset, sizes) != sizes:
            raise ValueError("Motion group sizes differ for the same library")
        view = {p: _summary(item) for p, item in data["profiles"].items()}
        for _, row, _ in policies:
            row["recipe_pair"]["consistency"] = view
