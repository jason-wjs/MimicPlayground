"""Link two independently trained policies without combining their rankings."""

import json

from . import final_pairs
from .compare import RULES, read
from .final_pairs import ENVIRONMENT, IMPLEMENTATION
from .sim import PROFILES

SCHEMA = "g1-official-budget30-pair-v1"
RECIPES = ("official", "budget30")


def _differences(left, right):
    return {k for k in left if left[k] != right[k]}


def _resolve(ranked, scope, method, seed):
    keys = [(scope, method, recipe, seed) for recipe in RECIPES]
    pair, digest, (a, b) = final_pairs.resolve(ranked, keys)
    if diff := _differences(a, b):
        raise ValueError(f"Recipe settings differ in {', '.join(sorted(diff))}")
    return pair, digest


def collect(ranked, scope, method, seed, paths):
    """Read one full replay at a time. Pair by motion ID, separately for each condition."""
    pair, digest = _resolve(ranked, scope, method, seed)
    profiles = final_pairs.changes(final_pairs.measure(paths, pair))
    result = {
        "schema": SCHEMA,
        "scope": scope,
        "method": method,
        "seed": seed,
        "pair_sha256": digest,
        "profiles": profiles,
    }
    checked(result, ranked)
    return result


def checked(data, ranked):
    if (
        not isinstance(data, dict)
        or set(data) != {"schema", "scope", "method", "seed", "pair_sha256", "profiles"}
        or data["schema"] != SCHEMA
        or not isinstance(data["profiles"], dict)
        or set(data["profiles"]) != set(PROFILES)
    ):
        raise ValueError("Invalid recipe comparison")
    pair, digest = _resolve(ranked, data["scope"], data["method"], data["seed"])
    if data["pair_sha256"] != digest:
        raise ValueError("Recipe evidence does not match the released policies")
    left, right = [r for _, r, _ in pair]
    final_pairs.validate(data["profiles"], left, right)
    return left, right


def attach(paths, ranked):
    """Make the same measured comparison visible from either final policy."""
    for path in paths:
        data = read(path)
        left, right = checked(data, ranked)
        if "recipe_pair" in left or "recipe_pair" in right:
            raise ValueError("Duplicate recipe comparison")
        view = {"profiles": data["profiles"], "seconds": [left["seconds"], right["seconds"]]}
        for row in (left, right):
            row["recipe_pair"] = view
    hardware = {"gpu", "memory_mib", "driver"}
    sections = {
        "training implementation": set(IMPLEMENTATION),
        "hardware or driver": hardware,
        "library or evaluation protocol": set(ENVIRONMENT) - hardware,
    }
    for (scope, method, recipe, seed), (manifest, left) in ranked.items():
        if recipe != "official" or seed not in RULES["formal_seeds"] or "recipe_pair" in left:
            continue
        other = ranked.get((scope, method, "budget30", seed))
        if other is None:
            continue
        a, b = final_pairs.setup(manifest, left), final_pairs.setup(*other)
        if a and b and (diff := _differences(a, b)):
            for row in (left, other[1]):
                row["recipe_mismatch"] = [name for name, keys in sections.items() if diff & keys]


def publish(args):
    from .dashboard import load_group

    ranked = {}
    panels = [load_group(path, ranked=ranked) for path in (args.official, args.budget30)]
    if tuple(p["recipe"] for p in panels) != RECIPES or panels[0]["scope"] != panels[1]["scope"]:
        raise ValueError("Supply official and Budget30 reports for one library")
    if args.cmd == "recipe-draws":
        from . import recipe_draw_replay

        if args.out.exists():
            raise FileExistsError(args.out)
        result = recipe_draw_replay.collect(args, ranked)
    elif args.cmd == "recipe-consistency":
        from . import recipe_consistency

        result = recipe_consistency.collect(
            ranked, panels, panels[0]["scope"], args.method, args.replays, store=args.store
        )
    else:
        result = collect(ranked, panels[0]["scope"], args.method, args.seed, args.replays)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    return result
