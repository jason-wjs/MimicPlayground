"""Matched, unranked one-hour data scaling experiments on a shared evaluation set."""

from . import transfer_view
from .compare import RULES

LAYOUT = {"mimicnow": "stream", "partymimic": "stream-fp32"}
BUDGET = 3600


def _actor(row, dataset, seed):
    updates = row["updates"]
    seconds = transfer_view.measurement(row["checkpoint_s"])
    if (
        row["training_reference"] != LAYOUT[row["method"]]
        or type(updates) is not int
        or updates <= 0
        or not 0 < seconds <= BUDGET
    ):
        raise ValueError("Unexpected training reference, update count or checkpoint for one-hour study")
    return {"updates": updates, "seconds": seconds}


def checked(raw, history=None, clock=None):
    transfer_view.identity(
        raw,
        {"schema": "scaling-g1-long3600-v1", "study": "long3600", "budget_s": BUDGET},
    )
    seeds = raw["seeds_by_method"]
    groups = ("rows", "pairs", "matched")
    if (
        seeds.keys() != LAYOUT.keys()
        or not any(seeds.values())
        or any(not isinstance(items, list) for items in seeds.values())
        or raw["complete"] is not all(items == RULES["formal_seeds"] for items in seeds.values())
        or any(not seeds.get(row["method"]) for group in groups for row in raw[group])
        or any(
            row.get("same_gpu") is not True or row.get("same_cache_start") is not True for row in raw["pairs"]
        )
    ):
        raise ValueError("Missing or inconsistent one-hour training controls")
    result = {}
    for method in LAYOUT:
        if seeds[method]:
            trials = {name: [row for row in raw[name] if row["method"] == method] for name in groups}
            result[method] = transfer_view.series(trials, method, "study", seeds[method], _actor)
    if history is not None:
        from .long_history_view import attach

        attach(history, raw, result, LAYOUT)
    if clock is not None:
        from . import mimicnow_clock

        breakdown = mimicnow_clock.checked(clock, raw)
        result["mimicnow"]["clocks"] = breakdown
    return result
