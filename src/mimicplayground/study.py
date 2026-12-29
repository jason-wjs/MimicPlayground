"""Unranked comparisons of precision at matched updates or quality at longer durations."""

import re
from collections import defaultdict
from functools import partial
from itertools import pairwise

from .boards import replay_evidence
from .catalog import FULL, for_scope
from .compare import compare, read
from .data import sha
from .diagnostics import MEASURES, ledger
from .evaluate import SIZES, selection
from .execution import metrics
from .train import training_metrics

LAYOUTS = ("stream-fp32", "compact-qd")
PUBLIC = (*MEASURES, "p95_mpjpe_mm", "foot_slide_cm_s", "contact_clips", "end_effector_mm")


def _telemetry(run, info):
    actual = metrics(run / "gpu.csv")
    interval = info["gpu_sample_interval_s"]
    if (
        type(interval) is not int
        or not 1 <= interval <= 60
        or actual != info["telemetry"]
        or actual["invalid_samples"]
        or not actual.get("peak_sampled_mib")
    ):
        raise ValueError("Missing or inconsistent GPU measurements")
    return {"interval_s": interval, **actual}


def _loader(run, info):
    layout = info.get("training_reference")
    lines = re.findall(
        r"^(stream-fp32|compact-qd) frames=(\d+) peak_allocated_bytes=(\d+)$",
        (run / "train.log").read_text(),
        re.MULTILINE,
    )
    if (
        layout not in LAYOUTS
        or [v for v in info["command"] if v in {"--" + x for x in LAYOUTS}] != ["--" + layout]
        or len(lines) != 1
        or lines[0][:2] != (layout, str(FULL.frames))
    ):
        raise ValueError("Inconsistent PartyMimic layout, library or log")
    return int(lines[0][2])


def point_evidence(run, ck, info, split, ids, runtime):
    folder = run / "eval" / ck["file"]
    if sha(run / "weights" / ck["file"]) != ck["sha256"]:
        raise ValueError("Changed study checkpoint")
    result, rows = replay_evidence(folder, "dev", ck, info, expected_ids=ids)
    if any(result.get(k) != v for k, v in split.items()):
        raise ValueError("Unexpected development selection")
    for key in ("mujoco", "ort", "xml_sha256"):
        if runtime.setdefault(key, result[key]) != result[key]:
            raise ValueError("Different replay runtimes")
    point = {
        "checkpoint_s": ck["seconds"],
        "checkpoint_sha256": ck["sha256"],
        "policy_sha256": result["policy_sha256"],
        "onnx_max_abs_error": result["onnx_max_abs_error"],
    }
    match = re.fullmatch(r"ckpt_(\d+)\.(pt|npz)", ck["file"])
    if match:
        point["update"] = int(match[1])
    return point, rows


def _point(run, ck, info, split, ids, runtime):
    point, _ = point_evidence(run, ck, info, split, ids, runtime)
    return point, run / "eval" / ck["file"] / "dev"


def _difference(left, right):
    (a, first), (b, second) = left, right
    result = compare(first, second)
    for p in result["profiles"].values():
        for key in ("common_failed", "recovered", "lost"):
            p[key] = len(p[key])
        for method, stats in p["paired"].items():
            p["paired"][method] = {k: stats[k] for k in PUBLIC if k in stats}
    return {"baseline": a, "candidate": b, "profiles": result["profiles"]}


def _precision(sides, updates):
    if set(sides) != set(LAYOUTS):
        raise ValueError("Each seed needs both PartyMimic layouts")
    left, right = (sides[k] for k in LAYOUTS)
    if left["setup"] != right["setup"]:
        raise ValueError("Only joint velocity precision may differ within a seed")
    update = updates[-1]
    earlier = [{"update": n, **_difference(left["at"][n], right["at"][n])} for n in updates[:-1]]
    return {
        "update": update,
        "layouts": {k: sides[k]["metrics"] for k in LAYOUTS},
        "sampled_mib_saved": left["metrics"]["gpu"]["peak_sampled_mib"]
        - right["metrics"]["gpu"]["peak_sampled_mib"],
        **({"earlier_updates": earlier} if earlier else {}),
        "fixed_update": _difference(left["at"][update], right["at"][update]),
        "last_save": _difference(left["last"], right["last"]),
    }


def _duration(saves, cuts, check):
    prior = 0
    last = check(saves[-1])
    pairs = []
    for cut in cuts:
        ck = next((c for c in reversed(saves) if c["seconds"] <= cut), None)
        if ck is None or not prior < ck["seconds"] < saves[-1]["seconds"]:
            raise ValueError("Each cut needs a distinct earlier durable checkpoint")
        pairs.append({"cut_s": cut, **_difference(check(ck), last)})
        prior = ck["seconds"]
    return pairs


def study_inputs(info, split, precision):
    dataset = for_scope(info["scope"])
    method, seed, recipe = info["method"], info["seed"], info["recipe"]
    native = recipe == "native6h" and method == "nablamimic"
    if (
        info.get("timing_eligible") is not False
        or info["status"] != "completed"
        or not native
        and (recipe != "study" or method not in {"partymimic", "mimicnow", "xmimic"})
        or type(seed) is not int
        or seed < 0
        or dataset.protocol != split["protocol"]
        or "H100" not in info["gpu"]
        or type(info["budget_s"]) is not int
        or not 60 <= info["budget_s"] <= 86400
        or native
        and (info["budget_s"] != 21600 or info.get("observer_limit_s") != 22800)
        or any(
            info.get(k) != split[k]
            for k in ("protocol", "revision", "states", "fixture_sha256", "index_sha256", "names_sha256")
            if k in split
        )
    ):
        raise ValueError("Expected a completed, unranked study on the selected store")
    if precision and (method != "partymimic" or dataset is not FULL):
        raise ValueError("Velocity studies require PartyMimic on Full-323K")
    keys = ["commit", "adapter_sha256", "execution_sha256"]
    if method == "partymimic":
        keys.append("party_loader_sha256")
    elif native:
        keys.extend(("nabla_adapter_sha256", "nabla_train_sha256", "native_wrapper_sha256"))
    elif dataset is FULL or info.get("full_loader_sha256"):
        keys.append("full_loader_sha256")
    version = {k: info.get(k) for k in keys}
    if any(
        not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?" if k == "commit" else r"[0-9a-f]{64}", v or "")
        for k, v in version.items()
    ):
        raise ValueError("Invalid implementation identity")
    inputs = {
        "method": method,
        "recipe": recipe,
        "scope": dataset.scope,
        "budget_s": info["budget_s"],
        "implementation": version,
    }
    if not precision:
        layout = info.get("training_reference")
        if layout not in (None, "stream", *LAYOUTS):
            raise ValueError("Unknown motion representation")
        inputs["training_reference"] = layout
    return inputs


def collect(runs, store, *, update=None, before=None):
    """Use one algorithm, library, observer and budget. Keep each seed visible."""
    precision = update is not None
    updates = list(update) if isinstance(update, (list, tuple)) else [update]
    if (
        not runs
        or precision == (before is not None)
        or precision
        and (
            not updates
            or any(type(n) is not int or n <= 0 for n in updates)
            or updates != sorted(set(updates))
        )
        or not precision
        and (not before or any(type(cut) is not int or cut <= 0 for cut in before))
    ):
        raise ValueError("Supply runs and either increasing fixed updates or one or more observer cuts")
    split, bounds = selection(store, "dev", False)
    ids = {item[0] for item in bounds}
    if split["init"] != "p_init" or len(ids) != SIZES["dev"]:
        raise ValueError("Expected the pinned development split")
    cohort, runtime = {}, {}
    by_seed = defaultdict(dict)
    for run in runs:
        info = read(run / "run.json")
        inputs = study_inputs(info, split, precision)
        if cohort and cohort != inputs:
            raise ValueError("Mixed implementations or clocks")
        cohort = inputs
        limit = info["observer_limit_s"] if info["recipe"] == "native6h" else info["budget_s"]
        saves = ledger(run, limit)
        stats = training_metrics(run, info["method"]) | {"gpu": _telemetry(run, info), "saves": len(saves)}
        if stats["gpu"]["samples"] * stats["gpu"]["interval_s"] < saves[-1]["seconds"] * 0.9:
            raise ValueError("GPU sampler stopped before the final checkpoint")

        check = partial(_point, run, info=info, split=split, ids=ids, runtime=runtime)
        entry = by_seed[info["seed"]]
        if precision:
            layout = info["training_reference"]
            stats["loader_peak_bytes"] = _loader(run, info)
            args = read(run / "weights/args.json")
            args.pop("log_dir", None)
            by_name = {ck["file"]: ck for ck in saves}
            targets = [by_name.get(f"ckpt_{n:06d}.pt") for n in updates]
            if layout in entry or args["seed"] != info["seed"] or None in targets:
                raise ValueError("Duplicated layout, seed mismatch or absent update")
            if any(a["seconds"] >= b["seconds"] for a, b in pairwise(targets)):
                raise ValueError("Training updates occurred out of observer order")
            at = {n: check(ck) for n, ck in zip(updates, targets, strict=True)}
            entry[layout] = {
                "setup": (info["gpu"], info["gpu_sample_interval_s"], args, read(run / "environment.json")),
                "metrics": stats,
                "at": at,
                "last": at[updates[-1]] if targets[-1] == saves[-1] else check(saves[-1]),
            }
        else:
            if entry:
                raise ValueError("Duplicate study seed")
            entry.update(metrics=stats, prefixes=_duration(saves, before, check))
    pairs = [
        {"seed": seed, **(_precision(sides, updates) if precision else sides)}
        for seed, sides in sorted(by_seed.items())
    ]
    return {
        "schema": "g1-study-v1",
        "diagnostic_only": True,
        "contrast": "joint_velocity_precision" if precision else "training_duration",
        "protocol": split["protocol"],
        "split": "dev",
        "ids_sha256": split["ids_sha256"],
        "fixture_sha256": split["fixture_sha256"],
        "clips": len(ids),
        **cohort,
        **runtime,
        "pairs": pairs,
    }
