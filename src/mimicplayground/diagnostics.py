"""Publish comparable 512-clip diagnostics while full CPU replays are pending."""

import re

from .adapter import identify
from .boards import evidence, nominal_trace
from .catalog import for_scope
from .compare import RULES, read
from .data import sha
from .evaluate import SIZES, selection
from .gpu_window import training_samples
from .sim import PROFILES
from .train import CKPT, training_metrics

MEASURES = (
    "failed",
    "steps",
    "mpjpe_mm",
    "joint_mae_deg",
    "root_xy_cm",
    "progress",
    "saturation",
    "target_rate_rad_s",
)


def ledger(run, budget):
    """Validate the save order, the observer budget and the final weight digest."""
    saves, seen = read(run / "checkpoints.json"), set()
    previous = 0
    for ck in saves:
        file = ck["file"]
        if (
            file in seen
            or not CKPT.fullmatch(file)
            or not previous < ck["seconds"] <= budget
            or not re.fullmatch("[a-f0-9]{64}", ck["sha256"])
        ):
            raise ValueError("Invalid checkpoint ledger")
        previous = ck["seconds"]
        seen.add(file)
    if not saves or sha(run / "weights" / saves[-1]["file"]) != saves[-1]["sha256"]:
        raise ValueError("Missing or changed final checkpoint")
    return saves


def _coverage(source, info, saves, dev):
    """A dev copy can hold just the final weight. Require the same original training ledger."""
    origin = read(source / "run.json")
    if (
        any(
            origin.get(k) != info.get(k)
            for k in (
                "commit",
                "adapter_sha256",
                "external_adapter_sha256",
                "adapter_contract_sha256",
                "protocol",
                "revision",
                "states",
                "fixture_sha256",
                "started_utc",
            )
        )
        or read(source / "checkpoints.json") != saves
    ):
        raise ValueError("Different training ledger for nominal evidence")
    trace = nominal_trace(source, reference=dev)
    last = trace[-1]
    failed = dev["profiles"]["nominal"]["failed"]
    if last["full_nominal"] and last["failure_floor"] < failed:
        raise ValueError("Nominal result contradicts development failures")
    last["failure_floor"] = max(failed, last["failure_floor"])
    return trace


def benchmark_inputs(run, info, identity, implementations):
    """Admit completed benchmark runs on the same store as the selected dev clips."""
    spec = for_scope(info["scope"])
    seed = info["seed"]
    if (
        spec.protocol != identity["protocol"]
        or info["protocol"] != spec.protocol
        or info["recipe"] not in ("budget30", "official")
        or type(seed) is not int
        or seed < 0
        or info["status"] != "completed"
        or info["budget_s"] != RULES["budget_s"]
        or info.get("timing_eligible", True) is not True
        or (run / "pilot.txt").exists()
        or "H100" not in info["gpu"]
        or not re.fullmatch("[a-f0-9]{40}(?:[a-f0-9]{24})?", info["commit"])
        or not re.fullmatch("[a-f0-9]{64}", info["adapter_sha256"])
        or any(
            info.get(k) != identity[k]
            for k in ("revision", "states", "fixture_sha256", "index_sha256", "names_sha256")
            if k in identity
        )
    ):
        raise ValueError("Incompatible training run")
    identify(info, implementations)
    return spec


def collect(runs, store, *, gpu_log=None, period=15, coverage_from=None):
    """Recompute the last-save dev observations. Publish no trajectories or run paths."""
    identity, bounds = selection(store, "dev", False)
    ids = {b[0] for b in bounds}
    if len(ids) != SIZES["dev"] or identity["init"] != "p_init":
        raise ValueError("Expected the pinned development split")
    methods, seen = {}, set()
    sources = {}
    for root in coverage_from or ():
        original = read(root / "run.json")
        key = tuple(original[k] for k in ("scope", "method", "recipe", "seed"))
        if key in sources:
            raise ValueError("Duplicate source for nominal evidence")
        sources[key] = root
    dataset = runtime = None
    rows = []
    for run in runs:
        info = read(run / "run.json")
        recipe, seed, method = info["recipe"], info["seed"], info["method"]
        spec = benchmark_inputs(run, info, identity, methods.setdefault(recipe, {}))
        if (dataset and spec != dataset) or (method, recipe, seed) in seen:
            raise ValueError("Duplicate or incompatible training run")
        dataset = spec
        seen.add((method, recipe, seed))
        saves = ledger(run, info["budget_s"])
        ck, n = saves[-1], len(saves)
        d = evidence(run / "eval" / ck["file"], "dev", ck, info, expected_ids=ids)
        actual = {k: d[k] for k in ("mujoco", "ort", "xml_sha256")}
        if any(d.get(k) != v for k, v in identity.items()) or (runtime and runtime != actual):
            raise ValueError("Different replay selections or solver versions")
        runtime = actual
        source = sources.pop((spec.scope, method, recipe, seed), None)
        metrics = training_metrics(run, method)
        gpu = (
            training_samples(gpu_log, info, read(run / "environment.json"), ck["seconds"], period)
            if gpu_log is not None
            else None
        )
        rows.append(
            {
                "method": method,
                "seed": seed,
                "recipe": recipe,
                "saved": n,
                "checkpoint_s": ck["seconds"],
                "checkpoint_sha256": ck["sha256"],
                "policy_sha256": d["policy_sha256"],
                "onnx_max_abs_error": d["onnx_max_abs_error"],
                "upstream": info["commit"],
                "adapter_sha256": info["adapter_sha256"],
                **{k: info[k] for k in ("external_adapter_sha256", "adapter_contract_sha256") if k in info},
                **metrics,
                **({"gpu_samples": gpu} if gpu else {}),
                **({"nominal_trace": _coverage(source, info, saves, d)} if source else {}),
                "profiles": {p: {k: d["profiles"][p][k] for k in MEASURES} for p in PROFILES},
            }
        )
    if sources:
        raise ValueError("No matching development run for nominal evidence")
    if not rows:
        raise ValueError("Provide at least one run")
    return {
        "schema": "g1-dev-v1",
        "diagnostic_only": True,
        "scope": dataset.scope,
        "protocol": dataset.protocol,
        "split": "dev",
        "clips": len(ids),
        "fixture_sha256": identity["fixture_sha256"],
        "ids_sha256": identity["ids_sha256"],
        **runtime,
        "runs": sorted(rows, key=lambda r: (r["recipe"], r["method"], r["seed"])),
    }
