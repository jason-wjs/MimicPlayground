"""An explicit, versioned boundary between mplay and a trusted external G1 trainer."""

import math
import re
from statistics import median

import numpy as np

from .data import sha

METHODS = {"partymimic": "PartyMimic", "mimicnow": "MimicNow", "xmimic": "xmimic", "nablamimic": "NablaMimic"}


def identify(info, implementations):
    """Group seeds only if they have the same algorithm, source commit and adapter."""
    method = info["method"]
    if method in METHODS:
        if "external_adapter_sha256" in info:
            raise ValueError("An external adapter cannot claim a built-in method")
        # Older observer revisions can change logging without changing the
        # trainer. Compare the upstream and training-specific inputs directly.
        version = tuple(
            info.get(key)
            for key in (
                "commit",
                "party_loader_sha256",
                "full_loader_sha256",
                "nabla_adapter_sha256",
                "training_reference",
            )
        )
        if (
            info["recipe"] not in ("official", "budget30")
            or implementations.setdefault(method, version) != version
        ):
            raise ValueError("Incompatible built-in recipe, upstream or motion representation")
        return
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", method) or info["recipe"] not in ("official", "budget30"):
        raise ValueError("Invalid external method or recipe")
    source = tuple(info.get(k) for k in ("commit", "external_adapter_sha256", "adapter_contract_sha256"))
    if (
        not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", source[0] or "")
        or not all(re.fullmatch("[0-9a-f]{64}", v or "") for v in source[1:])
        or implementations.setdefault(method, source) != source
    ):
        raise ValueError("Missing or inconsistent external adapter identity")


def resolve(method, path):
    if method in METHODS:
        if path is not None:
            raise ValueError("An external adapter cannot override a built-in method")
        return None
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", method):
        raise ValueError("Invalid method name")
    if path is None or path.suffix != ".py" or not path.is_file():
        raise ValueError("A new method requires --adapter with a trusted Python file")
    return path.resolve()


def train(path, py, store, weights, seed, smoke, recipe):
    return [
        py,
        "-u",
        str(path),
        "train",
        "--store",
        str(store),
        "--out",
        str(weights),
        "--seed",
        str(seed),
        "--recipe",
        recipe,
        "--budget-s",
        "1800",
        *(["--smoke"] if smoke else []),
    ]


def export(path, py, info, source, policy):
    # Never load executable paths from the submitted run or its training command.
    path = resolve(info["method"], path)
    if path is None or sha(path) != info.get("external_adapter_sha256"):
        raise ValueError("Expected the same trusted adapter used for training")
    return [
        str(py.absolute()),
        "-u",
        str(path),
        "export",
        "--checkpoint",
        str(source.resolve()),
        "--onnx",
        str(policy.resolve()),
    ]


def check_fixture(path):
    """Catch incompatible exports before caching a policy for a long replay."""
    shapes = {
        "history": (8, 10, 99),
        "goal": (8, 730),
        "action": (8, 29),
        "pose": (8, 47),
        "reference": (8, 10, 68),
        "residual": (8, 29),
    }
    with np.load(path, allow_pickle=False) as fixture:
        if set(fixture.files) not in (
            {"history", "goal", "action"},
            {"history", "goal", "action", "pose"},
            {"history", "reference", "action", "residual"},
        ):
            raise ValueError("Expected a supported G1 parity fixture")
        for name, array in fixture.items():
            if array.dtype != np.float32 or array.shape != shapes[name] or not np.isfinite(array).all():
                raise ValueError(f"Invalid parity tensor {name}")


def metrics(rows):
    previous, steps = -1, 0
    rates = []
    for row in rows:
        try:
            update, n = int(row["iteration"]), int(row["sim_steps"])
            rate, loss = float(row["it_per_s"]), float(row["loss"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError("Malformed adapter training log") from e
        if not (
            update > previous and n >= steps and math.isfinite(rate) and rate > 0 and math.isfinite(loss)
        ):
            raise ValueError("Nonfinite or nonmonotone adapter training log")
        previous, steps = update, n
        rates.append(rate)
    return {"last_logged_iteration": previous, "logged_steps": steps, "median_iters_s": median(rates)}
