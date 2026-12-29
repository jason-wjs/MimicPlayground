"""Separate the deployed XMimic tensors from metadata and the trainer's action fixture."""

import json

import numpy as np

from .compare import read
from .sim import Policy


def _layout(archive, run, update, states):
    if not {"meta", "enc.0.w", "dec.0.w"}.issubset(archive.files):
        raise ValueError("Missing XMimic metadata or first layer")
    meta = json.loads(str(archive["meta"]))
    args = read(run / "weights/args.json")
    if (
        not isinstance(meta, dict)
        or meta.get("args") != args
        or meta.get("iteration") != update
        or meta.get("training_states_sha256") != states
    ):
        raise ValueError("XMimic checkpoint metadata disagrees with its training run")
    shapes = {}
    for name, width in (("obs_norm", 99), ("goal_norm", 730)):
        shapes[name + ".count"] = ()
        shapes[name + ".mean"] = shapes[name + ".var"] = (width,)
    for block, output in (("enc", 32), ("dec", 29)):
        widths = args[block + "_hidden"]
        if isinstance(widths, str):
            widths = widths.split(",")
        # The actor's first input width depends on the optional body features.
        weight = archive[block + ".0.w"]
        if weight.ndim != 2:
            raise ValueError("Malformed XMimic input layer")
        n = weight.shape[0]
        for i, m in enumerate([*map(int, widths), output]):
            shapes[f"{block}.{i}.w"] = (n, m)
            shapes[f"{block}.{i}.b"] = (m,)
            n = m
    names = {*shapes, "test_oh", "test_g", "test_a", "meta"}
    if len(archive.files) != len(names) or set(archive.files) != names:
        raise ValueError("Unknown or missing XMimic actor arrays")
    return shapes


def _array(archive, name, shape):
    x = archive[name]
    if x.shape != shape or x.dtype != np.float32 or not x.size or not np.isfinite(x).all():
        raise ValueError(f"Malformed XMimic array {name}")
    if name.endswith((".var", ".count")) and np.any(x < 0):
        raise ValueError("Invalid XMimic normalization statistics")
    return x


def _delta(a, b):
    return float(np.max(np.abs(a.astype(np.float64) - b)))


def compare(first, second, file, update, states):
    """Compare two verified archives and evaluate both exports on identical native inputs."""
    a, b = (run / "weights" / file for run in (first, second))
    with np.load(a, allow_pickle=False) as left, np.load(b, allow_pickle=False) as right:
        shapes = _layout(left, first, update, states)
        if shapes != _layout(right, second, update, states):
            raise ValueError("Mismatched XMimic model dimensions")
        changed = 0
        for name, shape in shapes.items():
            x, y = (_array(z, name, shape) for z in (left, right))
            changed += x.tobytes() != y.tobytes()
        inputs = {}
        for key, name, shape in (("history", "test_oh", (4, 10, 99)), ("goal", "test_g", (4, 730))):
            x, y = (_array(z, name, shape) for z in (left, right))
            if x.tobytes() != y.tobytes():
                raise ValueError("XMimic checkpoints contain different action fixture inputs")
            inputs[key] = x
        actions = [_array(z, "test_a", (4, 29)) for z in (left, right)]
    predictions = [Policy(run / "eval" / file / "policy.onnx").run(inputs) for run in (first, second)]
    return {
        "tensor_count": len(shapes),
        "changed_tensors": changed,
        "fixture_rows": len(inputs["history"]),
        "native_max_abs_delta": _delta(*actions),
        "onnx_max_abs_delta": _delta(*predictions),
        "native_onnx_relative_peak": [
            _delta(pred, ref) / max(1.0, float(np.abs(ref).max()))
            for pred, ref in zip(predictions, actions, strict=True)
        ],
    }
