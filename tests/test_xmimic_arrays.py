import json
from itertools import pairwise

import numpy as np
import pytest

from mimicplayground import xmimic_arrays

FILE = "ckpt_001000.npz"


def _actor(path, **changes):
    weights = path / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    cfg = {"log_dir": str(weights), "enc_hidden": "2", "dec_hidden": "3,2"}
    (weights / "args.json").write_text(json.dumps(cfg))
    data = {
        "meta": json.dumps({"iteration": 1000, "args": cfg, "training_states_sha256": "a" * 64}),
        "test_g": np.zeros((4, 730), np.float32),
        "test_oh": np.zeros((4, 10, 99), np.float32),
        "test_a": np.ones((4, 29), np.float32),
    }
    for name, width in (("obs_norm", 99), ("goal_norm", 730)):
        data[name + ".count"] = np.float32(4)
        data[name + ".mean"] = np.zeros(width, np.float32)
        data[name + ".var"] = np.ones(width, np.float32)
    for name, dims in (("enc", (730, 2, 32)), ("dec", (1022, 3, 2, 29))):
        for i, (a, b) in enumerate(pairwise(dims)):
            data[f"{name}.{i}.w"] = np.ones((a, b), np.float32)
            data[f"{name}.{i}.b"] = np.zeros(b, np.float32)
    for key, value in changes.items():
        if value is None:
            del data[key]
        else:
            data[key] = value
    np.savez(weights / FILE, **data)


@pytest.fixture
def actors(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    _actor(first)
    _actor(second)

    class Policy:
        def __init__(self, path):
            assert path.name == "policy.onnx" and path.parent.name == FILE

        def run(self, feed):
            assert feed["history"].shape == (4, 10, 99) and feed["goal"].shape == (4, 730)
            return np.ones((4, 29), np.float32)

    monkeypatch.setattr(xmimic_arrays, "Policy", Policy)
    return first, second


def test_native_action_fixture_can_change_without_an_actor_change(actors):
    _, second = actors
    _actor(second, test_a=np.full((4, 29), 1.025, np.float32))
    result = xmimic_arrays.compare(*actors, FILE, 1000, "a" * 64)
    assert result == {
        "tensor_count": 16,
        "changed_tensors": 0,
        "fixture_rows": 4,
        "native_max_abs_delta": pytest.approx(0.025),
        "onnx_max_abs_delta": 0,
        "native_onnx_relative_peak": [0, pytest.approx(0.025 / 1.025)],
    }


def test_compare_includes_normalization_and_detects_bit_differences(actors):
    _actor(
        actors[1],
        **{"obs_norm.count": np.float32(5), "dec.2.b": np.full(29, -0.0, np.float32)},
    )
    assert xmimic_arrays.compare(*actors, FILE, 1000, "a" * 64)["changed_tensors"] == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"meta": "{}"},
        {"enc.0.b": None},
        {"enc.0.w": None},
        {"dec.0.w": np.float32(0)},
        {"extra": np.array([5])},
        {"test_g": np.ones((4, 730), np.float32)},
        {"test_oh": np.zeros((3, 10, 99), np.float32)},
        {"test_a": np.ones((4, 29), np.float64)},
        {"goal_norm.var": np.full(730, -1, np.float32)},
        {"enc.0.w": np.full((730, 2), np.nan, np.float32)},
        {"dec.0.w": np.ones((1, 3), np.float32)},
        {"test_a": np.array([object()])},
    ],
)
def test_unmatched_inputs_or_damaged_tensor_evidence_are_rejected(actors, bad):
    _actor(actors[1], **bad)
    with pytest.raises(ValueError):
        xmimic_arrays.compare(*actors, FILE, 1000, "a" * 64)


def test_reject_wrong_training_identity(actors):
    with pytest.raises(ValueError):
        xmimic_arrays.compare(*actors, FILE, 1000, "b" * 64)
    with pytest.raises(ValueError):
        xmimic_arrays.compare(*actors, FILE, 2000, "a" * 64)
