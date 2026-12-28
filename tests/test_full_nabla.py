"""Check how the optional fourth cohort member is bound to the common G1 simulator."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mimicplayground import data, full_heldout, full_nabla, sim
from mimicplayground.g1 import Q0, SCALE
from tools import full_nabla_probe as probe

XML = Path("external/MimicNow/data/g1_description/g1_29dof.xml")


@pytest.mark.skipif(not XML.exists(), reason="fetch the pinned MuJoCo XML first")
@pytest.mark.parametrize("profile", sim.PROFILES)
def test_probe_confirms_history_delay_target_and_padding(profile):
    model = sim.build_model(XML)
    frames = next(data.examples())[1][:19].copy()
    frames[:, 18] += np.arange(len(frames)) * 0.002
    initial = Q0 + 0.001
    scale = np.full(29, 0.25)
    limits = np.tile([-1.0, 1.0], (29, 1))

    class Actor:
        pose = False
        residual = True

        def predict(self, inputs):
            residual = np.full((1, 29), 0.013, np.float32)
            target = np.clip(inputs["reference"][:, 1, :29] + Q0 + scale * residual, *limits.T)
            return (target - Q0) / SCALE, residual

    trace = probe.Trace(Actor())
    sim.rollouts(model, trace, [(4, frames, initial)], profile)
    sample = probe.check_trace(model, frames, initial, 4, profile, trace.rows, scale, limits)
    assert sample["history"].shape == (10, 99) and sample["reference"].shape == (10, 68)
    np.testing.assert_array_equal(sample["frames"], frames[9:19])
    np.testing.assert_allclose(sample["history"][1:, 64:93], 0.013)
    with pytest.raises(AssertionError):
        probe.check_trace(model, frames, Q0, 4, profile, trace.rows, scale, limits)
    with pytest.raises(AssertionError):
        probe.check_trace(model, frames, initial, 4, profile, trace.rows, scale * 2, limits)
    trace.rows[-1][1][-1, 0] += 0.01
    with pytest.raises(AssertionError):
        probe.check_trace(model, frames, initial, 4, profile, trace.rows, scale, limits)


def test_training_checks_recipe_and_terminal_save(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.mkdir()
    info = {"seed": 1, "recipe": "budget30", "commit": full_nabla.REVISION}
    config = {
        "seed": 1,
        "git_commit": full_nabla.REVISION,
        "git_dirty": False,
        "residual_action": True,
        "anchor_to_decoder": True,
        "obs_mode": "anchor_ori",
        "hist_len": 10,
        "ws_shards": 8,
        "ws_swap": 320,
        "ckpt_every": 64,
        "horizon": 64,
    }
    path = weights / "config.json"
    path.write_text(json.dumps(config))
    stats = {"last_logged_iteration": 2890}
    monkeypatch.setattr(full_nabla.nabla_audit, "training_metrics", lambda run: stats)
    record = {"file": "ckpt_002880.npz"}
    assert full_nabla.training(tmp_path, info, record) == stats
    with pytest.raises(ValueError, match="last save"):
        full_nabla.training(tmp_path, info, {"file": "ckpt_002816.npz"})
    for key, value in (("hist_len", 9), ("residual_action", False), ("ws_swap", 2000), ("seed", 2)):
        path.write_text(json.dumps(config | {key: value}))
        with pytest.raises(ValueError, match="recipe"):
            full_nabla.training(tmp_path, info, record)


def test_probe_checks_real_and_synthetic_parity_and_private_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(full_nabla, "training", lambda *a: None)
    policy = tmp_path / "policy.onnx"
    fixture = tmp_path / "heldout-probe.npz"
    policy.write_bytes(b"policy")
    fixture.write_bytes(b"private file")
    parity = {"jax_action_max_abs": 1e-6, "jax_residual_max_abs": 5e-6}
    synthetic = tmp_path / "jax-parity.json"
    synthetic.write_text(json.dumps(parity))
    path = tmp_path / "heldout-parity.json"
    report = parity | {
        "selection_sha256": full_heldout.SELECTION_SHA,
        "xml_sha256": full_heldout.XML_SHA,
        "fixture_sha256": full_heldout.FIXTURE_SHA,
        "private_probe_sha256": data.sha(fixture),
        "policy_sha256": data.sha(policy),
        "source_sha256": "weights",
        "capture_sha256": data.sha(Path(probe.__file__)),
        "verifier_sha256": data.sha(full_nabla.TOOLS / "nabla_parity.py"),
        "decisions": 10,
        "profiles": {"nominal": 3, "delay20": 3, "dr": 2},
    }

    def verify():
        full_nabla.verify(tmp_path, {}, {"sha256": "weights"}, policy)

    path.write_text(json.dumps(report))
    verify()
    for change in (
        {"jax_action_max_abs": 0.05},
        {"jax_residual_max_abs": float("nan")},
        {"decisions": 9},
        {"profiles": {"nominal": 8}},
        {"source_sha256": "other"},
        {"xml_sha256": "other"},
    ):
        path.write_text(json.dumps(report | change))
        with pytest.raises(ValueError):
            verify()
    path.write_text(json.dumps(report))
    fixture.write_bytes(b"changed")
    with pytest.raises(ValueError, match="validation"):
        verify()
