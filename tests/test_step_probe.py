"""Check the experimental step boundary against CPU MuJoCo on every subcommand."""

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from mimicplayground.data import examples
from mimicplayground.g1 import Q0, SCALE, TRACKED
from mimicplayground.sim import PROFILES, Episode, build_model, mj
from mimicplayground.step_probe import compile_kernel

XML = Path("external/MimicNow/data/g1_description/g1_29dof.xml")


@pytest.fixture(scope="module")
def kernel():
    if not XML.exists() or sys.platform != "linux" or not shutil.which("cc"):
        pytest.skip("This optional probe requires G1, Linux and a C compiler")
    return compile_kernel()


@pytest.mark.parametrize("profile", PROFILES)
def test_kernel_conserves_forces_and_kinematics(kernel, profile):
    model = build_model(XML)
    ref = mj.MjData(model)
    tracked = np.array([model.body(n).id for n in TRACKED])
    feet = np.flatnonzero(
        np.isin(model.geom_bodyid, tracked[[3, 6]]) & (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
    )
    rng = np.random.default_rng(151)
    pairs = [
        [Episode(model, x, x[0, 18:47], i, profile) for _ in range(2)] for i, (_, x) in enumerate(examples())
    ]
    delays = set()
    for t in range(48):
        for a, b in pairs:
            action = rng.normal(size=29) * (9 if t > 20 else 0.04)
            target = Q0 + SCALE * action
            delays.add(int(a.delays[t]))
            ended = a.step(t, model, ref, tracked, feet, action, target)
            assert kernel(b, t, model, ref, tracked, feet, action, target) == ended
            for key in ("qpos", "qvel", "ctrl", "qacc_warmstart", "actuator_force"):
                assert np.array_equal(getattr(a.d, key), getattr(b.d, key)), key
            for key in ("targets", "rot", "pos", "ref", "q", "feet"):
                assert np.array_equal(getattr(a, key)[t], getattr(b, key)[t]), key
            assert a.saturated == b.saturated
    assert all(a.saturated > 0 for a, b in pairs)
    if profile == "dr":
        assert delays == {1, 2, 3, 4}


def test_invalid_shapes_cannot_reach_native_code(kernel):
    model = build_model(XML)
    ref = mj.MjData(model)
    x = next(iter(examples()))[1]
    ep = Episode(model, x, x[0, 18:47], 0, "nominal")
    for t in [-1, 0, 101]:
        with pytest.raises(ValueError):
            kernel(ep, t, model, ref, np.arange(14), np.arange(9), Q0, Q0)


def test_sweep_compares_both_paths_with_same_batches(kernel):
    from mimicplayground.replay_benchmark import sweep, synthetic

    class Quiet:
        pose = False

        def run(self, inputs):
            return np.zeros((len(inputs["history"]), 29), np.float32)

    original = Episode.step
    results = sweep(build_model(XML), Quiet(), synthetic(4), "dr", [3], 1, kernel=kernel)
    assert Episode.step is original
    assert [r["engine"] for r in results] == ["reference", "compiled_step"]
    assert all(r["different_clips"] == 0 and r["batch"] == 3 and r["steps"] > 0 for r in results)
    with pytest.raises(ValueError):
        sweep(None, None, synthetic(4), "dr", [4, 2], 1, kernel=kernel)


def test_sweep_fails_closed_if_compiled_step_differs_or_raises(kernel):
    from mimicplayground.replay_benchmark import sweep, synthetic

    class Quiet:
        pose = False

        def run(self, inputs):
            return np.zeros((len(inputs["history"]), 29), np.float32)

    original = Episode.step

    def bad(ep, *args):
        original(ep, *args)
        return True

    with pytest.raises(ValueError, match="reference"):
        sweep(build_model(XML), Quiet(), synthetic(4), "nominal", [2], 1, kernel=bad)
    assert Episode.step is original

    def broken(*args):
        raise RuntimeError("test")

    with pytest.raises(RuntimeError, match="test"):
        sweep(build_model(XML), Quiet(), synthetic(4), "nominal", [2], 1, kernel=broken)
    assert Episode.step is original
