"""Cross-check exported probes against the pinned JAX environment, actor and motor commands on CPU."""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mimicplayground.g1 import Q0, SCALE
from mimicplayground.nabla_cache import kinematics


def parity(weights, probes):
    import jax
    import jax.numpy as jnp
    from nablamimic import env, nets
    from nablamimic.motion import MotionLibrary

    cfg = env.EnvConfig(dr=False, reset_noise=False, obs_noise=False, residual_action=True)
    model, _ = env.build_model(cfg)
    starts = np.arange(8) * 10
    lib = MotionLibrary(
        **kinematics(model, probes["frames"].reshape(-1, 76)),
        names=list(map(str, starts)),
        starts=starts,
        last=np.repeat(starts + 9, 10),
        fps=50,
        bodies=env.BM_BODIES,
    )
    tracker = env.TrackingEnv(lib, cfg)
    nets.set_matmul_precision("highest")
    params = {
        name: [(weights[f"{name}_{i}_weight"], weights[f"{name}_{i}_bias"]) for i in range(5)]
        for name in ("enc", "dec")
    }
    params["anchor_dec"] = jnp.zeros(6)
    hist = probes["history"].reshape(-1, 99)
    pos = np.zeros((len(hist), 36), np.float32)
    for mat, row in zip(probes["robot"].reshape(-1, 9), pos, strict=True):
        q = np.empty(4)
        mj.mju_mat2Quat(q, mat.astype(np.float64))
        row[3:7] = q
    pos[:, 7:] = hist[:, :29] + Q0
    vel = np.concatenate([np.zeros((len(hist), 3)), hist[:, 58:61], hist[:, 29:58]], axis=1)
    xi = tracker.sample_xi(jax.random.PRNGKey(0))

    def proprio(qpos, qvel, previous):
        return tracker.proprio(SimpleNamespace(qpos=qpos, qvel=qvel), xi, previous)

    observations = jax.vmap(proprio)(pos, vel, hist[:, 64:93])
    d = mj.MjData(model)
    residuals, actions = [], []
    for start in starts:
        d.qpos[:] = pos[start + 9]
        mj.mj_kinematics(model, d)
        dx = SimpleNamespace(xpos=jnp.asarray(d.xpos), xquat=jnp.asarray(d.xquat))
        state = SimpleNamespace(dx=dx, frame=start, hist=observations[start : start + 10])
        inputs = tracker.policy_obs(state, None)
        residual = nets.actor_apply(params, *inputs)
        target = tracker.ctrl_of(residual, start)
        residuals.append(np.asarray(residual))
        actions.append((np.asarray(target) - Q0) / SCALE)

    result = {}
    for name, expected in (("action", actions), ("residual", residuals)):
        np.testing.assert_allclose(probes[name], expected, atol=1e-4, rtol=1e-5)
        result[f"jax_{name}_max_abs"] = float(np.max(abs(probes[name] - expected)))
    return result


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    with (
        np.load(args.checkpoint, allow_pickle=False) as weights,
        np.load(args.fixture, allow_pickle=False) as data,
    ):
        print(json.dumps(parity(weights, data)))


if __name__ == "__main__":
    main()
