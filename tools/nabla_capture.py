"""Capture private BONES probes for independent ONNX-to-JAX replay checks."""

import argparse
import os
from pathlib import Path

import mujoco as mj
import numpy as np

from mimicplayground import nabla, sim
from mimicplayground.catalog import BONES
from mimicplayground.evaluate import selection
from mimicplayground.g1 import Q0, SCALE, TRACKED


def capture(model, policy, states, clips):
    """Keep the tenth decision and the preceding sensor history from eight real rollouts."""
    if not policy.residual:
        raise ValueError("Expected a NablaMimic residual controller")
    ids = np.array([model.body(n).id for n in TRACKED])
    feet = np.flatnonzero(
        np.isin(model.geom_bodyid, ids[[3, 6]]) & (model.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
    )
    ref = mj.MjData(model)
    samples = []
    for i, lo, hi, initial in clips:
        if hi - lo < 11:
            continue
        profile = sim.PROFILES[len(samples) % len(sim.PROFILES)]
        ep = sim.Episode(model, states[lo:hi], initial, i, profile)
        orientations = []
        for t in range(10):
            ep.observe(t, None)
            orientations.append(ep.rot[t].copy())
            frames = ep.x[t : t + 10]
            inputs = {"history": ep.hist[None], "reference": nabla.reference(frames[None])}
            action, residual = policy.predict(inputs)
            if t == 9:
                samples.append(
                    {
                        "history": ep.hist.copy(),
                        "reference": inputs["reference"][0],
                        "frames": frames,
                        "robot": orientations,
                        "action": action[0],
                        "residual": residual[0],
                        "clip": i,
                        "profile": profile,
                    }
                )
            elif ep.step(t, model, ref, ids, feet, residual[0], Q0 + SCALE * action[0]):
                break
        if len(samples) == 8:
            return {k: np.asarray([sample[k] for sample in samples]) for k in samples[0]}
    raise ValueError("Too few quick clips reached the tenth decision")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument(
        "--xml", type=Path, default=Path("external/MimicNow/data/g1_description/g1_29dof.xml")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    identity, clips = selection(args.store, "quick", False)
    if identity["protocol"] != BONES.protocol:
        raise ValueError("Expected the BONES-129514 evaluation fixture")
    states = np.load(args.store / "states.npy", mmap_mode="r", allow_pickle=False)
    samples = capture(sim.build_model(args.xml), sim.Policy(args.policy), states, clips)
    # This contains licensed reference frames. Keep it separate from the synthetic ONNX checks.
    with open(args.output, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
        np.savez(f, **samples)


if __name__ == "__main__":
    main()
