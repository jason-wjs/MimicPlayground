"""A CPU-only G1 onboarding example. Fit joint setpoints on four synthetic trajectories."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np


def train(a):
    if not a.smoke or json.loads((a.store / "library.json").read_text())["dataset"] != "synthetic":
        raise ValueError("This example is for --smoke only")
    started = time.monotonic()
    states = np.load(a.store / "states.npy", allow_pickle=False)
    # The first synthetic reference is the neutral G1 posture. Fit the gain
    # at each joint using independent ridge regressions, one pass over the store.
    neutral = states[0, 18:47]
    x = states[:, 18:47] - neutral
    y = x * np.float32(2.5)
    gain = np.sum(x * y, axis=0) / (np.sum(x * x, axis=0) + 0.01)
    loss = float(np.mean((x * gain - y) ** 2))
    a.out.mkdir()
    with (a.out / "train_log.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("iteration", "sim_steps", "loss", "it_per_s"))
        writer.writerow((1, 0, loss, 1 / (time.monotonic() - started)))
    pending = a.out / "pending.npz"
    np.savez(pending, neutral=neutral, gain=gain, seed=a.seed)
    pending.rename(a.out / "ckpt_000001.npz")


def export(a):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    with np.load(a.checkpoint, allow_pickle=False) as ck:
        neutral, gain, seed = ck["neutral"], ck["gain"], int(ck["seed"])
    rng = np.random.default_rng(seed)
    hist = rng.standard_normal((8, 10, 99), dtype=np.float32)
    goal = rng.standard_normal((8, 730), dtype=np.float32)
    # The first predicted joint-position vector follows 15 root features.
    action = (goal[:, 15:44] - neutral) * gain
    values = {"joints": np.arange(15, 44, dtype=np.int64), "neutral": neutral, "gain": gain}

    def tensor(name, *shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, ["batch", *shape])

    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["goal", "joints"], ["q"], axis=1),
            helper.make_node("Sub", ["q", "neutral"], ["x"]),
            helper.make_node("Mul", ["x", "gain"], ["action"]),
        ],
        "linear-smoke",
        [tensor("history", 10, 99), tensor("goal", 730)],
        [tensor("action", 29)],
        initializer=[numpy_helper.from_array(v, name=k) for k, v in values.items()],
    )
    model = helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, a.onnx)
    np.savez(a.onnx.with_suffix(".check.npz"), history=hist, goal=goal, action=action)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    t = sub.add_parser("train")
    t.set_defaults(fn=train)
    t.add_argument("--store", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--recipe", choices=["official", "budget30"], required=True)
    t.add_argument("--budget-s", type=int, required=True)
    t.add_argument("--smoke", action="store_true")
    e = sub.add_parser("export")
    e.set_defaults(fn=export)
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--onnx", type=Path, required=True)
    a = parser.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
