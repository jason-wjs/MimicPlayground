"""Export the BONES residual actor and a batch of deterministic parity probes."""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


from mimicplayground.g1 import Q0, SCALE
from mimicplayground.nabla import reference


def network(data, name, sizes):
    layers = []
    for i, (n, m) in enumerate(itertools.pairwise(sizes)):
        layer = torch.nn.Linear(n, m)
        w = data[f"{name}_{i}_weight"]
        b = data[f"{name}_{i}_bias"]
        if w.shape != (n, m) or b.shape != (m,):
            raise ValueError("Unexpected BONES actor dimensions")
        layer.weight.data.copy_(torch.from_numpy(w.T))
        layer.bias.data.copy_(torch.from_numpy(b))
        layers.extend([layer, torch.nn.ELU()])
    return torch.nn.Sequential(*layers[:-1])


def waist(q):
    """Pelvis to torso in G1's joint order, Rz(yaw) Rx(roll) Ry(pitch)."""
    cy, cr, cp = torch.cos(q[:, 12:15]).unbind(-1)
    sy, sr, sp = torch.sin(q[:, 12:15]).unbind(-1)
    return torch.stack(
        (
            cy * cp - sy * sr * sp,
            -sy * cr,
            cy * sp + sy * sr * cp,
            sy * cp + cy * sr * sp,
            cy * cr,
            sy * sp - cy * sr * cp,
            -cr * sp,
            sr,
            cr * cp,
        ),
        dim=-1,
    ).reshape(-1, 3, 3)


class Actor(torch.nn.Module):
    def __init__(self, data):
        super().__init__()
        hidden = (2048, 1024, 512, 256)
        self.encoder = network(data, "enc", (680, *hidden, 32))
        self.decoder = network(data, "dec", (32 + 930 + 6, *hidden, 29))
        self.register_buffer("q0", torch.tensor(Q0, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(SCALE, dtype=torch.float32))
        self.register_buffer("nabla_scale", torch.from_numpy(data["action_scale"]))
        self.register_buffer("limits", torch.from_numpy(data["ctrlrange"]))
        self.register_buffer("weights", torch.tensor([1.0] * 29 + [0.2] * 29 + [0.5] * 3 + [1.0] * 32))

    def forward(self, history, reference):
        # The last six shared features are the first two columns of R_body.T @ R_ref.
        cols = history[:, -1, 93:].reshape(-1, 3, 2)
        third = torch.cross(cols[:, :, 0], cols[:, :, 1], dim=-1)
        relative = torch.cat([cols, third.unsqueeze(-1)], dim=2)
        torso = waist(history[:, -1]).transpose(-1, -2) @ relative @ waist(reference[:, 0])
        anchor = torch.cat([torso[:, :, 0], torso[:, :, 1]], dim=-1)
        z = torch.tanh(self.encoder(reference.flatten(1)))
        proprio = (history[:, :, :93] * self.weights).flatten(1)
        residual = self.decoder(torch.cat([z, proprio, anchor], dim=-1))
        base = reference[:, 1, :29] + self.q0
        target = torch.clamp(base + residual * self.nabla_scale, self.limits[:, 0], self.limits[:, 1])
        return (target - self.q0) / self.scale, residual


def probes():
    rng = np.random.default_rng(23)

    def rotations():
        # A nontrivial orientation at every step, including pitch and roll.
        a = np.eye(3) + rng.normal(size=(8, 10, 3, 3)) * 0.18
        u, _, v = np.linalg.svd(a)
        return (u @ v).astype(np.float32)

    robot, target = rotations(), rotations()
    frames = rng.normal(size=(8, 10, 76)).astype(np.float32) * 0.2
    frames[:, :, 2] += 0.75
    frames[:, :, 3:12] = target.reshape(8, 10, 9)
    frames[:, :, 18:47] += Q0
    hist = rng.normal(size=(8, 10, 99)).astype(np.float32) * 0.15
    hist[:, :, 61:64] = -robot[:, :, 2]
    hist[:, :, 93:] = (robot.swapaxes(-1, -2) @ target[:, :1])[..., :2].reshape(8, 10, 6)
    return {"history": hist, "reference": reference(frames)}, frames, robot


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with np.load(args.checkpoint, allow_pickle=False) as data:
        actor = Actor(data).eval()
    fixtures, frames, robot = probes()
    inputs = tuple(torch.from_numpy(v) for v in fixtures.values())
    outputs = ("action", "residual")
    single = [actor(*(x[i : i + 1] for x in inputs)) for i in range(8)]
    torch.onnx.export(
        actor,
        inputs,
        str(args.output),
        input_names=list(fixtures),
        output_names=list(outputs),
        dynamic_axes={key: {0: "batch"} for key in (*fixtures, *outputs)},
        opset_version=17,
        dynamo=False,
    )
    np.savez(
        args.output.with_suffix(".check.npz"),
        **fixtures,
        **{name: torch.cat([x[i] for x in single]).numpy() for i, name in enumerate(outputs)},
        frames=frames,
        robot=robot,
    )


if __name__ == "__main__":
    main()
