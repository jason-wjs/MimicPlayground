"""Export trusted upstream checkpoints in an isolated training environment."""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch


def cpu_mimicnow(mn, tmp):
    # Only the Isaac Lab articulation construction requires the simulator. Use a
    # temporary CPU-only copy of the pinned upstream code, keeping all policy math.
    pkg = Path(tmp) / "mimicnow"
    shutil.copytree(mn / "mimicnow", pkg, ignore=shutil.ignore_patterns("__pycache__"))
    robot = pkg / "robot.py"
    constants, sep, _ = robot.read_text().partition("def _actuators(")
    if not sep:
        raise ValueError("Unexpected MimicNow robot module")
    robot.write_text(
        "\n".join(
            line
            for line in constants.splitlines()
            if not line.startswith(("from isaaclab", "import isaaclab"))
        )
    )
    (Path(tmp) / "data").symlink_to((mn / "data").resolve(), target_is_directory=True)
    sys.path.insert(0, tmp)


def actor(args, tmp):
    cpu_mimicnow(args.mn, tmp)
    from mimicnow.networks import Policy

    if args.method == "xmimic":
        # The legacy exporter otherwise traces len(q) as a constant batch size.
        bridge = Path(tmp) / "xm" / "tools"
        bridge.mkdir(parents=True)
        (bridge.parent / "assets").symlink_to((args.xm / "assets").resolve(), target_is_directory=True)
        points = (
            (args.xm / "tools/body_points.py")
            .read_text()
            .replace("goal.unflatten(-1, (-1, 73))", "goal.reshape(-1, 10, 73)")
        )
        (bridge / "body_points.py").write_text(
            points.replace("self.eye.expand(len(q), 3, 3)", "self.eye + zero.unsqueeze(-1)")
        )
        sys.path[:0] = [str(bridge), str(args.xm / "tools"), str(args.xm)]
        from mimicnow_actor import policy_for
        from xmimic_to_mimicnow import convert

        path = Path(tmp) / "converted.pt"
        convert(args.checkpoint, path)
    else:
        path = args.checkpoint
    ck = torch.load(path, map_location="cpu", weights_only=True)
    arch = ck["architecture"]
    if (ck["args"]["hist"], ck["args"]["goal_frames"]) != (10, 10):
        raise ValueError("Expected 10 history and 10 goal frames")
    build = policy_for(arch) if args.method == "xmimic" else Policy
    pi = build(
        99,
        730,
        hist=10,
        hidden=tuple(arch["policy_hidden"]),
        encoder_hidden=arch.get("encoder_hidden"),
        action_prior=arch.get("action_prior", "off"),
        action_prior_rho=arch.get("action_prior_rho", 0.0),
    )
    pi.load_state_dict(ck["pi"])
    return pi.eval()


def party(args):
    sys.path[:0] = [str(args.party / "src"), str(args.party / "tools")]
    import export_deploy_onnx as deploy

    deploy.networks.AMP_DTYPE = None
    pi, a = deploy.load(str(args.checkpoint))
    spec = deploy.SPEC
    if spec.name not in ("g1", "g1mj") or (a["hist"], a["goal_frames"], a.get("interface", "joint")) != (
        10,
        10,
        "joint",
    ):
        raise ValueError("Expected G1 full joint checkpoint with H=K=10")
    if a.get("obs_err", "none") == "none":
        return pi.eval(), False
    if a["obs_err"] != "kp":
        raise ValueError("Unknown PartyMimic observation")

    # The public MLP also observes wrist, ankle and head errors at the current pose.
    from partymimic.motion import sparse5_bodies
    from partymimic.rotations import so3_log, yaw_mat

    kin = deploy.Kinematics(spec, "cpu")
    bodies = sparse5_bodies(spec.tracked_bodies)[1:]

    class Keypoints(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.actor = pi
            self.register_buffer("q0", torch.tensor(spec.default_joint_pos_list()))

        def forward(self, history, goal, pose):
            r = pose[:, :18].reshape(-1, 3, 3)
            rotations = (yaw_mat(r).transpose(-1, -2) @ r).reshape(-1, 2, 3, 3)
            p, rot = kin.pose(rotations[:, 0], history[:, -1, :29] + self.q0, bodies)
            ref, target = kin.pose(rotations[:, 1], pose[:, 18:], bodies)
            angle = so3_log(target.transpose(-1, -2) @ rot)
            err = torch.cat(((p - ref)[:, 1:].flatten(1), angle[:, 1:].flatten(1), angle[:, 0]), -1)
            return self.actor(torch.cat((history, err[:, None].expand(-1, 10, -1)), -1), goal)

    return Keypoints().eval(), True


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=["partymimic", "mimicnow", "xmimic"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--mn", type=Path, default=Path("external/MimicNow"))
    p.add_argument("--xm", type=Path, default=Path("external/xmimic"))
    p.add_argument("--party", type=Path, default=Path("external/PartyMimic"))
    args = p.parse_args()
    torch.set_num_threads(1)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        pi, needs_pose = party(args) if args.method == "partymimic" else (actor(args, tmp), False)
        gen = torch.Generator().manual_seed(23)
        inputs = {
            "history": torch.randn(8, 10, 99, generator=gen) * 0.1,
            "goal": torch.randn(8, 730, generator=gen) * 0.1,
        }
        if needs_pose:
            r = torch.eye(3).flatten().repeat(8, 2)
            inputs["pose"] = torch.cat((r, inputs["history"][:, -1, :29] + 0.03), -1)
        import numpy as np

        # The single-controller path is the reference for both batch and scalar replay.
        expected = torch.cat([pi(*(x[None] for x in row)) for row in zip(*inputs.values())])
        torch.onnx.export(
            pi,
            tuple(inputs.values()),
            str(args.output),
            input_names=list(inputs),
            output_names=["action"],
            dynamic_axes={key: {0: "batch"} for key in (*inputs, "action")},
            opset_version=17,
            dynamo=False,
        )
        np.savez(
            args.output.with_suffix(".check.npz"),
            **{k: v.numpy() for k, v in inputs.items()},
            action=expected.numpy(),
        )
        print(json.dumps({"method": args.method, "path": str(args.output)}))


if __name__ == "__main__":
    main()
