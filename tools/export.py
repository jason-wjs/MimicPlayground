"""Export trusted upstream checkpoints in an isolated training environment."""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch


def actor(args, tmp):
    # Only the Isaac Lab articulation construction requires the simulator. Use a
    # temporary CPU-only copy of the pinned upstream code, keeping all policy math.
    pkg = Path(tmp) / "mimicnow"
    shutil.copytree(args.mn / "mimicnow", pkg, ignore=shutil.ignore_patterns("__pycache__"))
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
    sys.path.insert(0, tmp)
    from mimicnow.networks import Policy

    if args.method == "xmimic":
        sys.path.insert(0, str(args.xm / "tools"))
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
    return pi.eval(), {"history": (1, 10, 99), "goal": (1, 730)}


def party(args):
    sys.path[:0] = [str(args.party / "src"), str(args.party / "tools")]
    import export_deploy_onnx as deploy
    from partymimic.motion import sparse5_bodies

    deploy.networks.AMP_DTYPE = None
    pi, a = deploy.load(str(args.checkpoint))
    spec = deploy.SPEC
    if spec.name not in ("g1", "g1mj") or (a["hist"], a["goal_frames"], a.get("interface", "joint")) != (
        10,
        10,
        "joint",
    ):
        raise ValueError("Expected G1 full joint checkpoint with H=K=10")
    model = deploy.DeployBlink(
        pi,
        10,
        10,
        29,
        a.get("obs_err", "none"),
        deploy.Kinematics(spec, "cpu") if a.get("obs_err", "none") != "none" else None,
        sparse5_bodies(spec.tracked_bodies),
        spec.default_joint_pos_list(),
    )
    return model.eval(), {
        "proprio": (930,),
        "root_quat_hist": (80,),
        "ref_joint_pos": (348,),
        "ref_root": (84,),
    }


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
        pi, shapes = party(args) if args.method == "partymimic" else actor(args, tmp)
        gen = torch.Generator().manual_seed(23)
        batch = {k: torch.randn(8, *shape, generator=gen) * 0.1 for k, shape in shapes.items()}
        if "root_quat_hist" in batch:
            for v in (batch["root_quat_hist"].view(-1, 4), batch["ref_root"].view(-1, 7)[:, 3:]):
                v[:, 0] += 1
                v /= v.norm(dim=-1, keepdim=True)
        inputs = list(zip(*batch.values()))
        import numpy as np

        expected = torch.stack([pi(*x) for x in inputs])
        torch.onnx.export(
            pi,
            inputs[0],
            str(args.output),
            input_names=list(shapes),
            output_names=["action"],
            opset_version=17,
            dynamo=False,
        )
        np.savez(
            args.output.with_suffix(".check.npz"),
            **{k: v.numpy() for k, v in batch.items()},
            action=expected.numpy(),
        )
        print(json.dumps({"method": args.method, "path": str(args.output), "inputs": shapes}))


if __name__ == "__main__":
    main()
