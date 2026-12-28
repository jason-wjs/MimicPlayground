"""Check the streamed G1 reference, contacts, goals and sampler against upstream operations."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from party_train import from_store


@torch.no_grad()
def verify(store, device):
    from partymimic.kinematics import Kinematics
    from partymimic.robot import get_robot

    from mimicplayground.data import library

    meta, _ = library(store)
    states = meta["states_sha256"]
    del meta
    robot = get_robot("g1mj")
    kin = Kinematics(robot, device)
    feet = [robot.tracked_bodies.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
    eager, streamed = [from_store(store, robot, kin, device, dev=True, stream=s) for s in (False, True)]
    for lib in (eager, streamed):
        lib.set_interface("joint", robot.tracked_bodies, "none")
        lib.set_ref_contact(feet)
    if eager.names != streamed.names or len(eager.names) != 512:
        raise ValueError("Expected the full 512-clip development selection")
    ix = torch.arange(eager.num_frames, device=device)
    for name in ("clip_id", "clip_len", "clip_start", "clip_end", "bin_start", "bin_clip", "frame_bin"):
        if not torch.equal(getattr(eager, name), getattr(streamed, name)):
            raise ValueError(f"Different lookup table {name}")
    if not torch.equal(eager.ref_contact, streamed.ref_contact[ix]):
        raise ValueError("Mismatched stance labels")
    goal_diff = 0.0
    for indices in ix.split(4096):
        for a, b in zip(eager.ref_state(indices), streamed.ref_state(indices), strict=True):
            if not torch.equal(a, b):
                raise ValueError("Mismatched FP32 reference")
        goal_diff = max(goal_diff, (eager.goal(indices, 10) - streamed.goal(indices, 10)).abs().max().item())
    # The original CUDA sampler uses nondeterministic atomic sums.
    a, b = eager.bin_features(), streamed.bin_features()
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-3 if ix.is_cuda else 0)
    if goal_diff > 1e-6:
        raise ValueError(f"Goal mismatch {goal_diff}")
    return {
        "states_sha256": states,
        "device": device,
        "clips": len(eager.names),
        "frames": len(ix),
        "bins": eager.num_bins,
        "contact_elements": eager.ref_contact.numel(),
        "contact_mismatches": 0,
        "state_mismatches": 0,
        "goal_max_absolute_error": goal_diff,
        "bin_feature_max_absolute_error": (a - b).abs().max().item(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--repo", type=Path, default=Path("external/PartyMimic"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = p.parse_args()
    sys.path.insert(0, str(args.repo.resolve() / "src"))
    print(json.dumps(verify(args.store, args.device), indent=2))
