"""Exercise the XMimic NPZ bridge with a tiny synthetic actor. No learned weights."""

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from export import actor


def main():
    torch.manual_seed(9)
    with tempfile.TemporaryDirectory() as tmp:
        # Initialize CPU-only upstream imports with the same pinned network definitions.
        args = SimpleNamespace(
            mn=Path("external/MimicNow"), method="mimicnow", checkpoint=Path("runs/mimicnow_seed0.pt")
        )
        actor(args, tmp)
        sys.path.insert(0, str(Path("external/xmimic/tools").resolve()))
        from mimicnow_actor import policy_for

        cfg = {
            "hist": 10,
            "goal_frames": 10,
            "pi_skip": 3,
            "pi_body": 3,
            "action_prior_rho": 0.25,
            "dec_hidden": [64, 32],
            "enc_hidden": [64, 32],
        }
        net = policy_for(cfg)(
            99,
            730,
            hist=10,
            hidden=cfg["dec_hidden"],
            encoder_hidden=cfg["enc_hidden"],
            action_prior="reference_pd",
            action_prior_rho=0.25,
        ).eval()
        hist = torch.randn(4, 10, 99)
        goal = torch.randn(4, 730)
        data = {
            "meta": json.dumps({"args": cfg, "iteration": 1}),
            "test_oh": hist.numpy(),
            "test_g": goal.numpy(),
            "test_a": net(hist, goal).detach().numpy(),
        }
        for name, v in net.state_dict().items():
            if name.startswith(("enc.", "dec.")):
                group, index, attr = name.split(".")
                suffix = "w" if attr == "weight" else "b"
                data[f"{group}.{int(index) // 2}.{suffix}"] = v.numpy().T
            if name.startswith(("obs_norm.", "goal_norm.")):
                data[name] = v.numpy()
        np.savez("runs/synthetic-xmimic.npz", **data)


if __name__ == "__main__":
    main()
