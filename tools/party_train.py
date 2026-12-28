"""PartyMimic adapter for the shared 50 Hz store. Leave training code untouched."""

import json
import runpy
import sys
from pathlib import Path

import numpy as np
import torch


def from_store(path, robot, kin, device):
    from partymimic.motion import BIN_FRAMES, MotionLib, _LazyBodies

    from mimicplayground.g1 import JOINTS

    if list(robot.joint_names) != JOINTS:
        raise ValueError("G1 joint order mismatch")
    root = Path(path)
    motions = json.loads((root / "library.json").read_text())["motions"]
    frames = np.load(root / "states.npy", mmap_mode="c")
    lib = MotionLib.__new__(MotionLib)
    lib.names = [m["name"] for m in motions]
    lib.kin, lib.device, lib.lazy_fk = kin, device, True
    lib.num_frames = len(frames)
    starts = np.array([m["start"] for m in motions])
    lengths = np.array([m["resampled_frames"] for m in motions])
    lib.clip_start = torch.as_tensor(starts, device=device)
    lib.clip_len = torch.as_tensor(lengths, device=device)
    lib.clip_end = lib.clip_start + lib.clip_len - 1
    lib.clip_id = torch.repeat_interleave(torch.arange(len(starts), device=device), lib.clip_len)
    states = torch.from_numpy(frames).to(device)
    lib.root_p = states[:, :3]
    lib.root_R = states[:, 3:12].reshape(-1, 3, 3)
    lib.root_v, lib.root_w = states[:, 12:15], states[:, 15:18]
    lib.q, lib.qd = states[:, 18:47], states[:, 47:]
    lib.root_gz = lib.root_R[:, 2, 2]
    lib.root_v_local = (lib.root_R.mT @ lib.root_v.unsqueeze(-1)).squeeze(-1)
    lib.root_w_local = (lib.root_R.mT @ lib.root_w.unsqueeze(-1)).squeeze(-1)
    lib.body_p, lib.body_R, lib.body_v, lib.body_w = (_LazyBodies(lib, k) for k in range(4))
    bins = np.concatenate([np.arange(s, s + n, BIN_FRAMES) for s, n in zip(starts, lengths)])
    lib.bin_start = torch.as_tensor(bins, device=device)
    lib.bin_clip = lib.clip_id[lib.bin_start]
    lib.num_bins = len(bins)
    lib.frame_bin = (
        torch.searchsorted(lib.bin_start, torch.arange(len(frames), device=device), right=True) - 1
    )
    return lib


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.path.insert(0, str(Path(sys.argv.pop(1)) / "src"))
    from partymimic.motion import MotionLib

    MotionLib.from_dir = staticmethod(from_store)
    runpy.run_module("partymimic.train", run_name="__main__")
