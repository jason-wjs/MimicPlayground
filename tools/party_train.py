"""PartyMimic adapter for the shared 50 Hz store. Leave training code untouched."""

import json
import runpy
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

CHUNK = 262144


class HalfVelocity:
    """Round joint velocities once. Gather the requested frames before upcasting."""

    def __init__(self, values):
        self.values = values

    def __getitem__(self, key):
        return self.values[key].float()

    def norm(self, *, dim):
        # The diversity sampler only needs one scalar per frame.
        if dim != -1:
            raise ValueError("Compact joint velocities support per-frame norms")
        result = torch.empty(len(self.values), device=self.values.device, dtype=torch.float32)
        for start in range(0, len(result), CHUNK):
            rows = slice(start, start + CHUNK)
            result[rows] = self[rows].norm(dim=-1)
        return result


def compact_states(lib, frames, device):
    n = len(frames)
    pose = torch.empty((n, 47), dtype=torch.float32, device=device)
    velocity = torch.empty((n, 29), dtype=torch.float16, device=device)
    lib.root_v_local = torch.empty((n, 3), dtype=torch.float32, device=device)
    lib.root_w_local = torch.empty_like(lib.root_v_local)
    for start in range(0, n, CHUNK):
        rows = slice(start, start + CHUNK)
        block = torch.from_numpy(frames[rows]).to(device)
        pose[rows].copy_(block[:, :47])
        velocity[rows].copy_(block[:, 47:])
        rotation = block[:, 3:12].reshape(-1, 3, 3).mT
        lib.root_v_local[rows] = (rotation @ block[:, 12:15, None]).squeeze(-1)
        lib.root_w_local[rows] = (rotation @ block[:, 15:18, None]).squeeze(-1)
        del rotation, block
    lib.qd = HalfVelocity(velocity)
    return pose


def from_store(path, robot, kin, device, *, dev=False, compact=False):
    from partymimic.motion import BIN_FRAMES, MotionLib, _LazyBodies

    from mimicplayground.g1 import JOINTS

    if list(robot.joint_names) != JOINTS:
        raise ValueError("G1 joint order mismatch")
    root = Path(path)
    motions = json.loads((root / "library.json").read_text())["motions"]
    frames = np.load(root / "states.npy", mmap_mode="c")
    if dev:
        with np.load(root / "evaluation.npz") as fixture:
            motions = [motions[i] for i in fixture["ids"][:512]]
        frames = np.concatenate([frames[c["start"] : c["end_inclusive"] + 1] for c in motions])
    if compact and torch.device(device).type == "cuda":
        # 47 FP32 + 29 FP16 + 6 local velocity floats and 2 int64 lookup tables.
        # Leave room for contact initialization, training, graphs and the allocator.
        required = len(frames) * 286 + 19 * 1024**3
        if torch.cuda.mem_get_info(device)[0] < required:
            raise RuntimeError("Insufficient free GPU memory for the compact PartyMimic reference")
    lib = MotionLib.__new__(MotionLib)
    lib.names = [m["name"] for m in motions]
    lib.kin, lib.device, lib.lazy_fk = kin, device, True
    lib.num_frames = len(frames)
    lengths = np.array([m["resampled_frames"] for m in motions])
    starts = np.cumsum(lengths) - lengths
    if starts[-1] + lengths[-1] != len(frames):
        raise ValueError("Broken packed motion lengths")
    lib.clip_start = torch.as_tensor(starts, device=device)
    lib.clip_len = torch.as_tensor(lengths, device=device)
    lib.clip_end = lib.clip_start + lib.clip_len - 1
    lib.clip_id = torch.repeat_interleave(torch.arange(len(starts), device=device), lib.clip_len)
    states = compact_states(lib, frames, device) if compact else torch.from_numpy(frames).to(device)
    lib.root_p = states[:, :3]
    lib.root_R = states[:, 3:12].reshape(-1, 3, 3)
    lib.root_v, lib.root_w = states[:, 12:15], states[:, 15:18]
    lib.q = states[:, 18:47]
    lib.root_gz = lib.root_R[:, 2, 2]
    if not compact:
        lib.qd = states[:, 47:]
        lib.root_v_local = (lib.root_R.mT @ lib.root_v.unsqueeze(-1)).squeeze(-1)
        lib.root_w_local = (lib.root_R.mT @ lib.root_w.unsqueeze(-1)).squeeze(-1)
    lib.body_p, lib.body_R, lib.body_v, lib.body_w = (_LazyBodies(lib, k) for k in range(4))
    bins = np.concatenate([np.arange(s, s + n, BIN_FRAMES) for s, n in zip(starts, lengths)])
    lib.bin_start = torch.as_tensor(bins, device=device)
    lib.bin_clip = lib.clip_id[lib.bin_start]
    lib.num_bins = len(bins)
    if compact:
        lib.frame_bin = torch.empty(len(frames), device=device, dtype=torch.long)
        for start in range(0, len(frames), CHUNK):
            ids = torch.arange(start, min(start + CHUNK, len(frames)), device=device)
            lib.frame_bin[start : start + CHUNK] = torch.searchsorted(lib.bin_start, ids, right=True) - 1
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
            print(
                f"compact-qd frames={len(frames)} peak_allocated_bytes={torch.cuda.max_memory_allocated(device)}",
                flush=True,
            )
    else:
        lib.frame_bin = (
            torch.searchsorted(lib.bin_start, torch.arange(len(frames), device=device), right=True) - 1
        )
    return lib


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.path.insert(0, str(Path(sys.argv.pop(1)) / "src"))
    from partymimic.motion import MotionLib

    # Native eval creates one simulation per clip. Limit it to the fixed dev set.
    dev = "--dev-eval" in sys.argv
    if dev:
        sys.argv.remove("--dev-eval")
    compact = "--compact-qd" in sys.argv
    if compact:
        if dev:
            raise ValueError("Velocity packing is training-only")
        sys.argv.remove("--compact-qd")
    MotionLib.from_dir = staticmethod(partial(from_store, dev=dev, compact=compact))
    runpy.run_module("partymimic.evaluate" if dev else "partymimic.train", run_name="__main__")
