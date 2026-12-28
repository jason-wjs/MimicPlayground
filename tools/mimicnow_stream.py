"""Build MimicNow's compact tensors directly, without the transient full FP32 GPU copy."""

import json
import runpy
import time
from pathlib import Path

import numpy as np


def init_streamed(self, directory, kin, device, reserve_gib=26, *, chunk=262144):
    import torch
    from mimicnow.compact_motion import HalfField
    from mimicnow.motion import BIN_FRAMES

    started = time.monotonic()
    root = Path(directory)
    meta = json.loads((root / "library.json").read_text())
    frames = np.load(root / "states.npy", mmap_mode="r", allow_pickle=False)
    n = meta["num_frames"]
    if frames.dtype != np.float32 or frames.shape != (n, 76) or chunk <= 0:
        raise ValueError("Expected packed 76-component states and a positive chunk")
    self.kin, self.device, self.states, self.num_frames = kin, device, None, n
    clips = meta["motions"]
    self.names = [c["name"] for c in clips]
    lengths = np.asarray([c["resampled_frames"] for c in clips], dtype=np.int64)
    starts = np.cumsum(lengths) - lengths
    if (
        lengths.min() < 2
        or lengths.sum() != n
        or any(c["start"] != s for c, s in zip(clips, starts, strict=True))
    ):
        raise ValueError("Invalid motion boundaries")
    # The last frame belongs to its predecessor's bin, even at a multiple of 50.
    counts = (lengths - 2) // BIN_FRAMES + 1
    self.num_bins = int(counts.sum())
    gpu = torch.device(device).type == "cuda"
    if gpu:
        free, _ = torch.cuda.mem_get_info(device)
        packed = n * (3 * 4 + 73 * 2 + 4 + 8) + self.num_bins * 16 + len(clips) * 24 + chunk * 76 * 4
        if free < packed + reserve_gib * 1024**3:
            raise RuntimeError(
                f"Compact reference needs {packed / 1024**3:.2f} GiB plus {reserve_gib:g} GiB reserve"
            )
    del meta, clips
    self.root_p = torch.empty((n, 3), device=device, dtype=torch.float32)
    half = torch.empty((n, 73), device=device, dtype=torch.float16)
    for start in range(0, n, chunk):
        rows = slice(start, start + chunk)
        block = torch.from_numpy(frames[rows].copy()).to(device)
        self.root_p[rows].copy_(block[:, :3])
        half[rows].copy_(block[:, 3:])
        del block
    self.root_R = HalfField(half[:, :9], (3, 3))
    self.root_v = HalfField(half[:, 9:12], (3,))
    self.root_w = HalfField(half[:, 12:15], (3,))
    self.q = HalfField(half[:, 15:44], (29,))
    self.qd = HalfField(half[:, 44:], (29,))
    self.clip_start = torch.as_tensor(starts, device=device)
    self.clip_len = torch.as_tensor(lengths, device=device)
    self.clip_end = self.clip_start + self.clip_len - 1
    self.clip_id = torch.repeat_interleave(
        torch.arange(len(lengths), dtype=torch.int32, device=device), self.clip_len, output_size=n
    )
    owners = np.repeat(np.arange(len(lengths), dtype=np.int64), counts)
    offsets = np.cumsum(counts) - counts
    bins = starts[owners] + (np.arange(self.num_bins) - offsets[owners]) * BIN_FRAMES
    self.bin_clip = torch.as_tensor(owners, device=device)
    self.bin_start = torch.as_tensor(bins, device=device)
    self.frame_bin = torch.empty(n, dtype=torch.int64, device=device)
    for start in range(0, n, chunk):
        ix = torch.arange(start, min(n, start + chunk), device=device)
        self.frame_bin[start : start + chunk] = torch.searchsorted(self.bin_start, ix, right=True) - 1
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    print(
        json.dumps(
            {
                "loader": "mimicnow_stream",
                "frames": n,
                "clips": len(lengths),
                "bin_count": self.num_bins,
                "elapsed_s": time.monotonic() - started,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if gpu else None,
            }
        ),
        flush=True,
    )


def bin_features(motion, block):
    """Accumulate the 38 curriculum features a block at a time, in frame order."""
    import torch

    if block < 1:
        raise ValueError("Expected a positive frame block")
    counts = torch.zeros(motion.num_bins, device=motion.device)
    sums = torch.zeros(motion.num_bins, 38, device=motion.device)
    for start in range(0, motion.num_frames, block):
        rows = slice(start, start + block)
        rotation = motion.root_R[rows]
        velocity = motion.root_v[rows]
        features = torch.cat(
            (
                motion.root_p[rows, 2:3],
                rotation[:, 2, :],
                velocity[:, :2].norm(dim=-1, keepdim=True),
                velocity[:, 2:3],
                torch.einsum("nji,nj->ni", rotation, motion.root_w[rows]),
                motion.q[rows],
            ),
            dim=-1,
        )
        bins = motion.frame_bin[rows]
        counts.index_add_(0, bins, torch.ones(len(bins), device=motion.device))
        sums.index_add_(0, bins, features)
    return sums / counts.clamp_min(1)[:, None]


def streamed_rarity(
    motion, clusters=1024, iters=12, seed=0, chunk=200000, return_labels=False, *, frames_per_block=262144
):
    """Match the upstream standardized k-means curriculum without expanding all half fields."""
    import torch

    with torch.no_grad():
        features = bin_features(motion, frames_per_block)
        features = (features - features.mean(0)) / features.std(0).clamp_min(1e-6)
        features[:, :9] *= 2
        bins = motion.num_bins
        k = min(bins, clusters)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        chosen = torch.randperm(bins, generator=generator)[:k].to(features.device)
        centers = features[chosen].clone()
        for _ in range(iters):
            labels = torch.cat([torch.cdist(x, centers).argmin(1) for x in features.split(chunk)])
            counts = torch.bincount(labels, minlength=k).float()
            centers = torch.zeros_like(centers).index_add_(0, labels, features) / counts.clamp_min(1)[:, None]
            empty = counts == 0
            if empty.any():
                indices = torch.randint(bins, (int(empty.sum()),), generator=generator)
                centers[empty] = features[indices.to(features.device)]
        rarity = 1.0 / (counts[labels] / bins * k).clamp_min(1e-6)
        return (rarity, labels) if return_labels else rarity


if __name__ == "__main__":
    # Start the upstream process timer before importing its Torch modules.
    upstream = runpy.run_path("scripts/train.py")
    from mimicnow import failure_segment_reset
    from mimicnow.compact_motion import CompactMotionLib

    CompactMotionLib.__init__ = init_streamed
    failure_segment_reset.reference_rarity = streamed_rarity
    upstream["main"]()
