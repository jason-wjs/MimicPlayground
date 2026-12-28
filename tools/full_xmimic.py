"""XMimic entry point for Full-323K. Run in the pinned upstream checkout via mplay train."""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def check_training_store(cfg, motion):
    """Require Full-323K identity on the actual loaded motion, after mplay's file-level checks."""
    import numpy as np

    from mimicplayground import data, full

    root = Path(cfg.bones_store)
    if cfg.bones_clip_list or cfg.bones_limit or not motion.is_compact:
        raise ValueError("Full-323K requires the complete compact motion store")
    if (
        data.sha(root / "selection.json") != full.SELECTION_SHA
        or data.sha(root / "compact.json") != full.COMPACT_SHA
        or len(motion.names) != full.CLIPS
        or full.digest("\n".join(motion.names)) != full.NAMES_SHA
        or motion.num_frames != full.FRAMES
        or motion.num_bins != full.INTERVALS
        or motion.num_joints != 29
        or motion.library_sha256 != full.STATES_SHA
    ):
        raise ValueError("XMimic loaded a different Full-323K store")
    from xmimic import practice, real_pass

    # Upstream uses fixed-size, zero-padded tables. Grow capacity without dropping starts.
    rows = [
        len(np.load(root / "compact" / name, mmap_mode="r", allow_pickle=False))
        for name in ("moments.npy", "postures.npy")
    ]
    practice.MOMENTS = max(practice.MOMENTS, *rows)
    practice.FIRST = max(practice.FIRST, 4096)
    real_pass.ROOM = max(real_pass.ROOM, (full.CLIPS + cfg.num_envs - 1) // cfg.num_envs + 1)
    print(
        f"[{full.SCOPE}] XMimic tables: MOMENTS={practice.MOMENTS} FIRST={practice.FIRST} ROOM={real_pass.ROOM}",
        flush=True,
    )


def main():
    # Keep the upstream CLI, execution directory, and hardware-specific startup unchanged.
    sys.path.insert(0, str(Path.cwd()))
    from xmimic import bones_benchmark

    bones_benchmark.check_training_store = check_training_store
    runpy.run_path(str(Path.cwd() / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
