"""Freeze evaluation IDs and MimicNow's 1 cm start correction without editing references."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from export import cpu_mimicnow

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mimicplayground.data import library, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    args = parser.parse_args()
    meta, states = library(args.store)
    taxonomy = args.store / "curricula/bones_seed_categories.json"
    groups = json.loads(taxonomy.read_text())
    if groups["library_sha256"] != sha(args.store / "library.json"):
        raise ValueError("Curriculum and motion library disagree")
    starts = np.array([c["start"] for c in meta["motions"]])
    sizes = np.diff(starts, append=len(states))
    height = np.maximum.reduceat(states[:, 2], starts) - np.minimum.reduceat(states[:, 2], starts)
    speed = np.maximum.reduceat(np.linalg.norm(states[:, 15:18], axis=1), starts)
    # Systematic sampling from the taxonomy, then duration, height range and turning speed.
    rng = np.random.default_rng(42)
    order = np.lexsort(
        (rng.random(len(starts)), speed // 2, height // 0.25, sizes // 200, groups["clip_group_ids"])
    )
    slots = np.array([int(f"{i:012b}"[::-1], 2) for i in range(4096)])
    edges = np.arange(len(slots) + 1) * len(order) // len(slots)
    ids = order[rng.integers(edges[slots], edges[slots + 1])]
    if len(np.unique(ids)) != len(slots):
        raise ValueError("Overlapping evaluation strata")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        cpu_mimicnow(ROOT / "external/MimicNow", tmp)
        from mimicnow.kinematics import G1Kinematics
        from mimicnow.start_state import LegSeparator

        separator = LegSeparator(G1Kinematics("cpu"), "cpu", gap=0.01)
        q = torch.from_numpy(states[starts, 18:47])
        initial = torch.cat([separator(batch)[0] for batch in q.split(2048)]).numpy()
    changed = np.flatnonzero((initial != q.numpy()).any(1))
    tmp = args.store / "evaluation.tmp.npz"
    np.savez(tmp, ids=ids, initial=initial, states=meta["states_sha256"], changed=changed)
    tmp.replace(args.store / "evaluation.npz")
    print(json.dumps({"adjusted": len(changed), "evaluation_sha256": sha(args.store / "evaluation.npz")}))


if __name__ == "__main__":
    main()
