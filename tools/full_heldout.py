"""Build or replay G1 held-out candidates with a separate, non-leaderboard identity."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mimicplayground import data, full
from mimicplayground import full_heldout as held


def initial_positions(states, rows, mn):
    import torch
    from export import cpu_mimicnow

    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as temp:
        cpu_mimicnow(mn, temp)
        from mimicnow.kinematics import G1Kinematics
        from mimicnow.start_state import LegSeparator

        separator = LegSeparator(G1Kinematics("cpu"), "cpu", gap=0.01)
        q = states[[c["start"] for c in rows], 18:47]
        initial = separator(torch.from_numpy(q))[0].numpy()
    return initial, np.flatnonzero((q != initial).any(1))


def build(raw, store, out, mn):
    from full_build import checked_json, save_json

    if out.exists():
        raise FileExistsError("Choose a new held-out destination")
    # The pinned training manifest authenticates the source and qpos hashes used for disjointness.
    train, _ = full.library(store, verify=False)
    extra = train["motions"][data.CLIPS :]
    trained = {c["source_sha256"] for c in extra}
    content = {c["qpos_sha256"] for c in extra}
    del train, extra
    candidates = checked_json(raw / "heldout_manifest_full.json", full.HOLDOUT_SHA)["clips"]
    clips = []
    for row in candidates:
        if row["subset"] not in full.SUBSETS:
            continue
        values, info = full.convert((raw / row["motion"]).read_bytes(), row)
        if info["source_sha256"] in trained or info["qpos_sha256"] in content:
            raise ValueError("Held-out reference overlaps training")
        key = (row["subset"], row["source_motion"], *info["source_interval"])
        clips.append((key, info | {"source_frames": row["frames"]}, values))
    rows, arrays = [], []
    offset = 0
    for key, info, values in sorted(clips, key=lambda c: c[0]):
        n = len(values)
        rows.append(
            info
            | {
                "source_key": key,
                "subset": key[0],
                "resampled_frames": n,
                "start": offset,
                "end_inclusive": offset + n - 1,
            }
        )
        arrays.append(values)
        offset += n
    states = np.concatenate(arrays)
    unique, duplicates = held.validate(rows, states)
    initial, changed = initial_positions(states, rows, mn)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        target = Path(folder)
        np.save(target / "states.npy", states, allow_pickle=False)
        states_sha = data.sha(target / "states.npy")
        np.savez(
            target / "evaluation.npz", initial=initial, changed=changed, unique_ids=unique, states=states_sha
        )
        save_json(
            target / "library.json",
            {
                "dataset": held.SCOPE,
                "revision": held.REVISION,
                "selection_sha256": held.SELECTION_SHA,
                "states_sha256": states_sha,
                "training_index_sha256": full.INDEX_SHA,
                "control_fps": 50,
                "motion_count": len(rows),
                "num_frames": len(states),
                "motions": rows,
                "duplicates": duplicates,
            },
        )
        print(
            json.dumps(
                {
                    "adjusted": len(changed),
                    "unique": len(unique),
                    "states_sha256": states_sha,
                    "library_sha256": data.sha(target / "library.json"),
                    "fixture_sha256": data.sha(target / "evaluation.npz"),
                }
            ),
            flush=True,
        )
        held.library(target)
        target.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="cmd", required=True)
    b = commands.add_parser("build")
    b.add_argument("--raw", type=Path, required=True)
    b.add_argument("--full", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--mn", type=Path, default=ROOT / "external/MimicNow")
    audit = commands.add_parser("audit", help="Scan training windows for exact held-out joint trajectories")
    audit.add_argument("--full", type=Path, required=True)
    audit.add_argument("--store", type=Path, required=True)
    e = commands.add_parser("evaluate")
    e.add_argument("onnx", type=Path)
    e.add_argument("--store", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--xml", type=Path, default=ROOT / "external/MimicNow/data/g1_description/g1_29dof.xml")
    e.add_argument("--unique", action="store_true")
    e.add_argument("--resume", action="store_true")
    e.add_argument("--profiles", nargs="+", default=["nominal"])
    e.add_argument("--workers", type=int, default=1)
    e.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if args.cmd == "build":
        build(args.raw, args.full, args.out, args.mn)
    elif args.cmd == "audit":
        print(json.dumps(held.audit(args.full, args.store), indent=2, allow_nan=False))
    else:
        from mimicplayground.evaluate import evaluate

        result = evaluate(
            args.onnx,
            args.xml,
            args.out,
            args.store,
            args.workers,
            batch=args.batch,
            profiles=args.profiles,
            resume=args.resume,
            prepared=held.selection(args.store, args.unique),
        )
        print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
