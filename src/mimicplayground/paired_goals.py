"""Convert verified qpos clips to S0 Sparse5 references in the same held-out order."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from .data import sha
from .evaluate import save
from .paired import HELDOUT, HELDOUT_SHA
from .paired_verify import manifest, verify_trajectory
from .robots import robot


def forward(model, r, pose):
    """Use the serial reference MJCF, even when A3 deployment uses the parallel linkage."""
    if model.jnt_type[0] != mj.mjtJoint.mjJNT_FREE or pose.shape[1:] != (36,):
        raise ValueError("Expected floating base and 29 ordered hinges")
    joints = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, name) for name in r.joints]
    bodies = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name) for name in r.sparse5]
    if min(*joints, *bodies) < 1 or len(set(joints)) != 29 or len(set(bodies)) != 6:
        raise ValueError("Missing or duplicated Sparse5 joint or tracked body")
    if np.any(model.jnt_type[joints] != mj.mjtJoint.mjJNT_HINGE):
        raise ValueError("Expected named hinges")
    dest = np.r_[np.arange(7), model.jnt_qposadr[joints]]
    data = mj.MjData(model)
    out = np.empty((len(pose), 6, 7), dtype=np.float32)
    for state, kp in zip(pose, out, strict=True):
        data.qpos[dest] = state
        mj.mj_kinematics(model, data)
        kp[:, :3] = data.xpos[bodies]
        kp[:, 3:] = data.xquat[bodies]
    return out


def load(folder, r):
    stamp = json.loads((folder / "goals.json").read_text())
    path = folder / "goals.npz"
    n = sum(HELDOUT.values())
    if (
        stamp["protocol"] != r.protocol
        or stamp["spec_sha256"] != r.spec_sha256
        or stamp["source_sha256"] != HELDOUT_SHA
        or stamp["goals_sha256"] != sha(path)
        or stamp["clips"] != n
    ):
        raise ValueError("Unexpected Paired reference identity")
    with np.load(path, allow_pickle=False) as z:
        initial, offsets, kp = z["initial"], z["offsets"], z["keypoints"]
    if (
        initial.shape != (n, 36)
        or offsets.shape != (n + 1,)
        or offsets.dtype != np.int64
        or offsets[0] != 0
        or offsets[-1] != len(kp)
        or np.min(np.diff(offsets)) < 2
        or kp.shape != (stamp["frames"], 6, 7)
        or not (initial.dtype == kp.dtype == np.float32)
    ):
        raise ValueError("Malformed Sparse5 clip bounds or references")
    for array in (kp, initial):
        norm = np.linalg.norm(array[..., 3:7], axis=-1)
        if not np.isfinite(array).all() or np.max(np.abs(norm - 1)) > 1e-3:
            raise ValueError("Nonfinite clip or invalid quaternion")
    return stamp, initial, offsets, kp


def build(index, verified, out, r):
    from s0_assets import registry
    from s0_bridge.sim2sim import runner

    r.verify(Path(registry.__file__).parent)
    spec = registry.get_robot_spec(r.name)
    rows, checksum = manifest(index, r, "heldout")
    proof = json.loads((verified / "verification.json").read_text())
    if (
        proof["protocol"] != r.protocol
        or proof["overlap"]
        or proof["heldout"]["manifest"] != checksum
        or proof["heldout"]["spec"] != r.spec_sha256
        or tuple(spec.joint_names) != r.joints
        or tuple(spec.sparse5_bodies) != r.sparse5
    ):
        raise ValueError("Robot, split or runtime differs from verification")
    model = mj.MjModel.from_xml_path(str(spec.mjcf_path))
    offsets = [0]
    first, targets = [], []
    digest = hashlib.sha256()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        base = Path(tmp) / "ready"
        base.mkdir(mode=0o700)
        for i, row in enumerate(rows):
            pose, record = verify_trajectory(Path(row["path"]).read_bytes(), row, r)
            digest.update(record["file_sha256"].encode())
            kp = runner._resample_kp(forward(model, r, pose), row["fps"], 50)
            # Check the accelerated gather against S0's supported root + joint format.
            if i in (0, HELDOUT["100style"]):
                probe = Path(tmp) / "probe.npz"
                np.savez(
                    probe,
                    joint_pos=pose[:, 7:],
                    joint_names=r.joints,
                    root_pos=pose[:, :3],
                    root_quat=pose[:, 3:7],
                    fps=row["fps"],
                )
                expected = runner.load_sparse5_motion_npz(probe, spec, target_fps=50)
                np.testing.assert_array_equal(kp, expected)
            targets.append(kp)
            offsets.append(offsets[-1] + len(kp))
            first.append(pose[0].copy())
        if digest.hexdigest() != proof["heldout_files_sha256"]:
            raise ValueError("Raw held-out files changed")
        path = base / "goals.npz"
        np.savez(
            path,
            initial=np.stack(first),
            offsets=np.asarray(offsets, np.int64),
            keypoints=np.concatenate(targets),
        )
        stamp = {
            "protocol": r.protocol,
            "clips": len(rows),
            "frames": offsets[-1],
            "spec_sha256": r.spec_sha256,
            "source_sha256": HELDOUT_SHA,
            "manifest_sha256": checksum,
            "raw_sha256": digest.hexdigest(),
            "goals_sha256": sha(path),
            "reference_xml_sha256": sha(spec.mjcf_path),
            "s0_runner_sha256": sha(runner.__file__),
            "builder_sha256": sha(__file__),
            "mujoco": mj.__version__,
            "fps": 50,
            "native_loader_checks": 2,
        }
        save(base / "goals.json", stamp)
        load(base, r)
        base.rename(out)
    return stamp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--robot", required=True)
    p.add_argument("--verified", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.index, a.verified, a.out, robot(a.robot)), indent=2))


if __name__ == "__main__":
    main()
