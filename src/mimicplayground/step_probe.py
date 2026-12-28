"""Optional single-process diagnostic of the MuJoCo stepping boundary."""

import ctypes as ct
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .sim import LIMIT, failed, mj


class Motion(ct.Structure):
    _fields_ = [
        (k, ct.c_void_p)
        for k in (
            "model",
            "data",
            "ref",
            "kp",
            "kd",
            "threshold",
            "tracked",
            "feet",
            "x",
            "targets",
            "pos",
            "ref_pos",
            "rot",
            "q",
            "centers",
        )
    ] + [("friction", ct.c_double), ("n", ct.c_int)]


def _bind(ep, model, ref, tracked, feet):
    """Validate every buffer once. Keep the backing objects alive until the episode ends."""
    n = len(ep.targets)
    threshold = LIMIT - 1e-6
    if (
        type(model) is not mj.MjModel
        or type(ref) is not mj.MjData
        or type(ep.d) is not mj.MjData
        or ref.model is not model
        or ep.d.model is not model
        or not 0 < n < 2147483647
    ):
        raise ValueError("Expected corresponding MuJoCo model and data")

    def array(a, shape, dtype=np.float64):
        if (
            a.shape != shape
            or a.dtype != dtype
            or not a.flags.c_contiguous
            or not a.flags.aligned
            or not a.flags.writeable
        ):
            raise ValueError(f"Expected aligned contiguous {dtype} data of shape {shape}")
        return a.ctypes.data

    if (
        np.any(tracked < 0)
        or np.any(tracked >= model.nbody)
        or np.any(feet < 0)
        or np.any(feet >= model.ngeom)
    ):
        raise ValueError("Invalid body or foot indices")
    binding = Motion(
        model._address,
        ep.d._address,
        ref._address,
        array(ep.kp, (29,)),
        array(ep.kd, (29,)),
        array(threshold, (29,)),
        array(tracked, (14,), np.int64),
        array(feet, (8,), np.int64),
        array(ep.x, (n + 10, 76), np.float32),
        array(ep.targets, (n, 29)),
        array(ep.pos, (n, 14, 3)),
        array(ep.ref, (n, 14, 3)),
        array(ep.rot, (n, 3, 3)),
        array(ep.q, (n, 29)),
        array(ep.feet, (n, 8, 3)),
        ep.friction,
        n,
    )
    binding.owners = (
        model,
        ep.d,
        ref,
        ep.kp,
        ep.kd,
        threshold,
        tracked,
        feet,
        ep.x,
        ep.targets,
        ep.pos,
        ep.ref,
        ep.rot,
        ep.q,
        ep.feet,
    )
    return binding


def compile_kernel():
    if sys.platform != "linux" or mj.__version__ != "3.7.0":
        raise ValueError("Requires Linux and the pinned MuJoCo 3.7.0 wheel")
    root = Path(mj.__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        out = Path(tmp) / "step.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O3",
                "-fPIC",
                "-shared",
                "-ffp-contract=off",
                "-I",
                str(root / "include"),
                str(Path(__file__).with_suffix(".c")),
                str(root / "libmujoco.so.3.7.0"),
                "-o",
                str(out),
            ],
            check=True,
        )
        lib = ct.CDLL(str(out))
    lib.check_abi.argtypes = [ct.c_int, ct.c_int]
    lib.check_abi.restype = ct.c_int
    if not lib.check_abi(mj.mj_version(), ct.sizeof(Motion)):
        raise ValueError("Incompatible MuJoCo / step ABI")
    advance = lib.advance
    advance.argtypes = [ct.POINTER(Motion), ct.c_int, ct.c_int]
    advance.restype = ct.c_int

    def step(ep, t, model, ref, ids, feet, action, target):
        if not 0 <= t < len(ep.targets):
            raise ValueError("Invalid control time")
        if t == 0:
            ep.native = _bind(ep, model, ref, ids, feet)
        if ep.native.owners[0] is not model or ep.native.owners[2] is not ref:
            raise ValueError("Cannot change the model or reference mid-episode")
        ep.prev = action
        ep.targets[t] = target
        sat = advance(ep.native, t, int(ep.delays[t]))
        if sat < 0:
            raise ValueError(f"Invalid integration in clip {ep.clip_id} at step {t}")
        ep.saturated += sat
        return failed(ep.d.qpos[2], ep.rot[t, 2, 2], ep.x[t + 1])

    return step
