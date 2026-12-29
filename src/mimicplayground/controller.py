"""One independent G1 policy stream for offline simulators."""

import numpy as np

from . import g1, nabla


def _array(value, shape, name, dtype=np.float64):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu":
        raise ValueError(f"Expected {name} with shape {shape}")
    a = a.astype(dtype, copy=False)
    if not np.isfinite(a).all():
        raise ValueError(f"Non-finite {name}")
    return a


def _rotations(r):
    if not np.allclose(r.swapaxes(-1, -2) @ r, np.eye(3), atol=1e-4, rtol=0) or np.any(np.linalg.det(r) <= 0):
        raise ValueError("Expected proper rotation matrices")


def _window(frames):
    frames = np.asarray(frames)
    if frames.ndim != 2 or not 2 <= len(frames) <= 11:
        raise ValueError("Expected the current frame and one to ten future frames")
    frames = _array(frames, (len(frames), 76), "reference", np.float32)
    _rotations(frames[:, 3:12].reshape(-1, 3, 3))
    if len(frames) < 11:
        frames = np.pad(frames, ((0, 11 - len(frames)), (0, 0)), mode="edge")
    return frames


class G1Controller:
    """Stateful scalar inference. Each instance owns exactly one simulated robot's history.

    Pass a verified sim.Policy or use from_onnx. Joint sensors and returned targets
    follow the supplied joint names. Stored reference frames always use SDK order.
    """

    def __init__(self, policy, *, joints=g1.JOINTS):
        names = tuple(joints)
        if len(names) != len(g1.JOINTS) or set(names) != set(g1.JOINTS):
            raise ValueError("Expected a permutation of the 29 G1 joint names")
        self._sdk = np.array([names.index(j) for j in g1.JOINTS])
        self._external = np.argsort(self._sdk)
        self._policy = policy
        self.reset()

    @classmethod
    def from_onnx(cls, path, *, joints=g1.JOINTS):
        """Verify the adjacent parity fixture before accepting sensor inputs."""
        from .sim import Policy

        return cls(Policy(path), joints=joints)

    def reset(self):
        """Discard history and previous actions at a clip boundary."""
        self._history = None
        self._previous = np.zeros(29, np.float32)

    def step(self, *, q, dq, rotation, omega, frames):
        """Return 29 joint position targets in radians for one 20 ms simulation step.

        rotation maps the floating base into the world. omega is in that base's
        local frame, in rad/s. frames starts at the current 50 Hz reference row.
        Only shorten the 11-row window at the end of a recording.
        """
        q = _array(q, (29,), "joint positions")[self._sdk]
        dq = _array(dq, (29,), "joint velocities")[self._sdk]
        rotation = _array(rotation, (3, 3), "root rotation")
        _rotations(rotation)
        omega = _array(omega, (3,), "local angular velocity")
        frames = _window(frames)
        desired = frames[0, 3:12].reshape(3, 3)
        relative = (rotation.T @ desired)[:, :2].ravel()
        row = np.concatenate((q - g1.Q0, dq, omega, -rotation[2], self._previous, relative), dtype=np.float32)
        if self._history is None:
            history = np.repeat(row[None], 10, axis=0)
        else:
            history = np.concatenate((self._history[1:], row[None]))
        inputs = {"history": history[None]}
        if self._policy.residual:
            inputs["reference"] = nabla.reference(frames[None, :10])
        else:
            inputs["goal"] = g1.goal(frames[None])
            if self._policy.pose:
                inputs["pose"] = np.concatenate(
                    (rotation.ravel(), desired.ravel(), frames[0, 18:47]), dtype=np.float32
                )[None]
        if not all(np.isfinite(a).all() for a in inputs.values()):
            raise ValueError("Non-finite observation")
        # Commit only after a successful prediction, so a failed call can be retried.
        outputs = self._policy.predict(inputs)
        if len(outputs) != (2 if self._policy.residual else 1):
            raise ValueError("Unexpected action count")
        action = _array(outputs[0], (1, 29), "action", np.float32)[0]
        previous = _array(outputs[1], (1, 29), "residual", np.float32)[0] if self._policy.residual else action
        target = g1.Q0 + g1.SCALE * action
        self._history, self._previous = history, previous.copy()
        return target[self._external]
