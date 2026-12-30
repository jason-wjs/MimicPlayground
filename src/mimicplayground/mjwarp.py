"""Experimental batched G1 replay. Keep results separate from CPU v1 certification."""

from contextlib import contextmanager

import numpy as np
import onnxruntime as ort
import torch

from . import g1, sim


def rotation(q):
    """Batched scalar-first MuJoCo free joint rotation."""
    w, x, y, z = q.unbind(1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        dim=1,
    ).unflatten(1, (3, 3))


def heading(r):
    x, y = r[..., 0, 0], r[..., 1, 0]
    length = (x.square() + y.square() + 1e-9).sqrt()
    c, s = x / length, y / length
    zero = torch.zeros_like(x)
    return torch.stack((c, -s, zero, s, c, zero, zero, zero, torch.ones_like(x)), -1).unflatten(-1, (3, 3))


def goals(frames):
    """Current heading, then ten future frames."""
    f = frames[:, 1:]
    rot = f[:, :, 3:12].unflatten(-1, (3, 3))
    yaw = heading(frames[:, 0, 3:12].unflatten(-1, (3, 3)))
    return torch.cat(
        (
            (f[:, :, :3] - frames[:, :1, :3]) @ yaw,
            (yaw[:, None].mT @ rot)[..., :2].flatten(2),
            (f[:, :, 12:18].unflatten(-1, (2, 3)) @ rot).flatten(2),
            f[:, :, 18:47],
            f[:, :, 47:] * 0.1,
        ),
        dim=2,
    ).flatten(1)


def reference(frames, q0):
    """NablaMimic includes the current frame and omits the last future frame."""
    f = frames[:, :10]
    rot = f[:, :, 3:12].unflatten(-1, (3, 3))
    yaw = torch.atan2(rot[..., 1, 0], rot[..., 0, 0])
    c, s = torch.cos(yaw), torch.sin(yaw)
    vx, vy, vz = f[:, :, 12:15].unbind(-1)
    return torch.cat(
        (
            f[:, :, 18:47] - q0,
            f[:, :, 47:] * 0.2,
            -rot[..., 2, :],
            (f[:, :, None, 15:18] @ rot).squeeze(2) * 0.5,
            torch.stack((c * vx + s * vy, c * vy - s * vx, vz), dim=-1),
            f[:, :, 2:3],
        ),
        dim=2,
    )


def starts(clips, profile):
    """Reproduce the CPU generator for each global clip ID, independent of packing."""
    if profile not in sim.PROFILES:
        raise ValueError("Unknown profile")
    rows = np.stack([x[0] for _, x, _ in clips])
    initial = np.stack([q for _, _, q in clips])
    rotation = rows[:, 3:12].reshape(-1, 3, 3)
    quats = np.stack([sim.quat(r) for r in rotation])
    omega = (rotation.transpose(0, 2, 1) @ rows[:, 15:18, None])[..., 0]
    n = len(clips)
    gain = np.ones((n, 29))
    friction = np.ones(n)
    length = max(len(x) - 1 for _, x, _ in clips)
    delays = np.full((n, length), 4 if profile == "delay20" else 0, dtype=np.int8)
    if profile == "dr":
        for i, (gid, x, _) in enumerate(clips):
            rng = np.random.default_rng([42, gid])
            gain[i] = rng.uniform(0.85, 1.15, 29)
            friction[i] = rng.uniform(0.4, 1.2)
            delays[i, : len(x) - 1] = rng.integers(1, 5, len(x) - 1)
    return {
        "qpos": np.column_stack((rows[:, :3], quats, initial)),
        "qvel": np.column_stack((rows[:, 12:15], omega, rows[:, 47:])),
        "kp": g1.KP * gain,
        "kd": g1.KD * gain,
        "friction": friction,
        "delays": delays,
    }


def observe(history, previous, q, v, rot, frame, q0, first):
    ref = frame[:, 3:12]
    delta = rot.mT @ ref.reshape(-1, 3, 3)
    row = torch.cat((q - q0, v[:, 6:], v[:, 3:6], -rot[:, 2], previous, delta[..., :2].flatten(1)), dim=1)
    shifted = torch.cat((history[:, 1:], row[:, None]), dim=1)
    pose = torch.cat((rot.flatten(1), ref, frame[:, 18:47]), dim=1)
    return torch.where(first, row[:, None], shifted), pose


class DevicePolicy:
    """Fixed device buffers on the same non-default stream as physics and observations."""

    def __init__(self, path, batch):
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("Install onnxruntime-gpu with CUDAExecutionProvider")
        oracle = sim.Policy(path)
        self.residual = oracle.residual
        self.pose = oracle.pose
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_free_dimension_override_by_name("batch", batch)
        cuda = {"user_compute_stream": str(torch.cuda.current_stream().cuda_stream), "use_tf32": "0"}
        self.session = ort.InferenceSession(str(path), options, providers=[("CUDAExecutionProvider", cuda)])
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("CUDAExecutionProvider initialization failed")
        self.session.disable_fallback()
        self.binding = self.session.io_binding()
        self.options = ort.RunOptions()
        self.options.add_run_config_entry("disable_synchronize_execution_providers", "1")
        self.inputs, self.outputs = {}, {}
        with np.load(path.with_suffix(".check.npz"), allow_pickle=False) as check:
            for node in self.session.get_inputs():
                a = torch.empty((batch, *check[node.name].shape[1:]), device="cuda")
                self.binding.bind_input(node.name, "cuda", 0, np.float32, tuple(a.shape), a.data_ptr())
                self.inputs[node.name] = a
            for name in oracle.outputs:
                a = torch.empty((batch, 29), device="cuda")
                self.binding.bind_output(name, "cuda", 0, np.float32, tuple(a.shape), a.data_ptr())
                self.outputs[name] = a
            self.parity = 0.0
            for start in range(0, 8, batch):
                ids = (np.arange(batch) + start) % 8
                for k, a in self.inputs.items():
                    a.copy_(torch.from_numpy(check[k][ids]))
                self.run()
                for k, a in self.outputs.items():
                    got, expected = a.cpu().numpy(), check[k][ids]
                    np.testing.assert_allclose(got, expected, atol=1e-4, rtol=1e-5)
                    self.parity = max(self.parity, float(np.max(abs(got - expected))))

    def run(self):
        self.session.run_with_iobinding(self.binding, self.options)


def failed(z, zz, frame):
    return ((z - frame[:, 2]).abs() > 0.25) | ((zz - frame[:, 11]).abs() > 0.8)


def statistics(pos, rot, q, ref_body, frame, feet, prev_feet, target, last, saturated, first):
    """One post-step contribution, including the failure step. Reference FK has an identity root."""
    actual = (pos - pos[:, :1]) @ heading(rot)
    ref_rot = frame[:, 3:12].unflatten(-1, (3, 3))
    expected = ref_body @ (ref_rot.mT @ heading(ref_rot))
    local = torch.linalg.vector_norm(actual - expected, dim=-1) * 1000
    ee = (local[:, 3] + local[:, 6] + local[:, 10] + local[:, 13]) / 4
    joint = torch.rad2deg((q - frame[:, 18:47]).abs().mean(-1))
    drift = torch.linalg.vector_norm(pos[:, 0, :2] - frame[:, :2], dim=-1) * 100
    rate = ((target - last) / sim.DT).square().mean(-1)
    pairs = (feet[:, :, 2] <= 0.005) & (prev_feet[:, :, 2] <= 0.005) & ~first
    slide = torch.linalg.vector_norm(feet[:, :, :2] - prev_feet[:, :, :2], dim=-1)
    return torch.stack(
        (
            local.mean(-1),
            ee,
            joint,
            drift,
            saturated,
            torch.where(first, 0, rate),
            pairs.sum(-1),
            (slide * pairs).sum(-1),
        ),
        dim=1,
    )


def metrics(totals, n, length, stopped):
    mpjpe, ee, joint, drift, sat, rate, pairs, slide = totals
    return {
        "failed": stopped,
        "steps": n,
        "progress": n / length,
        "mpjpe_mm": mpjpe / n,
        "end_effector_mm": ee / n,
        "joint_mae_deg": joint / n,
        "root_xy_cm": drift / n,
        "saturation": sat / (4 * 29 * n),
        "target_rate_rad_s": (rate / max(n - 1, 1)) ** 0.5,
        "contact_pairs": int(pairs),
        "foot_slide_cm_s": slide * 100 / sim.DT / pairs if pairs else None,
    }


def motion_batches(path, bounds, batch):
    """Yield views into one host buffer, largest batch first. Consume each before advancing."""
    if not bounds or len({b[0] for b in bounds}) != len(bounds):
        raise ValueError("Empty or duplicate motion selection")
    states = np.load(path, mmap_mode="r", allow_pickle=False)
    if batch < 1 or any(lo < 0 or hi > len(states) or hi - lo < 2 for _, lo, hi, _ in bounds):
        raise ValueError("Invalid motion bounds or batch size")
    ordered = sorted(bounds, key=lambda b: b[1] - b[2])
    capacity = sum(hi - lo for _, lo, hi, _ in ordered[:batch])
    table = np.empty((capacity, states.shape[1]), dtype=states.dtype)
    for start in range(0, len(ordered), batch):
        spans, offset = [], 0
        for gid, lo, hi, initial in ordered[start : start + batch]:
            end = offset + hi - lo
            table[offset:end] = states[lo:hi]
            spans.append((gid, offset, end, initial))
            offset = end
        yield table[:offset], spans


def determinism(mode):
    from mujoco_warp import DeterminismType as flags

    if mode == "strict":
        return flags.ALL
    if mode == "ordered":
        return flags.CONTACTS | flags.CONSTRAINT
    if mode == "off":
        return flags.NONE
    raise ValueError("Unknown determinism mode")


def replay_model(xml):
    """Apply the CPU v1 solver and contact settings before conversion to MJWarp."""
    model = sim.build_model(xml)
    # AUTO chooses dense on CPU and sparse in MJWarp for nv=35. A deterministic
    # sparse Newton solve can exceed Warp's 32-bit workspace limit at 512 worlds.
    if sim.mj.mj_isSparse(model):
        raise ValueError("Expected a dense G1 Jacobian")
    model.opt.jacobian = sim.mj.mjtJacobian.mjJAC_DENSE
    # MultiCCD was opt-in in 3.7. The same XML enables it by default in 4.1.
    model.opt.disableflags |= sim.mj.mjtDisableBit.mjDSBL_MULTICCD
    return model


@contextmanager
def convex_workspace():
    """Reserve EPA edges while MJWarp 4.1 allocates rigid collision buffers for the graph."""
    from mujoco_warp._src import collision_convex

    # make_data has no horizon argument. The 24-edge default overflowed in a G1 replay.
    previous = collision_convex.MJ_MAX_EPAHORIZON
    try:
        collision_convex.MJ_MAX_EPAHORIZON = max(previous, 128)
        yield collision_convex.MJ_MAX_EPAHORIZON
    finally:
        collision_convex.MJ_MAX_EPAHORIZON = previous


class Replay:
    """One graph per fixed batch size. Reset all dynamics and feedback between waves."""

    def __init__(self, model, policy, table, batch, longest, *, mode="strict"):
        import mujoco_warp as mw
        import warp as wp

        self.policy, self.table, self.batch = policy, table, batch
        self.frames = torch.as_tensor(table, device="cuda")
        sizes = dict.fromkeys(("actuator_gainprm", "actuator_biasprm", "geom_friction"), batch)
        self.m = mw.put_model(model, batch_sizes=sizes)
        # Contact ordering and parallel constraint reductions can otherwise vary across identical resets.
        self.m.opt.deterministic = determinism(mode)
        self.d = mw.make_data(model, nworld=batch, nconmax=96, njmax=512)
        self.q, self.v, self.ctrl = (wp.to_torch(getattr(self.d, name)) for name in ("qpos", "qvel", "ctrl"))
        bodies = np.array([model.body(name).id for name in g1.TRACKED])
        feet = np.flatnonzero(
            np.isin(model.geom_bodyid, bodies[[3, 6]]) & (model.geom_type == sim.mj.mjtGeom.mjGEOM_SPHERE)
        )
        if len(feet) != 8 or not np.allclose(model.geom_size[feet, 0], 0.005):
            raise ValueError("Unexpected foot model")
        self.bodies, self.feet = (torch.as_tensor(a, device="cuda") for a in (bodies, feet))
        self.q0, self.scale, self.limit = (self.q.new_tensor(x) for x in (g1.Q0, g1.SCALE, g1.LIMIT - 1e-6))
        self.time = torch.zeros((), dtype=torch.long, device="cuda")
        self.offset = torch.arange(11, device="cuda")
        self.first, self.last, self.count = torch.empty((3, batch), dtype=torch.long, device="cuda")
        self.delays = torch.empty((batch, longest), dtype=torch.int8, device="cuda")
        self.stopped = torch.empty(batch, dtype=torch.bool, device="cuda")
        self.errors = torch.empty(batch, dtype=torch.int32, device="cuda")
        self.totals = torch.empty((batch, 8), dtype=torch.float64, device="cuda")
        self.prev = torch.empty_like(self.ctrl)
        self.prev_feet = self.q.new_empty((batch, 8, 3))
        self.history = policy.inputs["history"]
        self.identity = self.q.new_tensor([0, 0, 0, 1, 0, 0, 0])
        self.idle = self.q.new_tensor([0, 0, 2, 1, 0, 0, 0, *g1.Q0])

    def load(self, table):
        """Retain the device address captured by the graph when staging a new wave."""
        self.table = table
        self.frames[: len(table)].copy_(torch.from_numpy(table))

    def reset(self, bounds, profile):
        import mujoco_warp as mw
        import warp as wp

        padded = bounds + [bounds[-1]] * (self.batch - len(bounds))
        clips = [(gid, self.table[lo:hi], q) for gid, lo, hi, q in padded]
        a = starts(clips, profile)
        mw.reset_data(self.m, self.d)
        for buf in (
            self.stopped,
            self.count,
            self.time,
            self.totals,
            self.errors,
            self.history,
            self.prev,
            self.prev_feet,
        ):
            buf.zero_()
        self.first.copy_(torch.tensor([lo for _, lo, _, _ in padded]))
        self.last.copy_(torch.tensor([hi - 1 for _, _, hi, _ in padded]))
        self.q.copy_(torch.from_numpy(a["qpos"]))
        self.v.copy_(torch.from_numpy(a["qvel"]))
        self.ctrl.copy_(self.q[:, 7:])
        self.delays[:, : a["delays"].shape[1]].copy_(torch.from_numpy(a["delays"]))
        wp.to_torch(self.m.actuator_gainprm)[:, :, 0].copy_(torch.from_numpy(a["kp"]))
        bias = wp.to_torch(self.m.actuator_biasprm)
        bias[:, :, 1].copy_(torch.from_numpy(-a["kp"]))
        bias[:, :, 2].copy_(torch.from_numpy(-a["kd"]))
        wp.to_torch(self.m.geom_friction)[:, :, 0].copy_(torch.from_numpy(a["friction"])[:, None])
        mw.kinematics(self.m, self.d)

    def step(self):
        import mujoco_warp as mw
        import warp as wp

        first = self.time == 0
        index = self.first + self.time
        active = (index < self.last) & ~self.stopped
        frames = self.frames[torch.minimum(index[:, None] + self.offset, self.last[:, None])]
        h, pose = observe(
            self.history,
            self.prev,
            self.q[:, 7:],
            self.v,
            rotation(self.q[:, 3:7]),
            frames[:, 0],
            self.q0,
            first,
        )
        self.history.copy_(h)
        p = self.policy
        if p.residual:
            p.inputs["reference"].copy_(reference(frames, self.q0))
        else:
            p.inputs["goal"].copy_(goals(frames))
            if p.pose:
                p.inputs["pose"].copy_(pose)
        p.run()
        self.prev.copy_(p.outputs["residual" if p.residual else "action"])
        target = self.q0 + self.scale * p.outputs["action"]
        last = self.ctrl.clone()
        delay = self.delays.index_select(1, self.time.reshape(1))
        saturated = torch.zeros_like(self.count)
        health = torch.zeros_like(self.errors)
        for j in range(4):
            self.ctrl.copy_(torch.where(delay == j, target, self.ctrl))
            mw.step(self.m, self.d)
            saturated += (wp.to_torch(self.d.actuator_force).abs() >= self.limit).sum(-1)
            health.bitwise_or_(wp.to_torch(self.d.overflow))
        self.ctrl.copy_(target)
        feet = wp.to_torch(self.d.geom_xpos).index_select(1, self.feet)
        # Use the same model for both FK calls. The reference is in the pelvis frame.
        frame = frames[:, 1]
        current = self.q.clone()
        pos = wp.to_torch(self.d.xpos)
        self.q[:, :7].copy_(self.identity)
        self.q[:, 7:].copy_(frame[:, 18:47])
        mw.kinematics(self.m, self.d)
        ref = pos.index_select(1, self.bodies)
        self.q.copy_(current)
        mw.kinematics(self.m, self.d)
        rot = rotation(self.q[:, 3:7])
        part = statistics(
            pos.index_select(1, self.bodies),
            rot,
            self.q[:, 7:],
            ref,
            frame,
            feet,
            self.prev_feet,
            target,
            last,
            saturated,
            first,
        )
        self.prev_feet.copy_(feet)
        bad = ~torch.isfinite(torch.cat((self.q, self.v, self.prev, target, part), dim=1)).all(-1)
        self.errors.bitwise_or_(torch.where(active, health | (bad.int() << 29), 0))
        self.totals.add_(torch.where(active[:, None], part, 0))
        self.stopped.logical_or_(active & failed(self.q[:, 2], rot[:, 2, 2], frame))
        self.count.add_(active)
        self.time.add_(1)
        # Do not keep simulating a crashed controller during the rest of the wave.
        idle = (self.stopped | (index + 1 >= self.last))[:, None]
        self.q.copy_(torch.where(idle, self.idle, self.q))
        self.v.masked_fill_(idle, 0)
        self.ctrl.copy_(torch.where(idle, self.q0, self.ctrl))

    def capture(self, bounds, profile):
        import warp as wp

        self.reset(bounds, profile)
        for _ in range(min(3, self.delays.shape[1])):
            self.step()
        stream = torch.cuda.current_stream()
        self.graph = torch.cuda.CUDAGraph()
        with (
            torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"),
            wp.ScopedCapture(
                stream=wp.get_stream(), external=True, force_module_load=False
            ) as self.capture_handle,
        ):
            self.step()

    def run(self, bounds, profile):
        self.reset(bounds, profile)
        for _ in range(max(hi - lo - 1 for _, lo, hi, _ in bounds)):
            self.graph.replay()
        errors = self.errors.tolist()
        bad = {gid: errors[i] for i, (gid, *_) in enumerate(bounds) if errors[i]}
        if bad:
            raise ValueError(f"Invalid simulation or MJWarp overflow in {profile}: {list(bad.items())[:8]}")
        out = {}
        for (gid, lo, hi, _), sums, n, stop in zip(
            bounds, self.totals.tolist(), self.count.tolist(), self.stopped.tolist()
        ):
            if not 0 < n <= hi - lo - 1 or (not stop and n != hi - lo - 1):
                raise ValueError("Incomplete rollout")
            out[gid] = metrics(sums, n, hi - lo - 1, stop)
        return out


def report(identity, rows, profiles):
    from .evaluate import aggregate

    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Empty or duplicate replay results")
    return {
        "protocol": "g1-mjwarp-experimental-v1",
        "scope": "diagnostic",
        "diagnostic_only": True,
        "selection": identity,
        "count": len(rows),
        "profiles": {p: aggregate([r[p] for r in rows]) for p in profiles},
    }


def evaluate(onnx, xml, store, out, split, profiles, batch, mode="strict", *, select=None):
    import json
    import time
    from pathlib import Path

    import mujoco_warp as mw
    import warp as wp

    from .data import sha
    from .evaluate import save, selection

    if (
        batch < 1
        or not profiles
        or len(set(profiles)) != len(profiles)
        or not set(profiles) <= set(sim.PROFILES)
    ):
        raise ValueError("Invalid batch or profiles")
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    identity, bounds = (select or selection)(store, split, False)
    batch = min(batch, len(bounds))
    waves = motion_batches(store / "states.npy", bounds, batch)
    table, group = next(waves)
    allocated = table.nbytes
    scheduled = 0
    wp.init()
    wp.set_device("cuda:0")
    stream = torch.cuda.Stream()
    rows = []
    with torch.cuda.stream(stream), wp.ScopedStream(wp.stream_from_torch(stream)):
        policy = DevicePolicy(onnx, batch)
        sim_gpu = Replay(
            replay_model(xml),
            policy,
            table,
            batch,
            max(b[2] - b[1] - 1 for b in bounds),
            mode=mode,
        )
        with convex_workspace() as epa_horizon:
            sim_gpu.capture(group, profiles[0])
        stream.synchronize()
        ready = time.monotonic()
        print(f"Ready in {ready - started:.2f}s, parity {policy.parity:.3g}", flush=True)
        with (out / "clips.jsonl").open("x") as log:
            while True:
                scheduled += batch * (group[0][2] - group[0][1] - 1) * len(profiles)
                results = {p: sim_gpu.run(group, p) for p in profiles}
                for gid, *_ in group:
                    row = {"id": gid, **{p: results[p][gid] for p in profiles}}
                    print(json.dumps(row, allow_nan=False), file=log)
                    rows.append(row)
                log.flush()
                print(f"Replayed {len(rows)}/{len(bounds)} in {time.monotonic() - ready:.2f}s", flush=True)
                next_wave = next(waves, None)
                if next_wave is None:
                    break
                table, group = next_wave
                sim_gpu.load(table)
    elapsed = time.monotonic() - ready
    if len(rows) != len(bounds):
        raise ValueError("Incomplete replay")
    summary = report(identity, rows, profiles)
    summary.update(
        batch=batch,
        epa_horizon=epa_horizon,
        jacobian="dense",
        multiccd=False,
        determinism=mode,
        deterministic_physics=mode == "strict",
        reference_bytes=allocated,
        scheduled_steps=scheduled,
        setup_s=ready - started,
        replay_s=elapsed,
        steps_per_s=sum(values["steps"] for values in summary["profiles"].values()) / elapsed,
        onnx_max_abs_error=policy.parity,
        policy_sha256=sha(onnx),
        xml_sha256=sha(xml),
        check_sha256=sha(onnx.with_suffix(".check.npz")),
        clips_sha256=sha(out / "clips.jsonl"),
        implementation={
            name: sha(Path(__file__).with_name(name))
            for name in ("mjwarp.py", "sim.py", "g1.py", "evaluate.py")
        },
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        mujoco=sim.mj.__version__,
        mujoco_warp=mw.__version__,
        warp=wp.__version__,
        ort=ort.__version__,
        numpy=np.__version__,
    )
    save(out / "summary.json", summary)
    return summary


def main():
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("onnx", type=Path, nargs="+", help="One policy or a series in replay order")
    p.add_argument("--xml", type=Path, default=Path("external/MimicNow/data/g1_description/g1_29dof.xml"))
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["quick", "dev", "screen", "full"], default="quick")
    p.add_argument("--profiles", nargs="+", choices=sim.PROFILES, default=["nominal"])
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument(
        "--mode",
        choices=("strict", "ordered", "off"),
        default="strict",
        help="MJWarp determinism. Only strict includes reproducible atomic reductions",
    )
    options = vars(p.parse_args())
    policies = options.pop("onnx")
    if len(policies) == 1:
        evaluate(policies[0], **options)
        return

    from .data import sha
    from .evaluate import save
    from .replay_queue import verified_selections

    root = options.pop("out")
    root.mkdir(parents=True, exist_ok=False)
    select = verified_selections()
    digests = []
    expected = None
    for i, policy in enumerate(policies):
        out = root / f"{i:03d}"
        print(f"Policy {i + 1}/{len(policies)}", flush=True)
        result = evaluate(policy, out=out, select=select, **options)
        inputs = result["selection"], result["xml_sha256"]
        if expected is not None and inputs != expected:
            raise ValueError("Motion selection or robot changed during replay series")
        expected = inputs
        digests.append(sha(out / "summary.json"))
    save(root / "series.json", digests)


if __name__ == "__main__":
    main()
