"""FlashMimic G1 adapter for the fixed 200 ms MimicPlayground lookahead."""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "external/FlashMimic"
sys.path[:0] = [str(ROOT / "src"), str(REPO / "src"), str(REPO / "deploy")]

import flashmimic_contract as contract

from mimicplayground import shared_cache
from mimicplayground.catalog import BONES
from mimicplayground.data import library, sha
from mimicplayground.g1 import JOINTS, Q0, SCALE


class Controller(torch.nn.Module):
    def __init__(self, decoder, scale=contract.SONIC_ACTION_SCALE_SDK):
        super().__init__()
        if list(contract.SONIC_JOINT_ORDER) != JOINTS:
            raise ValueError("Unexpected G1 SDK order")
        np.testing.assert_allclose(contract.SONIC_DEFAULT_JOINT_POS_SDK, Q0)
        self.decoder = decoder
        self.register_buffer("order", torch.tensor(contract.POLICY_TO_JOINT_ARR, dtype=torch.long))
        self.register_buffer("sdk", torch.tensor(contract.JOINT_TO_POLICY_ARR, dtype=torch.long))
        self.register_buffer("ratio", torch.tensor(SCALE / scale, dtype=torch.float32))

    def observation(self, history, goal, pose):
        # Keep history in the actor's action units even when the two hip scales differ.
        p = self.order
        g = goal.reshape(-1, 10, 73)
        terms = (
            history[:, :, 58:61],
            history[:, :, :29][:, :, p],
            history[:, :, 29:58][:, :, p],
            (history[:, :, 64:93] * self.ratio)[:, :, p],
            history[:, :, 61:64],
            history[:, :, 93:],
            pose[:, 18:][:, p],
            torch.cat((g[:, :, :15], g[:, :, 15:44][:, :, p], g[:, :, 44:][:, :, p]), dim=2),
        )
        return torch.cat([term.flatten(1) for term in terms], dim=1)

    def forward(self, history, goal, pose):
        obs = self.observation(history, goal, pose)
        physical = self.decoder(obs)[1]
        return physical.index_select(1, self.sdk) / self.ratio


def check_config(cfg):
    offsets = list(range(1, 11))
    if (
        contract.extract_future_frame_offsets(cfg) != offsets
        or cfg["flashmimic"]["future_frame_offsets"] != offsets
        or cfg["env"]["ctrl_dt"] != 0.02
    ):
        raise ValueError("Expected 50 Hz with a contiguous 200 ms lookahead")


def aligned_config(method="flashmimic"):
    from flashmimic.config import load_config

    if method == "flashmimic":
        cfg = load_config(REPO / "configs/g1_default.yaml")
    elif method in ("flashmimic-sprint", "flashmimic-sprint-88", "flashmimic-sprint-88-delay"):
        cfg = load_config(REPO / "configs/g1_h200_10m.yaml")
        # Preserve the preset's two sampled transitions per newly collected transition.
        cfg["algo"].update(num_envs=6144, learning_starts=98, updates_per_env_step=3)
        cfg["flashmimic"]["updates_per_env_step"] = 3
    else:
        raise ValueError(f"Unknown FlashMimic method: {method}")
    if method in ("flashmimic-sprint-88", "flashmimic-sprint-88-delay"):
        from flashmimic.engine.hardware_dr import G1_HIP_PITCH_JOINTS, G1_LOW_HIP_SCALE

        action = cfg["env"]["actions"]["joint_pos"]
        action["actuator_profile"] = "g1_low_hip_stiffness"
        action["scale"].update(dict.fromkeys(G1_HIP_PITCH_JOINTS, G1_LOW_HIP_SCALE))
    if method == "flashmimic-sprint-88-delay":
        # Isolate the one-cycle delay schedule from upstream g1_robust.
        for section in (cfg["flashmimic"], cfg["env"]):
            section.update(
                control_delay_prob=0.15, control_delay_prob_start=0.0, control_delay_ramp=[0.3, 0.7]
            )
    # Reserve headroom for the 42.3 GiB reference, learner graphs and replay sampling.
    cfg["algo"]["replay_buffer_n"] = 384
    cfg["algo"]["algo_params"]["compact_replay"] = True
    for section in (cfg["flashmimic"], cfg["env"]["commands"]["motion"]["params"]):
        section["future_frame_offsets"] = list(range(1, 11))
    cfg["flashmimic"].update(wall_clock_minutes=30, wall_clock_schedules=True)
    check_config(cfg)
    return cfg


def save_ema(path, cfg, learner, updates):
    """Publish only the EMA actor pack. A partial write is invisible to the observer."""
    from flashmimic.algorithms.checkpoint import ACTOR_PACK_SCHEMA

    state = learner.get_state_dict()
    pack = {
        "schema": ACTOR_PACK_SCHEMA,
        "config": cfg,
        "method": "ema",
        "update_count": updates,
        "actor": state["actor_ema"]["states"][0],
        "actor_semantics": state["actor_semantics"],
        "obs_normalizer": state["obs_normalizer"],
    }
    pending = path.with_suffix(".tmp")
    torch.save(pack, pending)
    pending.rename(path)


def smoke(store, path, seed, method="flashmimic"):
    """Exercise the upstream actor optimizer and EMA on CPU without simulating a training run."""
    from flashmimic.algorithms.flashsac_learner import SonicFlashSACLearner

    _, states = source(store, smoke=True)
    torch.manual_seed(seed)
    cfg = aligned_config(method)
    spec = cfg["algo"]["algo_params"]["actor_config"]
    spec["kwargs"].update(hidden_dim=64, num_blocks=1)
    learner = SonicFlashSACLearner(
        obs_dim=1749,
        action_dim=29,
        critic_obs_dim=29,
        device="cpu",
        use_amp=False,
        use_compile=False,
        obs_normalization=True,
        actor_config=spec,
        actor_ema_half_lives=[1.0],
        critic_hidden_dim=64,
        critic_num_blocks=1,
    )
    q = torch.from_numpy(states[:, 18:47][:, contract.POLICY_TO_JOINT_ARR])
    obs = torch.zeros(len(q), 1749)
    obs[:, contract.SLICE_REFERENCE_JOINT_POS] = q
    batch = {"obs": obs, "next_obs": obs, "actions": torch.zeros_like(q), "critic": q}
    metrics = learner.update_actor(batch, read_metrics=True)
    if learner.actor_ema.updates != 1 or learner.actor_skip_stats() != (0, 0):
        raise RuntimeError("FlashSAC skipped the smoke update")
    save_ema(path, cfg, learner, 1)
    return metrics["Loss/actor"]


def export(checkpoint, path):
    from export_onnx import DeterministicPolicyWithDecoderExportModule
    from flashmimic.algorithms.checkpoint import load_actor_checkpoint
    from flashmimic.robots import G1, from_cfg

    saved = load_actor_checkpoint(checkpoint)
    cfg = saved.config
    check_config(cfg)
    action = cfg["env"]["actions"]["joint_pos"]
    if from_cfg(cfg) != G1 or list(action["actuator_names"]) != JOINTS:
        raise ValueError("Unexpected G1 SDK order")
    profile = action.get("actuator_profile")
    if profile not in (None, "g1_low_hip_stiffness"):
        raise ValueError("Unexpected hip actuator profile")
    scale = np.array([action["scale"][j] for j in JOINTS])
    expected = SCALE if profile else contract.SONIC_ACTION_SCALE_SDK
    if not np.allclose(scale, expected, rtol=1e-6, atol=1e-7):
        raise ValueError("Unexpected G1 action scale for this profile")
    decoder = DeterministicPolicyWithDecoderExportModule(
        saved.actor, saved.obs_normalizer, contract.ActionDecoderConfig.from_run_config(cfg)
    )
    decoder.scale_pol.copy_(torch.tensor(scale[contract.POLICY_TO_JOINT_ARR]))
    model = Controller(decoder, scale).eval()
    rng = torch.Generator().manual_seed(42)
    inputs = {
        k: torch.randn(8, *shape, generator=rng)
        for k, shape in (("history", (10, 99)), ("goal", (730,)), ("pose", (47,)))
    }
    with torch.no_grad():
        action = model(**inputs)
        torch.onnx.export(
            model,
            tuple(inputs.values()),
            path,
            input_names=list(inputs),
            output_names=["action"],
            opset_version=17,
            dynamo=False,
            dynamic_axes={key: {0: "batch"} for key in (*inputs, "action")},
        )
    np.savez(path.with_suffix(".check.npz"), **inputs, action=action)


def resolve(seed, method="flashmimic"):
    from flashmimic.engine.runner import load_training_config

    return load_training_config(
        aligned_config(method), seed=seed, require_core_index=False, allow_uniform_fallback=True
    )


def source(store, smoke, *, verify=True):
    if smoke:
        meta = json.loads((store / "library.json").read_text())
        if meta["dataset"] != "synthetic":
            raise ValueError("Expected a smoke store")
        meta["states_sha256"] = sha(store / "states.npy")
        return meta, np.load(store / "states.npy")
    meta, states = library(store, verify=verify)
    if meta["dataset"] != BONES.dataset:
        raise ValueError("The GPU-resident FlashMimic recipe supports BONES-129K only")
    return meta, states


def file_id(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def cache_identity(store, meta):
    import mujoco
    from flashmimic.data import kinematics
    from flashmimic.engine import motion
    from flashmimic.robots import G1

    return {
        "builder": shared_cache.flash_builder(__file__),
        "bodies": list(G1.bodies),
        "library": sha(store / "library.json"),
        "states": meta["states_sha256"],
        "model": shared_cache.model_digest(kinematics.load_kinematics_model(G1)),
        "joints": list(G1.joints),
        "packing": sha(Path(motion.__file__)),
        "fk": sha(Path(kinematics.__file__)),
        "width": G1.ref_width,
        "numpy": np.__version__,
        "mujoco": mujoco.__version__,
    }


def prepare(store, *, smoke=False):
    """Build FlashMimic's 14-body, 240-column training table clip by clip."""
    from flashmimic.robots import G1

    meta, states = source(store, smoke)

    def verify(stage):
        receipt = json.loads((stage / "receipt.json").read_text())
        if receipt["states"] != meta["states_sha256"] or receipt["reference"] != sha(stage / "reference.npy"):
            raise ValueError("FlashMimic cache mismatch")

    return shared_cache.build(
        store / "flashmimic",
        cache_identity(store, meta),
        lambda stage: _prepare(stage, states, meta, G1.ref_width),
        verify,
    )


def _prepare(cache, states, meta, width):
    target = cache / "reference.npy"
    rows = np.lib.format.open_memmap(target, "w+", np.float32, (len(states), width))
    fill(rows, states, meta["motions"])
    rows.flush()
    del rows
    receipt = {"states": meta["states_sha256"], "reference": sha(target), "file": file_id(target)}
    (cache / "receipt.json").write_text(json.dumps(receipt))


def fill(rows, states, clips):
    import mujoco
    from flashmimic.data.kinematics import compute_fk_motion_fields, load_kinematics_model
    from flashmimic.engine.motion import pack
    from flashmimic.robots import G1

    if list(G1.joints) != JOINTS:
        raise ValueError("Unexpected G1 training order")
    model = load_kinematics_model(G1)
    for clip in clips:
        span = slice(clip["start"], clip["end_inclusive"] + 1)
        x = states[span]
        quat = np.empty((len(x), 4))
        for q, r in zip(quat, x[:, 3:12].astype(float), strict=True):
            mujoco.mju_mat2Quat(q, r)
        fields = compute_fk_motion_fields(G1, x[:, :3], quat, x[:, 18:47], model=model)
        # FK derives limb velocities per clip. Retain the exact shared root and joint velocities.
        fields["body_lin_vel_w"][:, 0] = x[:, 12:15]
        fields["body_ang_vel_w"][:, 0] = x[:, 15:18]
        fields["joint_vel"] = x[:, 47:]
        rows[span] = pack(fields)


def assets(store, *, smoke=False):
    from flashmimic.engine.runner import AssetSpec
    from flashmimic.robots import G1

    # The outer observer already validated states.npy before starting its clock.
    meta, states = source(store, smoke, verify=False)
    cache = (store / "flashmimic").resolve(strict=True)
    if os.path.lexists(cache / shared_cache.INDEX):
        shared_cache.check(cache, cache_identity(store, meta))
    path = cache / "reference.npy"
    receipt = json.loads((cache / "receipt.json").read_text())
    # The private cache is sealed by prepare. Recheck its content if copied or modified.
    if receipt["states"] != meta["states_sha256"] or (
        receipt.get("file") != file_id(path) and receipt["reference"] != sha(path)
    ):
        raise ValueError("FlashMimic cache mismatch")
    rows = np.load(path, mmap_mode="c")
    if rows.shape != (len(states), G1.ref_width) or rows.dtype != np.float32:
        raise ValueError("Invalid FlashMimic cache layout")
    ends = np.array([c["end_inclusive"] + 1 for c in meta["motions"]])
    return AssetSpec(backend="direct", motion_ref=torch.from_numpy(rows), motion_ends=ends)


def next_checkpoint(elapsed):
    """Allow one log interval and the atomic save before the next 30 s mark."""
    return (int((elapsed + 4) // 30) + 1) * 30 - 4


def run_flashsac(args, log, stream, started):
    from flashmimic.engine.runner import TrainingRunner
    from flashmimic.runtime import apply_runtime_config

    cfg = resolve(args.seed, args.method)
    apply_runtime_config(cfg.raw_config.get("runtime"))
    data = assets(args.store)
    next_save = 0

    def on_log(row):
        nonlocal next_save
        if row["active_clips"] != len(data.motion_ends):
            raise ValueError("FlashMimic did not load the entire training library")
        learner = runner._agent.learner
        updates = row["total_critic_updates"]
        loss = learner.last_critic_cycle_sample_losses().mean().item()
        log.writerow(
            [updates, row["total_env_steps"] * cfg.num_envs, loss, row["ups"]]
            + [row.get(key) for key in TELEMETRY]
        )
        stream.flush()
        elapsed = time.monotonic() - started
        if elapsed >= next_save:
            save_ema(args.out / f"ckpt_{updates:06d}.pt", cfg.raw_config, learner, updates)
            next_save = next_checkpoint(elapsed)

    # The external observer owns the 1800 s cutoff, including startup and checkpoint I/O.
    runner = TrainingRunner(cfg, assets=data, on_log=on_log)
    runner.run(output_dir=args.out / "upstream")


TELEMETRY = (
    "active_clips",
    "actor_skipped_total",
    "actor_skip_streak",
    "mean_episode_length",
    "pure_train_elapsed_s",
    "progress",
    "delay_prob",
)


def train(args):
    args.method = os.environ["MPLAY_METHOD"]
    if Path.cwd() != REPO.resolve():
        raise ValueError("Use --repo external/FlashMimic")
    started = float(os.environ["MPLAY_START_MONOTONIC"])
    args.out.mkdir()
    with (args.out / "train_log.csv").open("x", newline="") as stream:
        log = csv.writer(stream)
        log.writerow(["iteration", "sim_steps", "loss", "it_per_s", *TELEMETRY])
        if args.smoke:
            loss = smoke(args.store, args.out / "ckpt_000001.pt", args.seed, args.method)
            log.writerow([1, 0, loss, 1 / (time.monotonic() - started)])
        else:
            with shared_cache.reader(args.store / "flashmimic"):
                run_flashsac(args, log, stream, started)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--store", type=Path, required=True)
    p.set_defaults(run=lambda a: prepare(a.store))
    t = commands.add_parser("train")
    t.add_argument("--store", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--budget-s", type=int, choices=[1800], required=True)
    t.add_argument("--recipe", choices=["budget30"], required=True)
    t.add_argument("--smoke", action="store_true")
    t.set_defaults(run=train)
    e = commands.add_parser("export")
    e.add_argument("--checkpoint", type=Path, required=True)
    e.add_argument("--onnx", type=Path, required=True)
    e.set_defaults(run=lambda a: export(a.checkpoint, a.onnx))
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
