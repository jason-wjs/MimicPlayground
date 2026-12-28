import json
from types import SimpleNamespace

import pytest

from mimicplayground import research, research_publish
from mimicplayground.data import sha
from mimicplayground.evaluate import PROTOCOL, SIZES, aggregate, save
from mimicplayground.sim import PROFILES


def make_run(path, seed, variant, identity):
    ck = "ckpt_006000.npz"
    folder = path / "eval" / ck
    dev, weights = folder / "dev", path / "weights"
    dev.mkdir(parents=True)
    weights.mkdir()
    cmd, overrides = research.command("py", "/private/store", path, variant, seed, 6000, 6000)
    info = {
        **{k: identity[k] for k in ("states", "fixture_sha256", "revision")},
        "status": "completed",
        "scope": "bones129k",
        "protocol": research.PROTOCOL,
        "recipe": f"research-{variant}",
        "method": "xmimic",
        "gpu": "private-device",
        "seed": seed,
        "iterations": 6000,
        "commit": "a" * 40,
        "adapter_sha256": "b" * 64,
        "monitor_sha256": "c" * 64,
        "command": cmd,
        "overrides": overrides,
        "stats": {"reported_compile_s": 1},
    }
    save(path / "run.json", info)
    cfg = {
        **research_publish.BASE,
        "seed": seed,
        "iterations": 6000,
        "ckpt_every": 6000,
        "bones_store": "/private/store",
        "log_dir": str(weights),
        "w_q_track": 0.3 if variant == "joint" else 0.0,
    }
    save(weights / "args.json", cfg)
    save(weights / "compile.json", {"compile_s": 1})
    for file in (weights / ck, folder / "policy.onnx", folder / "policy.check.npz"):
        file.write_text(f"private-{seed}-{variant}")
    record = {"seconds": 300, "file": ck, "sha256": sha(weights / ck)}
    save(path / "checkpoints.json", [record])
    hashes = {"policy_sha256": sha(folder / "policy.onnx"), "check_sha256": sha(folder / "policy.check.npz")}
    save(folder / "export.json", record | hashes)
    metric = {
        "steps": 10,
        "failed": False,
        "progress": 1,
        "contact_pairs": 2,
        "foot_slide_cm_s": 3,
        "mpjpe_mm": 14.0 - cfg["w_q_track"],
        "end_effector_mm": 19,
        "joint_mae_deg": 2,
        "root_xy_cm": 4,
        "target_rate_rad_s": 1,
        "saturation": 0.01,
    }
    count = SIZES["dev"]
    summary = {
        **identity,
        **hashes,
        "count": count,
        "xml_sha256": "f" * 64,
        "mujoco": "3.7.0",
        "ort": "1.32.0",
        "profiles": {name: aggregate([metric] * count) for name in PROFILES},
    }
    save(dev / "summary.json", summary)
    with (dev / "clips.jsonl").open("w") as f:
        for i in range(count):
            print(json.dumps({"id": i, **dict.fromkeys(PROFILES, metric)}), file=f)
    return path


def test_publication_rechecks_private_files_without_exposing_paths_or_motion_ids(tmp_path, monkeypatch):
    identity = {
        "scope": "subset",
        "split": "dev",
        "revision": "local-v003",
        "protocol": PROTOCOL,
        "init": "p_init",
        "states": "d" * 64,
        "fixture_sha256": "e" * 64,
        "ids_sha256": "0" * 64,
    }
    targets = [(i, 0, 11, None) for i in range(SIZES["dev"])]
    monkeypatch.setattr(research_publish, "selection", lambda *_: (identity, targets))
    monkeypatch.setattr(research_publish, "Policy", lambda _: SimpleNamespace(parity=1e-6))
    runs = [
        tuple(make_run(tmp_path / f"{name}-{s}", s, name, identity) for name in ("control", "joint"))
        for s in (1, 2)
    ]
    data = research_publish.publish(tmp_path, runs, [(6000, 6000)])
    assert data["contrast"] == "joint_reward"
    assert "private" not in json.dumps(data)
    assert str(tmp_path) not in json.dumps(data)
    row = data["pairs"][0]["profiles"]["nominal"]
    assert row["common_success"] == 512
    assert row["lost"] == 0
    assert row["paired"]["candidate"]["mpjpe_mm"] == pytest.approx(13.7)
    assert row["mpjpe_change_mm"] == {"median": pytest.approx(-0.3), "improved": 512, "worsened": 0}
    delayed = data["pairs"][0]["profiles"]["delay20"]
    assert delayed["excess_mpjpe_mm"] == {
        "common_success": 512,
        "baseline": 0,
        "candidate": 0,
        "delta": 0,
    }

    baseline = runs[0][0]
    dev = baseline / "eval/ckpt_006000.npz/dev"
    lengths = dict.fromkeys(range(SIZES["dev"]), 10)
    lengths[1] = 20
    with pytest.raises(ValueError, match="length"):
        research_publish._point(dev, identity, {}, lengths)
    (baseline / "weights/ckpt_006000.npz").write_bytes(b"changed")
    lengths[1] = 10
    with pytest.raises(ValueError, match="digest"):
        research_publish._point(dev, identity, {}, lengths)
