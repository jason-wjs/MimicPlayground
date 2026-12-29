import json
from types import SimpleNamespace

import pytest

from mimicplayground import research, research_publish
from mimicplayground.data import sha
from mimicplayground.evaluate import PROTOCOL, SIZES, aggregate, save
from mimicplayground.research_pair import paired_trial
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
        "w_q_track": 0.3 if variant in ("joint", "delay-joint") else 0.0,
    }
    if variant.startswith("delay"):
        flags = research.VARIANTS[variant]
        cfg.update({name[2:]: value for name, value in zip(flags[::2], flags[1::2], strict=True)})
        cfg["w_q_track"] = float(cfg["w_q_track"])
        cfg["delay_max_substeps"] = int(cfg["delay_max_substeps"])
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


@pytest.fixture
def dev(monkeypatch):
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
    return identity


def test_publication_rechecks_private_files_without_exposing_paths_or_motion_ids(tmp_path, dev):
    identity = dev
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


def _replicas(tmp_path, dev):
    runs = []
    for i in (1, 2):
        run = make_run(tmp_path / f"private-run-{i}", 1, "delay", dev)
        info = json.loads((run / "run.json").read_bytes())
        info["gpu"] = f"NVIDIA H100 80GB HBM3, 81559, GPU-{i:08d}-0000-1111-2222-0123456789ab"
        save(run / "run.json", info)
        save(
            run / "environment.json",
            {
                "python": "private-python",
                "platform": "private-platform",
                "driver": "580",
                "packages": {"private-module": "1.0"},
                "variables": {
                    "CUDA_VISIBLE_DEVICES": str(i),
                    "XDG_CACHE_HOME": str(run),
                    "OMP_NUM_THREADS": "1",
                },
            },
        )
        cache = {"schema": "study-cache-v1", "method": "xmimic", "files": 2, "bytes": 13, "sha256": "4" * 64}
        save(run / "cache-start.json", cache)
        runs.append(run)
    return runs


def _record_cache(run, device, digest="3"):
    root = str(run / "local-copy")
    auto = root + "/xmimic/autotune_sm90"
    env = {
        "XLA_AUTOTUNE_CACHE_DIR": auto,
        "XMIMIC_AOT_CACHE_DIR": root + "/xmimic/aot_v1_sm90",
        "XLA_FLAGS": "--xla_gpu_enable_triton_gemm=false --xla_gpu_per_fusion_autotune_cache_dir=" + auto,
        "CUDA_VISIBLE_DEVICES": str(device),
        "XMIMIC_FAST_OPTS": research.GENERIC_OPTS,
    }
    args = run / "weights/args.json"
    save(args, json.loads(args.read_bytes()) | {"_env": env})
    info = run / "run.json"
    gpu = f"NVIDIA H100 80GB HBM3, 81559, GPU-{device:08d}-0000-1111-2222-0123456789ab"
    save(info, json.loads(info.read_bytes()) | {"gpu": gpu})
    save(
        run / "environment.json",
        {"variables": {"CUDA_VISIBLE_DEVICES": str(device), "XDG_CACHE_HOME": root}},
    )
    save(
        run / "cache-start.json",
        {"schema": "study-cache-v1", "method": "xmimic", "files": 2, "bytes": 13, "sha256": digest * 64},
    )


def test_fixed_updates_keep_each_initial_cache_digest_and_match_private_copies(tmp_path, dev):
    runs = []
    for seed in (1, 2):
        pair = tuple(
            make_run(tmp_path / f"private-{v}-{seed}", seed, v, dev) for v in ("delay", "delay-joint")
        )
        _record_cache(pair[0], seed)
        _record_cache(pair[1], seed, "4" if seed == 2 else "3")
        runs.append(pair)
    result = research_publish.publish(tmp_path, runs, [(6000, 6000)], device_per_seed=True)
    assert "private" not in json.dumps(result) and "GPU-" not in json.dumps(result)
    first, second = result["pairs"]
    assert first["baseline"]["configuration_sha256"] == second["baseline"]["configuration_sha256"]
    assert first["candidate"]["cache_sha256"] == second["baseline"]["cache_sha256"] == "3" * 64
    assert second["candidate"]["cache_sha256"] == "4" * 64
    second["candidate"]["cache_sha256"] = "private-cache"
    with pytest.raises(ValueError):
        research_publish.rows(result)


@pytest.mark.parametrize("change", ["device", "path", "format", "flags", "aot", "internal", "unrecorded"])
def test_cache_copy_matching_must_preserve_runtime_choices(tmp_path, dev, change):
    old, new = [make_run(tmp_path / v, 1, v, dev) for v in ("delay", "delay-joint")]
    for run in (old, new):
        _record_cache(run, 1)
    file = new / "weights/args.json"
    cfg = json.loads(file.read_bytes())
    env = cfg["_env"]
    if change == "device":
        env["CUDA_VISIBLE_DEVICES"] = "2"
    elif change == "path":
        env["XMIMIC_AOT_CACHE_DIR"] += "/../other"
    elif change == "format":
        env["XLA_FLAGS"] = env["XLA_FLAGS"].replace("autotune_sm90", "another")
    elif change == "flags":
        env["XLA_FLAGS"] = env["XLA_FLAGS"].replace("false", "true")
    elif change == "aot":
        env["XMIMIC_AOT_CACHE_DIR"] += "_changed"
    elif change == "internal":
        env["XMIMIC_FAST_OPTS"] = "different"
    else:
        (new / "cache-start.json").unlink()
    save(file, cfg)
    with pytest.raises(ValueError):
        paired_trial(old / "eval/ckpt_006000.npz/dev", new / "eval/ckpt_006000.npz/dev")


def test_repeated_seed_across_devices_checks_motion_rows_and_preserves_privacy(tmp_path, dev, monkeypatch):
    from mimicplayground import research_repeat, xmimic_arrays

    runs = _replicas(tmp_path, dev)

    def fake_comparison(first, second, file, update, states):
        assert [first, second] == runs and file == "ckpt_006000.npz"
        assert update == 6000 and states == dev["states"]
        return {"changed_tensors": 0}

    monkeypatch.setattr(xmimic_arrays, "compare", fake_comparison)
    report = research_repeat.audit(tmp_path, *runs)
    assert "GPU-" not in json.dumps(report) and "private" not in json.dumps(report)
    assert report["diagnostic_only"] and report["seed"] == 1 and report["variant"] == "delay"
    (row,) = report["checkpoints"]
    assert row["actor"]["changed_tensors"] == 0
    assert report["ort"] == "1.32.0" and report["mujoco"] == "3.7.0"
    assert row["same_policy"] and row["same_weights"]
    assert all(r["changed_rows"] == 0 and r["shared"] == 512 for r in row["profiles"].values())
    path = runs[1] / "eval/ckpt_006000.npz/dev"
    items = [json.loads(line) for line in (path / "clips.jsonl").read_text().splitlines()]
    for i in (0, 1):
        items[i]["nominal"]["mpjpe_mm"] += 1 - i * 2
    items[0]["dr"].update(failed=True, steps=1, progress=0.1)
    summary = json.loads((path / "summary.json").read_bytes())
    summary["profiles"] = {k: aggregate([r[k] for r in items]) for k in PROFILES}
    save(path / "summary.json", summary)
    (path / "clips.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reversed(items)))
    row = research_repeat.audit(tmp_path, *runs)["checkpoints"][0]
    assert row["profiles"]["nominal"]["changed_rows"] == 2
    assert row["profiles"]["nominal"]["max_abs_delta_mm"] == 1
    assert row["profiles"]["dr"]["lost"] == 1 and row["profiles"]["dr"]["shared"] == 511
    assert row["profiles"]["delay20"]["changed_rows"] == 0


@pytest.mark.parametrize(
    "file,key,value",
    [
        ("environment.json", "driver", "581"),
        ("cache-start.json", "sha256", "9" * 64),
        ("run.json", "gpu", "NVIDIA H100 80GB HBM3, 81559, GPU-00000001-0000-1111-2222-0123456789ab"),
        ("run.json", "gpu", "NVIDIA H100 PCIe, 81559, GPU-00000002-0000-1111-2222-0123456789ab"),
        ("run.json", "seed", 2),
        ("run.json", "adapter_sha256", "1" * 64),
        ("weights/args.json", "batch_size", 13),
    ],
)
def test_repeated_seed_rejects_mismatched_trials(tmp_path, dev, file, key, value):
    from mimicplayground import research_repeat

    runs = _replicas(tmp_path, dev)
    path = runs[1] / file
    save(path, json.loads(path.read_bytes()) | {key: value})
    with pytest.raises(ValueError):
        research_repeat.audit(tmp_path, *runs)


def test_delay_joint_compares_matched_devices_per_seed_and_conceals_identifiers(tmp_path, dev):
    runs = [
        tuple(make_run(tmp_path / f"{name}-{s}", s, name, dev) for name in ("delay", "delay-joint"))
        for s in (1, 2, 3)
    ]

    def locate(run, index, model="NVIDIA H100 80GB HBM3", memory=81559):
        path = run / "run.json"
        gpu = f"{model}, {memory}, GPU-{index:08d}-0000-1111-2222-0123456789ab"
        save(path, json.loads(path.read_bytes()) | {"gpu": gpu})

    for i, pair in enumerate(runs):
        for run in pair:
            locate(run, i)
    updates = [(6000, 6000)]
    with pytest.raises(ValueError, match="settings"):
        research_publish.publish(tmp_path, runs, updates)
    data = research_publish.publish(tmp_path, runs, updates, device_per_seed=True)
    assert data["contrast"] == "delay_joint_reward"
    assert data["device_matching"] == {
        "within_seed": True,
        "gpu_model": "NVIDIA H100 80GB HBM3",
        "memory_mib": 81559,
        "devices": 3,
    }
    assert "GPU-" not in json.dumps(data)
    records = research_publish.rows(data)
    assert [row["seed"] for row in records] == [1, 2, 3]
    assert all(row["devices"] == 3 and row["iterations"] == 6000 for row in records)
    locate(runs[-1][1], 0)
    with pytest.raises(ValueError, match="device"):
        research_publish.publish(tmp_path, runs, updates, device_per_seed=True)
    for pair in (("NVIDIA H100 80GB HBM3", 81000), ("NVIDIA H100 NVL", 81559), ("other", 81559)):
        for run in runs[-1]:
            locate(run, 2, *pair)
        with pytest.raises(ValueError):
            research_publish.publish(tmp_path, runs, updates, device_per_seed=True)
