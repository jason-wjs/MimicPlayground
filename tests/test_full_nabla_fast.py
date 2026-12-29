"""Synthetic fast-rotation pairs exercise the research schema without any training artefacts."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.scaling_g1_v1 import build
from benchmarks.scaling_g1_v1 import nabla_fast as fast
from mimicplayground import data, full_heldout, nabla_full
from mimicplayground.catalog import BONES, FULL

ENV = {
    "XLA_PYTHON_CLIENT_ALLOCATOR": "bfc",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "true",
    "XLA_CLIENT_MEM_FRACTION": "0.90",
}


def training(dataset):
    bones = dataset is BONES
    return build.TRAINING[dataset.scope] | {
        "scope": dataset.scope,
        "method": "nablamimic",
        "recipe": fast.RECIPES[dataset.scope],
        "seed": 1,
        "status": "completed",
        "commit": nabla_full.REVISION,
        "budget_s": 1800,
        "timing_eligible": False,
        "gpu": "H100, 81559, GPU-private",
        "working_set_plan": {
            "clips": dataset.clips,
            "frames": dataset.frames,
            "shards": 65 if bones else 162,
            "ws_shards": 4,
            "ws_swap": 64,
            "ckpt_every": 64,
            "max_replay_rows_per_set": 161,
            "capacity_frames": 3044211 if bones else 5518713,
            "first_all_shards_update": 1024 if bones else 2560,
            "first_save_after_all_shards_update": 1088 if bones else 2624,
        },
        **fast.IMPLEMENTATION,
        "nabla_cache_sha256": ("b" if bones else "f") * 64,
    }


@pytest.mark.parametrize("dataset", (BONES, FULL))
def test_fast_rotation_requires_the_exact_working_set_and_1800_second_clock(dataset):
    info = training(dataset)
    fast.validate_identity(info, ENV)
    for change in (
        {"recipe": "official"},
        {"recipe": "budget30"},
        {"recipe": "native6h"},
        {"recipe": info["recipe"] + "-probe"},
        {"seed": 0},
        {"seed": True},
        {"timing_eligible": True},
        {"budget_s": 21600},
        {"working_set_plan": info["working_set_plan"] | {"ws_swap": 320}},
        {"states": "unexpected"},
        {"gpu": "H100, 47000, private"},
    ):
        with pytest.raises(ValueError):
            fast.validate_identity(info | change, ENV)
    with pytest.raises(ValueError, match="BFC"):
        fast.validate_identity(info, ENV | {"XLA_CLIENT_MEM_FRACTION": "0.8"})


def test_fast_checkpoint_revalidates_logs_and_preserves_incomplete_coverage(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    probe = tmp_path / "independent"
    stats = {
        "first_all_shards_save_s": None,
        "max_logged_replay_rows": 158,
        "last_actor_shards_available": 120,
        "last_actor_clips_available": 240000,
    }
    info = training(FULL) | {"training_metrics": stats}
    (run / "run.json").write_text(json.dumps(info))
    (run / "environment.json").write_text(json.dumps({"variables": ENV}))
    record = {"file": "ckpt_001920.npz", "seconds": 1770.1, "sha256": "private"}
    (run / "checkpoints.json").write_text(json.dumps([record]))
    folder = run / "eval" / record["file"]
    folder.mkdir(parents=True)
    policy = folder / "policy.onnx"
    fixture = folder / "policy.check.npz"
    policy.write_bytes(b"private")
    fixture.write_bytes(b"fixture")
    export = record | {"policy_sha256": data.sha(policy), "check_sha256": data.sha(fixture)}
    (folder / "export.json").write_text(json.dumps(export))
    calls = []

    def audit(source, seed, is_probe, *, bones_control):
        assert (source, seed, is_probe, bones_control) == (run, 1, False, False)
        calls.append(seed)
        return stats

    monkeypatch.setattr(fast.nabla_full, "audit", audit)
    monkeypatch.setattr(fast.full_nabla, "verify_probe", lambda *args: calls.append(args))
    datasets = {}
    key, _, _, row = fast.checkpoint(run, probe, datasets)
    assert key == ("nablamimic", "fast-rotation", 1, FULL.scope)
    assert row["updates"] == 1920 and row["first_all_shards_save_s"] is None
    assert row["last_actor_clips_available"] == 240000
    assert calls == [1, (record, policy, probe)]
    with pytest.raises(ValueError, match="separate"):
        fast.checkpoint(run, run / "probe", datasets)
    for change in ({"nabla_cache_sha256": "e" * 64}, {"observer_sha256": "2" * 64}, {"training_metrics": {}}):
        (run / "run.json").write_text(json.dumps(info | change))
        with pytest.raises(ValueError):
            fast.checkpoint(run, probe, datasets.copy())


def example(seeds):
    """Produce fully synthetic records at the actual sample size for consumer tests."""
    motions = [
        {
            "subset": "100style" if i < 49 else "motion_decode",
            "source_sha256": "private-source-" + str(i % 149),
            "qpos_sha256": "private-qpos-" + str(i % 290),
        }
        for i in range(296)
    ]
    trials, datasets = {}, {}
    for dataset in (BONES, FULL):
        scope = dataset.scope
        datasets[scope] = build.TRAINING[scope] | {
            "nabla_cache_sha256": training(dataset)["nabla_cache_sha256"]
        }
        for seed in seeds:
            for profile in build.PROFILES:
                row = {
                    "training_recipe": fast.RECIPES[scope],
                    "updates": 2880,
                    "checkpoint_s": 1760 + seed,
                    "last_actor_shards_available": 65 if dataset is BONES else 162,
                    "last_actor_clips_available": dataset.clips,
                    "first_all_shards_save_s": 601.5 if dataset is BONES else 1610.0,
                    "max_logged_replay_rows": 158,
                }
                metrics = {}
                for i in range(296):
                    failed = profile == "dr" and dataset is BONES and i == seed
                    metrics[i] = {
                        profile: {
                            "failed": failed,
                            "steps": 1,
                            "progress": 0.5 if failed else 1.0,
                            "joint_mae_deg": 2.0,
                            "root_xy_cm": 3.0,
                            "mpjpe_mm": (20 if dataset is BONES else 15) + seed + i * 0.1,
                            "foot_slide_cm_s": None,
                            "contact_pairs": 0,
                        }
                    }
                trials["nablamimic", "fast-rotation", seed, scope, profile] = row, metrics
    identity = {
        "mujoco": "3.7.0",
        "ort": "1.32.0",
        "revision": full_heldout.REVISION,
        "states": full_heldout.STATES_SHA,
        "fixture_sha256": full_heldout.FIXTURE_SHA,
        "training_index_sha256": build.full.INDEX_SHA,
        "ids_sha256": hashlib.sha256(np.arange(296, dtype="<i8").tobytes()).hexdigest(),
        "init": "p_init",
    }
    return motions, trials, identity, datasets


@pytest.mark.parametrize("seeds", [(1,), (1, 2), (1, 2, 3)])
def test_study_keeps_complete_pairs_and_only_aggregates_three_seeds(seeds):
    motions, trials, identity, datasets = example(seeds)
    report = fast.report(motions, trials, identity, datasets)
    assert report["schema"] == fast.SCHEMA and report["study"] == fast.STUDY
    assert report["study_revision"] == fast.STUDY_REVISION
    assert not report["timing_eligible"] and report["diagnostic_only"]
    assert report["seeds"] == list(seeds) and report["complete"] is (len(seeds) == 3)
    assert all(report[k] == v for k, v in identity.items()) and report["training_sets"] == datasets
    assert len(report["rows"]) == len(seeds) * 6 and len(report["pairs"]) == len(seeds) * 3
    assert "private-" not in json.dumps(report)
    assert all(p["full_minus_bones_mpjpe_mm"] == pytest.approx(-5) for p in report["pairs"])
    if len(seeds) == 3:
        assert len(report["matched"]) == 6
        assert all(r["clips"] == (293 if r["profile"] == "dr" else 296) for r in report["matched"])
    else:
        assert report["matched"] == []
    trials.pop(next(iter(trials)))
    with pytest.raises(ValueError, match="both training sets"):
        fast.report(motions, trials, identity, datasets)


def test_study_rejects_nonconsecutive_seeds():
    with pytest.raises(ValueError, match="consecutive seeds"):
        fast.report(*example((1, 3)))


def test_generate_preserves_simulator_identity_and_rejects_mixed_versions(tmp_path, monkeypatch):
    motions, source, identity, bindings = example((1,))
    manifest = tmp_path / "manifest.json"
    entries = []
    for scope in build.SCOPES:
        run = tmp_path / scope
        run.mkdir()
        replay = run / "replay"
        replay.mkdir()
        entries.append({"run": scope, "probe": scope + "-probe", "replays": [f"{scope}/replay"]})
        header = (
            build.identity(fast.SCHEMA)
            | identity
            | {
                "policy_sha256": f"private-{scope}",
                "profiles": {profile: {} for profile in build.PROFILES},
            }
        )
        (replay / "summary.json").write_text(json.dumps(header))
    manifest.write_text(json.dumps(entries))

    def checkpoint(run, probe, datasets):
        key = ("nablamimic", fast.STUDY, 1, run.name)
        datasets[run.name] = bindings[run.name]
        assert probe == tmp_path / (run.name + "-probe")
        return key, nabla_full.REVISION, f"private-{run.name}", source[*key, "dr"][0]

    def evidence(store, folder):
        key = ("nablamimic", fast.STUDY, 1, folder.parent.name)
        rows = {i: {p: source[*key, p][1][i][p] for p in build.PROFILES} for i in range(len(motions))}
        return build.compare.read(folder / "summary.json"), motions, rows

    monkeypatch.setattr(fast, "checkpoint", checkpoint)
    monkeypatch.setattr(build.fb, "evidence", evidence)
    result = fast.generate(manifest, tmp_path)
    assert result["mujoco"] == "3.7.0" and result["ort"] == "1.32.0"
    assert result["seeds"] == [1] and not result["complete"]
    assert all(result[k] == v for k, v in identity.items())
    assert "private-" not in json.dumps(result)
    path = tmp_path / FULL.scope / "replay/summary.json"
    path.write_text(json.dumps(build.compare.read(path) | {"ort": "other"}))
    with pytest.raises(ValueError, match="simulation identities"):
        fast.generate(manifest, tmp_path)


def test_released_working_set_snapshot_is_verifiable_without_private_paths():
    from mimicplayground import fast_view

    text = Path(build.__file__).with_name("nabla_fast.json").read_text()
    assert not any(k in text for k in ("/", "\\", "@", "GPU-", "source_sha256", "policy_sha256"))
    raw = json.loads(text)
    summary = fast_view.checked(raw)
    assert len(summary["profiles"]) == 3
    assert all(len(profile["pairs"]) == len(raw["seeds"]) for profile in summary["profiles"].values())
    assert all(
        (profile["matched"] is not None) == raw["complete"] for profile in summary["profiles"].values()
    )
