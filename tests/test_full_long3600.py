"""Matched one-hour research pairs have independent private evidence and anonymous output."""

import hashlib
import json
import runpy
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.scaling_g1_v1 import build, long3600
from mimicplayground import data, execution
from mimicplayground.catalog import BONES, FULL


def digests(method, seed, scope, cut):
    return {
        k: hashlib.sha256(f"{method}-{seed}-{scope}-{cut}-{k}".encode()).hexdigest()
        for k in ("checkpoint_sha256", "policy_sha256")
    }


def _trials(mn, party):
    # Reuse the synthetic 296 references, simulation identities and per-profile
    # observations, discarding all working-set-specific training fields.
    fixture = runpy.run_path(str(Path(__file__).with_name("test_full_nabla_fast.py")))
    motions, source, identity, _ = fixture["example"](sorted(set(mn) | set(party)))
    trials, checked = {}, set()
    for method, seeds in (("mimicnow", mn), ("partymimic", party)):
        for (_, _, seed, scope, profile), (_, observations) in source.items():
            if seed in seeds:
                training = {
                    "training_reference": long3600.LAYOUT[method],
                    "updates": (12100 if method == "mimicnow" else 27600) + seed,
                    "checkpoint_s": 3580.0 + seed,
                    **digests(method, seed, scope, 3600),
                }
                trials[method, "study", seed, scope, profile] = training, observations
                checked.add((method, seed))
    return motions, trials, identity, checked


def example(mn=(1, 2, 3), party=(1, 2, 3)):
    """Return an anonymous synthetic report, including asymmetric interim snapshots."""
    return json.loads(json.dumps(long3600.report(*_trials(mn, party))))


@pytest.mark.parametrize("mn,party", [((1,), ()), ((), (1, 2)), ((1, 2, 3), (1,)), ((1, 2, 3), (1, 2, 3))])
def test_only_pairs_with_three_conditions_are_public(mn, party):
    report = example(mn, party)
    count = len(mn) + len(party)
    assert report["schema"] == "scaling-g1-long3600-v1" and report["study"] == "long3600"
    assert report["budget_s"] == 3600 and report["timing_eligible"] is False
    assert report["diagnostic_only"] and report["complete"] is (count == 6)
    assert report["seeds_by_method"] == {"mimicnow": list(mn), "partymimic": list(party)}
    assert report["training_sets"] == build.TRAINING
    assert len(report["rows"]) == count * 6 and len(report["pairs"]) == count * 3
    assert all(p["same_gpu"] is True and p["same_cache_start"] is True for p in report["pairs"])
    assert all(p["full_minus_bones_mpjpe_mm"] == pytest.approx(-5) for p in report["pairs"])
    assert all(r["recipe"] == "study" and r["heldout_clips"] == 296 for r in report["rows"])
    assert len(report["matched"]) == 6 * ((len(mn) == 3) + (len(party) == 3))
    assert all(r["clips"] == (293 if r["profile"] == "dr" else 296) for r in report["matched"])
    assert "private-" not in json.dumps(report)


def test_interim_report_rejects_missing_controls_or_trials():
    for mn, party in (((), ()), ((1, 3), (1,)), ((1,), (0,))):
        with pytest.raises(ValueError):
            example(mn, party)
    motions, trials, identity, checked = _trials((1,), ())
    with pytest.raises(ValueError):
        long3600.report(motions, trials, identity, set())
    trials.pop(next(iter(trials)))
    with pytest.raises(ValueError):
        long3600.report(motions, trials, identity, checked)


def archive(run):
    """Only the flat training files and weights belong to the private archive."""
    files = {
        path.relative_to(run).as_posix(): {"bytes": path.stat().st_size, "sha256": data.sha(path)}
        for path in (*run.iterdir(), *(run / "weights").iterdir())
        if path.is_file() and path.name != "training-archive.json"
    }
    (run / "training-archive.json").write_text(json.dumps({"version": 1, "files": files}))


def training(root, method, dataset):
    run = root / dataset.scope
    weights = run / "weights"
    weights.mkdir(parents=True)
    store = f"/private-{dataset.scope}"
    (run / "gpu.csv").write_text("92,71000,500\n" * 1201)
    first = (method == "mimicnow") == (dataset is FULL)
    info = build.TRAINING[dataset.scope] | {
        "started_utc": "2026-01-15T10:00:00Z" if first else "2026-01-15T11:00:00Z",
        "finished_utc": "2026-01-15T11:00:00Z" if first else "2026-01-15T12:00:00Z",
        "method": method,
        "seed": 1,
        "scope": dataset.scope,
        "recipe": "study",
        "timing_eligible": False,
        "budget_s": 3600,
        "status": "completed",
        "training_reference": long3600.LAYOUT[method],
        "commit": long3600.UPSTREAM[method],
        "adapter_sha256": "a" * 64,
        "execution_sha256": "f" * 64,
        "gpu": "NVIDIA H100 80GB HBM3, 81559, GPU-01234567-abcd-1234-5678-000012345678",
        "gpu_sample_interval_s": 3,
        "telemetry": execution.metrics(run / "gpu.csv"),
    }
    args = {"seed": 1, "log_dir": "/source/weights", "motion_dir": store}
    if method == "mimicnow":
        name = "final.pt"
        info["full_loader_sha256"] = "3" * 64
        info["command"] = [
            "/python",
            "/tools/mimicnow_stream.py",
            "--config",
            "/source/recipe.yaml",
            "--seed",
            "1",
            "--max-wall-seconds",
            "3600",
            "--run-dir",
            "/source/weights",
            "--cache-dir",
            "/cache/mn",
        ]
        cfg = {
            "motion_dir": store,
            "checkpoint_seconds": list(range(30, 3600, 30)),
            "adaptive_actor_taxonomy": store + "/curricula/bones_seed_categories.json",
        }
        args.update(**cfg, max_wall_seconds=3600)
        (run / "recipe.yaml").write_text(yaml.safe_dump(cfg))
        timing = {
            "seed": 1,
            "deadline_s": 3600,
            "deadline_met": True,
            "iteration": 12000,
            "process_to_checkpoint_s": 3589,
            "checkpoint_path": "/source/weights/final.pt",
        }
        (weights / "timing.json").write_text(json.dumps(timing))
        loader = json.dumps(
            {
                "loader": "mimicnow_stream",
                "frames": dataset.frames,
                "clips": dataset.clips,
                "peak_allocated_bytes": 15000,
            }
        )
    else:
        name = "ckpt_028200.pt"
        info["party_loader_sha256"] = "3" * 64
        info["command"] = [
            "/python",
            "-u",
            "/tools/party_train.py",
            "/PartyMimic",
            "--robot",
            "g1mj",
            "--seed",
            "1",
            "--log_dir",
            "/source/weights",
            "--motion_dir",
            store,
            "--stream-fp32",
            "--iterations",
            "1000000",
            "--ckpt_minutes",
            "0.5",
        ]
        args.update(robot="g1mj", iterations=1000000, ckpt_minutes=0.5)
        loader = f"stream-fp32 frames={dataset.frames} peak_allocated_bytes=23000"
    (run / "train.log").write_text(loader + "\n")
    (run / "run.json").write_text(json.dumps(info))
    (weights / "args.json").write_text(json.dumps(args))
    cache = {"schema": "study-cache-v1", "method": method, "files": 3, "bytes": 500, "sha256": "b" * 64}
    (run / "cache-start.json").write_text(json.dumps(cache))
    (weights / name).write_text("final private weight")
    last = {"file": name, "seconds": 3591.0, "sha256": data.sha(weights / name)}
    (run / "checkpoints.json").write_text(json.dumps([last]))
    export = run / "eval" / name
    export.mkdir(parents=True)
    (export / "policy.onnx").write_text("private-" + dataset.scope)
    (export / "policy.check.npz").write_text("private-fixture")
    (export / "export.json").write_text(
        json.dumps(
            last
            | {
                "check_sha256": data.sha(export / "policy.check.npz"),
                "policy_sha256": data.sha(export / "policy.onnx"),
            }
        )
    )
    archive(run)
    return run


def modify(run, path, **changes):
    p = run / path
    p.write_text(json.dumps(json.loads(p.read_text()) | changes))
    archive(run)


@pytest.mark.parametrize("method", ["mimicnow", "partymimic"])
def test_rechecks_the_command_loader_ledger_and_terminal_export(tmp_path, method):
    run = training(tmp_path, method, FULL)
    key, commit, digest, row = long3600.checkpoint(run, {})
    assert key == (method, "study", 1, FULL.scope) and commit == long3600.UPSTREAM[method]
    assert row["training_reference"] == long3600.LAYOUT[method]
    assert row["updates"] == (12000 if method == "mimicnow" else 28200)
    assert row["checkpoint_s"] == 3591.0 and len(digest) == 64
    assert (
        row["policy_sha256"] == digest
        and row["checkpoint_sha256"] == json.loads((run / "checkpoints.json").read_text())[-1]["sha256"]
    )
    info = json.loads((run / "run.json").read_text())
    for change in (
        {"recipe": "official"},
        {"budget_s": 1800},
        {"seed": 0},
        {"timing_eligible": True},
        {"states": "0" * 64},
        {"gpu_sample_interval_s": 30},
        {"finished_utc": "2026-01-15T10:30:00Z"},
        {"commit": "0" * 40},
        {"training_reference": "compact-qd"},
        {"command": info["command"] + ["--seed", "1"]},
        {
            "command": [
                "--compact-qd" if v == "--stream-fp32" else "1800" if v == "3600" else v
                for v in info["command"]
            ]
        },
    ):
        (run / "run.json").write_text(json.dumps(info | change))
        archive(run)
        with pytest.raises(ValueError):
            long3600.checkpoint(run, {})
    (run / "run.json").write_text(json.dumps(info))
    log = (run / "train.log").read_text()
    (run / "train.log").write_text(log.replace(str(FULL.frames), str(BONES.frames)))
    archive(run)
    with pytest.raises(ValueError):
        long3600.checkpoint(run, {})
    (run / "train.log").write_text(log)
    archive(run)
    (run / "gpu.csv").write_text("92,71000,500\n")
    with pytest.raises(ValueError):
        long3600.checkpoint(run, {})
    (run / "gpu.csv").write_text("92,71000,500\n" * 1201)
    save = json.loads((run / "checkpoints.json").read_text())[0]
    (run / "checkpoints.json").write_text(json.dumps([save | {"seconds": 3600.1}]))
    archive(run)
    with pytest.raises(ValueError):
        long3600.checkpoint(run, {})
    (run / "checkpoints.json").write_text(json.dumps([save]))
    archive(run)
    (run / "eval" / save["file"] / "policy.onnx").write_text("unrelated")
    with pytest.raises(ValueError):
        long3600.checkpoint(run, {})


@pytest.mark.parametrize("method", ["mimicnow", "partymimic"])
def test_controls_compare_the_private_card_cache_sources_and_resolved_recipe(tmp_path, method):
    runs = [training(tmp_path, method, ds) for ds in (BONES, FULL)]

    def controls():
        private = {}
        for run in runs:
            long3600.checkpoint(run, private)
        return long3600.paired(private)

    assert controls() == {(method, 1)}
    run = runs[1]
    info = json.loads((run / "run.json").read_text())
    for change in ({"gpu": info["gpu"][:-1] + "9"}, {"adapter_sha256": "e" * 64}):
        modify(run, "run.json", **change)
        with pytest.raises(ValueError):
            controls()
        modify(run, "run.json", **info)
    modify(run, "cache-start.json", sha256="e" * 64)
    with pytest.raises(ValueError):
        controls()
    modify(run, "cache-start.json", sha256="b" * 64)
    modify(run, "weights/args.json", num_envs=64)
    with pytest.raises(ValueError):
        controls()


def test_generate_binds_replays_without_publishing_private_identifiers(tmp_path, monkeypatch):
    motions, trials, identity, _ = _trials((1,), ())
    manifest = tmp_path / "private-manifest.json"
    entries = []
    for dataset in (BONES, FULL):
        run = training(tmp_path, "mimicnow", dataset)
        record = json.loads((run / "checkpoints.json").read_text())[-1]
        policy = run / "eval" / record["file"] / "policy.onnx"
        entries.append({"run": run.name, "replays": [run.name + "/replay"]})
        out = run / "replay"
        out.mkdir()
        header = (
            build.identity(long3600.SCHEMA)
            | identity
            | {
                "policy_sha256": data.sha(policy),
                "profiles": {key: {} for key in build.PROFILES},
            }
        )
        (out / "summary.json").write_text(json.dumps(header))
    manifest.write_text(json.dumps(entries))

    def evidence(store, folder):
        key = ("mimicnow", "study", 1, folder.parent.name)
        rows = {i: {p: trials[*key, p][1][i][p] for p in build.PROFILES} for i in range(len(motions))}
        return build.compare.read(folder / "summary.json"), motions, rows

    monkeypatch.setattr(build.fb, "evidence", evidence)
    report = long3600.generate(manifest, tmp_path)
    assert report["ort"] == identity["ort"] and report["training_sets"] == build.TRAINING
    assert report["seeds_by_method"] == {"mimicnow": [1], "partymimic": []}
    assert not any(s in json.dumps(report) for s in ("GPU-", "private-", str(tmp_path), "b" * 64))
    modify(tmp_path / BONES.scope, "replay/summary.json", policy_sha256="0" * 64)
    with pytest.raises(ValueError, match="Incompatible policies"):
        long3600.generate(manifest, tmp_path)


@pytest.mark.parametrize("method", ["mimicnow", "partymimic"])
def test_predeclared_crossover_order_and_distinct_device_reservations(tmp_path, method):
    runs = [training(tmp_path, method, dataset) for dataset in (BONES, FULL)]
    _, second = runs if method == "partymimic" else runs[::-1]

    def check():
        private = {}
        for run in runs:
            long3600.checkpoint(run, private)
        return long3600.paired(private)

    assert check() == {(method, 1)}
    modify(second, "run.json", started_utc="2026-01-15T10:59:59Z")
    with pytest.raises(ValueError, match="order"):
        check()
    modify(second, "run.json", started_utc="2026-01-15T09:00:00Z", finished_utc="2026-01-15T10:00:00Z")
    with pytest.raises(ValueError, match="order"):
        check()


def test_crossovers_allow_both_sides_to_arrive_first_across_seeds(tmp_path, monkeypatch):
    monkeypatch.setattr(long3600.study_cache, "check_pair", lambda a, b, method: a != b)
    private = {}
    for method in ("mimicnow", "partymimic"):
        for seed in build.SEEDS:
            bones_first = (method == "mimicnow") == (seed == 3)
            for dataset in (BONES, FULL):
                earlier = bones_first == (dataset is BONES)
                start = seed * 10000 + (0 if earlier else 3600)
                private[method, seed, dataset.scope] = long3600._Control(
                    tmp_path / f"{method}-{seed}-{dataset.scope}",
                    f"private-{seed}",
                    ({"method": method}, {}),
                    start,
                    start + 3600,
                )
    assert len(long3600.paired(private)) == 6
