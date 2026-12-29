import pytest

from mimicplayground import boards, dashboard, report
from mimicplayground.catalog import BONES
from mimicplayground.compare import IDENTITY, read
from mimicplayground.data import sha
from mimicplayground.evaluate import save


@pytest.fixture
def completed(tmp_path, monkeypatch):
    """Two non-dominated saves. Use the standard loader with a tiny stand-in for verified rollouts."""
    root = tmp_path / "secret-trial"
    (root / "weights").mkdir(parents=True)
    save(
        root / "run.json",
        {
            "method": "xmimic",
            "commit": "c" * 40,
            "adapter_sha256": "a" * 64,
            "party_loader_sha256": None,
            "protocol": BONES.protocol,
            "scope": BONES.scope,
            "recipe": "official",
            "seed": 1,
            "budget_s": 1800,
            "gpu": "NVIDIA H100, 81559, GPU-private",
            "status": "completed",
        },
    )
    save(root / "environment.json", {"driver": "test"})
    ledger, folders = [], []
    for i in (1, 2):
        file = f"ckpt_{i:06d}.npz"
        weights = root / "weights" / file
        weights.write_text(str(i))
        ck = {"file": file, "seconds": 10.0 * i, "sha256": sha(weights)}
        ledger.append(ck)
        path = root / "eval" / file
        folders.append(path)
        for stage in ("final", "latency"):
            (path / stage).mkdir(parents=True)
        policy = str(i) * 64
        save(path / "export.json", ck | {"policy_sha256": policy})
        measured = {
            "failed": 0,
            "steps": 100,
            "success": 1,
            "mpjpe_mm": 20 - i,
            "p95_mpjpe_mm": 30,
            "joint_mae_deg": 4,
            "p95_joint_mae_deg": 5,
            "root_xy_cm": 2,
            "p95_root_xy_cm": 4,
            "end_effector_mm": 24,
            "p95_end_effector_mm": 30,
            "progress": 1,
            "saturation": 0.05,
            "target_rate_rad_s": 0.4,
            "foot_slide_cm_s": 4,
            "contact_clips": 3,
        }
        result = dict.fromkeys(IDENTITY, "test") | {
            "protocol": BONES.protocol,
            "count": BONES.clips,
            "policy_sha256": policy,
            "replay_s": 500 + i,
            "onnx_max_abs_error": 1e-6,
            "profiles": dict.fromkeys(("nominal", "delay20", "dr"), measured),
        }
        save(path / "final/summary.json", result)
        timing = {"cpu": "test", "affinity": [88], "samples": 12000 + i, "p99_ms": 1.0 + i}
        save(path / "latency/summary.json", result | {"latency": timing, "batch": 1, "workers": 1})
    save(root / "checkpoints.json", ledger)
    monkeypatch.setattr(
        boards, "evidence", lambda folder, stage, ck, info: read(folder / stage / "summary.json")
    )
    monkeypatch.setattr(boards, "training_metrics", lambda *args: {"last_logged_iteration": 2})
    return root, *folders


def build(root):
    return boards.boards(boards.load_runs([root], False)) | {"scope": BONES.scope}


def test_release_binds_primary_latency_and_preserves_the_original(completed, tmp_path):
    from mimicplayground.latency_study import ReleaseTiming

    root, _, last = completed
    original = read(last / "latency/summary.json")
    primary = tmp_path / "private-a"
    folder = primary / "latency"
    folder.mkdir(parents=True)
    timing = original["latency"] | {"p99_ms": 9}
    save(folder / "summary.json", original | {"latency": timing})
    (folder / "latency_ms.npy").write_bytes(b"timing")
    save(folder / "isolation.json", {"cpu": 88})
    repeat = tmp_path / "private-b/latency"
    repeat.mkdir(parents=True)
    (repeat / "latency_ms.npy").write_bytes(b"repeat")
    save(repeat / "isolation.json", {"cpu": 89})
    proof = {
        "schema": "guarded-latency-pair-v1",
        "trial": "first",
        "p99_ms": [9, 2],
        "trace_sha256": [sha(p / "latency_ms.npy") for p in (folder, repeat)],
        "guard_sha256": [sha(p / "isolation.json") for p in (folder, repeat)],
    }
    sources = {root: ReleaseTiming(primary, repeat.parent, timing, proof)}
    result = boards.boards(boards.load_runs([root], False, sources)) | {"scope": BONES.scope}
    assert [p["p99_ms"] for p in result["pareto"]] == [2, 9]
    out = tmp_path / "public"
    report.release(out, [root], result, None, timing_sources=sources)
    assert read(last / "latency/summary.json") == original
    panel = dashboard.load_group(out)
    assert panel["fixed"][0]["p99_ms"] == 9
    manifest = read(out / "dataset_manifest.json")
    source = manifest["runs"]["xmimic-official-s1"]
    assert source["latency_pair"] == proof
    assert "private-a" not in str(manifest)
    for change in (
        {"schema": "other"},
        {"trial": "minimum"},
        {"p99_ms": [2, 9]},
        {"p99_ms": [9, 0]},
        {"p99_ms": [9, True]},
        {"p99_ms": [9]},
        {"guard_sha256": ["a", "b"]},
        {"trace_sha256": ["6" * 64] * 2},
        {"raw_path": "private"},
    ):
        source["latency_pair"] = proof | change
        with pytest.raises(ValueError, match="latency"):
            dashboard.group(result, manifest)
    source["latency_pair"] = proof
    for path in (repeat / "isolation.json", folder / "latency_ms.npy"):
        previous = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="Latency"):
            report.release(tmp_path / "changed", [root], result, None, timing_sources=sources)
        path.write_bytes(previous)


def test_gated_report_round_trips_the_distinct_first_pass_and_first_accurate_save(completed, tmp_path):
    import csv

    root, _, _ = completed
    limits = {"mpjpe_mm": 18.5, "dr_failed": 0}
    data = boards.boards(boards.load_runs([root], False), limits) | {"scope": BONES.scope}
    report.release(tmp_path / "public", [root], data, None)
    panel = dashboard.load_group(tmp_path / "public")
    (speed,) = panel["speed"]
    assert speed["time_to_coverage_s"] == 10
    assert speed["time_to_quality_s"] == speed["quality"]["observed_s"] == 20
    assert speed["quality"] == data["speedrun"][0]["quality"]
    assert panel["gates"] == limits
    with (tmp_path / "public/speedrun.csv").open() as f:
        (row,) = csv.DictReader(f)
    assert row["quality_status"] == "certified" and float(row["quality_observed_s"]) == 20
    assert row["quality_next_save_s"] == "" and "metrics" not in "".join(row.values())
    path = tmp_path / "public/dataset_manifest.json"
    manifest = read(path)
    manifest["quality_gates"]["mpjpe_mm"] = 18
    save(path, manifest)
    with pytest.raises(ValueError, match="quality"):
        dashboard.load_group(tmp_path / "public")


@pytest.mark.parametrize("timed", [True, False])
def test_earlier_frontier_policy_has_its_own_provenance_and_optional_timing(completed, tmp_path, timed):
    root, early, last = completed
    if not timed:
        (early / "latency").rename(early / "not-measured")
    result = build(root)
    a, b = result["pareto"]
    assert a.get("p99_ms") == (2 if timed else None)
    assert a.get("latency_samples") == (12001 if timed else None)
    assert b["p99_ms"] == 3 and result["fixed_budget"] == [b]
    report.release(tmp_path / "public", [root], result, None)
    manifest = read(tmp_path / "public/dataset_manifest.json")
    run = manifest["runs"]["xmimic-official-s1"]
    assert run["policy_sha256"] == "2" * 64
    (extra,) = run["earlier_frontier"]
    assert extra["checkpoint_sha256"] == read(early / "export.json")["sha256"]
    assert extra["policy_sha256"] == "1" * 64 and extra["seconds"] == 10
    assert extra["replay_s"] == 501 and extra.get("p99_ms") == a.get("p99_ms")
    assert "secret-trial" not in str(manifest) and "ckpt_" not in str(manifest)
    panel = dashboard.load_group(tmp_path / "public")
    assert panel["pareto"][0].get("p99_ms") == a.get("p99_ms")
    del run["earlier_frontier"]
    save(tmp_path / "public/dataset_manifest.json", manifest)
    with pytest.raises(ValueError, match="frontier"):
        dashboard.load_group(tmp_path / "public")
    run["earlier_frontier"] = [extra]
    extra["seconds"] += 0.5
    save(tmp_path / "public/dataset_manifest.json", manifest)
    with pytest.raises(ValueError, match="frontier"):
        dashboard.load_group(tmp_path / "public")
    (last / "latency").rename(last / "not-measured")
    with pytest.raises((FileNotFoundError, ValueError)):
        build(root)


@pytest.mark.parametrize("change", ["cpu", "affinity", "xml_sha256", "batch", "workers", "policy_sha256"])
def test_earlier_timing_must_match_the_replay_and_device(completed, change):
    root, early, _ = completed
    file = early / "latency/summary.json"
    d = read(file)
    if change in ("cpu", "affinity"):
        d["latency"][change] = "different" if change == "cpu" else [89]
    else:
        d[change] = 2 if change in ("batch", "workers") else "9" * 64
    save(file, d)
    with pytest.raises(ValueError):
        build(root)


def test_earlier_frontier_rejects_a_substituted_manifest_before_publication(completed, tmp_path):
    root, early, _ = completed
    result = build(root)
    export = early / "export.json"
    save(export, read(export) | {"policy_sha256": "8" * 64})
    with pytest.raises(ValueError):
        report.release(tmp_path / "public", [root], result, None)
    assert not (tmp_path / "public").exists()


def test_frontier_ledger_binds_one_time_to_each_unique_weight_name(completed):
    root, _, _ = completed
    path = root / "checkpoints.json"
    early, last = read(path)
    save(path, [early, early | {"seconds": 15.0}, last])
    with pytest.raises(ValueError, match="checkpoint"):
        build(root)
    save(path, [early | {"seconds": True}, last])
    with pytest.raises(ValueError, match="checkpoint"):
        build(root)
