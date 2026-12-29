import json
from itertools import pairwise

import numpy as np
import pytest

from mimicplayground import paired_replay
from mimicplayground import paired_results as results
from mimicplayground.data import sha
from mimicplayground.evaluate import save
from mimicplayground.paired import HELDOUT_SHA, TRAIN_SHA
from mimicplayground.paired_train import simulation_capacity
from mimicplayground.robots import ROBOTS


def test_difficulty_uses_native_reference_and_all_seed_duration_results(tmp_path, monkeypatch):
    from mimicplayground import paired_difficulty as difficulty

    paths = inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(results, "validate", lambda *a: {"last_logged_iteration": 12000})
    runs = trained(tmp_path, paths) + trained(tmp_path, paths, seed=2)
    old = results.load

    def goals(path, r):
        stamp, init, offsets, _ = old(path, r)
        kp = np.zeros((offsets[-1], 6, 7))
        kp[:, 0, 2] = 1.0
        for i, (a, b) in enumerate(pairwise(offsets)):
            kp[a:b, :, 0] = np.arange(b - a)[:, None] * (i + 1) / 50
        return stamp, init, offsets, kp

    monkeypatch.setattr(results, "load", goals)
    for _, folder in runs:
        rows = results.read(folder / "clips.json")
        for key in rows[0].keys() - {"id"}:
            n = rows[0][key]["total_steps"]
            rows[0][key] = step(n, True, 0.1)
        write(folder, rows, results.read(folder / "inputs.json"))
    file = tmp_path / "cohort.json"
    save(file, results.summarize(tmp_path, None, runs))
    data = difficulty.report(tmp_path, list(reversed(runs)), file)
    assert "secret" not in json.dumps(data)
    assert data["cohort_sha256"] == sha(file) and data["seeds"] == [1, 2]
    assert data["diagnostic_only"] is True
    groups = data["groups"]
    assert [groups[k]["clips"] for k in ("all", "none", "mixed")] == [1, 1, 2]
    assert groups["all"]["incomplete"]["count"] == 0
    assert groups["all"]["incomplete"]["median_fraction"] is None
    assert groups["none"]["incomplete"]["count"] == 10
    assert groups["none"]["incomplete"]["median_fraction"] == 0.5
    assert groups["mixed"]["incomplete"]["count"] == 10
    assert groups["none"]["native_medians"]["a3"]["duration_s"] == 7 / 50
    assert groups["none"]["native_medians"]["g1"]["duration_s"] == 3 / 50
    assert groups["mixed"]["native_medians"]["h2"]["speed_p99_mps"] == pytest.approx(3.5)
    with pytest.raises(ValueError, match="cohort"):
        difficulty.report(tmp_path, runs[:3], file)
    single = tmp_path / "single.json"
    save(single, results.summarize(tmp_path, None, runs[:3]))
    with pytest.raises(ValueError, match="at least two"):
        difficulty.report(tmp_path, runs[:3], single)
    meta = results.read(runs[0][1] / "summary.json")
    meta["profiles"]["native"]["fell"] += 1
    save(runs[0][1] / "summary.json", meta)
    with pytest.raises(ValueError, match="summary"):
        difficulty.report(tmp_path, runs, file)


def test_difficulty_counts_numerical_stops_and_does_not_impute_empty_groups():
    from mimicplayground.paired_difficulty import _group

    refs = {"g1": [{"speed_p99_mps": 0.9}]}
    assert _group([], refs)["native_medians"]["g1"] is None
    outcomes = [
        {"total_steps": 100, "completed_steps": 49, "numerical_stop": "BADQACC", "fell": False},
        step(100, True, 0.9),
        step(100, False, 0.5),
    ]
    assert _group([(0, outcomes)], refs)["incomplete"] == {
        "count": 2,
        "numerical_stops": 1,
        "within_first_second": 1,
        "median_fraction": 0.495,
    }


def test_reference_motion_is_independent_of_translation_and_uses_lower_ankle():
    from mimicplayground.paired_difficulty import features

    kp = np.zeros((3, 6, 7))
    kp[:, 0, 2] = [1.2, 0.7, 1.1]
    kp[:, -2, 2] = [0.2, 0.2, 0.15]
    kp[:, -1, 2] = [0.3, 0.1, 0.2]
    kp[2, 1, 0] = 2
    x = features(kp)
    assert x["initial_height_m"] == pytest.approx(1.0)
    assert x["min_height_m"] == pytest.approx(0.6)
    assert x["drop_m"] == pytest.approx(0.4)
    assert x["initial_peak_speed_mps"] == pytest.approx(25.0)
    assert x["speed_p99_mps"] == pytest.approx(91.75)
    kp[:, :, :3] += [100.4, -23, 3]
    assert features(kp) == pytest.approx(x)


def step(n, fell, error):
    done = n // 2 if fell else n
    return dict(
        completed_steps=done,
        total_steps=n,
        fell=fell,
        completion_ratio=round(done / n, 4),
        **{k: error for k in paired_replay.MEASURES},
    )


def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "COUNT", 4)
    n = {"g1": 4, "a3": 8, "h2": 6}
    paths = []
    runtime = {
        "mujoco": "3.11.0",
        "ort": "1.20.0",
        "runtime_sha256": "3" * 64,
        "replay_sha256": sha(paired_replay.__file__),
    }
    goals = {"s0_runner_sha256": "4" * 64, "mujoco": runtime["mujoco"], "fps": 50}
    monkeypatch.setattr(results, "load", lambda path, r: (goals, None, np.arange(5) * n[r.alias], None))
    for r in ROBOTS:
        folder = tmp_path / ("secret-device-" + r.alias)
        paths.append(folder)
        folder.mkdir()
        profiles = ["native"] + (["g1_duration"] if r.alias != "g1" else [])
        data = dict(
            protocol=r.protocol,
            evaluation=paired_replay.REPLAY,
            source_sha256=HELDOUT_SHA,
            robot=r.name,
            policy={"recipe": "standing-pd"},
            count=4,
            profiles=profiles,
            closed_chain=r.closed_chain,
            physics_hz=500,
            control_hz=50,
            start="first-qpos-zero-velocity",
            wrist_payload_kg=0,
            goals=goals,
            target_frames=[4] * 4,
            **runtime,
        )
        rows = []
        for i in range(4):
            row = {"id": i, "native": step(n[r.alias], i == 2, 0.1 + 0.1 * i)}
            if r.alias != "g1":
                row["g1_duration"] = step(4, i == 3, 0.2)
            rows.append(row)
        write(folder, rows, data)
    return paths


def write(folder, rows, data):
    save(folder / "inputs.json", data)
    save(folder / "clips.json", rows)
    save(
        folder / "summary.json",
        {
            "profiles": {p: paired_replay.aggregate([r[p] for r in rows]) for p in data["profiles"]},
            "clips_sha256": sha(folder / "clips.json"),
            "inputs_sha256": sha(folder / "inputs.json"),
        },
    )


def trained(tmp_path, paths, seed=1):
    runs = []
    for r, folder in zip(ROBOTS, paths, strict=True):
        run = tmp_path / f"secret-{r.alias}-{seed}"
        checkpoint = run / "weights/ckpt_012000.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"weights")
        ck = {"file": checkpoint.name, "seconds": 60.5, "sha256": sha(checkpoint)}
        save(run / "checkpoints.json", [ck])
        dest = run / "eval" / ck["file"]
        dest.mkdir(parents=True)
        files = {}
        for name in ("policy.yaml", "policy.onnx", "policy.check.npz"):
            (dest / name).write_bytes(name.encode())
            files[name] = sha(dest / name)
        audit = {
            "checkpoint": ck,
            "files": files,
            "onnx_max_abs_err": 1e-6,
            "exporter_sha256": "5" * 64,
        }
        save(dest / "export.json", audit)
        proof = {
            "train": {"manifest": "6" * 64},
            "packed_frames": 100,
            "protocol": r.protocol,
            "overlap": 0,
        }
        verified = tmp_path / f"{r.alias}-verified"
        verified.mkdir(exist_ok=True)
        save(verified / "verification.json", proof)
        info = {
            "seed": seed,
            "status": "completed",
            "method": "s0-partymimic",
            "scope": "paired304k",
            "recipe": "stage1",
            "timing_eligible": False,
            "debug": False,
            "updates": 12000,
            "budget_s": 3600,
            "robot": r.name,
            "protocol": r.protocol,
            "source_sha256": TRAIN_SHA,
            "spec_sha256": r.spec_sha256,
            "simulation_capacity": simulation_capacity(r),
            "manifest_sha256": "6" * 64,
            "num_frames": 100,
            "training_metrics": {"last_logged_iteration": 12000},
            "adapter_sha256": "7" * 64,
            "engine_sha256": {"source.py": "8" * 64},
        }
        save(run / "run.json", info)
        data = results.read(folder / "inputs.json")
        data["policy"] = {
            "manifest_sha256": sha(run / "run.json"),
            "export": audit,
            "recipe": "stage1",
            "seed": seed,
        }
        replay = run / "replay"
        replay.mkdir()
        write(replay, results.read(folder / "clips.json"), data)
        runs.append((run, replay))
    return runs


def test_compare_durations_on_identical_completed_sources(tmp_path, monkeypatch):
    paths = inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(results, "validate", lambda *a: {"last_logged_iteration": 12000})
    runs = trained(tmp_path, paths)
    result = results.summarize(tmp_path, [], runs)
    assert result["diagnostic_only"] and result["recipe"] == "stage1"
    assert result["common_completed"] == 2
    assert result["success_patterns"] == [{"seed": 1, "counts": {"11111": 2, "00011": 1, "11100": 1}}]
    assert len(result["runs"]) == 3
    assert "secret" not in json.dumps(result)
    for rec in result["runs"]:
        assert rec["seed"] == 1
        assert rec["simulation_capacity"]["njmax"] == 1536
        native = rec["profiles"]["native"]
        assert native["completed"] == 3
        assert native["complete_mean"]["wrist_pos_err_m"] == pytest.approx(0.7 / 3)
        assert native["common_mean"]["wrist_pos_err_m"] == pytest.approx(0.15)
        if rec["robot"] == "g1":
            assert "duration_change" not in rec
            continue
        delta = rec["duration_change"]
        assert delta["both_completed"] == 2
        assert delta["recovered"] == delta["lost"] == 1
        assert delta["both_failed"] == 0
        assert delta["delta_common"]["wrist_pos_err_m"] == pytest.approx(0.05)
    two = trained(tmp_path, paths, 2)
    report = results.summarize(tmp_path, [], two + runs)
    assert len(report["runs"]) == 6
    assert "across_seeds" not in result
    assert report["across_seeds"] == {
        "seeds": [1, 2],
        "counts": {"1111111111": 2, "0001100011": 1, "1110011100": 1},
    }

    # Marginal counts stay fixed, but the identity of incomplete intervals can change.
    traces = {}
    for alias, duration in results.OUTCOMES:
        traces[(1, alias), duration] = [step(4, False, 0), step(4, True, 0)]
        traces[(2, alias), duration] = [step(4, True, 0), step(4, False, 0)]
    assert results._outcome_counts(traces, [1, 2]) == {"1111100000": 1, "0000011111": 1}
    with pytest.raises(ValueError):
        results.summarize(tmp_path, [], runs + two[:1])
    with pytest.raises(ValueError):
        results.summarize(tmp_path, [], runs + trained(tmp_path, paths, 0))
    (runs[1][0] / "eval/ckpt_012000.pt/policy.onnx").write_bytes(b"changed policy")
    with pytest.raises(ValueError):
        results.summarize(tmp_path, [], runs)


def test_instability_cannot_be_counted_as_a_completion_or_contribute_pose_metrics():
    failure = {
        "numerical_stop": "BADQACC",
        "completed_steps": 2,
        "total_steps": 4,
        "fell": False,
        "completion_ratio": 0.5,
    }
    normal = step(4, False, 0.05)
    delta = results.duration_change([failure, normal], [normal, failure])
    assert delta["both_completed"] == 0 and delta["delta_common"] is None
    assert delta["lost"] == 1 and delta["recovered"] == 1
    traces = {((1, robot), profile): [normal] for robot, profile in results.OUTCOMES}
    traces[(1, "a3"), "g1_duration"] = [failure]
    assert results._success_patterns(traces, 1)["counts"] == {"11110": 1}


def test_control_is_target_independent(tmp_path, monkeypatch):
    paths = inputs(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="standing"):
        results.summarize(tmp_path, paths, [])
    for folder in paths:
        data = results.read(folder / "inputs.json")
        rows = results.read(folder / "clips.json")
        for row in rows:
            for p in data["profiles"]:
                row[p].update(
                    fell=True, completed_steps=1, completion_ratio=round(1 / row[p]["total_steps"], 4)
                )
        write(folder, rows, data)
    out = results.summarize(tmp_path, paths, [])
    assert out["recipe"] == "standing-pd" and out["common_completed"] == 0
    assert out["success_patterns"] == [{"seed": None, "counts": {"00000": 4}}]
    for row in out["runs"]:
        assert row["profiles"]["native"]["common_mean"] is None and row["seed"] is None
        if "duration_change" in row:
            assert row["duration_change"]["delta_common"] is None
            assert row["duration_change"]["both_failed"] == 4


@pytest.mark.parametrize("change", ["clip", "duration", "runtime", "order", "goals", "failed", "leak"])
def test_reject_invalid_or_inconsistent_evidence(tmp_path, monkeypatch, change):
    paths = inputs(tmp_path, monkeypatch)
    for path in paths:
        data = results.read(path / "inputs.json")
        rows = results.read(path / "clips.json")
        for row in rows:
            for p in data["profiles"]:
                row[p].update(fell=False, completed_steps=row[p]["total_steps"], completion_ratio=1)
        write(path, rows, data)
    assert results.summarize(tmp_path, paths, [])["common_completed"] == 4
    folder = paths[-1]
    data = results.read(folder / "inputs.json")
    rows = results.read(folder / "clips.json")
    if change == "clip":
        rows[3]["id"] = 2
    if change == "duration":
        rows[1]["g1_duration"] = step(3, False, 0.2)
    if change == "runtime":
        data["runtime_sha256"] = "f" * 64
    if change == "order":
        data["target_frames"] = [6, 6, 6, 6]
    if change == "goals":
        data["goals"]["fps"] = 60
    if change == "leak":
        data["source_sha256"] = TRAIN_SHA
    write(folder, rows, data)
    if change == "failed":
        stats = results.read(folder / "summary.json")
        stats["profiles"]["native"]["fell"] += 1
        save(folder / "summary.json", stats)
    with pytest.raises(ValueError):
        results.summarize(tmp_path, paths, [])


def test_no_partial_or_duplicate_cohorts(tmp_path, monkeypatch):
    paths = inputs(tmp_path, monkeypatch)
    for group in (paths[:2], paths + paths[:1], []):
        with pytest.raises(ValueError):
            results.summarize(tmp_path, group, [])
    with pytest.raises(ValueError):
        results.summarize(tmp_path, paths, [(tmp_path, paths[0])])
