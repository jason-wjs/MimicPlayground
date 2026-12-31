"""Paired statistics are diagnostics. Only successful intersections measure quality."""

import pytest

from mimicplayground.backend_parity import agreement, check_inputs


def sample(error, failed=False):
    return {
        "nominal": {
            "mpjpe_mm": error,
            "failed": failed,
            "steps": 5,
            "progress": 1,
            "foot_slide_cm_s": None,
            "contact_pairs": 0,
        }
    }


def test_lost_and_recovered_do_not_cancel_or_skew_error_means():
    a = {i: sample(float(i), i == 3) for i in range(5)}
    b = {1: sample(2), 4: sample(400, True), 3: sample(500), 2: sample(4), 0: sample(1)}
    stats = agreement(a, b, "nominal")
    assert stats["lost"] == [4] and stats["recovered"] == [3]
    assert stats["coverage_delta_pp"] == 0
    assert stats["common_success"] == 3
    assert stats["delta_mm"] == pytest.approx(4 / 3)
    assert stats["spearman"] == pytest.approx(1)
    assert stats["failures_match"] is False


def test_tied_ranks_and_degenerate_sets():
    a = {i: sample(e) for i, e in enumerate([12, 12, 13])}
    b = {i: sample(e) for i, e in enumerate([4, 3, 2])}
    assert agreement(a, b, "nominal")["spearman"] == pytest.approx(-0.866025403784)
    b = {i: sample(2) for i in range(3)}
    assert agreement(a, b, "nominal")["spearman"] is None
    b = {i: sample(2, True) for i in range(3)}
    s = agreement(a, b, "nominal")
    assert s["common_success"] == 0 and s["delta_mm"] is None
    with pytest.raises(ValueError, match="selection"):
        agreement(a, {0: sample(0)}, "nominal")


@pytest.mark.parametrize(
    "key", ["states", "fixture_sha256", "ids_sha256", "init", "policy_sha256", "xml_sha256", "check_sha256"]
)
def test_mismatched_inputs_are_not_backend_differences(key):
    raw = {
        "scope": "subset",
        "split": "dev",
        "states": "s",
        "fixture_sha256": "f",
        "ids_sha256": "i",
        "init": "p_init",
        "protocol": "bones",
        "revision": "v",
    }
    hashes = {"ort": "1.32.0", "policy_sha256": "p", "xml_sha256": "x", "check_sha256": "c"}
    gpu = dict(selection=raw, **hashes)
    cpu = raw | hashes
    check_inputs(cpu, gpu)
    with pytest.raises(ValueError, match=key):
        check_inputs(cpu | {key: "other"}, gpu)


def test_legacy_cpu_summary_requires_an_intact_sibling_export(tmp_path):
    import json

    from mimicplayground.backend_parity import verified_fixture
    from mimicplayground.data import sha

    stage = tmp_path / "dev"
    stage.mkdir()
    onnx = tmp_path / "policy.onnx"
    onnx.write_bytes(b"weights")
    check = tmp_path / "policy.check.npz"
    check.write_bytes(b"verify")
    cpu = {"policy_sha256": sha(onnx)}
    export = cpu | {"check_sha256": sha(check)}
    (tmp_path / "export.json").write_text(json.dumps(export))
    assert verified_fixture(stage, cpu) == export
    assert "check_sha256" not in cpu
    check.write_bytes(b"changed")
    with pytest.raises(ValueError, match="export"):
        verified_fixture(stage, cpu)


def selection():
    from mimicplayground.catalog import BONES

    return {
        "scope": "subset",
        "protocol": BONES.protocol,
        "revision": "v",
        "split": "dev",
        "states": "123",
        "fixture_sha256": "fixture",
        "ids_sha256": "ids",
        "init": "p_init",
    }


@pytest.mark.parametrize(
    "tamper", ["valid", "ort", "count", "summary", "bad_progress", "length", "empty_profiles"]
)
def test_backend_pair_validates_measurements_and_provenance(tmp_path, tamper):
    import json

    from mimicplayground.backend_parity import compare
    from mimicplayground.data import sha
    from mimicplayground.evaluate import aggregate, save

    cpu = tmp_path / "cpu"
    gpu = tmp_path / "gpu"
    cpu.mkdir()
    gpu.mkdir()
    identity = selection()
    common = {"policy_sha256": "p", "xml_sha256": "x", "check_sha256": "c", "ort": "1.32.0", "count": 1}
    clip = {
        "failed": False,
        "progress": 1,
        "steps": 5,
        "saturation": 0.2,
        "contact_pairs": 0,
        "foot_slide_cm_s": None,
        "mpjpe_mm": 10,
    }
    profiles = {"nominal": aggregate([clip])}
    save(cpu / "summary.json", identity | common | {"profiles": profiles, "mujoco": "3.7.0"})
    (cpu / "clips.jsonl").write_text(json.dumps({"id": 7, "nominal": clip}))
    info = common | {
        "selection": identity,
        "profiles": profiles,
        "diagnostic_only": True,
        "scope": "diagnostic",
        "protocol": "g1-mjwarp-experimental-v1",
        "mujoco": "4.1.0",
    }
    if tamper == "ort":
        info["ort"] = "different"
    if tamper == "count":
        info["count"] += 1
    if tamper == "summary":
        profiles["nominal"]["failed"] = 1
    if tamper == "bad_progress":
        clip["progress"] = 0.9
        profiles["nominal"] = aggregate([clip])
    if tamper == "length":
        clip.update(failed=True, progress=1, steps=4)
        profiles["nominal"] = aggregate([clip])
    if tamper == "empty_profiles":
        profiles.clear()
    path = gpu / "clips.jsonl"
    path.write_text(json.dumps({"id": 7, **{p: clip for p in profiles}}))
    save(gpu / "summary.json", info | {"clips_sha256": sha(path)})
    if tamper == "valid":
        result = compare(cpu, gpu)["profiles"]["nominal"]
        assert result["common_success"] == 1
        assert result["paired"]["cpu"] == result["paired"]["gpu"]
        assert result["paired"]["gpu"]["foot_slide_cm_s"] is None
    else:
        with pytest.raises(ValueError):
            compare(cpu, gpu)


def test_same_failures_can_have_different_failure_times():
    a, b = {1: sample(3, True)}, {1: sample(4, True)}
    a[1]["nominal"].update(steps=3, progress=0.6)
    result = agreement(a, b, "nominal")
    assert result["failures_match"] and result["different_failure_step"] == 1
    assert not result["paired"]
    a[1]["nominal"].update(progress=0.62)
    with pytest.raises(ValueError, match="length"):
        agreement(a, b, "nominal")


def gpu_run(path, failure, mode="ordered", **changes):
    import json

    from mimicplayground.data import sha
    from mimicplayground.evaluate import aggregate, save

    path.mkdir()
    clips = [sample(float(i), i == failure)["nominal"] | {"saturation": 0.2} for i in range(4)]
    records = path / "clips.jsonl"
    records.write_text("".join(json.dumps({"id": i, "nominal": c}) + "\n" for i, c in enumerate(clips)))
    summary = dict(
        scope="diagnostic",
        protocol="g1-mjwarp-experimental-v1",
        diagnostic_only=True,
        selection=selection() | changes.pop("selection", {}),
        count=len(clips),
        profiles={"nominal": aggregate(clips)},
        clips_sha256=sha(records),
        policy_sha256="p",
        check_sha256="c",
        xml_sha256="x",
        implementation={"mjwarp.py": "runner"},
        gpu="H100",
        batch=4,
        scheduled_steps=20,
        determinism=mode,
        deterministic_physics=mode == "strict",
        jacobian="dense",
        multiccd=False,
        epa_horizon=128,
        **dict.fromkeys(("mujoco", "mujoco_warp", "warp", "torch", "ort", "numpy"), "v"),
    )
    save(path / "summary.json", summary | changes)
    return path


def test_gpu_pair_reports_turnover_without_claiming_a_cpu_reference(tmp_path, monkeypatch):
    from mimicplayground import backend_parity
    from mimicplayground.compare import read

    a = gpu_run(tmp_path / "a", 1)
    b = gpu_run(tmp_path / "b", 2, "strict")
    out = tmp_path / "comparison.json"
    monkeypatch.setattr("sys.argv", ["backend_parity", str(a), str(b), "--gpu-pair", "--out", str(out)])
    backend_parity.main()
    report = read(out)
    assert report["diagnostic_only"] and not report["same_clip_bytes"] and "cpu_summary" not in report
    assert (report["mode_a"], report["mode_b"]) == ("ordered", "strict")
    stats = report["profiles"]["nominal"]
    assert stats["a_failures"] == stats["b_failures"] == 1
    assert stats["lost"] == [2] and stats["recovered"] == [1]
    assert stats["identical"] == stats["common_success"] == 2
    assert stats["paired"]["a"] == stats["paired"]["b"]
    assert stats["a_mm"] == stats["b_mm"] == 1.5


@pytest.mark.parametrize(
    "change",
    [
        {"policy_sha256": "another"},
        {"selection": {"fixture_sha256": "different"}},
        {"batch": 2},
        {"implementation": {"mjwarp.py": "different"}},
        {"epa_horizon": 24},
        {"multiccd": True},
        {"mujoco_warp": "another"},
        {"deterministic_physics": True},
    ],
)
def test_gpu_pair_cannot_attribute_input_or_engine_differences_to_mode(tmp_path, change):
    from mimicplayground.backend_parity import gpu_pair

    a = gpu_run(tmp_path / "a", 1)
    b = gpu_run(tmp_path / "b", 2, **change)
    with pytest.raises(ValueError):
        gpu_pair(a, b)


def test_gpu_repeat_checks_independent_summaries_and_both_clip_files(tmp_path):
    from mimicplayground.backend_parity import gpu_pair

    a = gpu_run(tmp_path / "a", 1, "strict", replay_s=1.0)
    b = gpu_run(tmp_path / "b", 1, "strict", replay_s=1.5)
    report = gpu_pair(a, b)
    assert report["same_clip_bytes"] and report["profiles"]["nominal"]["identical"] == 4
    with pytest.raises(ValueError, match="same summary"):
        gpu_pair(a, a)
    (a / "clips.jsonl").write_text("")
    with pytest.raises(ValueError, match="changed"):
        gpu_pair(a, b)
