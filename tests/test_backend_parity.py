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


@pytest.mark.parametrize(
    "tamper", ["valid", "ort", "count", "summary", "bad_progress", "length", "empty_profiles"]
)
def test_backend_pair_validates_measurements_and_provenance(tmp_path, tamper):
    import json

    from mimicplayground.backend_parity import compare
    from mimicplayground.catalog import BONES
    from mimicplayground.data import sha
    from mimicplayground.evaluate import aggregate, save

    cpu = tmp_path / "cpu"
    gpu = tmp_path / "gpu"
    cpu.mkdir()
    gpu.mkdir()
    identity = {
        "scope": "subset",
        "protocol": BONES.protocol,
        "revision": "v",
        "split": "dev",
        "states": "123",
        "fixture_sha256": "fixture",
        "ids_sha256": "ids",
        "init": "p_init",
    }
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
