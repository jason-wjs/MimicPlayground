from copy import deepcopy

import pytest

from mimicplayground.evaluate import save
from mimicplayground.research_view import HEADER, rows, series
from mimicplayground.sim import PROFILES
from mimicplayground.study import PUBLIC


def study():
    stats = dict.fromkeys(PUBLIC, 1.0) | {"steps": 186072, "progress": 1, "failed": 0, "contact_clips": 512}
    profile = {
        "common_success": 512,
        "common_failed": 0,
        "lost": 0,
        "recovered": 0,
        "paired": {side: dict(stats) for side in ("baseline", "candidate")},
    }
    pairs = []
    for seed in (1, 2):
        case = {"seed": seed, "profiles": {name: deepcopy(profile) for name in PROFILES}}
        for side, name in (("baseline", "control"), ("candidate", "joint")):
            case[side] = {
                "variant": name,
                "update": 6000,
                "checkpoint_s": 270.0,
                "compile_s": 0.2,
                "checkpoint_sha256": str(seed) * 64,
                "policy_sha256": ("e" if name == "control" else "f") * 64,
                "check_sha256": "4" * 64,
                "adapter_sha256": "b" * 64,
                "configuration_sha256": ("1" if name == "control" else "2") * 64,
                "onnx_max_abs_error": 1e-6,
            }
        pairs.append(case)
    return {
        **HEADER,
        "revision": "local-v003",
        "commit": "a" * 40,
        "states_sha256": "b" * 64,
        "monitor_sha256": "a" * 64,
        "fixture_sha256": "d" * 64,
        "ids_sha256": "c" * 64,
        "xml_sha256": "0" * 64,
        "mujoco": "3.7.0",
        "ort": "1.32.0",
        "contrast": "joint_reward",
        "iterations": 72000,
        "pairs": pairs,
    }


def test_research_series_retains_seed_and_keeps_the_view_unranked(tmp_path):
    path = tmp_path / "joint.json"
    save(path, study())
    results = series([path])
    assert [r["seed"] for r in results] == [1, 2]
    assert all("repeat" not in row for row in results)
    assert results[0]["contrast"] == "joint_reward"
    assert results[0]["kind"] == "fixed_updates"
    assert results[0]["points"][1] == {"variant": "joint", "update": 6000, "checkpoint_s": 270.0}
    assert results[0]["profiles"]["nominal"]["rows"][1]["failed"] == 0
    with pytest.raises(ValueError):
        series([path, path])


@pytest.mark.parametrize(
    "change",
    [
        {"devices": 3},
        {"devices": 0},
        {"devices": True},
        {"gpu_model": "GPU-private"},
        {"memory_mib": 10},
        {"within_seed": False},
        {"uuid": "private"},
    ],
)
def test_matched_device_metadata_has_public_aggregate_fields_only(change):
    data = study()
    data["device_matching"] = {
        "within_seed": True,
        "gpu_model": "NVIDIA H100 80GB HBM3",
        "memory_mib": 81559,
        "devices": 2,
    } | change
    with pytest.raises(ValueError, match="device"):
        rows(data)


def test_research_repeat_view_keeps_variants_and_update_pairs_separate(tmp_path):
    path = tmp_path / "joint.json"
    data = study()
    data["pairs"].append(data["pairs"][0] | {"seed": 3})
    later = []
    for pair in data["pairs"]:
        later.append(pair | {k: pair[k] | {"update": 36000} for k in ("baseline", "candidate")})
    save(path, data | {"pairs": data["pairs"] + later})
    tags = [r["repeat"] for r in series([path])]
    assert tags[0] == tags[1] == tags[2] != tags[3] == tags[4] == tags[5]


def test_cache_match_is_per_pair_with_one_record_per_training_launch():
    data = study()
    for pair in data["pairs"]:
        pair["baseline"]["cache_sha256"] = "1" * 64
        pair["candidate"]["cache_sha256"] = str(pair["seed"]) * 64
    assert [item["same_cache_start"] for item in rows(data)] == [True, False]
    for pair in list(data["pairs"]):
        later = {k: pair[k] | {"update": 36000} for k in ("baseline", "candidate")}
        data["pairs"].append(pair | later)
    assert len(rows(data)) == 4
    data["pairs"][2]["candidate"]["cache_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="cache"):
        rows(data)
    data["pairs"].pop()
    data["pairs"].pop()
    del data["pairs"][1]["candidate"]["cache_sha256"]
    with pytest.raises(ValueError, match="cache"):
        rows(data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("update", 36000),
        ("variant", "hard-moments"),
        ("checkpoint_s", float("inf")),
        ("compile_s", 300),
        ("configuration_sha256", "d" * 64),
        ("policy_sha256", "unverified"),
    ],
)
def test_research_rejects_mismatched_or_invalid_point(field, value):
    data = study()
    data["pairs"][1]["candidate"][field] = value
    with pytest.raises(ValueError):
        rows(data)


def test_duration_requires_same_config_and_complete_seed_repetitions():
    data = study() | {"contrast": "training_duration"}
    for pair in data["pairs"]:
        pair["candidate"] = pair["baseline"] | {"update": 36000, "checkpoint_s": 1600}
    assert len(rows(data)) == 2
    last = deepcopy(data["pairs"][0])
    last["baseline"] = last["candidate"]
    last["candidate"] = last["candidate"] | {"update": 72000, "checkpoint_s": 3100}
    data["pairs"].append(last)
    with pytest.raises(ValueError, match="same seeds"):
        rows(data)


def test_research_rejects_mixed_coverage_or_split(tmp_path):
    path = tmp_path / "study.json"
    for key, value in [("diagnostic_only", False), ("scope", "full323k"), ("split", "full"), ("clips", 32)]:
        save(path, study() | {key: value})
        with pytest.raises(ValueError):
            series([path])
    data = study()
    data["pairs"][0]["profiles"]["nominal"]["lost"] = 1
    save(path, data)
    with pytest.raises(ValueError):
        series([path])


def test_motion_change_and_perturbation_statistics_require_consistent_denominators():
    data = study()
    for case in data["pairs"]:
        for name, p in case["profiles"].items():
            p["mpjpe_change_mm"] = {"median": 0, "improved": 12, "worsened": 12}
            if name != "nominal":
                p["excess_mpjpe_mm"] = {"common_success": 512, "baseline": 0, "candidate": 0, "delta": 0}
    row = data["pairs"][0]["profiles"]["delay20"]
    row["mpjpe_change_mm"]["private"] = "motion ids"
    row["excess_mpjpe_mm"]["private"] = "paths"
    report = rows(data)
    assert len(report) == 2
    result = report[0]["profiles"]
    assert "excess_mpjpe_mm" not in result["nominal"]
    assert result["delay20"]["mpjpe_change_mm"] == {"median": 0, "improved": 12, "worsened": 12}
    assert result["delay20"]["excess_mpjpe_mm"] == {
        "common_success": 512,
        "baseline": 0,
        "candidate": 0,
        "delta": 0,
    }
    row["mpjpe_change_mm"]["improved"] = 501
    with pytest.raises(ValueError, match="motion"):
        rows(data)
    row["mpjpe_change_mm"]["improved"] = 12
    row["excess_mpjpe_mm"]["common_success"] = 511
    with pytest.raises(ValueError, match="perturbation"):
        rows(data)
    row["excess_mpjpe_mm"].update(common_success=512, baseline=1, delta=-1)
    with pytest.raises(ValueError, match="perturbation"):
        rows(data)
