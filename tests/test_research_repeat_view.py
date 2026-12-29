from copy import deepcopy

import pytest
from test_research_view import study

from mimicplayground import dashboard
from mimicplayground.evaluate import save
from mimicplayground.research_view import series
from mimicplayground.sim import PROFILES


def matched():
    data = study()
    data["iterations"] = 6000
    device = {"gpu_model": "NVIDIA H100 80GB HBM3", "memory_mib": 81559}
    data["device_matching"] = {**device, "within_seed": True, "devices": 2}
    for pair in data["pairs"]:
        for side in ("baseline", "candidate"):
            point = pair[side]
            point["cache_sha256"] = "d" * 64
            if side == "candidate":
                point["checkpoint_sha256"] = str(pair["seed"] + 2) * 64
    original = data["pairs"][0]["candidate"]
    other = original | {"checkpoint_sha256": "e" * 64, "checkpoint_s": 271.0}
    checkpoint = {
        "update": 6000,
        "points": [original.copy(), other],
        "same_weights": False,
        "same_policy": True,
        "actor": {
            "tensor_count": 26,
            "changed_tensors": 0,
            "fixture_rows": 4,
            "native_max_abs_delta": 0.012,
            "onnx_max_abs_delta": 0.0,
            "native_onnx_relative_peak": [0.002, 0.003],
        },
        "profiles": {
            name: {
                "shared": 512,
                "lost": 0,
                "recovered": 0,
                "changed_rows": 0,
                "mean_abs_delta_mm": 0.0,
                "max_abs_delta_mm": 0.0,
            }
            for name in PROFILES
        },
    }
    evidence = {
        **{k: v for k, v in data.items() if k not in ("iterations", "pairs", "contrast", "device_matching")},
        **device,
        "schema": "g1-research-repeat-v1",
        "seed": 1,
        "variant": "joint",
        "cache_sha256": original["cache_sha256"],
        "runtime_sha256": "f" * 64,
        "checkpoints": [checkpoint],
    }
    return data, evidence


def test_second_card_attaches_only_to_exact_seed_and_checkpoint(tmp_path):
    data, evidence = matched()
    path, repeat = tmp_path / "study.json", tmp_path / "repeat.json"
    save(path, data)
    save(repeat, evidence)
    results = series([path], [repeat])
    assert len(results) == 2
    a, b = results[0]["points"]
    assert "reproduction" not in a
    assert all("reproduction" not in p for p in results[1]["points"])
    verified = b["reproduction"]
    assert verified["same_policy"] and not verified["same_archive"]
    assert verified["native_max_abs_delta"] == 0.012 and verified["changed_tensors"] == 0
    assert verified["profiles"]["dr"]["changed_rows"] == 0
    assert "runtime_sha256" not in str(results)
    with pytest.raises(ValueError):
        series([path], [repeat, repeat])
    with pytest.raises(ValueError):
        series([], [repeat])


def test_benchmark_layout_picks_up_only_the_repeat_evidence_directory(tmp_path):
    root = tmp_path / "g1_research_v1"
    (root / "repeats").mkdir(parents=True)
    (root / "private").mkdir()
    rated = tmp_path / "budget30_g1_v1"
    rated.mkdir()
    (rated / "comparison.json").touch()
    for file in ("study.json", "repeats/second.json", "private/first.json"):
        (root / file).touch()
    inputs = dashboard.release_inputs(tmp_path)
    assert inputs["research"] == [root / "study.json"]
    assert inputs["research_repeats"] == [root / "repeats/second.json"]


@pytest.mark.parametrize(
    "keys,value",
    [
        (("seed",), True),
        (("seed",), 2),
        (("states_sha256",), "3" * 64),
        (("gpu_model",), "other GPU"),
        (("variant",), "control"),
        (("cache_sha256",), "b" * 64),
        (("runtime_sha256",), "private"),
        (("gpu_uuid",), "private"),
        (("checkpoints", 0, "actor", "weights_path"), "private"),
        (("checkpoints", 0, "points", 1, "run"), "private"),
        (("checkpoints", 0, "points", 0, "checkpoint_s"), 267),
        (("checkpoints", 0, "points", 1, "adapter_sha256"), "3" * 64),
        (("checkpoints", 0, "same_policy"), False),
        (("checkpoints", 0, "same_weights"), True),
        (("checkpoints", 0, "update"), 5000),
        (("checkpoints", 0, "actor", "changed_tensors"), 27),
        (("checkpoints", 0, "actor", "native_max_abs_delta"), -0.1),
        (("checkpoints", 0, "actor", "onnx_max_abs_delta"), 0.1),
        (("checkpoints", 0, "actor", "native_onnx_relative_peak"), [0.0]),
        (("checkpoints", 0, "profiles", "dr", "lost"), 1),
        (("checkpoints", 0, "profiles", "dr", "shared"), 511),
        (("checkpoints", 0, "profiles", "delay20", "changed_rows"), 513),
        (("checkpoints", 0, "profiles", "delay20", "mean_abs_delta_mm"), 0.2),
        (("checkpoints", 0, "profiles", "delay20", "max_abs_delta_mm"), 0.2),
        (("checkpoints", 0, "profiles", "delay20", "path"), "private"),
        (("checkpoints", 0, "profiles", "nominal", "changed_rows"), True),
    ],
)
def test_rejects_detached_or_inconsistent_second_card(tmp_path, keys, value):
    data, evidence = matched()
    node = evidence
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    path, repeat = tmp_path / "study.json", tmp_path / "repeat.json"
    save(path, data)
    save(repeat, evidence)
    with pytest.raises(ValueError):
        series([path], [repeat])


def test_reproduction_shows_real_deviations_and_all_matching_contrasts(tmp_path):
    data, evidence = matched()
    case = evidence["checkpoints"][0]
    case["points"][1]["policy_sha256"] = "5" * 64
    case["same_policy"] = False
    case["actor"].update(changed_tensors=2, onnx_max_abs_delta=0.5)
    case["profiles"]["nominal"].update(
        shared=511, lost=1, changed_rows=3, mean_abs_delta_mm=0.001, max_abs_delta_mm=0.3
    )
    other = deepcopy(data)
    other["contrast"] = "training_duration"
    for pair in other["pairs"]:
        pair["baseline"] = pair["candidate"] | {
            "update": 3000,
            "checkpoint_sha256": "9" * 64,
            "checkpoint_s": 140,
        }
    study1, study2, repeat = (tmp_path / f"{s}.json" for s in ("a", "b", "repeat"))
    for file, record in zip((study1, study2, repeat), (data, other, evidence), strict=True):
        save(file, record)
    results = series([study1, study2], [repeat])
    links = [p["reproduction"] for r in results for p in r["points"] if "reproduction" in p]
    assert len(links) == 2 and links[0] == links[1]
    assert not links[0]["same_policy"]
    assert links[0]["profiles"]["nominal"]["lost"] == 1
    assert links[0]["profiles"]["nominal"]["changed_rows"] == 3
    assert links[0]["export_max_abs_delta"] == 0.5


def test_no_shared_successes_keep_missing_mpjpe_and_all_failures(tmp_path):
    data, evidence = matched()
    case = evidence["checkpoints"][0]
    stats = case["profiles"]["nominal"]
    stats.update(shared=0, lost=512, changed_rows=512, mean_abs_delta_mm=None, max_abs_delta_mm=None)
    path, repeat = tmp_path / "study.json", tmp_path / "repeat.json"
    save(path, data)
    save(repeat, evidence)
    original = series([path], [repeat])[0]["points"][1]
    assert original["reproduction"]["profiles"]["nominal"] == stats
    stats.update(mean_abs_delta_mm=0.0)
    save(repeat, evidence)
    with pytest.raises(ValueError):
        series([path], [repeat])
