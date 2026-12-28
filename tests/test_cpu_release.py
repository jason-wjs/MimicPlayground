"""Make the CPU numbers traceable to the corresponding unranked G1 replays."""

import json
import math
from pathlib import Path
from statistics import median

from mimicplayground.compare import read
from mimicplayground.sim import PROFILES

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"


def test_cpu_measurements_match_the_same_development_policies():
    dev = read(BENCH / "g1_dev_v1/bones129k.json")
    runs = {r["policy_sha256"]: r for r in dev["runs"]}
    base = BENCH / "cpu_replay_v1"
    reports = sorted(path for stage in ("batches", "step") for path in (base / stage).glob("*.json"))
    assert reports
    seen = set()
    for path in reports:
        obs = read(path)
        assert obs["schema"] in ("g1-cpu-batch-v1", "g1-cpu-step-v1")
        assert obs["diagnostic_only"] is True and obs["selection"] == "dev"
        for key in ("protocol", "ids_sha256", "clips", "mujoco", "ort", "xml_sha256"):
            assert obs[key] == dev[key]
        assert obs["profile"] in PROFILES and obs["peak_process_rss_kib"] > 0
        run = runs[obs["policy_sha256"]]
        identity = (run["method"], run["seed"], run["recipe"], obs["schema"], obs["profile"])
        assert identity not in seen
        seen.add(identity)
        assert path.stem == f"{run['method']}-{run['recipe']}-s{run['seed']}-{obs['profile']}"
        expected = run["profiles"][obs["profile"]]
        trials = obs["trials"]
        assert trials[0]["steps"] == expected["steps"]
        assert trials[0]["failed"] == expected["failed"]
        probe = obs["schema"] == "g1-cpu-step-v1"
        if probe:
            assert [r["engine"] for r in trials] == ["reference", "compiled_step"]
            assert [r["batch"] for r in trials] == [96, 96]
            assert all(len(obs[k]) == 64 for k in ("step_sha256", "binding_sha256", "reference_sha256"))
        else:
            assert [r["batch"] for r in trials] == [96, 32, 192]
        for t in trials:
            assert len(t["seconds"]) >= 2 and all(math.isfinite(v) and v > 0 for v in t["seconds"])
            assert math.isclose(t["steps_per_s"], t["steps"] / median(t["seconds"]))
            assert math.isclose(t["relative_throughput"], t["steps_per_s"] / trials[0]["steps_per_s"])
            assert 0 <= t["different_terminations"] <= t["different_clips"] <= dev["clips"]
            assert abs(t["failed"] - expected["failed"]) <= t["different_terminations"]
            if probe or t["different_clips"] == 0:
                assert t["different_clips"] == t["max_step_difference"] == t["max_mpjpe_difference_mm"] == 0
                assert t["steps"] == expected["steps"]
        assert all(k not in json.dumps(obs) for k in ("GPU-", "/tmp/", "/home/", "/data_", ".onnx"))
