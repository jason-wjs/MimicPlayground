import json

import pytest

from mimicplayground import gpu_window as window


def test_separate_live_memory_from_work_and_weight_the_actual_intervals(tmp_path):
    log = tmp_path / "private.log"
    log.write_text("""1717000000, 6, 100, 78000, 500.0
1717000000, 7, 0, 9000, 120
1717000010, 6, 50, 3000, 220
1717000010, 7, 0, 0, 60
1717000030, 6, 100, 4100, 440
1717000030, 7, 100, 900, 100
""")
    d = window.summarize(log, [6, 7], period=10, bucket=15)
    assert d["duration_s"] == 30 and d["devices"] == 2
    assert len(d["windows"]) == 2
    a, b = d["overall"]["slots"]
    # A sample represents at most one expected interval plus one second of jitter.
    assert a["observed_s"] == 21
    assert a["utilization_pct"] == pytest.approx(1550 / 21)
    assert a["resident_pct"] == 100
    assert b["utilization_pct"] == 0 and b["resident_pct"] == pytest.approx(1000 / 21)
    assert d["overall"]["fleet"]["observed_s"] == 42
    assert d["overall"]["fleet"]["missing_s"] == 18
    assert d["overall"]["fleet"]["utilization_pct"] == pytest.approx(1550 / 42)
    assert d["overall"]["fleet"]["peak_sampled_mib"] == 78000
    assert d["windows"][0]["slots"][0]["utilization_pct"] == pytest.approx(1250 / 15)
    assert d["windows"][1]["slots"][0]["missing_s"] == 9
    assert not any(s in json.dumps(d) for s in ("private.log", "1717000", "device_id"))


def test_clip_requested_window_and_report_missing_samples(tmp_path):
    log = tmp_path / "gpu.csv"
    log.write_text("20,0,0,4000,118\n30,0,80,2000,310\n")
    d = window.summarize(log, [0, 1], period=10, bucket=10, start=25, end=44)
    a, b = d["overall"]["slots"]
    assert a["observed_s"] == 16 and a["missing_s"] == 3
    assert a["utilization_pct"] == 55 and a["busy_pct"] == 68.75
    assert b["observed_s"] == 0 and b["utilization_pct"] is None and b["peak_sampled_mib"] is None
    assert d["overall"]["fleet"]["missing_s"] == 22
    assert d["windows"][-1]["end_s"] == 19


@pytest.mark.parametrize(
    "bad",
    [
        "10,0,100,2300,420",
        "9,0,80,10,290",
        "20,0,101,2000,400",
        "20,0,12,-1,333",
        "20,0,30,12,nan",
        "20,0,12",
        "20,-1,30,12,400",
        "-2,1,30,12,400",
    ],
)
def test_reject_duplicate_misordered_or_malformed_samples(tmp_path, bad):
    p = tmp_path / "file"
    p.write_text("10,0,90,25000,405\n" + bad + "\n")
    with pytest.raises(ValueError):
        window.summarize(p, [0], period=10, bucket=10, start=10, end=30)


@pytest.mark.parametrize(
    ("indices", "args"),
    [
        ([0, 0], {}),
        ([-1], {}),
        ([], {}),
        ([0], {"period": 0}),
        ([0], {"bucket": -1}),
        ([0], {"start": 10, "end": 10}),
        ([0], {"start": 40, "end": 50}),
        ([1], {}),
    ],
)
def test_reject_invalid_or_unobserved_window(tmp_path, indices, args):
    p = tmp_path / "file"
    p.write_text("10,0,90,25000,405\n20,0,29,29000,200\n")
    with pytest.raises(ValueError):
        window.summarize(p, indices, **args)


def test_bad_cgroup_values_do_not_hide_ooms(tmp_path):
    p = tmp_path / "host"
    p.write_text("10 1000 0 0 0 5 0 -1 0 0 0\n20 1000 0 0 0 50 0 0 0 0 0\n")
    with pytest.raises(ValueError, match="negative"):
        window.host_stats(p, 10, 20)


def test_cgroup_cpu_and_oom_are_deltas_across_the_observation(tmp_path):
    p = tmp_path / "host.csv"
    p.write_text("10 1000 0 0 0 5000000 0 4 1 0 0\n20 9000 0 0 0 255000000 0 6 2 0 0\n")
    assert window.host_stats(p, 10, 20) == {
        "span_s": 10,
        "cpu_cores": 25,
        "peak_anon_bytes": 9000,
        "oom": 2,
        "oom_kill": 1,
    }
    p.write_text(p.read_text() + "30 1 0 0 0 1 0 0 0 0 0\n")
    with pytest.raises(ValueError, match="reset"):
        window.host_stats(p, 10, 30)


def test_training_scope_excludes_the_previous_job_and_stops_at_the_save(tmp_path):
    log = tmp_path / "samples"
    log.write_text("""100,0,98,80000,700
105,1,99,80000,700
110,0,100,65000,400
120,0,10,70000,100
130,0,88,82000,800
""")
    info = {"started_utc": "1970-01-01T00:01:45Z"}
    env = {"variables": {"CUDA_VISIBLE_DEVICES": "0"}}
    summary = window.training_samples(log, info, env, 20.0, 10)
    assert summary == {
        "period_s": 10,
        "samples": 2,
        "observed_s": 15,
        "utilization_pct": 70.0,
        "peak_sampled_mib": 70000,
        "power_w": 300.0,
    }
    assert window.training_samples(log, info, env, 4, 10) is None
    assert window.training_samples(log, info, env, 45, 10) is None
    early = {"started_utc": "1970-01-01T00:01:20Z"}
    assert window.training_samples(log, early, env, 40, 10) is None
    with pytest.raises(ValueError, match="device"):
        window.training_samples(log, info, {"variables": {"CUDA_VISIBLE_DEVICES": "0,1"}}, 20, 10)
    with pytest.raises(ValueError, match="clock"):
        window.training_samples(log, {"started_utc": "1970-01-01T00:01:45"}, env, 20, 10)


def test_gpu_sampling_does_not_carry_a_value_over_an_outage(tmp_path):
    log = tmp_path / "samples"
    log.write_text("100,0,100,65000,400\n140,0,10,70000,100\n150,0,0,82000,800\n")
    info = {"started_utc": "1970-01-01T00:01:40Z"}
    env = {"variables": {"CUDA_VISIBLE_DEVICES": "0"}}
    summary = window.training_samples(log, info, env, 45.25, 10)
    assert summary["observed_s"] == 16.25
    assert summary["samples"] == 2
    assert summary["power_w"] == pytest.approx((11 * 400 + 5.25 * 100) / 16.25)
