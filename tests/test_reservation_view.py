"""Dashboard accounting distinguishes reserved seconds from covered telemetry."""

import json

import pytest

from mimicplayground import dashboard, gpu_window
from mimicplayground.gpu_ledger import _coverage
from mimicplayground.reservation_view import checked


@pytest.fixture
def reservation(tmp_path):
    samples = tmp_path / "private.csv"
    samples.write_text("100,7,80,2000,100\n105,5,0,0,5\n130,5,90,5000,500\n")
    report = gpu_window.summarize(samples, [7, 5], start=100, end=135, period=5, bucket=10)
    report["host"] = {"span_s": 30, "cpu_cores": 12.5, "peak_anon_bytes": 1024, "oom": 2, "oom_kill": 1}
    first = [(1.0, 27.3, True), (28.0, 32.0, False)]
    second = [(26.0, 34.0, True)]
    for w in [report["overall"], *report["windows"]]:
        start, end = w["start_s"], w["end_s"]
        w["training"] = {
            "slots": [_coverage(spans, start, end, 1) for spans in (first, second)],
            "fleet": _coverage(first + second, start, end, 2),
        }
    return report


def test_coverage_counts_runs_once_and_weights_by_observed_device_seconds(reservation):
    data = checked(reservation)
    assert data["overall"]["training"]["fleet"]["completed_runs"] == 2
    assert data["overall"]["training"]["fleet"]["covered_pct"] == pytest.approx(38.3 / 70 * 100)
    assert data["overall"]["fleet"]["power_w"] == pytest.approx((600 + 30 + 2500) / 17)
    assert data["windows"][2]["fleet"]["missing_s"] == 20
    assert data["windows"][2]["fleet"]["power_w"] is None
    assert data["host"]["oom_kill"] == 1
    assert "private" not in json.dumps(data)
    del reservation["host"]
    assert "host" not in checked(reservation)


@pytest.mark.parametrize(
    "key,value",
    [
        ("schema", "unknown"),
        ("devices", True),
        ("devices", 3),
        ("period_s", 0),
        ("duration_s", 30),
        ("private_id", "/data/private"),
        ("host.span_s", 36),
        ("host.cpu_cores", float("nan")),
        ("host.oom_kill", True),
        ("host.oom", -1),
        ("windows.1.start_s", 9),
        ("windows.0.end_s", 0),
        ("windows.2.fleet.power_w", 0),
        ("windows.1.slots.0.utilization_pct", 100),
        ("windows.0.slots.0.resident_pct", 90),
        ("windows.0.slots.0.power_w", "private"),
        ("windows.0.slots.0.peak_sampled_mib", -5),
        ("windows.0.fleet.observed_s", 13),
        ("windows.0.training.slots.0.completed_s", -1),
        ("windows.1.training.slots.0.covered_pct", 99.9),
        ("windows.1.training.slots.0.completed_runs", 0),
        ("windows.1.training.fleet.ongoing_runs", 1),
        ("overall.fleet.utilization_pct", 99.0),
        ("overall.fleet.busy_pct", 0.0),
        ("overall.slots.1.missing_s", 0),
        ("overall.training.fleet.completed_runs", 4),
        ("overall.training.fleet.ongoing_s", 12),
        ("overall.training.fleet.unaccounted_s", -7),
        ("overall.training.fleet.extra", "private"),
    ],
)
def test_reject_forged_or_non_public_accounting(reservation, key, value):
    obj = reservation
    *parents, field = key.split(".")
    for k in parents:
        obj = obj[int(k) if k.isdigit() else k]
    obj[field] = value
    with pytest.raises(ValueError):
        checked(reservation)


def test_conserve_each_slot_across_windows_even_when_fleet_totals_match(reservation):
    reservation["windows"][0]["slots"].reverse()
    with pytest.raises(ValueError):
        checked(reservation)


def test_one_run_can_span_multiple_windows_but_disjoint_windows_require_distinct_runs(reservation):
    # Two slots contributed to the fleet. The first has one continuous completed span.
    for record in [
        reservation["overall"]["training"]["slots"][0],
        reservation["overall"]["training"]["fleet"],
    ]:
        record["completed_runs"] += 4
    with pytest.raises(ValueError):
        checked(reservation)


def test_release_can_include_a_reservation_without_any_cpu_profile(tmp_path, reservation):
    (tmp_path / "official_g1_v1").mkdir()
    (tmp_path / "official_g1_v1/comparison.json").touch()
    path = tmp_path / "compute_v1/reservation.json"
    assert dashboard.release_inputs(tmp_path)["reservation"] is None
    path.parent.mkdir()
    path.write_text(json.dumps(reservation))
    assert dashboard.release_inputs(tmp_path)["reservation"] == path
    assert '"reservation":' in dashboard.render([{}], reservation=checked(reservation))


def test_four_card_release_reconciles_training_time_and_full_sampling_window():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "benchmarks"
    source = dashboard.release_inputs(root)["reservation"]
    assert source == root / "compute_v1/reservation.json"
    report = checked(json.loads(source.read_bytes()))
    assert report["devices"] == 4 and report["period_s"] == 15
    assert report["duration_s"] == 18 * 3600 + 4 * 60 + 46
    assert len(report["windows"]) == 37
    measured = report["overall"]["fleet"]
    saved = report["overall"]["training"]["fleet"]
    seconds = report["duration_s"] * report["devices"]
    assert measured["observed_s"] + measured["missing_s"] == seconds
    assert 0 < report["host"]["span_s"] <= report["duration_s"]
    assert report["host"]["oom"] == report["host"]["oom_kill"] == 0
    assert saved["ongoing_runs"] == saved["ongoing_s"] == 0
    assert saved["completed_s"] + saved["unaccounted_s"] == pytest.approx(seconds)
    assert saved["completed_s"] / seconds > 0.9
