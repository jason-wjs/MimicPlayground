"""Separate observed GPU activity from wall time backed by durable training saves."""

import hashlib
import json
from datetime import UTC, datetime

import pytest

from mimicplayground import gpu_window
from mimicplayground.evaluate import save


def stamp(t):
    return datetime.fromtimestamp(t, UTC).isoformat()


def run(tmp, name, device=5, start=100, saves=(5, 20), status="completed"):
    root = tmp / name
    (root / "weights").mkdir(parents=True)
    info = {"status": status, "started_utc": stamp(start), "budget_s": 75}
    if status == "completed":
        info["finished_utc"] = stamp(start + saves[-1] + 3)
    save(root / "run.json", info)
    save(root / "environment.json", {"variables": {"CUDA_VISIBLE_DEVICES": str(device)}})
    ledger = []
    for i, s in enumerate(saves):
        path = root / "weights" / f"ckpt_{i:06d}.pt"
        payload = f"confidential-{name}-{i}".encode()
        path.write_bytes(payload)
        ledger.append({"file": path.name, "seconds": s, "sha256": hashlib.sha256(payload).hexdigest()})
    if ledger:
        save(root / "checkpoints.json", ledger)
    return root


def summary(tmp, roots):
    path = tmp / "timestamped.csv"
    path.write_text("102,5,0,5000,35.1\n120,5,80,8192,209\n135,6,100,4096,102\n")
    return gpu_window.summarize(path, [5, 6], start=100, end=150, period=15, bucket=30, runs=roots)


def test_ledger_clips_boundaries_and_excludes_missing_work_without_exposing_names(tmp_path):
    a = run(tmp_path, "private-one", start=95, saves=(6, 21))
    b = run(tmp_path, "private-two", start=120, saves=(10, 27), status="running")
    c = run(tmp_path, "private-three", device=6, start=119, saves=(4, 12, 35))
    bad = run(tmp_path, "private-four", status="failed")
    empty = run(tmp_path, "private-five", saves=(), status="running")
    doc = summary(tmp_path, [c, a, b, bad, empty])
    fleet = doc["overall"]["training"]["fleet"]
    # 16 s of a, 27 s of b, only 12 s of c by the cutoff. Missing GPU samples do not remove clock time.
    assert fleet == {
        "completed_s": 16,
        "ongoing_s": 39,
        "unaccounted_s": 45,
        "covered_pct": 55,
        "completed_runs": 1,
        "ongoing_runs": 2,
    }
    assert doc["overall"]["training"]["slots"][0]["covered_pct"] == 86
    assert doc["overall"]["training"]["slots"][1]["covered_pct"] == 24
    assert [w["training"]["fleet"]["ongoing_s"] for w in doc["windows"]] == [21, 18]
    assert doc["overall"]["fleet"]["missing_s"] > 0
    assert doc["overall"]["fleet"]["utilization_pct"] != 55
    text = json.dumps(doc)
    assert all(key not in text for key in ("private-", "sha256", stamp(100), str(tmp_path)))


def test_observer_time_is_not_counted_twice(tmp_path):
    a = run(tmp_path, "one")
    b = run(tmp_path, "two", start=119.9)
    for group in ([a, a], [a, b], [b, a]):
        with pytest.raises(ValueError, match="overlap"):
            summary(tmp_path, group)


def test_native_training_clock_uses_its_external_observer_for_device_time(tmp_path):
    job = run(tmp_path, "native", saves=(21580, 21654))
    info = json.loads((job / "run.json").read_bytes())
    info.update(
        method="nablamimic", recipe="native6h", budget_s=21600, observer_limit_s=22800, timing_eligible=False
    )
    save(job / "run.json", info)
    trace = tmp_path / "trace.csv"
    trace.write_text("100,5,70,4000,140\n21760,5,0,0,65\n")

    def measure(cut):
        data = gpu_window.summarize(trace, [5], start=100, end=100 + cut, runs=[job])
        return data["overall"]["training"]["fleet"]

    assert measure(21600)["ongoing_s"] == 21580
    assert measure(21660)["completed_s"] == 21654
    for change in (
        {"timing_eligible": True},
        {"observer_limit_s": 40000},
        {"method": "other"},
        {"recipe": "budget30"},
    ):
        save(job / "run.json", info | change)
        with pytest.raises(ValueError):
            measure(21660)


@pytest.mark.parametrize("problem", ["outside", "late", "ledger", "naive", "multi", "uncertain", "future"])
def test_reject_untraceable_training_windows(tmp_path, problem):
    r = run(tmp_path, "one", device=7 if problem == "outside" else 5)
    meta = json.loads((r / "run.json").read_text())
    if problem == "late":
        meta["finished_utc"] = stamp(107)
    elif problem == "ledger":
        (r / "weights/ckpt_000001.pt").write_bytes(b"changed")
    elif problem == "naive":
        meta["started_utc"] = "1970-01-01T00:01:40"
    elif problem == "multi":
        save(r / "environment.json", {"variables": {"CUDA_VISIBLE_DEVICES": "5,6"}})
    elif problem == "uncertain":
        meta.pop("finished_utc")
    elif problem == "future":
        r = run(tmp_path, "future", saves=(12, 61))
        (r / "weights/ckpt_000000.pt").write_bytes(b"changed")
        meta = json.loads((r / "run.json").read_text())
    save(r / "run.json", meta)
    with pytest.raises(ValueError):
        summary(tmp_path, [r])


def test_running_with_no_durable_save_and_ready_reservations_count_zero(tmp_path):
    for state in ("ready", "running", "failed"):
        root = run(tmp_path, state, status=state, saves=())
        fleet = summary(tmp_path, [root])["overall"]["training"]["fleet"]
        assert fleet["unaccounted_s"] == 100
        assert fleet["covered_pct"] == 0
        if state == "running":
            save(root / "checkpoints.json", [])
            assert summary(tmp_path, [root])["overall"]["training"]["fleet"] == fleet
