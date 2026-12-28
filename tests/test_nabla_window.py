import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import save


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    import nabla_window

    monkeypatch.setattr(nabla_window, "Policy", lambda path: SimpleNamespace(parity=0.000001))
    root = tmp_path / "source"
    (root / "weights").mkdir(parents=True)
    save(
        root / "run.json",
        {
            "status": "running",
            "method": "nablamimic",
            "recipe": "native6h",
            "timing_eligible": False,
            "started_utc": "2026-01-01T00:00:00Z",
            "seed": 1,
            "commit": "pinned",
            "states": "store",
            "fixture_sha256": "fixture",
            "nabla_train_sha256": "trainer",
        },
    )
    records, stamps = [], []
    for i, elapsed in enumerate((1730.0, 1830.0, 1940.0, 21700.0), 1):
        n = 250 * i
        file = f"ckpt_{n:06d}.npz"
        weights = root / "weights" / file
        weights.write_bytes(str(n).encode())
        record = {"file": file, "sha256": sha(weights), "seconds": elapsed}
        records.append(record)
        stamps.append({"updates": n, "trainer_s": elapsed - 80, "env_steps": 4096 * 64 * n})
        folder = root / "eval" / file
        folder.mkdir(parents=True)
        (folder / "policy.onnx").write_bytes(b"policy")
        (folder / "policy.check.npz").write_bytes(b"checks")
        save(folder / "jax-parity.json", {"error": 1e-6})
        save(
            folder / "export.json",
            record
            | {
                "policy_sha256": sha(folder / "policy.onnx"),
                "check_sha256": sha(folder / "policy.check.npz"),
            },
        )
    save(root / "checkpoints.json", records[:3])
    (root / "weights/checkpoint_clocks.jsonl").write_text("\n".join(map(json.dumps, stamps)))
    return nabla_window, root, records, stamps


def complete(window, root, records, stamps):
    save(root / "checkpoints.json", records)
    manifest = root / "native_timeline.json"
    save(manifest, window.timeline(records, stamps))
    info = read(root / "run.json")
    save(root / "run.json", info | {"status": "completed", "native_timeline_sha256": sha(manifest)})


def test_frozen_exports_survive_training_progress(tmp_path, run):
    window, root, *_ = run
    for clock, update in (("observer_s", 250), ("trainer_s", 500)):
        dest = tmp_path / clock
        result = window.freeze(root, dest, Path(sys.executable), clock, "1800")
        assert result["updates"] == update
        assert read(dest / "source-run.json")["status"] == "running"
        assert read(dest / "window.json")["timing_eligible"] is False
        assert not (dest / "run.json").exists()
        assert read(dest / "jax-parity.json") == {"error": 1e-6}
        assert not (dest / result["file"]).samefile(root / "weights" / result["file"])
        with pytest.raises(FileExistsError):
            window.freeze(root, dest, Path(sys.executable), clock, "1800")
    complete(*run)
    assert window.verify(root, tmp_path / "observer_s")["updates"] == 250
    assert window.verify(root, tmp_path / "trainer_s")["updates"] == 500
    assert (
        window.freeze(root, tmp_path / "end", Path(sys.executable), "observer_s", "final")["updates"] == 1000
    )
    assert window.verify(root, tmp_path / "end")["trainer_s"] == 21620


def test_window_requires_closed_observer_and_completed_final(tmp_path, run):
    window, root, records, _ = run
    save(root / "checkpoints.json", records[:2])
    stamp = root / "weights/checkpoint_clocks.jsonl"
    stamp.write_text("\n".join(stamp.read_text().splitlines()[:2]) + '\n{"updates":')
    assert window.select(root, "observer_s", "1800")[2]["updates"] == 250
    with pytest.raises(ValueError, match="beyond"):
        window.select(root, "trainer_s", "1800")
    with pytest.raises(ValueError, match="validation"):
        window.select(root, "observer_s", "final")


def test_completed_run_can_end_exactly_on_the_boundary(run):
    window, root, _, stamps = run
    stamps[-1]["trainer_s"] = 21600
    (root / "weights/checkpoint_clocks.jsonl").write_text("\n".join(map(json.dumps, stamps)))
    complete(*run)
    assert window.select(root, "trainer_s", "21600")[2]["updates"] == 1000


@pytest.mark.parametrize("case", ["snapshot", "source", "parity", "timeline", "seed"])
def test_window_rejects_changes(tmp_path, run, case):
    window, root, records, _ = run
    dest = tmp_path / "frozen"
    window.freeze(root, dest, Path(sys.executable), "observer_s", "1800")
    complete(*run)
    if case == "snapshot":
        (dest / "policy.onnx").write_bytes(b"changed")
    elif case == "source":
        (root / "weights" / records[0]["file"]).write_bytes(b"changed")
    elif case == "parity":
        (dest / "jax-parity.json").write_text("{}")
    elif case == "timeline":
        (root / "native_timeline.json").write_text("{}")
    elif case == "seed":
        save(root / "run.json", read(root / "run.json") | {"seed": 9})
    with pytest.raises(ValueError):
        window.verify(root, dest)
