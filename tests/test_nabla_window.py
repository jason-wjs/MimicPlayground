import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mimicplayground.catalog import BONES
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import aggregate, save
from mimicplayground.sim import PROFILES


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
            "scope": BONES.scope,
            "protocol": BONES.protocol,
            "revision": BONES.revision,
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


def test_match_exact_saved_update_during_training_and_after_archive(tmp_path, run):
    window, root, _, _ = run
    out = tmp_path / "by-update"
    entry = window.freeze(root, out, Path(sys.executable), "updates", "750")
    assert entry["updates"] == 750
    assert read(out / "window.json")["clock"] == "updates"
    for update in ("500.0", "501", "1000", "-1", "final"):
        with pytest.raises(ValueError, match="exact update"):
            window.select(root, "updates", update)
    complete(*run)
    assert window.verify(root, out) == entry
    save(out / "window.json", read(out / "window.json") | {"window": "500"})
    with pytest.raises(ValueError, match="changed"):
        window.verify(root, out)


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


@pytest.fixture
def replay(run, tmp_path, monkeypatch):
    window, root, *_ = run
    out = tmp_path / "window"
    entry = window.freeze(root, out, Path(sys.executable), "observer_s", "1800")
    complete(*run)
    source = read(root / "run.json")
    identity = {k: source[k] for k in ("protocol", "states", "revision", "fixture_sha256")}
    identity.update(scope="subset", split="dev", init="p_init", ids_sha256="dev-hash")

    def selection(store, split, raw):
        assert store == tmp_path and split == "dev" and raw is False
        return identity, [(i, 0, 2, None) for i in range(512)]

    monkeypatch.setattr(window, "selection", selection)
    dev = out / "dev"
    dev.mkdir()
    metrics = {
        "failed": False,
        "steps": 1,
        "progress": 1.0,
        "saturation": 0.2,
        "contact_pairs": 0,
        "foot_slide_cm_s": None,
        "mpjpe_mm": 5.0,
    }
    rows = [{"id": i, **{p: metrics for p in PROFILES}} for i in range(512)]
    (dev / "clips.jsonl").write_text("\n".join(map(json.dumps, rows)))
    summary = {
        **identity,
        "count": 512,
        "policy_sha256": sha(out / "policy.onnx"),
        "check_sha256": sha(out / "policy.check.npz"),
        "profiles": {p: aggregate([metrics] * 512) for p in PROFILES},
    }
    save(dev / "summary.json", summary)
    return window, root, out, root / "eval" / entry["file"] / "dev"


def test_attach_verified_dev_without_moving_source_or_changing_status(replay, tmp_path):
    window, root, out, dest = replay
    original = sha(root / "run.json")
    (out / "dev/private.txt").write_text("exclude")
    assert window.attach_dev(root, out, tmp_path)["updates"] == 250
    assert sha(root / "run.json") == original
    assert {p.name for p in dest.iterdir()} == {"summary.json", "clips.jsonl"}
    for p in dest.iterdir():
        source = out / "dev" / p.name
        assert sha(source) == sha(p)
        assert not source.samefile(p)
    with pytest.raises(FileExistsError):
        window.attach_dev(root, out, tmp_path)


@pytest.mark.parametrize("case", ["running", "actor", "selection", "ids", "aggregate", "policy", "parity"])
def test_attach_rejects_wrong_or_incomplete_evidence(replay, tmp_path, case):
    window, root, out, dest = replay
    dev = out / "dev"
    summary = read(dev / "summary.json")
    if case == "running":
        save(root / "run.json", read(root / "run.json") | {"status": "running"})
    elif case == "actor":
        (out / "policy.check.npz").write_bytes(b"changed")
    elif case == "selection":
        summary["ids_sha256"] = "another-dev-split"
    elif case == "ids":
        rows = list(map(json.loads, (dev / "clips.jsonl").read_text().splitlines()))
        rows[1]["id"] = 550
        (dev / "clips.jsonl").write_text("\n".join(map(json.dumps, rows)))
    elif case == "aggregate":
        summary["profiles"]["dr"]["failed"] = 1
    elif case == "policy":
        summary["policy_sha256"] = "wrong-policy"
    elif case == "parity":
        summary["check_sha256"] = "wrong-check"
    save(dev / "summary.json", summary)
    with pytest.raises(ValueError):
        window.attach_dev(root, out, tmp_path)
    assert not dest.exists()


def test_attach_refuses_concurrent_empty_destination(replay, tmp_path, monkeypatch):
    window, root, out, dest = replay
    evidence = window.boards.evidence

    def concurrent_writer(*args, **kwargs):
        dest.mkdir()
        return evidence(*args, **kwargs)

    monkeypatch.setattr(window.boards, "evidence", concurrent_writer)
    with pytest.raises(FileExistsError):
        window.attach_dev(root, out, tmp_path)
    assert not list(dest.iterdir())


def test_attach_discards_changes_during_copy(replay, tmp_path, monkeypatch):
    window, root, out, dest = replay
    copyfile = window.shutil.copyfile

    def interrupted_copy(source, target):
        copyfile(source, target)
        if source.name == "summary.json":
            target.write_text("{}")

    monkeypatch.setattr(window.shutil, "copyfile", interrupted_copy)
    with pytest.raises(ValueError, match="changed during"):
        window.attach_dev(root, out, tmp_path)
    assert not dest.exists()
