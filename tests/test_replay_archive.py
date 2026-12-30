"""An evaluation snapshot must survive eviction of the working copy."""

import json
import shutil
import sys

import pytest

from mimicplayground import cli, replay_archive
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import save


@pytest.fixture
def example(tmp_path):
    run, storage = tmp_path / "scratch", tmp_path / "persistent"
    (run / "weights").mkdir(parents=True)
    storage.mkdir()
    save(
        run / "run.json", {"method": "xmimic", "budget_s": 1800, "scope": "bones129k", "status": "completed"}
    )
    (run / "weights/train_log.csv").write_text("training")
    (run / "environment.json").write_text("{}")
    file = "ckpt_000600.npz"
    weight = run / "weights" / file
    weight.write_bytes(b"checkpoint")
    ck = {"seconds": 35.0, "file": file, "sha256": sha(weight)}
    save(run / "checkpoints.json", [ck])
    folder = run / "eval" / file
    folder.mkdir(parents=True)
    (folder / "policy.onnx").write_bytes(b"policy")
    (folder / "policy.check.npz").write_bytes(b"inputs")
    export = ck | {
        "policy_sha256": sha(folder / "policy.onnx"),
        "check_sha256": sha(folder / "policy.check.npz"),
    }
    save(folder / "export.json", export)
    for stage in ("nominal", "witness-" + ("a" * 64), "latency"):
        d = folder / stage
        d.mkdir()
        meta = {"policy_sha256": export["policy_sha256"], "count": 1}
        if stage.startswith("witness-"):
            meta["nomination_sha256"] = stage[8:]
        if stage == "latency":
            meta["latency"] = {"samples": 1}
            (d / "latency_ms.npy").write_bytes(b"timing")
            save(d / "isolation.json", {"pinned": 1})
        save(d / "summary.json", meta)
        (d / "clips.jsonl").write_text('{"id":1}\n')
    (folder / ".final.partial").mkdir()
    (folder / ".final.partial/0001.part").write_text("unfinished")
    (folder / "tmp123").mkdir()
    (folder / "tmp123/pending").mkdir()
    save(folder / "tmp123/pending/summary.json", {})
    return run, storage, folder


def test_self_contained_replay_snapshot_only_contains_published_evidence(example, monkeypatch, capsys):
    run, storage, folder = example
    out = storage / "new"
    monkeypatch.setattr(sys, "argv", ["mplay", "archive-replay", str(run), "--to", str(out)])
    cli.main()
    record = json.loads(capsys.readouterr().out)
    assert record["replays"] == 3 and record["checkpoints"] == 1 and record["linked_files"] == 0
    assert record["bytes"] == record["copied_bytes"] > 0
    assert not out.stat().st_mode & 0o077
    assert all(not f.is_symlink() for f in out.rglob("*"))
    assert not any(s in json.dumps(record) for s in ("scratch", "policy.onnx", 'id":'))
    assert not any(".partial" in str(f) or "tmp123" in str(f) for f in out.rglob("*"))
    assert (out / folder.relative_to(run) / "latency/isolation.json").is_file()
    run.rename(run.with_name("evicted"))
    assert record == replay_archive.verify(out, expected=record["manifest_sha256"])
    with pytest.raises(ValueError, match="digest"):
        replay_archive.verify(out, expected="0" * 64)
    (out / folder.relative_to(run) / "nominal/clips.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="differs"):
        replay_archive.verify(out)


def test_linked_mode_only_reuses_verified_persistent_files_with_existing_run_untouched(example):
    run, storage, folder = example
    base = storage / "old"
    shutil.copytree(run, base)
    alt = base / folder.relative_to(run)
    # A different file of the right size may never act as a substitute.
    (alt / "nominal/clips.jsonl").write_text('{"id":2}\n')
    # A link under the archive can still refer to the ephemeral disk.
    (base / "environment.json").unlink()
    (base / "environment.json").symlink_to(run / "environment.json")
    out = storage / "new"
    report = replay_archive.publish(run, out, link_root=storage, reuse=[base])
    assert report["files"] == report["linked_files"] + 2
    assert report["copied_bytes"] == len('{"id":1}\n{}')
    assert (out / "weights/train_log.csv").is_symlink()
    fresh = out / folder.relative_to(run) / "nominal/clips.jsonl"
    assert not fresh.is_symlink() and fresh.read_text() == '{"id":1}\n'
    assert (alt / "nominal/clips.jsonl").read_text() == '{"id":2}\n'
    run.rename(run.with_name("evicted"))
    assert report == replay_archive.verify(out, link_root=storage)
    with pytest.raises(ValueError, match="link"):
        replay_archive.verify(out)
    (base / "weights/train_log.csv").write_text("changed")
    with pytest.raises(ValueError, match="differs"):
        replay_archive.verify(out, link_root=storage)


@pytest.mark.parametrize(
    "fault", ["existing", "nested", "reuse", "outside", "over", "empty", "badsource", "pilot", "outlink"]
)
def test_fails_closed_without_replacing_any_snapshot(example, fault):
    run, storage, folder = example
    dest = storage / "new"
    opts = {}
    if fault == "existing":
        dest.mkdir()
        (dest / "keep").write_text("keep")
    elif fault == "nested":
        dest = run / "inside"
    elif fault == "reuse":
        opts["reuse"] = [storage]
    elif fault == "outside":
        opts.update(link_root=storage, reuse=[run])
    elif fault == "over":
        opts.update(max_copy_bytes=1)
    elif fault == "empty":
        (folder / "nominal/clips.jsonl").write_text("")
    elif fault == "badsource":
        (folder / "policy.onnx").write_bytes(b"other")
    elif fault == "pilot":
        (run / "pilot.txt").touch()
    elif fault == "outlink":
        dest.symlink_to(storage / "absent")
    with pytest.raises((ValueError, FileExistsError)):
        replay_archive.publish(run, dest, **opts)
    if fault == "existing":
        assert (dest / "keep").read_text() == "keep"
    elif fault == "outlink":
        assert dest.is_symlink() and not (storage / "absent").exists()
    else:
        assert not dest.exists()


def test_moving_source_during_copy_is_rejected(example, monkeypatch):
    run, storage, _ = example
    copy = shutil.copyfile

    def race(src, dst):
        result = copy(src, dst)
        if src.name == "clips.jsonl":
            (run / "environment.json").write_text("modified")
        return result

    monkeypatch.setattr(shutil, "copyfile", race)
    with pytest.raises(ValueError, match="changed"):
        replay_archive.publish(run, storage / "out")
    assert not (storage / "out").exists()


def test_linked_manifest_rejects_same_bytes_moved_out_of_the_durable_root(example):
    run, storage, _ = example
    base = storage / "existing"
    run.rename(base)
    out = storage / "linked"
    report = replay_archive.publish(base, out, link_root=storage, max_copy_bytes=0)
    assert report["copied_bytes"] == 0 and report["linked_files"] == report["files"]
    original = out / "weights/train_log.csv"
    other = storage.parent / "ephemeral"
    other.write_bytes(original.read_bytes())
    original.unlink()
    original.symlink_to(other)
    with pytest.raises(ValueError, match="link root"):
        replay_archive.verify(out, link_root=storage, expected=report["manifest_sha256"])


@pytest.mark.parametrize("field", ["nomination_sha256", "check_sha256", "policy_sha256"])
def test_mixed_stages_do_not_publish(example, field):
    run, storage, folder = example
    path = folder / ("witness-" + "a" * 64) / "summary.json"
    save(path, read(path) | {field: "b" * 64})
    with pytest.raises(ValueError, match="summary"):
        replay_archive.publish(run, storage / "new")
    assert not (storage / "new").exists()


def completed(run, seed):
    from mimicplayground.catalog import BONES
    from mimicplayground.sim import PROFILES

    info = read(run / "run.json") | {
        "seed": seed,
        "recipe": "budget30",
        "protocol": BONES.protocol,
        "fixture_sha256": "f" * 64,
        "states": "a" * 64,
        "revision": "local-v003",
    }
    save(run / "run.json", info)
    (ck,) = read(run / "checkpoints.json")
    folder = run / "eval" / ck["file"]
    shutil.copytree(folder / "nominal", folder / "final")
    summary = folder / "final/summary.json"
    save(
        summary,
        read(summary)
        | {
            **{k: info[k] for k in ("scope", "protocol", "fixture_sha256", "states", "revision")},
            "split": "full",
            "init": "p_init",
            "count": BONES.clips,
            "profiles": {key: {} for key in PROFILES},
            "xml_sha256": "e" * 64,
            "mujoco": "3.7.0",
            "ort": "1.22.0",
        },
    )
    return ck["sha256"], read(summary)["policy_sha256"]


def test_replay_cohort_receipt_matches_the_final_policy_set(example, monkeypatch, capsys):
    run, storage, _ = example
    first, second = storage / "one", storage / "two"
    a = completed(run, 1)
    replay_archive.publish(run, first)
    save(run / "run.json", read(run / "run.json") | {"seed": 2})
    replay_archive.publish(run, second)
    report = replay_archive.audit([first, second])
    assert report["runs"] == 2 and report["replays"] == 8
    assert report["stages"] == {"final": 2, "latency": 2, "nominal": 2, "witness": 2}
    assert report["inventory_sha256"] != report["policies_sha256"]
    assert report["policies_sha256"] == replay_archive.policy_digest(
        {
            f"xmimic-budget30-s{i}": {"checkpoint_sha256": a[0], "policy_sha256": a[1], "other": "ignore"}
            for i in (2, 1)
        }
    )
    assert not any(k in json.dumps(report) for k in (str(run), "xmimic", "ckpt_", a[0], a[1]))
    with pytest.raises(ValueError, match="Duplicate"):
        replay_archive.audit([first, first])
    with pytest.raises(ValueError, match="inventory"):
        replay_archive.audit([first], expected=report)
    expected = storage / "receipt.json"
    save(expected, report)
    monkeypatch.setattr(
        sys, "argv", ["mplay", "audit-replays", str(second), str(first), "--expect", str(expected)]
    )
    cli.main()
    assert json.loads(capsys.readouterr().out) == report
    (second / "weights/train_log.csv").write_bytes(b"broken")
    with pytest.raises(ValueError, match="differs"):
        replay_archive.audit([first, second])


def test_replay_cohort_requires_each_final_policy(example):
    run, storage, _ = example
    completed(run, 1)
    shutil.move(run / "eval/ckpt_000600.npz/final", run / "elsewhere")
    replay_archive.publish(run, storage / "one")
    with pytest.raises(ValueError, match="final"):
        replay_archive.audit([storage / "one"])
    with pytest.raises(ValueError, match="run"):
        replay_archive.audit([])


@pytest.mark.parametrize("fault", ["seed", "recipe", "fixture", "count", "profiles", "runtime"])
def test_replay_inventory_rejects_mixed_cohorts_and_incompatible_final_metadata(example, fault):
    run, storage, folder = example
    completed(run, 1)
    replay_archive.publish(run, storage / "first")
    info = read(run / "run.json") | {"seed": 2}
    summary = folder / "final/summary.json"
    data = read(summary)
    if fault == "seed":
        info["seed"] = 0
    if fault == "recipe":
        info["recipe"] = "official"
    if fault == "fixture":
        data["fixture_sha256"] = "1" * 64
    if fault == "count":
        data["count"] -= 1
    if fault == "profiles":
        del data["profiles"]["dr"]
    if fault == "runtime":
        data["ort"] = "other"
    save(run / "run.json", info)
    save(summary, data)
    replay_archive.publish(run, storage / "second")
    with pytest.raises(ValueError, match="Incompatible"):
        replay_archive.audit([storage / "first", storage / "second"])
