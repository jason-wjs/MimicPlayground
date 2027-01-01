"""An interrupted clone can adopt a complete replay only after exact agreement."""

import fcntl
import json
import os
import shutil
import sys
from dataclasses import replace

import pytest

from mimicplayground import catalog, cli, recovery
from mimicplayground.data import sha
from mimicplayground.evaluate import aggregate, save
from mimicplayground.nominations import selection_digest
from mimicplayground.shards import Journal
from mimicplayground.sim import PROFILES


@pytest.fixture(params=["nominal", "final"])
def copies(request, tmp_path, monkeypatch):
    spec = replace(catalog.BONES, clips=5, frames=29)
    monkeypatch.setattr(catalog, "DATASETS", (spec,))
    source, target = tmp_path / "a", tmp_path / "b"
    xml = tmp_path / "g1.xml"
    xml.write_bytes(b"robot")
    key, stage = "ckpt_001200.npz", request.param
    profiles = ["nominal"] if stage == "nominal" else list(PROFILES)
    identity = {
        "scope": spec.scope,
        "protocol": spec.protocol,
        "revision": spec.revision,
        "states": "a" * 64,
        "fixture_sha256": "b" * 64,
        "init": "p_init",
        "split": "full",
        "ids_sha256": selection_digest(range(spec.clips)),
    }
    lengths = [2, 4, 8, 5, 5]
    bounds = [(i, 0, n + 1, None) for i, n in enumerate(lengths)]

    def select(store, split, raw):
        assert store == tmp_path and split == "full" and not raw
        return identity.copy(), bounds.copy()

    monkeypatch.setattr(recovery, "selection", select)
    folder = source / "eval" / key
    folder.mkdir(parents=True)
    (source / "weights").mkdir()
    weight = source / "weights" / key
    weight.write_bytes(b"trained")
    record = {"seconds": 20.0, "file": key, "sha256": sha(weight)}
    save(source / "checkpoints.json", [record])
    save(source / "run.json", identity | {"status": "completed", "budget_s": 1800, "seed": 1})
    for file in ("policy.onnx", "policy.check.npz"):
        (folder / file).write_bytes(file.encode())
    export = {"policy_sha256": sha(folder / "policy.onnx"), "check_sha256": sha(folder / "policy.check.npz")}
    save(folder / "export.json", record | export)
    shutil.copytree(source, target)
    base = (
        identity
        | export
        | {
            "batch": 2,
            "xml_sha256": sha(xml),
            "mujoco": "3.7.0",
            "ort": "1.32.0",
            "numpy": "2.5.5",
            "implementation": {"g1.py": "f" * 64},
            "onnx_max_abs_error": 1e-6,
        }
    )
    rows = []
    for i, n in enumerate(lengths):
        m = {
            "steps": n,
            "failed": False,
            "progress": 1.0,
            "saturation": 0.0,
            "contact_pairs": 0,
            "foot_slide_cm_s": None,
            "mpjpe_mm": 1.0,
        }
        rows.append({"id": i, **{p: m.copy() for p in profiles}})
    full = folder / stage
    full.mkdir()
    (full / "clips.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    totals = {p: aggregate([r[p] for r in rows]) for p in profiles}
    save(
        full / "summary.json", base | {"profiles": totals, "count": len(rows), "workers": 2, "replay_s": 12.5}
    )
    out = target / "eval" / key / stage
    path = out.with_name(f".{stage}.partial")
    path.mkdir()
    journal = Journal(path, base | {"profiles": profiles, "clips": len(rows)}, 2, 1)
    journal.seal(0, [rows[2], rows[3]])
    journal.seal(2, [rows[0]])
    args = [source, target, key, stage, tmp_path, xml]
    return args, full, out, journal, rows


def test_audit_then_publish_preserves_each_seal_and_original_report(copies, monkeypatch, capsys):
    args, full, out, journal, _ = copies
    before = {f.name: sha(f) for f in journal.path.iterdir()}
    assert recovery.recover(*args)["compared_clips"] == 3
    assert not out.exists()
    src, dst, name, stage, store, xml = args
    argv = [
        "mplay",
        "recover-replay",
        str(src),
        str(dst),
        name,
        "--stage",
        stage,
        "--store",
        str(store),
        "--xml",
        str(xml),
        "--publish",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    proof = json.loads(capsys.readouterr().out)
    assert proof["published"] and proof["compared_clips"] == 3 and proof["count"] == 5
    assert proof["missing_fields"] == []
    assert proof == json.loads((out / "recovery.json").read_bytes())
    assert {f.name: sha(f) for f in journal.path.iterdir()} == before
    for name in ("summary.json", "clips.jsonl"):
        assert sha(full / name) == sha(out / name) and not (full / name).samefile(out / name)
    with pytest.raises(FileExistsError):
        recovery.recover(*args, publish=True)


def test_legacy_replay_stays_legacy_and_is_never_silently_adopted(copies):
    args, full, out, _, _ = copies
    summary = full / "summary.json"
    meta = json.loads(summary.read_bytes())
    for key in ("implementation", "numpy", "check_sha256"):
        del meta[key]
    save(summary, meta)
    with pytest.raises(ValueError, match="legacy"):
        recovery.recover(*args, publish=True)
    assert not out.exists()
    audit = recovery.recover(*args, publish=True, allow_legacy=True)
    assert audit["missing_fields"] == ["check_sha256", "implementation", "numpy"]
    assert sha(out / "summary.json") == sha(summary)


def test_active_dispatcher_keeps_ownership(copies):
    args, _, out, journal, _ = copies
    fd = os.open(journal.path, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            recovery.recover(*args, publish=True)
        assert not out.exists()
    finally:
        os.close(fd)


@pytest.mark.parametrize("phase", ["read", "copy", "target"])
def test_recovery_is_atomic_when_paths_change(copies, monkeypatch, phase):
    args, full, out, journal, _ = copies
    before = sha(journal.file(0))
    read_rows, copy = recovery.replay_evidence, shutil.copyfile

    def changing_replay(*a, **kw):
        result = read_rows(*a, **kw)
        (full / "summary.json").write_text("{}")
        return result

    def changing_copy(src, dst):
        copy(src, dst)
        if dst.name == "clips.jsonl":
            if phase == "target":
                out.mkdir()
                (out / "owner").write_text("other")
            else:
                dst.write_bytes(b"truncated")

    if phase == "read":
        monkeypatch.setattr(recovery, "replay_evidence", changing_replay)
    else:
        monkeypatch.setattr(shutil, "copyfile", changing_copy)
    with pytest.raises(FileExistsError if phase == "target" else ValueError):
        recovery.recover(*args, publish=True)
    if phase == "target":
        assert (out / "owner").read_text() == "other"
    else:
        assert not out.exists()
    assert not (out / "recovery.json").exists()
    assert sha(journal.file(0)) == before


def test_pool_identifies_the_actual_export_across_run_copies(copies, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mimicplayground import replay_pool, score

    args, _, out, _, _ = copies
    _, dst, name, stage, store, xml = args
    other = tmp_path / "replica"
    shutil.copytree(dst, other)
    options = {
        "xml": xml,
        "store": store,
        "stage": stage,
        "batch": 2,
        "workers": 1,
        "resume": True,
        "selection": recovery.selection,
        "replay_pool": tmp_path / "pool",
        "select": ["last"],
    }
    # Run the real export verification. Stop both dispatchers before physics.
    for run in (other, dst):
        doc = run / "run.json"
        save(doc, json.loads(doc.read_bytes()) | {"method": "xmimic"})
    first = SimpleNamespace(**options, run=dst)
    second = SimpleNamespace(**(options | {"run": other, "select": [name]}))
    calls = []

    def simulate(*a, **kw):
        calls.append(a[0])
        if len(calls) == 1:
            with pytest.raises(replay_pool.Busy):
                score.score_run(second)
        return {"states": "a" * 64, "profiles": {"nominal": {"failed": 0}}}

    monkeypatch.setattr(score, "evaluate", simulate)
    assert score.score_run(first)["scored"] == 1
    assert calls == [out.parent / "policy.onnx"]
    assert score.score_run(second)["scored"] == 1
    assert len(calls) == 2


@pytest.mark.parametrize(
    "fault",
    [
        "seed",
        "weight",
        "wrong_export",
        "check",
        "ledger",
        "unlisted",
        "stage",
        "export_manifest",
        "missing_seals",
        "checksum",
        "reordered",
        "moved",
        "short",
        "overlap",
        "outside",
        "bad_total",
        "short_clip",
        "foreign_xml",
        "bad_size",
        "policy_sha256",
        "mujoco",
        "ort",
        "implementation",
        "numpy",
        "ids_sha256",
        "latency",
        "reused_profiles",
    ],
)
def test_conflicts_never_publish(copies, fault):
    args, full, out, journal, rows = copies
    src, dst, key, _, _, xml = args
    meta = json.loads((full / "summary.json").read_bytes())
    if fault == "seed":
        doc = dst / "run.json"
        save(doc, json.loads(doc.read_bytes()) | {"seed": 2})
    elif fault == "weight":
        (src / "weights" / key).write_bytes(b"bad")
    elif fault == "wrong_export":
        (out.parent / "policy.onnx").write_bytes(b"new")
    elif fault == "check":
        (full.parent / "policy.check.npz").write_bytes(b"bad")
    elif fault == "ledger":
        save(dst / "checkpoints.json", [])
    elif fault == "unlisted":
        args[2] = "../" + key
    elif fault == "stage":
        args[3] = "dev"
    elif fault == "export_manifest":
        (out.parent / "export.json").write_text("{}")
    elif fault == "missing_seals":
        for p in journal.path.glob("*.part"):
            p.unlink()
    elif fault == "checksum":
        journal.file(0).write_bytes(b"tampered")
    elif fault == "reordered":
        journal.seal(0, [rows[3], rows[2]])
    elif fault == "moved":
        journal.seal(1, [rows[2], rows[3]])
    elif fault == "short":
        journal.seal(0, [rows[2]])
    elif fault == "overlap":
        rows[0]["nominal"]["mpjpe_mm"] += 0.01
        journal.seal(2, [rows[0]])
    elif fault == "outside":
        journal.seal(99, [rows[0]])
    elif fault == "bad_total":
        meta["profiles"]["nominal"]["failed"] = 12
    elif fault == "short_clip":
        a, b = rows[1]["nominal"], rows[4]["nominal"]
        a["steps"], b["steps"] = b["steps"], a["steps"]
        (full / "clips.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif fault == "foreign_xml":
        xml.write_bytes(b"other")
    elif fault == "bad_size":
        meta["batch"] = 1
    else:
        meta[fault] = "changed"
    save(full / "summary.json", meta)
    with pytest.raises((KeyError, ValueError)):
        recovery.recover(*args, publish=True, allow_legacy=True)
    assert not out.exists()


def test_cross_run_reuse_never_overwrites_partial_work_or_replays_verified_profiles(copies, monkeypatch):
    from argparse import Namespace

    from mimicplayground import score

    args, full, out, journal, _ = copies
    src, dst, name, stage, store, xml = args
    for run in (src, dst):
        save(run / "run.json", json.loads((run / "run.json").read_text()) | {"method": "xmimic"})
    opts = Namespace(
        run=dst,
        stage=stage,
        store=store,
        xml=xml,
        select=None,
        workers=1,
        batch=2,
        reuse_from=src,
        selection=recovery.selection,
    )

    def no_sim(*a, **k):
        pytest.fail("verified replay invoked physics")

    monkeypatch.setattr(score, "evaluate", no_sim)
    with pytest.raises(ValueError, match="partial"):
        score.score_run(opts)
    journal.path.rename(journal.path.with_name("retained"))
    monkeypatch.setattr(recovery, "runtime", lambda path: {"implementation": {"changed": "0" * 64}})
    with pytest.raises(ValueError, match="runtime"):
        score.score_run(opts)
    assert not out.exists()
    monkeypatch.setattr(recovery, "runtime", lambda path: {"implementation": {"g1.py": "f" * 64}})
    opts.batch = 3
    with pytest.raises(ValueError, match="batch"):
        score.score_run(opts)
    opts.batch = 2
    result = score.score_run(opts)
    assert result["reused_profiles"] == len(score.STAGES[stage][1])
    assert score.score_run(opts)["reused_profiles"] == 0
    opts.reuse_from = src / "absent"
    with pytest.raises(FileNotFoundError):
        score.score_run(opts)
    for name in recovery.FILES:
        assert (out / name).read_bytes() == (full / name).read_bytes()


def test_reuse_nominal_only_runs_stress_conditions(copies, monkeypatch):
    from argparse import Namespace

    from mimicplayground import score

    args, full, _out, journal, _ = copies
    src, dst, _name, stage, store, xml = args
    if stage == "final":
        full = full.rename(full.with_name("nominal"))
        summary = json.loads((full / "summary.json").read_text())
        summary["profiles"] = {"nominal": summary["profiles"]["nominal"]}
        save(full / "summary.json", summary)
        rows = [json.loads(row) for row in (full / "clips.jsonl").read_text().splitlines()]
        (full / "clips.jsonl").write_text(
            "".join(json.dumps({k: r[k] for k in ("id", "nominal")}) + "\n" for r in rows)
        )
    for run in (src, dst):
        save(run / "run.json", json.loads((run / "run.json").read_text()) | {"method": "xmimic"})
    opts = Namespace(
        run=dst,
        stage="final",
        store=store,
        xml=xml,
        select=None,
        workers=1,
        batch=2,
        reuse_from=src,
        selection=recovery.selection,
        resume=True,
    )
    monkeypatch.setattr(recovery, "runtime", lambda path: {"implementation": {"g1.py": "f" * 64}})

    def evaluate(policy, xml, pending, store, workers, split, profiles, batch, **kwargs):
        assert kwargs["reuse_nominal"] == full and kwargs["resume"]
        assert list(profiles) == list(PROFILES)
        return {"states": "a" * 64, "profiles": {"nominal": {"failed": 0}}}

    monkeypatch.setattr(score, "evaluate", evaluate)
    if stage == "final":
        opts.resume = False
        with pytest.raises(ValueError, match="partial"):
            score.score_run(opts)
        opts.resume = True
        with pytest.raises(ValueError, match="partial"):
            score.score_run(opts)
        manifest = journal.path / "inputs.json"
        checkpoint = json.loads(manifest.read_bytes())
        prior = {"summary_sha256": sha(full / "summary.json"), "clips_sha256": sha(full / "clips.jsonl")}
        checkpoint["inputs"]["reused_profiles"] = {"nominal": prior}
        save(manifest, checkpoint)
        # A later complete donor must not override the resume journal's original selection.
        full.with_name("final").mkdir()
    assert score.score_run(opts)["reused_profiles"] == 1
    if stage == "final":
        (full / "summary.json").write_bytes((full / "summary.json").read_bytes() + b" ")
        with pytest.raises(ValueError, match="since interruption"):
            score.score_run(opts)


def test_queue_plan_finds_independent_completed_copy_without_writing(copies, monkeypatch, tmp_path):
    args, full, out, journal, _ = copies
    src, dst, _name, stage, store, xml = args
    journal.path.rename(journal.path.with_name("retained"))
    monkeypatch.setattr(recovery, "runtime", lambda policy: {"implementation": {"g1.py": "f" * 64}})
    queues = [tmp_path / "old", tmp_path / "new"]
    for queue, run, state in zip(queues, [src, dst], ["done", "blocked"], strict=True):
        queue.mkdir()
        job = {
            "run": str(run),
            "stage": stage,
            "select": ["last"],
            "batch": 2,
            "store": str(store),
            "xml": str(xml),
        }
        save(
            queue / ("a" * 64 + ".json"),
            {"id": "a" * 64, "priority": 0, "submitted": 0, "state": state, "job": job},
        )
    result = recovery.reuse_plan(queues, 1)
    row = result["jobs"][1]
    assert row["state"] == "blocked" and row["source"] == str(src)
    assert row["reusable"] == list(recovery.STAGES[stage][1]) and row["pending"] == []
    assert not out.exists()
    (full / "clips.jsonl").write_bytes(b"")
    row = recovery.reuse_plan(queues, 1)["jobs"][1]
    assert row["reusable"] == [] and row["pending"] and row["reason"]
