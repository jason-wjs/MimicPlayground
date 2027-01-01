import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mimicplayground import sim
from mimicplayground.data import examples, sha
from mimicplayground.evaluate import save
from mimicplayground.g1 import Q0
from mimicplayground.shared_cache import model_digest
from mimicplayground.terrain import replay
from mimicplayground.terrain.scenes import SCENES, build

XML = Path("external/MimicNow/data/g1_description/g1_29dof.xml")


def test_policy_receipt_requires_last_timed_save_and_complete_bones_identity(tmp_path, monkeypatch):
    source = {
        "scope": "bones129k",
        "protocol": "boneseed-g1-h100-v1",
        "revision": "local-v003",
        "states": "a" * 64,
        "fixture_sha256": "b" * 64,
        "init": "p_init",
        "ids_sha256": "c" * 64,
        "split": "full",
    }
    frame = {"source": source, "xml_sha256": "d" * 64, "mujoco": replay.mj.__version__}
    save(
        tmp_path / "run.json",
        dict(
            source,
            method="xmimic",
            gpu="NVIDIA H100 80GB HBM3",
            seed=1,
            status="completed",
            commit="3" * 40,
            recipe="budget30",
            budget_s=1800,
        ),
    )
    last = {"file": "ckpt_000321.npz", "seconds": 1795, "sha256": "e" * 64}
    save(tmp_path / "checkpoints.json", [last])
    folder = tmp_path / "eval" / last["file"]
    (folder / "final").mkdir(parents=True)
    policy = folder / "policy.onnx"
    policy.write_bytes(b"onnx")
    fixture = policy.with_suffix(".check.npz")
    fixture.write_bytes(b"fixture")
    save(folder / "export.json", dict(last, policy_sha256=sha(policy), check_sha256=sha(fixture)))
    summary = dict(
        source,
        xml_sha256=frame["xml_sha256"],
        count=129514,
        policy_sha256=sha(policy),
        profiles=dict.fromkeys(sim.PROFILES),
        mujoco=replay.mj.__version__,
        ort=replay.ort.__version__,
    )
    save(folder / "final/summary.json", summary)
    monkeypatch.setattr(sim, "Policy", lambda path: SimpleNamespace(residual=False, pose=False, parity=0.0))
    _, row = replay.candidate(tmp_path, frame)
    assert row["policy_sha256"] == sha(policy) and row["seconds"] == 1795
    (tmp_path / "pilot.txt").touch()
    with pytest.raises(ValueError, match="BONES"):
        replay.candidate(tmp_path, frame)
    (tmp_path / "pilot.txt").unlink()
    with pytest.raises(ValueError, match="No save"):
        replay.candidate(tmp_path, frame, 600)
    early = {"file": "ckpt_000123.npz", "seconds": 596, "sha256": "f" * 64}
    save(tmp_path / "checkpoints.json", [early, last])
    start = tmp_path / "eval" / early["file"]
    start.mkdir()
    (start / "policy.onnx").write_bytes(b"early")
    (start / "policy.check.npz").write_bytes(b"early fixture")
    save(
        start / "export.json",
        dict(early, policy_sha256=sha(start / "policy.onnx"), check_sha256=sha(start / "policy.check.npz")),
    )
    _, short = replay.candidate(tmp_path, frame, 600)
    assert short["seconds"] == 596 and short["cutoff_s"] == 600
    assert short["policy_sha256"] != row["policy_sha256"]
    assert short["final_policy_sha256"] == row["policy_sha256"]
    save(tmp_path / "checkpoints.json", [last])
    save(folder / "final/summary.json", dict(summary, count=256))
    with pytest.raises(ValueError, match="BONES"):
        replay.candidate(tmp_path, frame)
    save(folder / "final/summary.json", summary)
    fixture.write_bytes(b"altered")
    with pytest.raises(ValueError, match="Export"):
        replay.candidate(tmp_path, frame)
    fixture.write_bytes(b"fixture")
    save(tmp_path / "checkpoints.json", [last, dict(last, file="ckpt_000322.npz", seconds=1798)])
    with pytest.raises(FileNotFoundError):
        replay.candidate(tmp_path, frame)


class Actor:
    residual = pose = False

    def run(self, inputs):
        return self.predict(inputs)[0]

    def predict(self, inputs):
        return [np.zeros((1, 29), np.float32)]


@pytest.mark.skipif(not XML.exists(), reason="MimicNow robot checkout needed")
def test_private_partial_resume_and_offline_recomputation(tmp_path, monkeypatch):
    frames = np.stack([x[:31] for _, x in list(examples())[:2]])
    np.save(tmp_path / "motions.npy", frames)
    np.save(tmp_path / "initial.npy", np.stack([Q0, Q0]))
    spec = {
        "manifest_sha256": "1" * 64,
        "selection": [{"id": 11, "steps": 30}, {"id": 42, "steps": 30}],
        "scenes": {k: {"model_sha256": model_digest(build(XML, SCENES[k]))} for k in ("flat", "down-1")},
    }
    actor = tmp_path / "policy.onnx"
    actor.write_bytes(b"actor")
    check = actor.with_suffix(".check.npz")
    check.write_bytes(b"checks")
    evidence = {"policy_sha256": sha(actor), "check_sha256": sha(check)}
    monkeypatch.setattr(sim, "Policy", lambda path: Actor())
    monkeypatch.setattr(replay, "CHUNK", 1)
    out = tmp_path / "out"

    def interrupt():
        if (tmp_path / ".out.partial/00000001.part").exists():
            raise RuntimeError("interrupt")

    with pytest.raises(RuntimeError, match="interrupt"):
        replay.run(tmp_path, spec, XML, actor, evidence, out, 1, interrupt)
    assert not out.exists()
    with pytest.raises(ValueError, match="Inputs changed"):
        replay.run(tmp_path, spec, XML, actor, dict(evidence, seed=3), out, 1)
    (tmp_path / ".out.partial/00000000.part").write_bytes(b"interrupted write")
    result = replay.run(tmp_path, spec, XML, actor, evidence, out, 1)
    assert result["resumed"] == 1
    assert not (tmp_path / ".out.partial").exists()
    _, rows = replay.audit(tmp_path, spec, out)
    assert len(rows) == 4
    copy = tmp_path / "repeat"
    other = replay.run(tmp_path, spec, XML, actor, evidence, copy, 1)
    assert other["trace_sha256"] == result["trace_sha256"]
    path = out / "trials.jsonl"
    original = path.read_text()
    edited = original.splitlines()
    edited[0] = json.dumps(dict(json.loads(edited[0]), passed=True))
    path.write_text("\n".join(edited) + "\n")
    with pytest.raises(ValueError):
        replay.audit(tmp_path, spec, out)
    path.write_text(original)
    raw = np.load(out / "trace.npy", mmap_mode="r+")
    raw[0, 0, 0]["upright"] = 0
    raw.flush()
    with pytest.raises(ValueError, match="trace"):
        replay.audit(tmp_path, spec, out)


def test_hard_kill_resumes_only_the_locked_journal_and_reuses_the_staging_path(tmp_path):
    from mimicplayground.terrain import transaction

    out = tmp_path / "policy"
    partial = tmp_path / ".policy.partial"
    partial.mkdir()
    (partial / "inputs.tmp").write_bytes(b"interrupted")
    with pytest.raises(RuntimeError), transaction.publish(out, {"v": 1}, 8, 1, 2) as (dest, journal):
        assert dest.parent == partial
        journal.seal(0, [{"id": 7, "flat": "trace"}])
        (dest / "trace.npy").write_bytes(b"incomplete trace")
        (partial / "00000001.tmp").write_bytes(b"interrupted")
        raise RuntimeError("stop")
    with transaction.publish(out, {"v": 1}, 8, 2, 2) as (dest, journal):
        assert journal.recover(0, [(7,)], ["flat"])
        assert (dest / "trace.npy").read_bytes() == b"incomplete trace"
        assert not (partial / "00000001.tmp").exists()
        (dest / "trace.npy").write_bytes(b"complete trace")
        journal.seal(1, [{"id": 9, "flat": "trace"}])
    assert (out / "trace.npy").read_bytes() == b"complete trace"
    assert not partial.exists()


def test_unknown_files_and_symlinks_in_private_partial_are_never_removed(tmp_path):
    from mimicplayground.terrain import transaction

    out = tmp_path / "trial"
    partial = tmp_path / ".trial.partial"
    partial.mkdir()
    original = tmp_path / "unrelated"
    original.write_bytes(b"keep me")
    for name in ("inputs.tmp", "00000001.tmp", "progress.tmp", "other"):
        f = partial / name
        f.symlink_to(original)
        with pytest.raises(ValueError), transaction.publish(out, {"v": 1}, 8, 1, 2):
            pytest.fail("admitted unowned file")
        assert original.read_bytes() == b"keep me" and f.is_symlink()
        f.unlink()


def test_publish_interruption_during_cleanup_preserves_complete_output(tmp_path, monkeypatch):
    from mimicplayground.terrain import transaction

    out = tmp_path / "snapshot"
    inputs = {"policy": "A"}

    def killed(_):
        raise RuntimeError("interrupted cleanup")

    monkeypatch.setattr(transaction.Journal, "finish", killed)
    with pytest.raises(RuntimeError), transaction.publish(out, inputs, 8, 1, 1) as (dest, journal):
        journal.seal(0, [{"id": 8, "flat": 1}])
        (dest / "summary.json").write_text("published")
    with pytest.raises(ValueError, match="another replay"):
        transaction.finish_published(out, {"policy": "B"}, 1)
    transaction.finish_published(out, inputs, 1)
    assert (out / "summary.json").read_text() == "published"
    assert not (tmp_path / ".snapshot.partial").exists()
