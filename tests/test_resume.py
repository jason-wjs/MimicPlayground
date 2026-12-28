"""A CPU interruption may cost the in-flight batch, never an already sealed one."""

from pathlib import Path

import pytest

from mimicplayground import evaluate as ev
from mimicplayground.compare import read, replay

XML = Path("external/MimicNow/data/g1_description/g1_29dof.xml")
ONNX = Path("runs/v2/xm.onnx")


def test_restart_preserves_verified_batches_only(tmp_path, monkeypatch):
    onnx = tmp_path / "net.onnx"
    xml = tmp_path / "g1.xml"
    for p in (xml, onnx, onnx.with_suffix(".check.npz")):
        p.touch()
    monkeypatch.setattr(ev, "Policy", lambda path: type("Verified", (), {"parity": 0})())
    seen = []

    def batch(job, timings):
        clips, profiles = job[-2:]
        seen.extend(i for i, *_ in clips)
        if len(seen) == 3:
            raise InterruptedError
        row = {
            "failed": False,
            "steps": 100,
            "progress": 1,
            "saturation": 0,
            "contact_pairs": 0,
            "foot_slide_cm_s": None,
        }
        return [{"id": i, **{p: row for p in profiles}} for i, *_ in clips]

    monkeypatch.setattr(ev, "_batch", batch)
    out = tmp_path / "result"
    with pytest.raises(InterruptedError):
        ev.evaluate(onnx, xml, out, batch=1, resume=True)
    assert seen == [0, 1, 2] and not out.exists()
    assert read(tmp_path / ".result.partial/progress.json")["clips"] == 2
    xml.write_text("changed")
    with pytest.raises(ValueError, match="resume"):
        ev.evaluate(onnx, xml, out, batch=1, resume=True)
    xml.write_text("")
    parts = sorted((tmp_path / ".result.partial").glob("*.part"))
    assert len(parts) == 2
    parts[1].write_bytes(b"truncated")
    summary = ev.evaluate(onnx, xml, out, batch=1, resume=True)
    assert seen == [0, 1, 2, 1, 2, 3]
    assert summary["resumed_clips"] == 1
    assert replay(out)[0]["count"] == 4
    assert not (tmp_path / ".result.partial").exists()


@pytest.mark.skipif(not XML.exists() or not ONNX.exists(), reason="optional local G1 and policy")
def test_resume_exactly_matches_the_frozen_replay(tmp_path):
    ev.evaluate(ONNX, XML, tmp_path / "old", workers=1, batch=2)
    ev.evaluate(ONNX, XML, tmp_path / "new", workers=2, batch=2, resume=True)
    old, a = replay(tmp_path / "old")
    new, b = replay(tmp_path / "new")
    assert a == b and old["profiles"] == new["profiles"]


def test_latency_cannot_be_stitched(tmp_path):
    with pytest.raises(ValueError, match="latency"):
        ev.evaluate(ONNX, XML, tmp_path / "latency", batch=1, profiles=("nominal",), resume=True)


@pytest.mark.skipif(not XML.exists() or not ONNX.exists(), reason="optional local G1 and policy")
def test_queue_rechecks_evidence_in_existing_stage(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mimicplayground import score

    ev.save(tmp_path / "run.json", {"status": "completed", "scope": "smoke", "states": "synthetic-v1"})
    ev.save(tmp_path / "checkpoints.json", [{"file": "ckpt"}])
    policy = tmp_path / "actor.onnx"
    policy.symlink_to(ONNX.resolve())
    policy.with_suffix(".check.npz").symlink_to(ONNX.with_suffix(".check.npz").resolve())
    monkeypatch.setattr(score, "policy_for", lambda *args: policy)
    args = SimpleNamespace(
        run=tmp_path, store=None, stage="final", select=None, workers=1, xml=XML, batch=2, resume=True
    )
    score.score_run(args)
    assert score.score_run(args)["scored"] == 1
    path = tmp_path / "final/clips.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="replay"):
        score.score_run(args)


@pytest.mark.skipif(not XML.exists() or not ONNX.exists(), reason="optional local G1 and policy")
def test_full_replay_reuses_verified_nominal_and_rejects_modified_batches(tmp_path, monkeypatch):
    nominal, merged, direct = (tmp_path / k for k in ("nominal", "merged", "direct"))
    ev.evaluate(ONNX, XML, nominal, profiles=("nominal",), batch=2, resume=True)
    ev.evaluate(ONNX, XML, direct, batch=2)
    seen = []
    original = ev.rollouts

    def track(*args):
        seen.append(args[3])
        return original(*args)

    monkeypatch.setattr(ev, "rollouts", track)
    ev.evaluate(ONNX, XML, merged, batch=2, resume=True, reuse_nominal=nominal)
    a, ar = replay(direct)
    b, br = replay(merged)
    assert set(seen) == {"delay20", "dr"}
    assert a["profiles"] == b["profiles"] and ar == br
    assert b["reused_profiles"]["nominal"]["count"] == 4
    saved = read(nominal / "summary.json")
    ev.save(nominal / "summary.json", saved | {"implementation": {}})
    with pytest.raises(ValueError, match="nominal"):
        ev.evaluate(ONNX, XML, tmp_path / "bad", batch=2, resume=True, reuse_nominal=nominal)
    ev.save(nominal / "summary.json", saved)
    with pytest.raises(ValueError, match="batch"):
        ev.evaluate(ONNX, XML, tmp_path / "different", batch=3, resume=True, reuse_nominal=nominal)
    path = nominal / "clips.jsonl"
    path.write_text(path.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="replay|nominal"):
        ev.evaluate(ONNX, XML, tmp_path / "cut", batch=2, resume=True, reuse_nominal=nominal)
