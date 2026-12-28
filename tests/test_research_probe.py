from types import SimpleNamespace

import pytest

from mimicplayground import research, research_probe
from mimicplayground.evaluate import save


@pytest.fixture
def probe_run(tmp_path, monkeypatch):
    identity = {"states": "states", "fixture_sha256": "fixture", "revision": "rev"}
    save(
        tmp_path / "run.json",
        {
            **identity,
            "scope": "bones129k",
            "method": "xmimic",
            "protocol": research.PROTOCOL,
            "status": "running",
            "iterations": 72000,
        },
    )
    save(tmp_path / "checkpoints.json", [{"file": "ckpt_006000.npz"}])
    clips = [(i, 0, 10, None) for i in range(32)]
    monkeypatch.setattr(research_probe, "selection", lambda *a: (identity, clips))
    policy = tmp_path / "policy.onnx"
    policy.write_bytes(b"onnx")
    xml = tmp_path / "g1.xml"
    xml.write_bytes(b"xml")
    monkeypatch.setattr(research_probe, "policy_for", lambda *a: policy)
    result = {
        **identity,
        "profiles": dict.fromkeys(research_probe.PROFILES),
        "policy_sha256": research_probe.sha(policy),
        "xml_sha256": research_probe.sha(xml),
    }
    monkeypatch.setattr(research_probe, "replay", lambda p: (result, dict.fromkeys(range(32))))
    return SimpleNamespace(run=tmp_path, update=6000, store=tmp_path, xml=xml)


def test_live_probe_publishes_after_evaluation(probe_run, monkeypatch):
    calls = []

    def evaluate(policy, xml, path, store, **kwargs):
        path.mkdir()
        calls.append(kwargs["workers"])
        assert kwargs["profiles"] == ("nominal", "delay20", "dr")
        assert not (probe_run.run / "probe32").exists()

    monkeypatch.setattr(research_probe, "evaluate", evaluate)
    assert research_probe.probe(probe_run) == research_probe.probe(probe_run)
    assert calls == [1]
    assert research_probe.read(probe_run.run / "run.json")["status"] == "running"
    probe_run.xml.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Cached"):
        research_probe.probe(probe_run)


def test_probe_rejects_unpublished_checkpoints(probe_run):
    probe_run.update = 12000
    with pytest.raises(ValueError, match="published"):
        research_probe.probe(probe_run)


def test_export_all_needs_complete_series_and_records_parity(probe_run, monkeypatch):
    with pytest.raises(ValueError, match="Complete"):
        research_probe.export_all(probe_run)
    run = probe_run.run
    info = research_probe.read(run / "run.json")
    save(run / "run.json", info | {"status": "completed", "iterations": 12000})
    (run / "weights").mkdir()
    save(run / "weights/args.json", {"ckpt_every": 6000})
    with pytest.raises(ValueError, match="sequence"):
        research_probe.export_all(probe_run)
    assert not (run / "research-exports.json").exists()
    records = [{"file": "ckpt_006000.npz"}, {"file": "ckpt_012000.npz"}]
    save(run / "checkpoints.json", records)

    def export(_, __, record):
        folder = run / "eval" / record["file"]
        folder.mkdir(parents=True)
        save(folder / "export.json", record)
        return folder / "policy.onnx"

    monkeypatch.setattr(research_probe, "policy_for", export)
    monkeypatch.setattr(research_probe, "Policy", lambda path: SimpleNamespace(parity=1e-6))
    result = research_probe.export_all(probe_run)
    assert result == [r | {"onnx_max_abs_error": 1e-6} for r in records]
    assert result == research_probe.read(run / "research-exports.json")
