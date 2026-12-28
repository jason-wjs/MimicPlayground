"""Private nominations from in-flight journals never certify a checkpoint."""

import json
import sys

import pytest

from mimicplayground import boards, cli, nominations, replay_queue, score
from mimicplayground.data import sha
from mimicplayground.evaluate import save
from mimicplayground.shards import Journal
from mimicplayground.sim import PROFILES


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    xml = tmp_path / "robot.xml"
    xml.write_bytes(b"robot")
    identity = {
        "scope": "bones129k",
        "protocol": "boneseed-g1-h100-v1",
        "states": "abc",
        "fixture_sha256": "fixture",
        "init": "p_init",
        "revision": "rev",
        "split": "full",
        "ids_sha256": score.selection_digest(range(5)),
    }
    bounds = [(i, 10 * i, 10 * i + n + 1, object()) for i, n in enumerate([2, 4, 8, 5, 5])]

    def select(store, split, raw):
        assert store == tmp_path and split == "full" and raw is False
        return identity.copy(), bounds.copy()

    monkeypatch.setattr(nominations, "selection", select)

    def journal(key, failed, *, profiles=("nominal",), **extra):
        directory = tmp_path / key / ".replay.partial"
        directory.mkdir(parents=True)
        inputs = (
            identity
            | {
                "clips": len(bounds),
                "policy_sha256": key * 64,
                "xml_sha256": sha(xml),
                "profiles": list(profiles),
            }
            | extra
        )
        j = Journal(directory, inputs, 2, 1)
        sorted_ids = [2, 3, 4, 1, 0]
        for ix in (2, 0):  # results can arrive out of order and one batch is still pending
            rows = []
            for i in sorted_ids[2 * ix : 2 * ix + 2]:
                length = bounds[i][2] - bounds[i][1] - 1
                outcome = {"failed": i in failed, "steps": length, "progress": 1.0}
                rows.append(
                    {"id": i, **{p: outcome | {"failed": i in failed or p != "nominal"} for p in profiles}}
                )
            j.seal(ix, rows)
        (directory / "00000001.tmp").write_text("unfinished")
        return j

    return xml, select, journal, tmp_path / "private.json"


def test_candidates_are_private_frozen_and_replayed_as_a_subset(fixture, tmp_path, monkeypatch, capsys):
    xml, select, journal, out = fixture
    a = journal("a", [0, 2])
    b = journal("b", [2, 3], profiles=PROFILES)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in a.path.iterdir()}
    cmd = [
        "mplay",
        "nominate-failures",
        a.path,
        b.path,
        "--store",
        tmp_path,
        "--xml",
        xml,
        "--out",
        out,
        "--limit",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", list(map(str, cmd)))
    cli.main()
    summary = json.loads(capsys.readouterr().out)
    assert set(summary) == {"candidates", "policies", "parts", "nomination_sha256"}
    assert summary == {"candidates": 2, "policies": 2, "parts": 4, "nomination_sha256": sha(out)}
    assert before == {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in a.path.iterdir()}
    assert out.stat().st_mode & 0o077 == 0
    assert str(tmp_path) not in out.read_text()
    # Shared failure takes precedence, then the shorter of the two remaining clips.
    assert json.loads(out.read_bytes())["ids"] == [0, 2]
    with pytest.raises(FileExistsError):
        cli.main()
    a.file(0).unlink()
    d, chosen = score.witness_selection(tmp_path, out, xml, select)
    assert d["split"] == "witness" and d["witness_split"] == "candidates" and d["scope"] == "subset"
    assert d["nomination_sha256"] == sha(out) and d["ids_sha256"] == score.selection_digest([0, 2])
    identity, bounds = select(tmp_path, "full", False)
    assert chosen == [bounds[0], bounds[2]]
    d.update(count=2, profiles={"nominal": {"failed": 0}}, policy_sha256=sha(xml))
    monkeypatch.setattr(boards, "replay", lambda _: (d, {0: {}, 2: {}}))
    monkeypatch.setattr(boards, "verified_digest", lambda *_: sha(xml))
    assert boards.evidence(tmp_path, "witness", {}, identity) == d
    del d["nomination_sha256"]
    with pytest.raises(ValueError, match="witness"):
        boards.evidence(tmp_path, "witness", {}, identity)


@pytest.mark.parametrize(
    "fault",
    [
        "no-failure",
        "xml",
        "raw",
        "scope",
        "reused",
        "checksum",
        "index",
        "id",
        "steps",
        "failed",
        "progress",
        "policy",
        "duplicate",
        "limit",
    ],
)
def test_bad_journals_cannot_nominate(fixture, tmp_path, fault):
    xml, _, journal, out = fixture
    extra = {
        "xml": {"xml_sha256": "other"},
        "scope": {"scope": "subset"},
        "raw": {"init": "raw"},
        "reused": {"reused_profiles": {"nominal": {}}},
        "policy": {"policy_sha256": "unknown"},
    }
    a = journal("a", [] if fault == "no-failure" else [2], **extra.get(fault, {}))
    sources = [a.path]
    if fault == "checksum":
        a.file(0).write_bytes(a.file(2).read_bytes())
    if fault == "index":
        a.seal(3, [])
    if fault in ("id", "steps", "failed", "progress"):
        rows = json.loads(a.file(0).read_bytes().split(b"\n")[1])
        if fault == "id":
            rows[0]["id"] = 0
        else:
            rows[0]["nominal"][fault] = {"steps": 0, "failed": 1, "progress": 0.99}[fault]
        a.seal(0, rows)
    if fault == "duplicate":
        sources.append(a.path)
    with pytest.raises(ValueError):
        nominations.freeze(tmp_path, xml, sources, out, 4097 if fault == "limit" else 32)
    assert not out.exists()


@pytest.mark.parametrize("fault", ["store", "xml", "schema", "order", "digest", "range", "boolean", "empty"])
def test_bad_nominations_never_reach_the_evaluator(fixture, tmp_path, fault):
    xml, select, journal, out = fixture
    nominations.freeze(tmp_path, xml, [journal("a", [0, 3]).path], out, 32)
    data = json.loads(out.read_bytes())
    if fault == "store":
        data["identity"]["revision"] = "other"
    elif fault == "xml":
        xml.write_bytes(b"other")
    elif fault == "schema":
        data["schema"] = "unrecognized"
    elif fault == "digest":
        data["ids_sha256"] = "other"
    else:
        ids = {"boolean": [False, 3], "order": [3, 0], "range": [0, 5], "empty": []}[fault]
        data.update(ids=ids, ids_sha256=score.selection_digest(ids))
    save(out, data)
    with pytest.raises(ValueError):
        score.witness_selection(tmp_path, out, xml, select)


def test_dispatch_pins_the_nominations_file(fixture, tmp_path, monkeypatch, capsys):
    xml, select, journal, out = fixture
    nominations.freeze(tmp_path, xml, [journal("a", [2]).path], out, 32)
    q = tmp_path / "queue"
    identity, _ = select(tmp_path, "full", False)
    save(tmp_path / "run.json", identity | {"status": "completed"})
    save(tmp_path / "checkpoints.json", [{"file": "one"}])
    cmd = [
        "mplay",
        "queue",
        "add",
        q,
        tmp_path,
        "--stage",
        "witness",
        "--xml",
        xml,
        "--store",
        tmp_path,
        "--failures-from",
        out,
        "--python",
        sys.executable,
    ]
    monkeypatch.setattr(sys, "argv", list(map(str, cmd)))
    cli.main()
    item = json.loads(capsys.readouterr().out)
    assert item["job"]["nomination_sha256"] == sha(out)
    args = replay_queue._args(item)
    args.selection = select
    out.write_bytes(out.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed"):
        score.score_run(args)
