"""A low-start list chooses private motions for ordinary fresh nominal witnesses."""

import json
import sys

import numpy as np
import pytest

from mimicplayground import cli, full, nominations
from mimicplayground.data import sha


@pytest.fixture
def population(tmp_path, monkeypatch):
    # The ID order and duration order are deliberately different.
    specs = [
        ("discovery", 110, 0.40, 0),
        ("discovery", 135, 0.30, 0.03),
        ("a", 150, 0.40, 0),
        ("b", 110, 0.54, 0.05),
        ("c", 110, 0.53, 0),
        ("d", 109, 0.40, 0),
        ("e", 120, 0.55, 0),
        ("f", 115, 0.4, 0.051),
        ("g", 115, 0.35, 0),
        ("h", 110, 0.3, 0),
        ("i", 110, 0.5, 0),
    ]
    xml = tmp_path / "robot.xml"
    xml.write_text("robot")
    motions, bounds = [], []
    starts = np.zeros((sum(c[1] for c in specs), 76), dtype="<f4")
    offset = 0
    for i, (source, n, z, v) in enumerate(specs):
        c = {"source_sha256": source, "resampled_frames": n, "start": offset, "subset": "motion_decode"}
        starts[offset, 2] = z
        starts[offset, 12] = v
        motions.append(c)
        bounds.append((i, offset, offset + n, object()))
        offset += n
    motions[-1].pop("subset")
    motions[-2]["subset"] = "100style"
    np.save(tmp_path / "states.npy", starts)
    (tmp_path / "library.json").write_text(json.dumps({"motions": motions}))
    identity = {"protocol": full.PROTOCOL, "scope": full.SCOPE, "init": "p_init", "split": "full"}

    def select(store, split, raw):
        assert store == tmp_path and split == "full" and raw is False
        return identity, bounds

    monkeypatch.setattr(nominations, "selection", select)
    source = tmp_path / "discovery.json"
    source.write_text(
        json.dumps(
            {
                "schema": nominations.SCHEMA,
                "identity": identity,
                "xml_sha256": sha(xml),
                "ids": [0],
                "ids_sha256": nominations.selection_digest([0]),
            }
        )
    )
    return xml, source, tmp_path / "first.json", identity


def test_shortest_eligible_and_remaining_round_trip_through_real_witness_reader(population, tmp_path):
    xml, source, first, _ = population
    stats = nominations.freeze_starts(tmp_path, xml, source, first, 2)
    assert stats["candidates"] == 2 and stats["excluded"] == 0 and stats["eligible"] == 4
    assert stats["planned_steps"] == 2 * 109
    assert "ids" not in stats and sha(first) == stats["nomination_sha256"]
    data = json.loads(first.read_bytes())
    assert data["ids"] == [3, 4] and data["discovery_sha256"] == sha(source)
    assert first.stat().st_mode & 0o077 == 0
    second = tmp_path / "rest.json"
    rest = nominations.freeze_starts(tmp_path, xml, source, second, 4096, exclude=[first, first])
    assert rest["candidates"] == 2 and rest["excluded"] == 2
    assert rest["planned_steps"] == 149 + 114
    signature, bounds = nominations.candidates(tmp_path, second, xml, nominations.selection, sha(second))
    assert signature["scope"] == "subset" and signature["split"] == "witness"
    assert [b[0] for b in bounds] == [2, 8]
    with pytest.raises(FileExistsError):
        nominations.freeze_starts(tmp_path, xml, source, first, 4096)
    assert sha(first) == stats["nomination_sha256"]
    with pytest.raises(ValueError, match="No remaining"):
        nominations.freeze_starts(tmp_path, xml, source, tmp_path / "empty", 4096, exclude=[first, second])


@pytest.mark.parametrize(
    "error", ["scope", "protocol", "missing", "wrong_xml", "discovery", "prior", "limit", "size", "state"]
)
def test_invalid_input_prevents_creating_a_list(population, tmp_path, error):
    xml, source, first, identity = population
    prior = tmp_path / "prior"
    prior.write_text(json.dumps(json.loads(source.read_bytes()) | {"ids": [0, 1]}))
    if error in ("scope", "protocol"):
        identity[error] = "bones"
    if error == "wrong_xml":
        xml.write_text("changed")
    if error == "missing":
        source = tmp_path / "missing"
    if error == "discovery":
        source = prior
    if error == "state":
        state = np.load(tmp_path / "states.npy")
        state[0, 12] = np.inf
        np.save(tmp_path / "states.npy", state)
    with pytest.raises((ValueError, FileNotFoundError)):
        nominations.freeze_starts(
            tmp_path,
            xml,
            source,
            first,
            {"size": 4097, "limit": 0}.get(error, 4096),
            exclude=[prior] if error == "prior" else [],
        )
    assert not first.exists()


def test_cli_reports_selection_counts_but_no_labels(population, tmp_path, monkeypatch, capsys):
    xml, source, first, _ = population
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mplay",
            "nominate-starts",
            "--store",
            str(tmp_path),
            "--xml",
            str(xml),
            "--discovery",
            str(source),
            "--out",
            str(first),
            "--limit",
            "1",
        ],
    )
    cli.main()
    stats = json.loads(capsys.readouterr().out)
    assert stats["candidates"] == 1 and json.loads(first.read_bytes())["ids"] == [3]
    assert str(source) not in json.dumps(stats)
