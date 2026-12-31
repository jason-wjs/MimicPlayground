"""Private nominations from in-flight journals never certify a checkpoint."""

import json
import sys
from dataclasses import replace

import pytest

from mimicplayground import boards, cli, compare, nominations, replay_queue, score
from mimicplayground.catalog import BONES
from mimicplayground.data import sha
from mimicplayground.evaluate import aggregate, save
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
        assert store == tmp_path and raw is False
        if split == "full":
            return identity.copy(), bounds.copy()
        assert split in ("quick", "dev", "screen")
        ids = [4, 2, 1]
        return identity | {
            "scope": "subset",
            "split": split,
            "ids_sha256": score.selection_digest(ids),
        }, [bounds[i] for i in ids]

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


def completed(fixture, root, key="b", failures=(1, 2), split="dev", **extra):
    xml, select, _, _ = fixture
    folder = root / key / split
    folder.mkdir(parents=True)
    identity, bounds = select(root, split, False)
    profiles = PROFILES if split == "dev" else ("nominal",)
    rows = []
    for i, lo, hi, _ in bounds:
        row = {"id": i}
        for profile in profiles:
            failed = i in failures or profile != "nominal"
            steps = 1 if failed else hi - lo - 1
            row[profile] = {
                "steps": steps,
                "failed": failed,
                "progress": steps / (hi - lo - 1),
                "saturation": 0,
                "contact_pairs": 0,
                "foot_slide_cm_s": None,
            }
        rows.append(row)
    (folder / "clips.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    data = identity | {
        "count": len(rows),
        "profiles": {p: aggregate([r[p] for r in rows]) for p in profiles},
        "policy_sha256": key * 64,
        "xml_sha256": sha(xml),
    }
    save(folder / "summary.json", data | extra)
    return folder


@pytest.mark.parametrize("fault", [None, "digest", "scope", "label", "fixture", "aggregate"])
def test_gpu_results_can_only_nominate_for_fresh_replay(fixture, tmp_path, fault):
    xml, select, _, out = fixture
    cpu = completed(fixture, tmp_path, failures=(1,))
    source = completed(fixture, tmp_path, "c", failures=(2,))
    manifest = source / "summary.json"
    data = json.loads(manifest.read_text())
    identity, _ = select(tmp_path, "dev", False)
    gpu = {k: v for k, v in data.items() if k not in identity}
    gpu.update(
        selection=identity,
        protocol="g1-mjwarp-experimental-v1",
        scope="diagnostic",
        diagnostic_only=True,
        clips_sha256=sha(source / "clips.jsonl"),
    )
    if fault == "fixture":
        identity["fixture_sha256"] = "other"
    if fault == "digest":
        gpu["clips_sha256"] = "0" * 64
    if fault == "scope":
        gpu["scope"] = "subset"
    if fault == "label":
        gpu["diagnostic_only"] = False
    if fault == "aggregate":
        gpu["profiles"]["nominal"]["failed"] = 0
    save(manifest, gpu)
    if fault:
        with pytest.raises(ValueError):
            nominations.freeze(tmp_path, xml, [cpu, source], out, 32)
        assert not out.exists()
        return
    nominations.freeze(tmp_path, xml, [cpu, source], out, 32)
    record = json.loads(out.read_text())
    assert record["sources"][1]["diagnostic_protocol"] == gpu["protocol"]
    assert record["sources"][1]["summary_sha256"] == sha(manifest)
    info, bounds = score.witness_selection(tmp_path, out, xml, select, expected=sha(out))
    assert info["split"] == "witness" and [r[0] for r in bounds] == [1, 2]
    with pytest.raises(ValueError):
        compare.replay(source)
    gpu["policy_sha256"] = "b" * 64
    save(manifest, gpu)
    with pytest.raises(ValueError, match="distinct"):
        nominations.freeze(tmp_path, xml, [source, cpu], tmp_path / "dup", 32)


def test_mix_verified_completed_and_partial_sources_without_double_voting(fixture, tmp_path):
    xml, select, journal, out = fixture
    live = journal("a", [0, 2])
    source = completed(fixture, tmp_path)
    empty = completed(fixture, tmp_path, "c", (), "quick")
    result = nominations.freeze(tmp_path, xml, [live.path, source, empty], out, 2)
    assert result == {"policies": 3, "parts": 2, "candidates": 2, "nomination_sha256": sha(out)}
    private = json.loads(out.read_bytes())
    assert private["ids"] == [0, 2]  # repeated failure, then the shorter single vote
    assert private["sources"][1]["clips_sha256"] == sha(source / "clips.jsonl")
    assert private["sources"][1]["summary_sha256"] == sha(source / "summary.json")
    other = tmp_path / "second.json"
    nominations.freeze(tmp_path, xml, [source, empty, live.path], other, 2)
    assert other.read_bytes() == out.read_bytes()
    with pytest.raises(ValueError, match="distinct"):
        nominations.freeze(tmp_path, xml, [source, source], tmp_path / "bad.json", 4)
    _, bounds = score.witness_selection(tmp_path, out, xml, select, expected=sha(out))
    assert [item[0] for item in bounds] == [0, 2]


@pytest.mark.parametrize("split", ["dev", "quick", "screen"])
def test_only_nominal_failures_are_nominated_by_default(fixture, tmp_path, split):
    xml, _, _, out = fixture
    source = completed(fixture, tmp_path, split=split)
    assert nominations.freeze(tmp_path, xml, [source], out, 32)["parts"] == 0
    assert json.loads(out.read_bytes())["ids"] == [1, 2]
    with pytest.raises(ValueError, match="No nominal"):
        nominations.freeze(tmp_path, xml, [completed(fixture, tmp_path, "c", ())], out, 32)


def test_a_perturbation_can_select_clips_but_only_the_fresh_nominal_test_counts(
    fixture, tmp_path, monkeypatch, capsys
):
    xml, select, _, out = fixture
    source = completed(fixture, tmp_path, failures=())
    args = [
        "mplay",
        "nominate-failures",
        source,
        "--store",
        tmp_path,
        "--xml",
        xml,
        "--out",
        out,
        "--from-profile",
        "delay20",
    ]
    monkeypatch.setattr(sys, "argv", list(map(str, args)))
    cli.main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["from_profile"] == "delay20"
    assert summary["candidates"] == 3
    assert json.loads(out.read_bytes())["from_profile"] == "delay20"
    info, chosen = score.witness_selection(tmp_path, out, xml, select, expected=sha(out))
    assert [p[0] for p in chosen] == [1, 2, 4]
    assert info["witness_split"] == "candidates" and info["scope"] == "subset"
    assert "failed" not in info and "profiles" not in info
    assert score.STAGES["witness"][1] == ("nominal",)
    assert json.loads((source / "summary.json").read_bytes())["profiles"]["nominal"]["failed"] == 0


def test_any_profile_gives_a_single_vote_per_source_and_binds_its_selection(fixture, tmp_path):
    xml, _, _, out = fixture
    source = completed(fixture, tmp_path, failures=(2,))
    nominations.freeze(tmp_path, xml, [source], out, 1, from_profile="any")
    # The longer motion 2 failed three conditions, the shorter motion 1 failed two.
    assert json.loads(out.read_bytes())["ids"] == [1]
    other = tmp_path / "dr.json"
    nominations.freeze(tmp_path, xml, [source], other, 1, from_profile="dr")
    assert json.loads(other.read_bytes())["ids"] == [1]
    assert sha(out) != sha(other)
    result = tmp_path / "new.json"
    nominations.freeze(tmp_path, xml, [source], result, 3, from_profile="any", exclude=[out, other])
    assert json.loads(result.read_bytes())["ids"] == [2, 4]


@pytest.mark.parametrize("fault", ["missing", "invalid", "duration"])
def test_bad_completed_perturbation_sources_are_rejected(fixture, tmp_path, fault):
    xml, _, _, out = fixture
    path = completed(fixture, tmp_path, split="quick" if fault == "missing" else "dev")
    if fault == "duration":
        rows = [json.loads(line) for line in (path / "clips.jsonl").read_text().splitlines()]
        rows[0]["dr"]["progress"] = 0.5
        (path / "clips.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        meta = json.loads((path / "summary.json").read_bytes())
        meta["profiles"]["dr"] = aggregate([r["dr"] for r in rows])
        save(path / "summary.json", meta)
    with pytest.raises(ValueError):
        nominations.freeze(
            tmp_path, xml, [path], out, 2, from_profile="alien" if fault == "invalid" else "any"
        )
    assert not out.exists()


def stress_parts(fixture, *, reused=False, fault=None):
    _, _, journal, _ = fixture
    audit = {
        "count": 5,
        "clips_sha256": "b" * 64,
        "summary_sha256": "c" * 64,
        "replay_s": 2.5,
    }
    if fault == "digest":
        audit["clips_sha256"] = "broken"
    if fault == "count":
        audit["count"] = 4
    key = "dr" if fault == "reuse" else "nominal"
    extra = {"reused_profiles": {key: audit}} if reused else {}
    live = journal("a", [0], profiles=PROFILES, **extra)
    for index in (0, 2):
        rows = json.loads(live.file(index).read_bytes().split(b"\n")[1])
        for row in rows:
            if reused:
                del row["nominal"]
            row["delay20"]["failed"] = row["id"] == 2
            row["dr"]["failed"] = row["id"] == 3
        live.seal(index, rows)
    return live


@pytest.mark.parametrize(
    ("profile", "expected"),
    [("nominal", [0]), ("any", [0, 2, 3]), ("delay20", [2]), ("dr", [3]), ("stress", [2, 3])],
)
@pytest.mark.parametrize("reused", [False, True])
def test_live_nominations_only_use_freshly_simulated_conditions(fixture, tmp_path, profile, expected, reused):
    xml, _, _, out = fixture
    live = stress_parts(fixture, reused=reused)
    if reused and profile in ("nominal", "any"):
        with pytest.raises(ValueError, match="fresh"):
            nominations.freeze(tmp_path, xml, [live.path], out, 5, from_profile=profile)
        assert not out.exists()
        return
    summary = nominations.freeze(tmp_path, xml, [live.path], out, 5, from_profile=profile)
    frozen = json.loads(out.read_bytes())
    assert summary["parts"] == 2 and frozen["ids"] == expected
    assert frozen.get("from_profile", "nominal") == profile
    source = frozen["sources"][0]
    assert source["inputs_sha256"] == sha(live.path / "inputs.json")
    assert source["parts"] == 2


@pytest.mark.parametrize("profile", ["any", "delay20", "dr", "stress"])
def test_nominal_batches_cannot_supply_missing_stress_outcomes(fixture, tmp_path, profile):
    xml, _, journal, out = fixture
    with pytest.raises(ValueError, match="fresh"):
        nominations.freeze(tmp_path, xml, [journal("a", [2]).path], out, 5, from_profile=profile)
    assert not out.exists()


def test_stress_list_combines_live_and_completed_votes_and_skips_prior_ids(
    fixture, tmp_path, capsys, monkeypatch
):
    xml, select, _, out = fixture
    live = stress_parts(fixture, reused=True)
    done = completed(fixture, tmp_path)
    prior = tmp_path / "first.json"
    args = [
        "mplay",
        "nominate-failures",
        live.path,
        done,
        "--store",
        tmp_path,
        "--xml",
        xml,
        "--out",
        prior,
        "--from-profile",
        "stress",
        "--limit",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", list(map(str, args)))
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["from_profile"] == "stress" and result["policies"] == result["parts"] == 2
    # Both sources failed 2. Two failures on 1 in the same policy still give it one vote.
    assert json.loads(prior.read_bytes())["ids"] == [2]
    nominations.freeze(tmp_path, xml, [live.path, done], out, 5, exclude=[prior], from_profile="stress")
    info, chosen = score.witness_selection(tmp_path, out, xml, select, expected=sha(out))
    assert [row[0] for row in chosen] == [1, 3, 4]
    assert info["scope"] == "subset" and info["split"] == "witness"


@pytest.mark.parametrize("fault", ["missing", "extra", "steps", "progress", "digest", "count", "reuse"])
def test_live_stress_sources_need_exact_profile_rows_and_reuse_metadata(fixture, tmp_path, fault):
    xml, _, _, out = fixture
    live = stress_parts(fixture, reused=True, fault=fault)
    rows = json.loads(live.file(0).read_bytes().split(b"\n")[1])
    if fault == "missing":
        del rows[0]["dr"]
    if fault == "extra":
        rows[0]["nominal"] = rows[0]["delay20"]
    if fault in ("steps", "progress"):
        rows[0]["dr"][fault] = 0
    live.seal(0, rows)
    with pytest.raises(ValueError):
        nominations.freeze(tmp_path, xml, [live.path], out, 32, from_profile="delay20")
    assert not out.exists()


def test_finished_full_and_live_sources_are_interchangeable(fixture, tmp_path, monkeypatch):
    xml, _, journal, out = fixture
    monkeypatch.setattr(compare, "for_evidence", lambda *_: replace(BONES, clips=5, frames=29))
    sources = [journal("a", [0, 2]).path, completed(fixture, tmp_path, failures=(2, 4), split="full")]
    nominations.freeze(tmp_path, xml, sources, out, 1)
    assert json.loads(out.read_bytes())["ids"] == [2]


def test_exclude_verified_lists_before_limiting_new_candidates(fixture, tmp_path, monkeypatch, capsys):
    xml, _, journal, out = fixture
    prior, prior2 = tmp_path / "prior.json", tmp_path / "prior2.json"
    nominations.freeze(tmp_path, xml, [journal("a", [0, 2]).path], prior, 3)
    nominations.freeze(tmp_path, xml, [journal("b", [2, 3]).path], prior2, 3)
    sources = [journal("c", [0, 2, 3]).path, completed(fixture, tmp_path, "d", (1, 2))]
    cmd = [
        "mplay",
        "nominate-failures",
        *sources,
        "--xml",
        xml,
        "--store",
        tmp_path,
        "--limit",
        "1",
        "--exclude",
        prior2,
        "--exclude",
        prior,
        "--out",
        out,
    ]
    monkeypatch.setattr(sys, "argv", list(map(str, cmd)))
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["excluded"] == 3 and report["candidates"] == 1
    private = json.loads(out.read_bytes())
    assert private["ids"] == [1]
    assert private["excluded_sha256"] == sorted([sha(prior), sha(prior2)])
    assert str(tmp_path) not in out.read_text()
    new = tmp_path / "additional.json"
    with pytest.raises(ValueError, match="remaining"):
        nominations.freeze(tmp_path, xml, sources, new, 1, exclude=[prior, prior2, out])
    broken = json.loads(prior.read_bytes())
    broken["identity"]["fixture_sha256"] = "changed"
    save(prior, broken)
    with pytest.raises(ValueError, match="fixture"):
        nominations.freeze(tmp_path, xml, sources, new, 1, exclude=[prior])
    assert not new.exists()


def test_nominating_from_different_fixture_revisions_is_rejected(fixture, tmp_path, monkeypatch):
    xml, select, _, out = fixture
    source = completed(fixture, tmp_path, fixture_sha256="changed")

    def changing(store, split, raw):
        identity, bounds = select(store, split, raw)
        if split != "full":
            identity["fixture_sha256"] = "changed"
        return identity, bounds

    monkeypatch.setattr(nominations, "selection", changing)
    with pytest.raises(ValueError, match="Store changed"):
        nominations.freeze(tmp_path, xml, [source], out, 32)
    assert not out.exists()


@pytest.mark.parametrize(
    "fault", ["xml", "raw", "summary", "manifest", "policy", "split", "profiles", "id", "steps", "mixed"]
)
def test_bad_completed_replays_cannot_nominate(fixture, tmp_path, fault):
    xml, _, journal, out = fixture
    source = completed(fixture, tmp_path)
    manifest = source / "summary.json"
    raw = source / "clips.jsonl"
    data = json.loads(manifest.read_bytes())
    if fault == "summary":
        data["profiles"]["nominal"]["failed"] += 1
    elif fault == "profiles":
        data["split"] = "screen"
    elif fault == "mixed":
        data["policy_sha256"] = "a" * 64
    elif fault in ("id", "steps"):
        rows = [json.loads(line) for line in raw.read_text().splitlines()]
        if fault == "id":
            rows[0]["id"] = 0
        else:
            rows[0]["nominal"]["steps"] += 1
            data["profiles"]["nominal"]["steps"] += 1
        raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
    else:
        field = {
            "xml": "xml_sha256",
            "raw": "init",
            "manifest": "fixture_sha256",
            "policy": "policy_sha256",
            "split": "split",
        }[fault]
        data[field] = "invalid"
    save(manifest, data)
    with pytest.raises(ValueError):
        nominations.freeze(tmp_path, xml, [journal("a", [2]).path, source], out, 32)
    assert not out.exists()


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
    args.selection = lambda *_: pytest.fail("Changed lists should fail before reopening the full store")
    out.write_bytes(out.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed"):
        score.score_run(args)


def test_scoring_a_second_list_preserves_both_results_and_reuses_each(tmp_path, monkeypatch, fixture):
    from types import SimpleNamespace

    xml, select, journal, first = fixture
    second = tmp_path / "fresh.json"
    nominations.freeze(tmp_path, xml, [journal("a", [2]).path], first, 1)
    nominations.freeze(tmp_path, xml, [journal("b", [3]).path], second, 1)
    identity, _ = select(tmp_path, "full", False)
    save(tmp_path / "run.json", identity | {"status": "completed"})
    save(tmp_path / "checkpoints.json", [{"file": "one"}])
    policy = tmp_path / "eval" / "one" / "policy.onnx"
    policy.parent.mkdir(parents=True)
    policy.write_bytes(b"policy")
    monkeypatch.setattr(score, "policy_for", lambda *_: policy)
    calls = []

    def simulate(onnx, xml, pending, *args, prepared, **kwargs):
        data, bounds = prepared
        calls.append(bounds[0][0])
        pending.mkdir()
        result = data | {
            "policy_sha256": sha(onnx),
            "xml_sha256": sha(xml),
            "profiles": {"nominal": {"failed": 1}},
        }
        save(pending / "summary.json", result)
        return result

    monkeypatch.setattr(score, "evaluate", simulate)
    for source in (first, second, first, second):
        args = SimpleNamespace(
            run=tmp_path,
            store=tmp_path,
            select=None,
            stage="witness",
            failures_from=source,
            xml=xml,
            workers=1,
            batch=96,
            selection=select,
        )
        score.score_run(args)
    assert calls == [2, 3]
    for name, path in [("witness", first), ("witness-" + sha(second), second)]:
        result = json.loads((policy.parent / name / "summary.json").read_bytes())
        assert result["nomination_sha256"] == sha(path)


def test_cli_preserves_every_neighbor_when_selecting_library_batches(fixture, tmp_path, monkeypatch, capsys):
    xml, select, journal, out = fixture
    # Longest first, breaking the tie between 3 and 4 by global ID.
    # The library order at width two is [2,3], [4,1], [0].
    source = journal("a", [0, 2]).path
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mplay",
            "nominate-failures",
            str(source),
            "--store",
            str(tmp_path),
            "--xml",
            str(xml),
            "--limit",
            "2",
            "--library-batch",
            "2",
            "--out",
            str(out),
        ],
    )
    cli.main()
    result = json.loads(capsys.readouterr().out)
    private = compare.read(out)
    assert result["targets"] == result["batches"] == result["library_batch"] == 2
    assert result["candidates"] == 3
    assert "ids" not in result and "target_ids" not in result
    assert private["ids"] == [0, 2, 3] and private["target_ids"] == [0, 2]
    data, chosen = score.witness_selection(tmp_path, out, xml, select, expected=sha(out))
    assert data["library_batch"] == 2
    assert [b[0] for b in sorted(chosen, key=lambda b: b[1] - b[2])] == [2, 3, 0]
    assert "target_ids" not in data


@pytest.mark.parametrize("width", [1, 0, -1, 1.2, True, 4097])
def test_neighbor_lists_reject_invalid_widths(fixture, tmp_path, width):
    xml, _, journal, out = fixture
    with pytest.raises(ValueError, match="batch"):
        nominations.freeze(tmp_path, xml, [journal("a", [0]).path], out, 1, library_batch=width)
    assert not out.exists()


@pytest.mark.parametrize("fault", ["width", "drop", "foreign", "zero", "reverse", "duplicate", "missing"])
def test_neighbor_lists_validate_the_actual_expansion(fixture, tmp_path, fault):
    xml, select, journal, out = fixture
    nominations.freeze(tmp_path, xml, [journal("a", [0, 2]).path], out, 2, library_batch=2)
    data = compare.read(out)
    if fault == "width":
        data["library_batch"] = 4
    if fault == "drop":
        data["ids"] = [0, 2]
    if fault == "foreign":
        data["ids"] = [0, 1, 2]
    if fault == "zero":
        data["target_ids"] = []
    if fault == "reverse":
        data["target_ids"].reverse()
    if fault == "duplicate":
        data["target_ids"] = [2, 2, 0]
    if fault == "missing":
        del data["library_batch"]
    data["ids_sha256"] = score.selection_digest(data["ids"])
    save(out, data)
    with pytest.raises(ValueError, match="batch"):
        score.witness_selection(tmp_path, out, xml, select)


def test_neighbors_respect_screen_limits_and_do_not_reintroduce_excluded_ids(fixture, tmp_path, monkeypatch):
    xml, _, journal, out = fixture
    excluded = tmp_path / "excluded.json"
    nominations.freeze(tmp_path, xml, [journal("a", [3]).path], excluded, 1)
    source = journal("b", [2]).path
    with pytest.raises(ValueError, match="excluded"):
        nominations.freeze(tmp_path, xml, [source], out, 1, exclude=[excluded], library_batch=2)
    assert not out.exists()
    both = journal("c", [0, 2]).path
    monkeypatch.setitem(nominations.SIZES, "screen", 2)
    with pytest.raises(ValueError, match="limit"):
        nominations.freeze(tmp_path, xml, [both], out, 2, library_batch=2)
    assert not out.exists()


@pytest.mark.parametrize(
    ("failed", "targets", "workers", "width"),
    [
        ([2], [2, 3], 1, 2),
        ([0], [0], 1, 1),
        ([0, 2], [2, 3, 0], 1, 2),
        ([0, 2, 3], [2, 3, 0], 1, 2),
    ],
)
def test_worker_count_preserves_original_batches_even_with_short_tail(
    fixture,
    tmp_path,
    monkeypatch,
    failed,
    targets,
    workers,
    width,
):
    from types import SimpleNamespace

    xml, select, journal, out = fixture
    nominations.freeze(tmp_path, xml, [journal("a", failed).path], out, 4, library_batch=2)
    identity, _ = select(tmp_path, "full", False)
    save(tmp_path / "run.json", identity | {"status": "completed"})
    save(tmp_path / "checkpoints.json", [{"file": "one"}])
    policy = tmp_path / "eval" / "one" / "policy.onnx"
    policy.parent.mkdir(parents=True)
    policy.write_bytes(b"policy")
    monkeypatch.setattr(score, "policy_for", lambda *_: policy)
    calls = []

    def simulate(onnx, xml, pending, store, actual, split, profiles, batch, *, prepared, **kwargs):
        data, bounds = prepared
        assert [b[0] for b in sorted(bounds, key=lambda b: b[1] - b[2])] == targets
        assert batch == 2 and actual == workers
        effective = min(batch, (len(bounds) + actual - 1) // actual)
        assert effective == width
        calls.append(actual)
        pending.mkdir()
        result = data | {
            "policy_sha256": sha(onnx),
            "xml_sha256": sha(xml),
            "batch": effective,
            "profiles": {"nominal": {"failed": 1}},
        }
        save(pending / "summary.json", result)
        return result

    monkeypatch.setattr(score, "evaluate", simulate)
    args = SimpleNamespace(
        run=tmp_path,
        store=tmp_path,
        select=None,
        stage="witness",
        failures_from=out,
        xml=xml,
        workers=9,
        batch=96,
        selection=select,
    )
    with pytest.raises(ValueError, match="batch"):
        score.score_run(args)
    args.batch = 2
    score.score_run(args)
    score.score_run(args)
    assert calls == [workers]
    path = policy.parent / "witness" / "summary.json"
    save(path, compare.read(path) | {"batch": width + 1})
    with pytest.raises(ValueError, match="batch"):
        score.score_run(args)
