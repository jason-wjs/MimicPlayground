"""Only identical motion IDs in the fixed BONES block can be paired across libraries."""

import json
import sys
from copy import deepcopy
from dataclasses import replace

import pytest

from mimicplayground import cli, conditions, dashboard, data, full, library_pairs
from mimicplayground.catalog import BONES, FULL
from mimicplayground.nominations import selection_digest
from mimicplayground.sim import PROFILES


@pytest.fixture
def evidence(monkeypatch):
    a, b = replace(BONES, clips=4, frames=40), replace(FULL, clips=7, frames=70)
    monkeypatch.setattr(library_pairs, "BONES", a)
    monkeypatch.setattr(library_pairs, "FULL", b)
    monkeypatch.setattr(full, "SUBSETS", {"motion_decode": (2, 20, ""), "100style": (1, 10, "")})
    ranked, raw = {}, {}
    for j, dataset in enumerate((a, b)):
        scope, n = dataset.scope, dataset.clips
        run = "xm-" + scope
        source = {
            "upstream": "e" * 40,
            "adapter_sha256": "ab"[j] * 64,
            "checkpoint_sha256": "cd"[j] * 64,
            "policy_sha256": "ef"[j] * 64,
            "full_loader_sha256": "f" * 64 if j else None,
        }
        identity = {
            "protocol": dataset.protocol,
            "scope": scope,
            "revision": dataset.revision if j else "local-v003",
            "states": full.STATES_SHA if j else full.PREFIX_STATES_SHA,
            "fixture_sha256": full.FIXTURE_SHA if j else full.PREFIX_FIXTURE_SHA,
            "init": "p_init",
            "xml_sha256": "3" * 64,
            "mujoco": "3.7.0",
            "ort": "1.32.0",
        }
        manifest = identity | {
            "clips": n,
            "frames": dataset.frames,
            "recipe": "official",
            "index_sha256": full.INDEX_SHA if j else data.INDEX_SHA,
            "ordered_names_sha256": full.NAMES_SHA if j else data.NAMES_SHA,
            "rules_sha256": "1" * 64,
            "budget_s": 1800,
            "gpu": "H100",
            "memory_mib": 81559,
            "driver": "driver",
            "runs": {run: source},
        }
        summary = identity | {
            "policy_sha256": source["policy_sha256"],
            "split": "full",
            "ids_sha256": selection_digest(range(n)),
            "profiles": {},
            "count": n,
        }
        if j:
            summary.update(index_sha256=full.INDEX_SHA, names_sha256=full.NAMES_SHA)
        row = {
            "run": run,
            "method": "xmimic",
            "recipe": "official",
            "seconds": 60 + 100 * j,
            "seed": 1,
            "count": n,
        }
        samples = {i: {} for i in reversed(range(n))}
        for p, bad in zip(PROFILES, ({3, 4, 6}, {0, 1, 2, 3}, set()) if j else ({0}, {1}, {2}), strict=True):
            prefix = "" if p == "nominal" else p + "_"
            for i, sample in samples.items():
                sample[p] = {
                    "mpjpe_mm": 10 + i + j * (1, -2, -1, 2, 20, 30, 40)[i],
                    "root_xy_cm": 0.5 * i + j,
                    "failed": i in bad,
                }
            avg = sum(s[p]["mpjpe_mm"] for s in samples.values()) / n
            summary["profiles"][p] = {"failed": len(bad), "mpjpe_mm": avg}
            row[prefix + "failed"], row[prefix + "mpjpe_mm"] = len(bad), avg
        raw[scope] = summary, samples
        ranked[scope, "xmimic", "official", 1] = manifest, row
    monkeypatch.setattr(conditions, "replay", raw.__getitem__)
    return ranked, raw


def collect(ranked):
    return library_pairs.collect(ranked, "xmimic", "official", 1, [BONES.scope, FULL.scope])


def test_command_requires_two_complete_reports_and_never_overwrites(evidence, tmp_path, monkeypatch, capsys):
    snapshots, raw = evidence

    def load(path, *, ranked):
        scope = path.name
        key = (scope, "xmimic", "official", 1)
        ranked[key] = snapshots[key]
        return {"scope": scope, "recipe": "official"}

    path = tmp_path / "g1_library_pairs_v1" / "pair.json"
    monkeypatch.setattr(dashboard, "load_group", load)
    monkeypatch.setattr(conditions, "replay", lambda folder: raw[folder.name])
    args = [
        "mplay",
        "library-pair",
        BONES.scope,
        FULL.scope,
        "--bones",
        BONES.scope,
        "--full",
        FULL.scope,
        "--method",
        "xmimic",
        "--seed",
        "1",
        "--out",
        str(path),
    ]
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    saved = path.read_bytes()
    assert json.loads(saved) == json.loads(capsys.readouterr().out)
    assert not any(x in saved for x in (b"clip_ids", b"source_motion", b"checkpoint_sha256"))
    (tmp_path / "official_g1_v1").mkdir()
    (tmp_path / "official_g1_v1/comparison.json").touch()
    assert dashboard.release_inputs(tmp_path)["library_pairs"] == [path]
    with pytest.raises(FileExistsError):
        cli.main()
    args[5], args[7] = args[7], args[5]
    with pytest.raises(ValueError, match="Supply BONES"):
        cli.main()
    assert path.read_bytes() == saved


def test_prefix_pair_uses_common_successes_and_accounts_for_all_other_motions(evidence, tmp_path):
    ranked, _ = evidence
    result = collect(ranked)
    assert result["diagnostic_only"] is True
    nominal, delay, dr = (result["profiles"][p] for p in PROFILES)
    assert nominal["common"] == 2 and nominal["lost"] == nominal["recovered"] == 1
    assert nominal["mpjpe_mm"] == [11.5, 10]
    assert nominal["better"] == 2 and nominal["median_delta_mm"] == -1.5
    assert delay["common"] == 0 and delay["mpjpe_mm"] == [None, None]
    assert dr["recovered"] == 1 and dr["common"] == 3
    blocks = result["by_subset"]["nominal"]
    assert [s["failed"] for s in blocks.values()] == [1, 1, 1]
    assert blocks["motion_decode"] == {"clips": 2, "failed": 1, "mpjpe_mm": 39.5}
    assert blocks["100style"] == {"clips": 1, "failed": 1, "mpjpe_mm": 56}
    path = tmp_path / "pair.json"
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Duplicate"):
        library_pairs.attach([path, path], deepcopy(ranked))
    library_pairs.attach([path], ranked)
    for _, row in ranked.values():
        view = row["library_pair"]
        assert view["profiles"] == result["profiles"] and view["clips"] == 4
        assert view["seconds"] == [60, 160] and view["different_code"] is True
        assert "sha256" not in str(view)


@pytest.mark.parametrize(
    "key", ["revision", "states", "fixture_sha256", "index_sha256", "ordered_names_sha256"]
)
def test_both_libraries_must_match_the_validated_prefix(evidence, key):
    ranked, _ = evidence
    for manifest, _ in ranked.values():
        manifest[key] = "0" * 64
    with pytest.raises(ValueError, match="library"):
        collect(ranked)


@pytest.mark.parametrize("key", ["xml_sha256", "mujoco", "driver", "rules_sha256", "upstream", "gpu", "ort"])
def test_different_backends_or_trainers_cannot_be_paired(evidence, key):
    ranked, _ = evidence
    m, row = ranked[FULL.scope, "xmimic", "official", 1]
    (m if key in m else m["runs"][row["run"]])[key] = "0" * 40
    with pytest.raises(ValueError):
        collect(ranked)


def test_matching_is_bound_to_the_two_policies_and_adapters_only(evidence):
    ranked, _ = evidence
    pair = collect(ranked)
    m, row = ranked[FULL.scope, "xmimic", "official", 1]
    m["runs"]["more"] = {}
    library_pairs.checked(pair, ranked)
    m["runs"][row["run"]]["adapter_sha256"] = "7" * 64
    with pytest.raises(ValueError, match="policies"):
        library_pairs.checked(pair, ranked)


@pytest.mark.parametrize("key", ["ids_sha256", "names_sha256", "index_sha256", "policy_sha256", "init"])
def test_rejects_replay_substitution(evidence, key):
    ranked, raw = evidence
    raw[FULL.scope][0][key] = "9" * 64
    with pytest.raises(ValueError):
        collect(ranked)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("profiles", "lost", 0),
        ("profiles", "source", "private"),
        ("by_subset", "failed", 0),
        ("by_subset", "clips", 3),
        ("by_subset", "mpjpe_mm", float("nan")),
        ("by_subset", "mpjpe_mm", 38.5),
        ("by_subset", "clip_ids", []),
        ("root", "diagnostic_only", 1),
        ("root", "seed", True),
        ("root", "seed", 0),
        ("root", "recipe", "budget30"),
        ("root", "ids", []),
    ],
)
def test_release_rejects_inconsistent_coverage_and_leaks(evidence, section, key, value):
    ranked, _ = evidence
    pair = collect(ranked)
    target = pair if section == "root" else pair[section]["nominal"]
    if section == "by_subset":
        target = target["motion_decode"]
    target[key] = value
    with pytest.raises(ValueError):
        library_pairs.checked(pair, ranked)
