"""Account for every Motion Decode clip, including the ones ineligible for pairing."""

import json

import numpy as np
import pytest

from mimicplayground import start_population as pop


def trial(length, step):
    return {
        "nominal": {
            "failed": step is not None,
            "steps": step or length,
            "progress": (step or length) / length,
        }
    }


@pytest.fixture
def inputs():
    # The second clip is too short, despite sharing a source with the discovery list.
    specs = [
        ("discover", 110, 0.5, 0.00, 25),
        ("discover", 70, 0.5, 0.00, 50),
        ("discover", 160, 0.8, 0.01, 102),
        ("x", 110, 0.54, 0.05, 50),
        ("x", 110, 0.52, 0.03, 100),
        ("y", 110, 0.55, 0.00, None),
        ("x", 110, 0.75, 0.00, None),
        ("z", 160, 0.85, 0.00, 101),
        ("u", 140, 0.52, 0.06, 25),
        ("v", 110, 0.79, 0.09, None),
        ("u", 110, 0.87, 0.14, 26),
        ("other", 120, 0.5, 0, 1),
    ]
    motions, starts, rows = [], np.zeros((len(specs), 76), dtype=np.float32), {}
    for i, (source, length, z, speed, step) in enumerate(specs):
        motions.append({"subset": "motion_decode", "source_sha256": source, "resampled_frames": length})
        starts[i, 2] = z
        starts[i, 14] = speed
        rows[i] = trial(length - 1, step)
    motions[-1]["subset"] = "100style"
    return motions, starts, {0}, rows


def test_all_groups_are_exhaustive_with_the_original_float32_bounds(inputs):
    groups = pop.census(*inputs)
    assert sum(r["full"]["clips"] for r in groups.values()) == 11
    assert groups["short"]["50"]["failed"] == 1 and groups["short"]["100"]["clips"] == 0
    assert groups["discovery"]["100"] == {"clips": 2, "failed": 1, "recordings": 1, "failed_recordings": 1}
    assert groups["slow_low"]["100"] == {"clips": 2, "failed": 2, "recordings": 1, "failed_recordings": 1}
    assert groups["slow_low"]["50"]["failed"] == 1
    assert groups["slow_other"]["full"]["clips"] == 1
    assert groups["slow_reference"]["100"]["clips"] == 2
    assert groups["slow_reference"]["100"]["failed"] == 0
    assert groups["slow_reference"]["full"]["failed"] == 1
    assert groups["faster_low"]["25"]["failed"] == 1
    assert groups["faster_reference"]["full"]["clips"] == 1
    assert groups["faster_other"]["25"]["failed"] == 0
    assert groups["faster_other"]["50"]["failed"] == 1


@pytest.mark.parametrize("problem", ["shape", "speed", "missing", "id", "duration"])
def test_reject_damaged_reference_or_replay(inputs, problem):
    motions, starts, excluded, rows = inputs
    if problem == "shape":
        starts = starts[:-1]
    if problem == "speed":
        starts[0, 12] = np.nan
    if problem == "missing":
        del rows[1]
    if problem == "id":
        excluded.add(len(rows))
    if problem == "duration":
        rows[6]["nominal"]["steps"] -= 1
    with pytest.raises(ValueError):
        pop.census(motions, starts, excluded, rows)


def test_prefix_check_finds_changed_failures_even_when_the_counts_match(inputs):
    rows = inputs[-1]
    pairs = [(3, 6), (4, 7)]
    prefix = {3: trial(109, None), 4: trial(109, 37), 6: trial(109, None), 7: trial(109, None)}
    comparison = pop.compare_prefixes(pairs, prefix, rows)
    assert comparison["50"]["low"] == [[0, 1], [1, 0]]
    assert comparison["100"]["low"] == [[0, 1], [0, 1]]
    assert comparison["100"]["reference"] == [[2, 0], [0, 0]]
    with pytest.raises(ValueError):
        pop.compare_prefixes(pairs, prefix | {8: trial(109, None)}, rows)


@pytest.fixture
def evidence(inputs, tmp_path, monkeypatch):
    motions, starts, excluded, rows = inputs
    for i, clip in enumerate(motions):
        clip["start"] = len(starts) - i - 1
    np.save(tmp_path / "states.npy", starts[::-1])
    exclude, xml = tmp_path / "discovery", tmp_path / "robot"
    exclude.write_text(json.dumps({"ids": sorted(excluded)}))
    xml.write_text("g1")
    pairs = [(3, 6), (4, 7)]
    selection = {"exclusions_sha256": pop.sha(exclude), "ids_sha256": "paired", "split": "paired-starts"}
    monkeypatch.setattr(pop.start_probe, "prepare", lambda *a: (pairs, (selection, [])))
    shared = {
        **dict.fromkeys(pop.RUNTIME, "runtime"),
        "xml_sha256": pop.sha(xml),
        "policy_sha256": "same",
        "check_sha256": "checked",
        "profiles": {"nominal": {}},
    }
    prefix = shared | selection | {"workers": 1, "batch": 4}
    short = {i: rows[i] for i in (3, 4, 6)} | {7: trial(109, 101)}
    monkeypatch.setattr(pop.compare, "replay", lambda path: (prefix, short))
    whole = shared | {
        "scope": pop.full.SCOPE,
        "protocol": pop.full.PROTOCOL,
        "split": "full",
        "init": "p_init",
    }
    monkeypatch.setattr(pop.full_breakdown, "evidence", lambda *a: (whole, motions, rows))
    return (tmp_path, xml, exclude, "prefix", "full"), prefix, whole


def test_census_uses_real_offsets_and_only_exports_counts(evidence, inputs):
    args, _, meta = evidence
    report = pop.collect(*args)
    assert report["groups"] == pop.census(*inputs)
    assert report["prefix_vs_full"]["100"]["low"] == [[0, 0], [0, 2]]
    assert "source_sha256" not in json.dumps(report)
    assert "exclusions_sha256" not in json.dumps(report)
    meta["profiles"] = {key: {} for key in pop.PROFILES}
    assert pop.collect(*args) == report


@pytest.mark.parametrize(
    "change",
    [
        "split",
        "scope",
        "init",
        "policy_sha256",
        "check_sha256",
        *pop.RUNTIME,
        "profiles",
        "exclude",
        "xml",
        "pair_ids",
        "workers",
        "batch",
    ],
)
def test_reject_mismatched_prefix_population_and_runtime(evidence, change):
    args, brief, meta = evidence
    if change == "exclude":
        args[2].write_text('{"ids":[]}')
    elif change == "xml":
        args[1].write_text("other")
    elif change == "pair_ids":
        brief["ids_sha256"] = "other"
    elif change in ("workers", "batch"):
        brief[change] += 1
    elif change == "profiles":
        meta["profiles"] = {"nominal": {}, "dr": {}}
    else:
        meta[change] = "other"
    with pytest.raises(ValueError, match="Incompatible|Expected"):
        pop.collect(*args)
