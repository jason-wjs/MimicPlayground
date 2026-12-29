"""Check the nine-way counts directly against the individual rollout steps."""

import copy
import json
from types import SimpleNamespace

import pytest

from mimicplayground import failure_overlap as overlap
from mimicplayground import failure_timing as timing
from mimicplayground import shared_failures as shared
from mimicplayground.catalog import FULL


@pytest.fixture
def panel(monkeypatch):
    # Motions 0 to 7 cover all method combinations at the two-of-three threshold.
    lengths = [49, 50, 99, 100, 101, 250, 500, 2001]
    motions = [{"resampled_frames": n + 1, "path": "/private"} for n in lengths]
    monkeypatch.setattr(timing, "SOURCES", {"bones_seed": (len(lengths), sum(lengths))})
    trials = []
    for method in range(3):
        for seed in range(3):
            rows = {}
            for i, length in enumerate(lengths):
                votes = (2 if i & (1 << method) else 0) + ((method + i) % 2)
                fall = (seed + i) % 3 < votes
                step = min(length, (50, 100, 101)[seed]) if fall else length
                rows[i] = {"nominal": {"steps": step, "failed": fall}}
            totals = {k: sum(row["nominal"][k] for row in rows.values()) for k in ("steps", "failed")}
            meta = {
                "protocol": FULL.protocol,
                "split": "full",
                "scope": FULL.scope,
                "count": len(lengths),
                "init": "p_init",
                "policy_sha256": str(len(trials) + 1) * 64,
                "fixture_sha256": timing.full.FIXTURE_SHA,
                "xml_sha256": "a" * 64,
                "mujoco": "test",
                "ort": "test",
                "profiles": {"nominal": totals},
            }
            if seed == 2:
                rows = dict(reversed(rows.items()))
            trials.append((meta, copy.deepcopy(motions), rows))
    monkeypatch.setattr(timing, "evidence", lambda store, k: trials[k])
    cohorts = [overlap.collect(None, range(i, i + 3)) for i in (0, 3, 6)]
    records = [timing.collect(None, i) for i in range(9)]
    return trials, cohorts, records


def test_joint_population_recovers_each_three_way_count_at_every_horizon(panel):
    trials, cohorts, records = panel
    data = shared.collect(None, range(9), cohorts)
    assert "/private" not in json.dumps(data)
    cells = shared.checked(data, cohorts, records)["bones_seed"]
    assert cells["full"][1] == [1] * 8
    for horizon, counts in zip(timing.HORIZONS, cells["windows"], strict=True):
        for threshold, hist in enumerate(counts, 1):
            expected = [0] * 8
            for i, motion in enumerate(trials[0][1]):
                if motion["resampled_frames"] - 1 < horizon:
                    continue
                mask = 0
                for m in range(3):
                    outcomes = [rows[i]["nominal"] for _, _, rows in trials[3 * m : 3 * m + 3]]
                    if sum(r["failed"] and r["steps"] <= horizon for r in outcomes) >= threshold:
                        mask |= 1 << m
                expected[mask] += 1
            assert hist == expected


@pytest.mark.parametrize(
    "issue",
    ["duplicate", "extra", "type", "count", "interval", "projection", "environment", "missing", "order"],
)
def test_every_joint_source_projects_back_to_the_approved_within_method_histograms(panel, issue):
    _, cohorts, records = panel
    data = shared.collect(None, range(9), cohorts)
    rows = data["sources"]["bones_seed"]
    if issue == "duplicate":
        rows.append(rows[-1])
    elif issue == "extra":
        data["ids"] = [4]
    elif issue == "type":
        rows[0][-1] = True
    elif issue == "count":
        rows[0][-1] += 1
    elif issue == "interval":
        rows[0][1] = 6
    elif issue == "projection":
        rows[-1][3] = -1 if rows[-1][3] != -1 else 0
    elif issue == "environment":
        records[-1]["mujoco"] = "changed"
    elif issue == "missing":
        cohorts.pop()
    elif issue == "order":
        data["policies"].reverse()
    with pytest.raises(ValueError):
        shared.checked(data, cohorts, records)


def test_missing_or_duplicate_replays_or_different_schedules_cannot_be_combined(panel):
    trials, cohorts, _ = panel
    for paths in (range(8), [*range(6), 0, 1, 2], list(reversed(range(9)))):
        with pytest.raises(ValueError):
            shared.collect(None, paths, cohorts)
    shifted = trials[-1][1]
    shifted[0], shifted[1] = shifted[1], shifted[0]
    with pytest.raises(ValueError):
        shared.collect(None, range(9), cohorts)


def test_swapping_lengths_inside_a_duration_band_is_detected_despite_equal_margins(panel):
    trials, cohorts, _ = panel
    _, motions, rows = trials[6]
    assert all(not rows[i]["nominal"]["failed"] for i in (1, 2))
    motions[1], motions[2] = motions[2], motions[1]
    rows[1], rows[2] = rows[2], rows[1]
    with pytest.raises(ValueError, match="reference"):
        shared.collect(None, range(9), cohorts)
    with pytest.raises(ValueError, match="duration"):
        overlap.collect(None, [6, 7, 8])


def test_public_duration_margins_must_agree_between_methods(panel):
    trials, cohorts, records = panel
    data = shared.collect(None, range(9), cohorts)
    for i in (6, 7, 8):
        meta, motions, rows = trials[i]
        for j, delta in ((2, -1), (7, 1)):
            motions[j]["resampled_frames"] += delta
            if not rows[j]["nominal"]["failed"]:
                rows[j]["nominal"]["steps"] += delta
                meta["profiles"]["nominal"]["steps"] += delta
        records[i] = timing.collect(None, i)
    assert overlap.collect(None, [6, 7, 8]) == cohorts[-1]
    with pytest.raises(ValueError, match="schedule"):
        shared.checked(data, cohorts, records)


def test_attachment_requires_all_formal_official_policies_and_all_three_seed_tables(panel, tmp_path):
    _, cohorts, records = panel

    def write(i, doc):
        p = tmp_path / f"{i}.json"
        p.write_text(json.dumps(doc))
        return p

    runs = [
        {
            "method": ("xmimic", "mimicnow", "partymimic")[i // 3],
            "recipe": "official",
            "seed": i % 3 + 1,
            "policy_sha256": r["policy_sha256"],
            "nominal_trace": [
                {"full_nominal": True, "failure_floor": timing.checked(r)["nominal"]["bones_seed"]["failed"]}
            ],
        }
        for i, r in enumerate(records)
    ]
    groups = [write(i, c) for i, c in enumerate(cohorts)]
    inputs = [write(i + 3, r) for i, r in enumerate(records)]
    path = tmp_path / "all.json"
    opts = SimpleNamespace(replays=range(9), overlaps=groups, out=path, store=None)
    shared.publish(opts)
    with pytest.raises(FileExistsError):
        shared.publish(opts)

    def attach(paths, policies):
        source = {FULL.scope: {**records[0], "runs": policies}}
        rows = [{k: r[k] for k in ("method", "seed", "recipe")} for r in policies]
        timing.attach(paths, {FULL.scope: {"runs": rows}}, source, {})
        return rows

    files = [path, *reversed(groups), *reversed(inputs)]
    rows = attach(files, runs)
    assert rows[0]["shared_failures"]["bones_seed"]["full"][1] == [1] * 8
    assert all("shared_failures" not in r for r in rows[1:])
    assert records[0]["policy_sha256"] not in json.dumps(rows)
    for missing in (files[:-1], files[:1] + files[2:], [path, *files]):
        with pytest.raises(ValueError):
            attach(missing, runs)
    for field, value in (("method", "xmimic"), ("recipe", "budget30"), ("method", "other")):
        policies = [r | {field: value} if i >= 6 else r for i, r in enumerate(runs)]
        with pytest.raises(ValueError):
            attach(files, policies)
