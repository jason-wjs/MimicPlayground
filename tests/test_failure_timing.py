import copy
import json
from types import SimpleNamespace

import pytest

from mimicplayground import failure_timing as timing
from mimicplayground.catalog import FULL
from mimicplayground.sim import PROFILES


@pytest.fixture
def replays(monkeypatch):
    # The last clip fails early despite having a long reference.
    cases = [
        (49, 49, False),
        (50, 50, True),
        (99, 51, True),
        (100, 100, True),
        (101, 101, True),
        (250, 250, False),
        (2001, 1, True),
    ]
    motions = [{"resampled_frames": n + 1, "path": "/secret"} for n, _, _ in cases]
    rows = {i: {"nominal": {"steps": k, "failed": failed}} for i, (_, k, failed) in enumerate(cases)}
    meta = {
        "protocol": FULL.protocol,
        "split": "full",
        "scope": FULL.scope,
        "count": 7,
        "init": "p_init",
        "policy_sha256": "d" * 64,
        "fixture_sha256": timing.full.FIXTURE_SHA,
        "xml_sha256": "a" * 64,
        "mujoco": "test",
        "ort": "test",
        "profiles": {"nominal": {"failed": 5, "steps": 602}},
    }
    monkeypatch.setattr(timing, "SOURCES", {"bones_seed": (7, 2650)})
    monkeypatch.setattr(timing, "evidence", lambda *_: (meta, motions, rows))
    return meta, motions, rows


def test_eligible_uses_scheduled_length_and_counts_a_failure_on_the_boundary(replays):
    data = timing.collect(None, None)
    assert "/secret" not in json.dumps(data)
    result = timing.checked(data)["nominal"]["bones_seed"]
    assert (result["clips"], result["steps"], result["failed"]) == (7, 602, 5)
    assert result["windows"] == [[6, 2], [4, 2], [2, 1], [1, 1], [1, 1], [1, 1]]
    # The 50-step and 99-step references cannot have a late failure after step 100.
    assert result["later"] == [3, 1, 0, 0, 0, 0]
    assert result["failed_per_hour"] == pytest.approx(50 * 3600 * 5 / 602)


def test_zero_eligible_and_zero_failures_are_distinct(replays):
    meta, motions, rows = replays
    motions[-1]["resampled_frames"] = 501
    rows[6]["nominal"] = {"steps": 500, "failed": False}
    meta["profiles"]["nominal"].update(steps=1101, failed=4)
    timing.SOURCES["bones_seed"] = (7, 1149)
    result = timing.checked(timing.collect(None, None))["nominal"]["bones_seed"]
    assert result["windows"][-3:] == [[1, 0], [0, 0], [0, 0]]
    assert result["later"][-3:] == [0, 0, 0]


@pytest.fixture
def seeds(replays, monkeypatch):
    from mimicplayground import failure_overlap as overlap

    examples = []
    for i in range(3):
        meta, motions, rows = copy.deepcopy(replays)
        meta["policy_sha256"] = str(i + 1) * 64
        if i == 1:
            # This seed recovers four failures. The 100-step failure persists.
            for j in (1, 2, 4, 6):
                rows[j]["nominal"] = {"steps": motions[j]["resampled_frames"] - 1, "failed": False}
        if i == 2:
            rows[6]["nominal"] = {"steps": 51, "failed": True}
            rows[4]["nominal"] = {"steps": 101, "failed": False}
        meta["profiles"]["nominal"] = {
            k: sum(r["nominal"][k] for r in rows.values()) for k in ("steps", "failed")
        }
        examples.append((meta, motions, dict(reversed(rows.items())) if i == 1 else rows))
    monkeypatch.setattr(timing, "evidence", lambda store, k: examples[k])
    reports = [timing.collect(None, i) for i in range(3)]
    joint = overlap.collect(None, [0, 1, 2])
    return joint, reports, examples


def test_failure_overlap_tracks_motion_ids_and_the_planned_horizon(seeds):
    from mimicplayground import failure_overlap as overlap

    joint, reports, examples = seeds
    assert "/secret" not in json.dumps(joint)
    result = overlap.checked(joint, reports)["nominal"]["bones_seed"]
    assert result["full"] == [2, 1, 3, 1]
    assert result["windows"][0] == [4, 1, 1, 0]
    assert result["windows"][1] == [2, 0, 1, 1]
    for index, h in enumerate(timing.HORIZONS):
        expected = [0] * 4
        for i, m in enumerate(examples[0][1]):
            if m["resampled_frames"] - 1 >= h:
                n = sum(r[i]["nominal"]["failed"] and r[i]["nominal"]["steps"] <= h for _, _, r in examples)
                expected[n] += 1
        assert result["windows"][index] == expected


def test_stress_overlap_and_zero_eligible(seeds):
    from mimicplayground import failure_overlap as overlap

    _, _, examples = seeds
    for j, (meta, motions, rows) in enumerate(examples):
        motions[6]["resampled_frames"] = 501
        rows[6]["nominal"] = {"steps": 500, "failed": False}
        sums = {k: sum(r["nominal"][k] for r in rows.values()) for k in ("steps", "failed")}
        meta["profiles"] = {p: sums for p in PROFILES}
        for r in rows.values():
            r.update({p: r["nominal"].copy() for p in PROFILES})
    timing.SOURCES["bones_seed"] = (7, 1149)
    reports = [timing.collect(None, i) for i in range(3)]
    joint = overlap.collect(None, [0, 1, 2])
    result = overlap.checked(joint, reports)
    assert result["dr"] == result["delay20"] == result["nominal"]
    assert result["dr"]["bones_seed"]["windows"][-1] == [0] * 4


@pytest.mark.parametrize(
    "bad",
    [
        "extra",
        "duplicate",
        "zero",
        "type",
        "too_long",
        "wrong_count",
        "missing",
        "wrong_seed",
        "occurrence",
        "condition",
        "schedule",
        "implementation",
        "fields",
    ],
)
def test_failure_overlap_must_reproduce_every_seed_and_failure_interval(seeds, bad):
    from mimicplayground import failure_overlap as overlap

    joint, reports, _ = seeds
    rows = joint["profiles"]["nominal"]["bones_seed"]
    if bad == "extra":
        joint["private"] = [1]
    elif bad == "duplicate":
        rows.insert(0, rows[0])
    elif bad == "zero":
        rows[0][-1] = 0
    elif bad == "type":
        rows[0][-1] = True
    elif bad == "too_long":
        rows[0][1] = 2
    elif bad == "wrong_count":
        rows[1][-1] += 1
    elif bad == "missing":
        rows.pop()
    elif bad == "wrong_seed":
        reports.reverse()
    elif bad == "occurrence":
        row = next(r for r in rows if r[0] == 6)
        row[1] = 1
    elif bad == "condition":
        joint["profiles"]["dr"] = joint["profiles"]["nominal"]
    elif bad == "schedule":
        reports[1]["profiles"]["nominal"]["bones_seed"][1]["planned"] += 1
    elif bad == "implementation":
        reports[2]["ort"] = "other"
    else:
        rows[0].append(0)
    with pytest.raises(ValueError):
        overlap.checked(joint, reports)


def test_duplicate_export_or_changed_environment_invalidates_overlap(seeds):
    from mimicplayground import failure_overlap as overlap

    _, _, examples = seeds
    for selected in ([0, 1], [0, 1, 2, 2], [0, 0, 1]):
        with pytest.raises(ValueError):
            overlap.collect(None, selected)
    examples[1][0]["mujoco"] = "changed"
    with pytest.raises(ValueError):
        overlap.collect(None, [0, 1, 2])


def test_overlap_import_binds_the_three_formal_saves_even_if_sorted_first(seeds, tmp_path):
    from mimicplayground import failure_overlap as overlap

    joint, records, _ = seeds
    dest = tmp_path / "group.json"
    inputs = SimpleNamespace(store=None, replays=[0, 1, 2], out=dest)
    overlap.publish(inputs)
    assert json.loads(dest.read_text()) == joint
    with pytest.raises(FileExistsError):
        overlap.publish(inputs)
    paths = [dest]
    runs = []
    for seed, r in enumerate(records, 1):
        path = tmp_path / f"single-{seed}.json"
        path.write_text(json.dumps(r))
        paths.append(path)
        runs.append(
            {
                "seed": seed,
                "method": "example",
                "recipe": "official",
                "policy_sha256": r["policy_sha256"],
                "nominal_trace": [
                    {
                        "full_nominal": True,
                        "failure_floor": timing.checked(r)["nominal"]["bones_seed"]["failed"],
                    }
                ],
            }
        )

    def attach(files, policies):
        data = {FULL.scope: {"runs": copy.deepcopy(policies)}}
        source = {FULL.scope: {**records[0], "runs": policies}}
        timing.attach(files, data, source, None)
        return data[FULL.scope]["runs"]

    a, b, c = attach(paths, runs)
    assert a["failure_overlap"]["nominal"]["bones_seed"]["full"] == [2, 1, 3, 1]
    assert all("failure_overlap" not in r for r in (b, c))
    for subset in (paths[:-1], [*paths, dest]):
        with pytest.raises(ValueError):
            attach(subset, runs)
    for change in ({"method": "other"}, {"recipe": "budget30"}, {"seed": 0}, {"seed": 1}):
        with pytest.raises(ValueError):
            attach(paths, [*runs[:2], runs[2] | change])


@pytest.mark.parametrize(
    "field,value",
    [
        ("split", "dev"),
        ("scope", "subset"),
        ("count", 8),
        ("init", "other"),
        ("policy_sha256", "private"),
        ("fixture_sha256", "b" * 64),
    ],
)
def test_only_complete_standard_replays(replays, field, value):
    replays[0][field] = value
    with pytest.raises(ValueError):
        timing.collect(None, None)


def test_refuse_mismatched_outcomes(replays):
    replays[0]["profiles"]["nominal"]["failed"] -= 1
    with pytest.raises(ValueError):
        timing.collect(None, None)


def test_all_profiles_share_the_same_scheduled_denominators(replays):
    meta, _, rows = replays
    for p in PROFILES[1:]:
        meta["profiles"][p] = meta["profiles"]["nominal"]
        for v in rows.values():
            v[p] = v["nominal"]
    data = timing.collect(None, None)
    assert set(timing.checked(data)) == set(PROFILES)
    data["profiles"]["dr"]["bones_seed"][1]["planned"] += 1
    data["profiles"]["dr"]["bones_seed"][2]["planned"] -= 1
    with pytest.raises(ValueError):
        timing.checked(data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("clips", True),
        ("planned", 51),
        ("steps", -1),
        ("falls", [2, 0]),
        ("falls", [0, 0, 1]),
        ("falls", [0, True]),
        ("ids", [3]),
    ],
)
def test_reject_impossible_bins_and_unexpected_fields(replays, field, value):
    data = timing.collect(None, None)
    data["profiles"]["nominal"]["bones_seed"][1][field] = value
    with pytest.raises(ValueError):
        timing.checked(data)


def test_publication_and_attachment_require_the_same_full_nominal_policy(replays, tmp_path):
    path = tmp_path / "timing.json"
    opts = SimpleNamespace(store=None, replay=None, out=path)
    timing.publish(opts)
    with pytest.raises(FileExistsError):
        timing.publish(opts)
    record = json.loads(path.read_bytes())
    policy = {
        "policy_sha256": record["policy_sha256"],
        "method": "example",
        "seed": 1,
        "recipe": "official",
        "nominal_trace": [{"full_nominal": True, "failure_floor": 5}],
    }
    source = {**replays[0], "runs": [policy]}
    row = {k: policy[k] for k in ("method", "recipe", "seed")}
    dataset = {FULL.scope: {"runs": [row]}}
    snapshots = {FULL.scope: source}
    for edit in ({"ort": "other"}, {"xml_sha256": "0" * 64}, {"policy_sha256": "0" * 64}):
        path.write_text(json.dumps(record | edit))
        with pytest.raises(ValueError):
            timing.attach([path], copy.deepcopy(dataset), snapshots, {})
    path.write_text(json.dumps(record))
    for error in ({"failure_floor": 4}, {"full_nominal": False}):
        bad = copy.deepcopy(snapshots)
        bad[FULL.scope]["runs"][0]["nominal_trace"][0].update(error)
        with pytest.raises(ValueError):
            timing.attach([path], copy.deepcopy(dataset), bad, {})
    with pytest.raises(ValueError):
        timing.attach([path, path], copy.deepcopy(dataset), snapshots, {})
    timing.attach([path], dataset, snapshots, {})
    assert row["failure_timing"]["nominal"]["bones_seed"]["failed"] == 5
    assert record["policy_sha256"] not in json.dumps(dataset)


def test_disagreement_with_ranked_totals_or_source_breakdown(replays, tmp_path):
    meta, _, _ = replays
    path = tmp_path / "timing.json"
    path.write_text(json.dumps(timing.collect(None, None)))
    row = {"method": "example", "recipe": "official", "seed": 1}
    source = row | {
        "policy_sha256": meta["policy_sha256"],
        "nominal_trace": [{"failure_floor": 5, "full_nominal": True}],
    }
    sources = {FULL.scope: meta | {"runs": [source]}}
    ranked = {(FULL.scope, "example", "official", 1): ({}, {})}
    with pytest.raises(ValueError, match="policy differs"):
        timing.attach([path], {FULL.scope: {"runs": [row]}}, sources, ranked)
    row["matched_full"] = {"nominal": {"failed": 4}}
    with pytest.raises(ValueError, match="ranked failure"):
        timing.attach([path], {FULL.scope: {"runs": [row]}}, sources, ranked)
    row["matched_full"]["nominal"]["failed"] = 5
    block = {"failed": 4}
    point = next(iter(ranked.values()))[1]
    point["library_pair"] = {"by_subset": {"nominal": {"bones_seed": block}}}
    with pytest.raises(ValueError, match="library comparison"):
        timing.attach([path], {FULL.scope: {"runs": [row]}}, sources, ranked)
    block["failed"] = 5
    timing.attach([path], {FULL.scope: {"runs": [row]}}, sources, ranked)
    assert "failure_timing" in row


def test_bin_reduction_matches_direct_step_comparison_at_every_boundary(replays):
    meta, motions, rows = replays
    lengths = [t + d for t in timing.HORIZONS for d in (-1, 0, 1)]
    motions.clear()
    rows.clear()
    cases = []
    for n in lengths:
        for step in [1, *lengths]:
            if step <= n:
                cases.append((n, step, True))
        cases.append((n, n, False))
    for i, (n, k, failed) in enumerate(cases):
        motions.append({"resampled_frames": n + 1})
        rows[i] = {"nominal": {"steps": k, "failed": failed}}
    timing.SOURCES["bones_seed"] = (len(cases), sum(n for n, _, _ in cases))
    meta["count"] = len(cases)
    meta["profiles"]["nominal"] = {
        "failed": sum(f for _, _, f in cases),
        "steps": sum(k for _, k, _ in cases),
    }
    bins = timing.checked(timing.collect(None, None))["nominal"]["bones_seed"]
    for t, window, later in zip(timing.HORIZONS, bins["windows"], bins["later"], strict=True):
        eligible = [(k, f) for n, k, f in cases if n >= t]
        assert window == [len(eligible), sum(f and k <= t for k, f in eligible)]
        assert later == sum(f and k > t for k, f in eligible)
        assert bins["failed"] - window[1] - later == sum(f for n, k, f in cases if n < t)
