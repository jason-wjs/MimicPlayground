import json
from copy import deepcopy
from pathlib import Path

import pytest

from mimicplayground.study_view import series

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/g1_studies_v1"


def sample():
    return json.loads((ROOT / "party-fp32-900-s0-cut600.json").read_text())


def view(data, tmp_path):
    path = tmp_path / "study.json"
    path.write_text(json.dumps(data))
    return series([path])


def test_duration_conserves_outcomes_and_excludes_private_metadata(tmp_path):
    data = sample()
    pair = data["pairs"][0]["prefixes"][0]
    pair["candidate"]["path"] = "private"
    pair["profiles"]["nominal"]["paired"]["baseline"]["names"] = ["private"]
    [row] = view(data, tmp_path)
    assert row["kind"] == "duration" and row["cut"] == 600
    assert row["layout"] == "stream-fp32"
    assert row["seed"] == 0 and row["title"] == "Full-323K"
    assert [r["update"] for r in row["points"]] == [2000, 4271]
    p = row["profiles"]["nominal"]
    assert p["common_success"] == 505 and p["recovered"] == 6
    assert [r["failed"] for r in p["rows"]] == [7, 1]
    assert p["rows"][0]["mpjpe_mm"] == pytest.approx(13.98087)
    assert [r["p95_mpjpe_mm"] for r in p["rows"]] == pytest.approx([25.405529, 23.781616])
    assert row["peaks"] == [78561]
    assert "private" not in json.dumps(row)
    assert "sha256" not in json.dumps(row)


def test_repeat_view_requires_the_same_budget_cut_and_three_seeds_in_one_report(tmp_path):
    data = sample()
    pair = data["pairs"][0]
    data["pairs"] = [deepcopy(pair) | {"seed": seed} for seed in range(4)]
    data["pairs"][2]["prefixes"][0]["baseline"]["update"] += 50
    first, *formal = view(data, tmp_path)
    assert "repeat" not in first
    assert len({row["repeat"] for row in formal}) == 1
    data["pairs"][-1]["prefixes"][0]["cut_s"] += 10
    assert all("repeat" not in row for row in view(data, tmp_path))
    data["pairs"][-1]["prefixes"][0]["cut_s"] -= 10
    files = []
    for n, pairs in enumerate((data["pairs"][:2], data["pairs"][2:])):
        path = tmp_path / f"private-{n}.json"
        path.write_text(json.dumps(data | {"pairs": pairs}))
        files.append(path)
    assert all("repeat" not in row for row in series(files))


def test_percentile_can_be_absent_from_both_runs_but_never_just_one(tmp_path):
    data = sample()
    pair = data["pairs"][0]["prefixes"][0]["profiles"]["nominal"]["paired"]
    del pair["baseline"]["p95_mpjpe_mm"]
    with pytest.raises(ValueError, match="P95"):
        view(data, tmp_path)
    del pair["candidate"]["p95_mpjpe_mm"]
    rows = view(data, tmp_path)[0]["profiles"]["nominal"]["rows"]
    assert all("p95_mpjpe_mm" not in r for r in rows)


@pytest.mark.parametrize("invalid", [None, -1, False, float("inf"), float("nan")])
def test_reject_invalid_percentile(tmp_path, invalid):
    data = sample()
    pair = data["pairs"][0]["prefixes"][0]["profiles"]["nominal"]["paired"]
    pair["candidate"]["p95_mpjpe_mm"] = invalid
    with pytest.raises(ValueError):
        view(data, tmp_path)


def layouts():
    d = sample()
    d["contrast"] = "joint_velocity_precision"
    del d["training_reference"]
    p = d["pairs"][0]
    stats, [last] = p.pop("metrics"), p.pop("prefixes")
    other = deepcopy(stats)
    other["gpu"]["peak_sampled_mib"] -= 11000
    stats["loader_peak_bytes"] = 67000 * 2**20
    other["loader_peak_bytes"] = 56000 * 2**20
    last.pop("cut_s")
    fixed = deepcopy(last)
    fixed["candidate"]["update"] = fixed["baseline"]["update"]
    fixed["candidate"]["checkpoint_s"] = 604.0
    last["baseline"]["update"] = 4177
    last["baseline"]["checkpoint_s"] = 875.0
    p.update(
        layouts={"stream-fp32": stats, "compact-qd": other},
        update=2000,
        sampled_mib_saved=11000,
        fixed_update=fixed,
        last_save=last,
    )
    return d


def test_precision_separates_fixed_update_and_clock_and_shows_measured_memory(tmp_path):
    a, b = view(layouts(), tmp_path)
    assert a["kind"] == "fixed_update" and b["kind"] == "last_save"
    assert a["peaks"] == b["peaks"] == [78561, 67561]
    assert b["loader_mib"] == [67000, 56000]
    assert [p["update"] for p in a["points"]] == [2000, 2000]
    assert [p["update"] for p in b["points"]] == [4177, 4271]


def test_empty_shared_success_allows_failure_counts_only(tmp_path):
    d = sample()
    d["pairs"][0]["prefixes"][0]["profiles"]["nominal"].update(paired={}, common_success=0, common_failed=506)
    p = view(d, tmp_path)[0]["profiles"]["nominal"]
    assert p["rows"] == [{"failed": 512}, {"failed": 506}]


def multi_update():
    data = layouts()
    base = data["pairs"][0]
    early = deepcopy(base["fixed_update"])
    for k in ("baseline", "candidate"):
        early[k].update(update=1000, checkpoint_s=412.82)
    base["earlier_updates"] = [early | {"update": 1000}]
    data["pairs"] = [deepcopy(base) | {"seed": s} for s in (1, 2, 3)]
    return data


def test_multiple_precision_targets_never_repeat_the_last_save_or_cross_seed_groups(tmp_path):
    rows = view(multi_update(), tmp_path)
    assert len(rows) == 9
    assert [r["points"][0]["update"] for r in rows] == [1000, 2000, 4177] * 3
    assert len({r["repeat"] for r in rows}) == 3
    for i in range(3):
        assert rows[i]["repeat"] == rows[i + 3]["repeat"] == rows[i + 6]["repeat"]


@pytest.mark.parametrize(
    "change",
    [
        lambda pair: pair["earlier_updates"][0]["candidate"].update(checkpoint_s=710),
        lambda pair: pair["earlier_updates"][0].update(update=1200),
        lambda pair: pair["earlier_updates"][0]["baseline"].update(update=10),
        lambda pair: pair["earlier_updates"].append(pair["earlier_updates"][0]),
        lambda pair: pair.pop("earlier_updates"),
    ],
)
def test_reject_bad_fixed_update_positions_before_comparing_repeats(change, tmp_path):
    d = multi_update()
    change(d["pairs"][1])
    with pytest.raises(ValueError):
        view(d, tmp_path)


def test_native_trainer_can_save_after_six_observer_hours(tmp_path):
    d = sample()
    d.update(method="nablamimic", recipe="native6h", training_reference=None, budget_s=21600)
    prefix = d["pairs"][0]["prefixes"][0]
    prefix["cut_s"] = 21600
    prefix["candidate"]["checkpoint_s"] = 21675
    [row] = view(d, tmp_path)
    assert row["points"][1]["checkpoint_s"] == 21675
    prefix["candidate"]["checkpoint_s"] = 22801
    with pytest.raises(ValueError, match="window"):
        view(d, tmp_path)


def test_duration_layout_is_whitelisted_and_disambiguates_otherwise_equal_labels(tmp_path):
    d = sample()
    one = tmp_path / "one.json"
    two = tmp_path / "two.json"
    one.write_text(json.dumps(d))
    d["training_reference"] = "compact-qd"
    two.write_text(json.dumps(d))
    assert [case["layout"] for case in series([one, two])] == ["stream-fp32", "compact-qd"]
    d["training_reference"] = "/private"
    with pytest.raises(ValueError):
        view(d, tmp_path)


@pytest.mark.parametrize(
    "case",
    [
        "scope",
        "diagnostic",
        "mixed",
        "count",
        "missing",
        "time",
        "point",
        "seed",
        "rate",
        "update",
        "memory",
        "steps",
        "nonfinite",
    ],
)
def test_reject_inconsistent_studies(case, tmp_path):
    d = layouts() if case in ("update", "memory") else sample()
    group = d["pairs"][0]
    if case == "update":
        group["fixed_update"]["candidate"]["update"] += 1
    elif case == "memory":
        group["sampled_mib_saved"] += 1
    else:
        c = group["prefixes"][0]
        p = c["profiles"]["nominal"]
        if case == "scope":
            d["scope"] = "bones129k"
        if case == "diagnostic":
            d["diagnostic_only"] = False
        if case == "mixed":
            d["recipe"] = "official"
        if case == "count":
            p["common_success"] -= 1
        if case == "missing":
            del c["profiles"]["dr"]
        if case == "time":
            c["baseline"]["checkpoint_s"] = 601
        if case == "point":
            c["candidate"]["checkpoint_s"] = 901
        if case == "seed":
            d["pairs"].append(group)
        if case == "rate":
            p["paired"]["baseline"]["saturation"] = 2.0
        if case == "steps":
            p["paired"]["baseline"]["steps"] += 1
        if case == "nonfinite":
            p["paired"]["baseline"]["mpjpe_mm"] = float("inf")
    with pytest.raises(ValueError):
        view(d, tmp_path)
