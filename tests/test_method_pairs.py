"""Two methods keep exactly the same comparisons when other trackers join the report."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from mimicplayground import conditions
from mimicplayground.sim import PROFILES


@pytest.fixture
def release(monkeypatch):
    def build(methods=("zeta", "alpha"), *, stress=False):
        points, trials = {}, {}
        manifest = {"scope": "test", "clips": 8, "protocol": "test", "runs": {}}
        for method in methods:
            for seed in (3, 1, 2):
                name = f"{method}-{4 - seed}"
                key = f"{len(points):064x}"
                manifest["runs"][name] = {"policy_sha256": key}
                values, failures = {}, {}
                for p in PROFILES:
                    failed = np.zeros(8, dtype=bool)
                    metrics = np.full((8, 2), 10.0)
                    if method == "alpha":
                        failed[5] = True
                        failed[4] = seed == 1
                        if p == "dr":
                            failed[:] = True
                    elif method == "zeta":
                        failed[5] = seed == 2
                        failed[6] = True
                        metrics[:4] = [[12, 12], [11, 8], [9, 11], [8, 8]]
                        metrics[7, 1] += -1 if seed == 3 else 1
                    else:
                        failed[0] = True
                    metrics[failed] = 1000
                    values[p], failures[p] = metrics, failed
                points[name] = {
                    "method": method,
                    "seed": seed,
                    "failed": int(failures["nominal"].sum()),
                    "delay20_failed": int(failures["delay20"].sum()),
                    "dr_failed": int(failures["dr"].sum()),
                }
                trials[name] = (values, failures)

        def measure(name, policy, release, common):
            assert manifest["runs"][name]["policy_sha256"] == policy
            values, failed = trials.pop(name)  # each policy may only be loaded once
            for f in failed.values():
                common &= ~f
            return (
                {
                    "nominal": {},
                    "delay20": {"lost": 0, "recovered": 0},
                    "dr": {"lost": int((failed["dr"] & ~failed["nominal"]).sum()), "recovered": 0},
                },
                values,
                failed,
                {},
            )

        monkeypatch.setattr(conditions, "measure", measure)
        monkeypatch.setattr(conditions, "for_scope", lambda _: SimpleNamespace(clips=8, protocol="test"))
        data = conditions.collect({k: k for k in points}, manifest, points, include_stress=stress)
        assert not trials
        return data, manifest, points

    return build


def test_stress_counts_bind_all_profiles_in_seed_order_and_preserve_historical_reports(release):
    data, manifest, points = release(stress=True)
    assert data["stress_overlap"] == {
        "alpha": [[0, 0, 7, 6], [1, 1, 7, 1], [7, 7, 7, 1]],
        "zeta": [[0, 0, 0, 6], [2, 2, 2, 1], [7, 7, 7, 1]],
    }
    old, *_ = release()
    assert {k: v for k, v in data.items() if k != "stress_overlap"} == old
    assert conditions.checked(data, manifest, points) == data


@pytest.mark.parametrize("case", ["missing", "mask", "bool", "repeat", "order", "extra", "weight", "swap"])
def test_stress_check_requires_exact_counts_and_the_original_per_seed_switches(release, case):
    data, manifest, points = release(stress=True)
    table = data["stress_overlap"]
    rows = table["zeta"]
    if case == "missing":
        table.pop("alpha")
    elif case == "mask":
        rows[0][0] = 8
    elif case == "bool":
        rows[0][0] = False
    elif case == "repeat":
        rows.insert(1, rows[0][:])
    elif case == "order":
        rows.reverse()
    elif case == "extra":
        rows[0].append(42)
    elif case == "weight":
        rows[0][-1] += 1
    elif case == "swap":
        # Preserve every three-seed histogram but exchange two delay outcomes.
        rows[:] = [[0, 0, 0, 5], [0, 2, 0, 1], [2, 0, 2, 1], [7, 7, 7, 1]]
    with pytest.raises(ValueError, match="stress"):
        conditions.checked(data, manifest, points)


def test_pairs_keep_failures_and_distinguish_better_pose_from_better_root_tracking(release):
    result, manifest, points = release()
    (pair,) = result["method_pairs"]
    assert pair["methods"] == ["alpha", "zeta"]
    row = pair["profiles"]["nominal"]
    # Bit zero represents seed 1. The matrix has alpha on rows and zeta on columns.
    counts = row["failures"]
    assert counts[0][0] == 5
    assert counts[7][2] == counts[1][0] == counts[0][7] == 1
    assert sum(map(sum, counts)) == 8
    # The last common motion ties on position and changes direction on base drift.
    assert row["directions"] == [[1, 0, 1], [0, 1, 0], [1, 0, 1]]
    assert row["mpjpe_mm"] == [[10] * 3, [10] * 3]
    assert row["root_xy_cm"] == [[10] * 3, [10, 10, 9.6]]
    dr = pair["profiles"]["dr"]
    assert dr["failures"][0][0] == 0
    assert dr["directions"] == [[0] * 3] * 3
    assert dr["mpjpe_mm"] is dr["root_xy_cm"] is None
    assert conditions.checked(result, manifest, points) == result


def test_pair_results_survive_changes_to_the_other_policies_and_old_reports_still_load(release):
    first, manifest, points = release()
    data, _, _ = release(("alpha", "extra", "zeta"))
    assert data["method_pairs"][1] == first["method_pairs"][0]
    assert len(data["method_pairs"]) == 3
    assert "method_pairs" not in release(("alpha",))[0]
    old = deepcopy(first)
    old.pop("method_pairs")
    old["schema"] = conditions.WITH_REPEATS
    assert conditions.checked(old, manifest, points) == old


@pytest.mark.parametrize(
    "mutate",
    [
        lambda pairs: pairs.clear(),
        lambda pairs: pairs.append(pairs[0]),
        lambda pairs: pairs[0].update(path="/private"),
        lambda pairs: pairs[0]["methods"].reverse(),
        lambda pairs: pairs[0]["profiles"].pop("delay20"),
        lambda pairs: pairs[0]["profiles"]["nominal"]["failures"][1].__setitem__(0, True),
        lambda pairs: pairs[0]["profiles"]["nominal"]["failures"][7].reverse(),
        lambda pairs: pairs[0]["profiles"]["nominal"]["failures"].reverse(),
        lambda pairs: pairs[0]["profiles"]["nominal"]["directions"][0].__setitem__(0, 2),
        lambda pairs: pairs[0]["profiles"]["nominal"].update(directions=[[0, 0, 0]]),
        lambda pairs: pairs[0]["profiles"]["nominal"].update(mpjpe_mm=[[1, 2, 3]]),
        lambda pairs: pairs[0]["profiles"]["nominal"]["root_xy_cm"][0].__setitem__(0, float("nan")),
        lambda pairs: pairs[0]["profiles"]["nominal"]["root_xy_cm"][0].__setitem__(0, -1),
        lambda pairs: pairs[0]["profiles"]["nominal"]["root_xy_cm"][0].__setitem__(0, 10**400),
        lambda pairs: pairs[0]["profiles"]["dr"].update(root_xy_cm=[[1] * 3] * 2),
        lambda pairs: pairs[0]["profiles"]["nominal"].update(ids=[1]),
    ],
)
def test_reader_rejects_unknown_fields_and_conflicting_aggregate_measurements(release, mutate):
    data, manifest, points = release()
    mutate(data["method_pairs"])
    with pytest.raises(ValueError, match="method pair"):
        conditions.checked(data, manifest, points)
