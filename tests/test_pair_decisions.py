"""Directional checks on paired seeds must reproduce independent comparisons."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from mimicplayground import compare, conditions, pair_decisions, report
from mimicplayground.sim import PROFILES


@pytest.fixture
def trial(monkeypatch):
    def build(no_overlap=False, no_contact=False):
        points, speed, raw, calls = {}, {}, {}, []
        manifest = {k: "example" for k in compare.IDENTITY}
        manifest.update(scope="fixture", clips=5, runs={})
        for method in ("zulu", "alpha"):
            left = method == "alpha"
            for seed in (2, 1, 3):
                name = f"{method}-{seed}"
                manifest["runs"][name] = {"policy_sha256": name}
                rows = {}
                for i in reversed(range(5)):
                    rows[i] = {}
                    for p in PROFILES:
                        failed = (left and (i == seed and p != "nominal" or no_overlap)) or (
                            not left and p == "delay20" and i == 4
                        )
                        offset = 2.0 if left else 0.0
                        rows[i][p] = {
                            "steps": 1 if failed else i + 4,
                            "progress": 1 / (i + 4) if failed else 1.0,
                            "failed": failed,
                            "mpjpe_mm": 12.0 + i + offset,
                            "root_xy_cm": 5.0 + i,
                            "target_rate_rad_s": 2.0 + offset,
                            "foot_slide_cm_s": None if i == int(left) or no_contact else (i + 1) * 0.2,
                            "saturation": 0.0,
                        }
                raw[name] = rows
                points[name] = {
                    "run": name,
                    "seed": seed,
                    "method": method,
                    "p99_ms": 20.0 if not left and seed == 2 else 3.0,
                    "count": 5,
                    **{
                        ("" if p == "nominal" else p + "_") + "failed": sum(
                            r[p]["failed"] for r in rows.values()
                        )
                        for p in PROFILES
                    },
                }
                speed[name] = {
                    "run": name,
                    "time_to_coverage_s": 90 if left else 50,
                    "resolution_s": 40 if seed == 2 else 10,
                }

        def replay(name):
            assert name not in calls
            calls.append(name)
            meta = {k: manifest[k] for k in compare.IDENTITY}
            meta.update(
                scope="fixture", split="full", count=5, policy_sha256=name, profiles=dict.fromkeys(PROFILES)
            )
            return meta, raw[name]

        monkeypatch.setattr(conditions, "replay", replay)
        monkeypatch.setattr(conditions, "for_scope", lambda _: SimpleNamespace(clips=5, protocol="example"))
        data = conditions.collect({k: k for k in points}, manifest, points, include_decisions=True)
        assert set(calls) == set(points)
        return data, manifest, points, speed, raw

    return build


@pytest.mark.parametrize("no_contact,no_overlap", [(False, False), (True, False), (False, True)])
def test_all_directions_match_separate_comparisons(trial, no_contact, no_overlap):
    data, _, points, speed, raw = trial(no_overlap, no_contact)
    assert data["schema"] == conditions.WITH_DECISIONS
    decisions = pair_decisions.evaluate(data, list(points.values()), list(speed.values()))
    assert len(decisions) == 1
    for reverse, (base, method) in enumerate((("alpha", "zulu"), ("zulu", "alpha"))):
        expected = []
        for seed in (1, 2, 3):
            a, b = f"{base}-{seed}", f"{method}-{seed}"
            profiles = {p: compare.paired(raw[a], raw[b], p) for p in PROFILES}
            issues = compare.regression(profiles, 5)
            if points[b]["p99_ms"] >= 20:
                issues.append("p99_ms")
            expected.append(
                {
                    "seed": seed,
                    "failed": points[b]["failed"],
                    "improved": compare.improvements(profiles, 5, speed[a], speed[b]),
                    "regressions": issues,
                }
            )
        assert decisions[0][reverse] == report.decisions(expected)
    candidate = decisions[0][0]
    assert "speed" in candidate["majority_improvements"]
    assert "p99_ms" in candidate["seeds"][1]["regressions"]
    assert "speed" not in candidate["seeds"][1]["improved"]
    assert candidate["eligible"] is False
    shared = data["decision_inputs"][0]["seeds"][0]
    assert shared["contact_clips"] == (0 if no_contact or no_overlap else 3)
    if no_overlap:
        assert shared["paired"] == []
    elif no_contact:
        assert shared["paired"][0]["foot_slide_cm_s"] is None
    else:
        assert shared["paired"][0]["foot_slide_cm_s"] == pytest.approx(0.8)
        points["zulu-2"]["p99_ms"] = 19.999
        assert pair_decisions.evaluate(data, list(points.values()), list(speed.values()))[0][0]["eligible"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.pop(),
        lambda d: d[0]["methods"].reverse(),
        lambda d: d[0]["seeds"].pop(),
        lambda d: d[0]["seeds"][0].update(common_success=4),
        lambda d: d[0]["seeds"][0].update(contact_clips=6),
        lambda d: d[0]["seeds"][0].update(contact_clips=0),
        lambda d: d[0]["seeds"][0].update(steps=True),
        lambda d: d[0]["seeds"][0].update(clip_ids=[1]),
        lambda d: d[0]["seeds"][0]["paired"][0].update(foot_slide_cm_s=None),
        lambda d: d[0]["seeds"][0]["paired"][1].update(p95_mpjpe_mm=float("nan")),
        lambda d: d[0]["seeds"][0]["paired"][0].update(saturation=1.1),
        lambda d: d[0]["seeds"][0]["paired"][1].update(extra=True),
    ],
)
def test_invalid_nominal_pair_inputs_rejected(trial, mutation):
    data, manifest, points, _, _ = trial()
    before = deepcopy(data)
    mutation(data["decision_inputs"])
    with pytest.raises(ValueError):
        conditions.checked(data, manifest, points)
    before.pop("decision_inputs")
    before["schema"] = conditions.WITH_PAIRS
    assert conditions.checked(before, manifest, points) == before


@pytest.mark.parametrize(
    "field, value", [("p95_mpjpe_mm", 0), ("target_rate_rad_s", 50), ("saturation", 0.2)]
)
def test_metrics_on_all_clips_must_match_the_same_policy(trial, field, value):
    data, manifest, points, _, raw = trial()
    for key, point in points.items():
        means = compare.aggregate([r["nominal"] for r in raw[key].values()])
        point.update(means)
        point["rate"] = point.pop("target_rate_rad_s")
    assert conditions.checked(data, manifest, points) == data
    data["decision_inputs"][0]["seeds"][0]["paired"][1][field] = value
    with pytest.raises(ValueError, match="ranked"):
        conditions.checked(data, manifest, points)
