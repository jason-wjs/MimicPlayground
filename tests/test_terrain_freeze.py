"""Only the reference, start pose and fixed G1 course may affect pilot selection."""

from collections import Counter

import numpy as np
import pytest

from mimicplayground.data import examples
from mimicplayground.g1 import Q0
from mimicplayground.terrain.freeze import candidate, select, source_ids


def walking(speed=1.0):
    x = np.tile(next(examples())[1][0], (201, 1))
    x[:, 0] = np.arange(len(x)) * 0.02 * speed
    x[:, 12] = speed
    return x


def test_reason_codes_do_not_require_a_trained_policy():
    x = walking()

    def ok(first, initial):
        assert first[0] == 0 and np.array_equal(initial, Q0)

    assert candidate(x, Q0, ok)[0] == "eligible"
    assert candidate(x[:50], Q0, ok)[0] == "too_short"
    assert candidate(walking(0.5), Q0, ok)[0] == "low_displacement"
    assert candidate(walking(3.0), Q0, ok)[0] == "fast"
    assert candidate(x, Q0, lambda *_: "penetration")[0] == "penetration"
    for k, value, reason in [(2, 0.3, "posture"), (1, 1, "curved"), (0, 0, "reverse")]:
        y = x.copy()
        y[100, k] = value
        assert candidate(y, Q0, ok)[0] == reason
    x[:, [3, 7]] = -1
    assert candidate(x, Q0, ok)[0] == "non_forward"


def test_mirrors_and_repeated_takes_share_a_group():
    a = source_ids("jog_01_003__A007_M")
    assert a == source_ids("jog_01_001__A007")
    assert a[0] != source_ids("jog_01_001__A108")[0]
    assert a[0] != source_ids("walk_01_003__A007")[0]
    assert a[1] == source_ids("walk_01_003__A007")[1]


def test_deterministic_stratification_is_independent_of_listing_order():
    items = [
        {"id": i, "source": str(i // 2), "actor": str(i % 17), "speed": i * 0.003, "steps": 100 + i % 101}
        for i in range(1000)
    ]
    chosen = select(items)
    assert len(chosen) == len({x["source"] for x in chosen}) == 256
    assert Counter(x["quartile"] for x in chosen) == {i: 64 for i in range(4)}
    assert select(items[::-1]) == chosen
    with pytest.raises(ValueError, match="distinct"):
        select(items[:300])


def test_inventory_rebuilds_every_assignment_before_accepting_the_pilot(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from mimicplayground.terrain import freeze

    monkeypatch.setattr(freeze, "COUNT", 4)
    monkeypatch.setattr(freeze, "BONES", SimpleNamespace(frames=5 * 201))
    arr = np.concatenate([walking(speed) for speed in (0.5, 0.8, 1.0, 1.2, 1.4)])
    bounds = [(i, i * 201, (i + 1) * 201, Q0) for i in range(5)]
    meta = {"motions": [{"name": f"walk_01_001__A{i}"} for i in range(5)]}
    picks, counts = freeze._inventory(tmp_path, meta, arr, bounds, SimpleNamespace(spawn=lambda *_: None))
    assert counts["reasons"] == {"low_displacement": 1, "eligible": 4}
    roster = tmp_path / "roster.jsonl"
    freeze._audit_roster(roster, picks, counts)
    lines = roster.read_text().splitlines()
    lines[0] = json.dumps(dict(json.loads(lines[0]), flat=[1, 201]))
    roster.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="assignments"):
        freeze._audit_roster(roster, picks, counts)


def test_freeze_rejects_invalid_midwindow_rotations_and_infeasible_finish():
    x = walking()
    # Proper roll whose last-frame Rzz is below the standing gate.
    c = 0.67
    s = np.sqrt(1 - c * c)
    x[-1, 3:12] = [1, 0, 0, 0, c, -s, 0, s, c]
    assert candidate(x, Q0, lambda *_: None)[0] == "posture"
    x = walking()
    x[50, 3] = 1.001
    assert candidate(x, Q0, lambda *_: None)[0] == "invalid_rotation"
