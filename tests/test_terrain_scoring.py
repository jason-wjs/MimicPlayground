import numpy as np
import pytest

from mimicplayground.terrain.metrics import TRACE, score, termination
from mimicplayground.terrain.scenes import SCENES

UP = SCENES["up-2"]


def route():
    a = np.zeros(151, dtype=TRACE)
    a["qpos"][:, 0] = np.linspace(0, 3, len(a))
    a["qpos"][:, 3] = 1
    a["ref"][:, 0] = a["qpos"][:, 0]
    a["ref"][:, 2] = 0.74
    a["ref"][:, 3] = a["upright"] = 1.0
    a["force"][:, 0] = 25.0
    a["height"][43:59, 0] = 0.1
    a["height"][59:75, 0] = 0.2
    a["height"][75:, 0] = 0.3
    a["qpos"][:, 2] = a["ref"][:, 2] + a["height"][:, 0]
    a["obstacle"][43:75, 0] = 50
    a["landing"][100:, 0] = 50
    return a


def test_success_requires_route_progress_contact_and_a_stable_landing():
    a = route()
    assert score(a, UP, 151)["reason"] == "pass"
    for field, value, reason in [
        ("obstacle", 0, "no_interaction"),
        ("landing", 0, "unstable_finish"),
        ("body_force", 50, "body_contact"),
    ]:
        b = a.copy()
        b[field] = value
        assert score(b, UP, 151)["reason"] == reason
    a["qpos"][20, 1] = -0.82
    assert score(a, UP, 151)["reason"] == "off_route"
    a = route()
    a["qpos"][:, 0] = 0.4
    assert score(a, UP, 151)["reason"] == "no_progress"
    assert score(a, UP, 151)["route_progress"] == pytest.approx(0.4 / 2.05)
    a = route()
    a["qpos"][-1, 2] = 0.15
    end = score(a, UP, 151)
    assert end["reason"] == "fall_after_goal" and end["stop"] == "height"
    a = route()[:72]
    a["upright"][-1] = 0.1
    assert score(a, UP, 151)["reason"] == "fall_before_goal"


def test_trace_cannot_ignore_stops_or_censor_failed_episodes():
    a = route()
    with pytest.raises(ValueError, match="length"):
        score(a[:-1], UP, len(a))
    a["upright"][5] = -1
    with pytest.raises(ValueError, match="stop"):
        score(a, UP, len(a))
    a["upright"][5] = np.nan
    with pytest.raises(ValueError, match="finite"):
        score(a, UP, len(a))


def test_body_contact_sensitivity_retains_every_other_gate_and_read_only_packets():
    from tools.terrain_contacts import body_only

    for other in (None, "landing", "obstacle", "stop", "pass"):
        a = route()
        if other != "pass":
            a["body_force"][58] = 20
        if other in ("landing", "obstacle"):
            a[other] = 0
        if other == "stop":
            a["upright"][-1] = -1
        a.flags.writeable = False
        verdict = dict(score(a, UP, len(a)), scene=UP.key)
        before = a.tobytes()
        assert body_only(verdict, a) is (other is None)
        assert a.tobytes() == before


def test_short_impacts_do_not_substitute_for_loaded_treads_or_landing():
    a = route()
    a["obstacle"] = 0
    a["obstacle"][45:47, 0] = 500
    a["obstacle"][47:49, 1] = 500
    assert score(a, UP, len(a))["reason"] == "no_interaction"
    a = route()
    a["landing"] = 0
    a["landing"][-8::2, 0] = 100
    assert score(a, UP, len(a))["reason"] == "unstable_finish"


def test_opposite_tread_heights_and_no_support_in_flight():
    a = route()
    a["force"][74, 1] = 25.0
    a["height"][74, 1] = 0.3
    a["force"][75:80] = 0
    state = 0.0
    for row in a[:80]:
        state, stop = termination(row, state)
        assert not stop
    assert state == pytest.approx(0.25)
    a["force"] = a["obstacle"] = a["landing"] = 0
    a["qpos"][:, 2] = 0.74
    empty = score(a, UP, 151)
    assert empty["stances"] == 0
    assert empty["support_rate"] is None and empty["slip_cm_s"] is None


def test_each_loaded_stance_contributes_one_peak_to_support_rate():
    a = route()
    a["force"][14:16] = 0
    a["force"][5, 0, 0] = 100.0
    a["gap"][5, 0, :5] = 0.04
    a["slip"] = 0.025
    result = score(a, UP, 151)
    assert result["stances"] == 2
    assert result["supported"] == 1
    assert result["support_rate"] == 0.5
    assert result["slip_cm_s"] == pytest.approx(2.5)
