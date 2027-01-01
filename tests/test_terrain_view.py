from pathlib import Path

import numpy as np
import pytest

from mimicplayground.g1 import Q0
from mimicplayground.terrain.metrics import TRACE
from mimicplayground.terrain.scenes import SCENES, build
from mimicplayground.terrain.view import choose, events, frames, html

XML = Path("external/MimicNow/data/g1_description/g1_29dof.xml")


def samples():
    return [
        {"id": i, "scene": key, "passed": i != 1 and (i != 2 or key == "flat")}
        for key in ("flat", "down-1")
        for i in (1, 2, 3)
    ]


def test_default_case_is_a_flat_pass_then_terrain_failure():
    rows = samples()
    assert choose(rows, "down-1", None) == 2
    assert choose(rows, "down-1", 1) == 1
    with pytest.raises(ValueError, match="Unknown"):
        choose(rows, "down-1", 0)
    with pytest.raises(ValueError, match="failure"):
        choose([r for r in rows if r["id"] == 3], "down-1", None)


def test_select_failure_type_without_accidentally_changing_the_motion():
    rows = [dict(r, reason="pass" if r["passed"] else "tracking") for r in samples()]
    rows[-3]["reason"] = "off_route"
    assert choose(rows, "down-1", None, "off_route") == 1
    assert choose(rows, "down-1", None, "tracking") == 2
    assert choose(rows, "down-1", None, "pass") == 3
    with pytest.raises(ValueError, match="matching"):
        choose(rows, "down-1", 2, "off_route")
    with pytest.raises(ValueError, match="matching"):
        choose(rows, "down-1", None, "body_contact")


def test_frame_shortcuts_are_one_based_and_do_not_round_contacts_or_crossings():
    a = np.zeros(20, dtype=TRACE)
    a["wall_force"][:3] = [19.9999, 20, 26]
    a["body_force"][8] = 31
    a["obstacle"][2, 1] = 24
    a["qpos"][17:19, 0] = [2.0499999, 2.05]
    jumps = events(a)
    assert jumps == {
        "First wall load": 2,
        "First obstacle load": 3,
        "First body load": 9,
        "First gate crossing": 19,
        "Last frame": 20,
    }
    assert events(a[:1]) == {"Last frame": 1}


@pytest.mark.skipif(not XML.exists(), reason="MimicNow robot checkout needed")
def test_inspector_poses_are_computed_from_real_joint_states_and_surface():
    scene = SCENES["down-1"]
    model = build(XML, scene)
    x = np.zeros(2, dtype=TRACE)
    x["qpos"][:, :7] = [0, 0, scene.start_z + 0.76, 1, 0, 0, 0]
    x["qpos"][:, 7:] = Q0
    x["qpos"][1, 0] = 1.0
    x["force"][1, 0] = 25
    data = frames(model, scene, x)
    assert data[0]["joints"][0] == [0.0, 0.0, 0.88]
    assert data[1]["joints"][0][0] == 1.0
    assert data[0]["height"] == [None, None]
    assert data[1]["force"] == [100, 0]
    assert data[0]["support"] == pytest.approx(scene.start_z)
    assert data[1]["support"] == 0


def test_offline_template_escapes_embedded_json():
    page = html("inspect", {"title": "</script><script>alert(1)</script>"})
    assert "</script><script>alert" not in page
    assert "https://" not in page
    assert 'type="range"' in page and "textContent" in page


def test_dashboard_is_self_contained_and_preserves_method_order():
    data = {"panels": {"1800": {"methods": ["xmimic", "mimicnow"]}}}
    page = html("dashboard", data)
    assert "__MPLAY_JSON__" not in page
    assert "https://" not in page and "fetch(" not in page
    assert "Pass rate" in page and "Support" in page and "Failure" in page
    assert '"methods":["xmimic","mimicnow"]' in page
