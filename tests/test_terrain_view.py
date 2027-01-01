from pathlib import Path

import numpy as np
import pytest

from mimicplayground.g1 import Q0
from mimicplayground.terrain.metrics import TRACE
from mimicplayground.terrain.scenes import SCENES, build
from mimicplayground.terrain.view import choose, frames, html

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
