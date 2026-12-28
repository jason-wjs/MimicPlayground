import json
import re

import pytest

from mimicplayground.catalog import BONES
from mimicplayground.evaluate import save


def sample():
    row = {
        "run": "alpha-official-s0",
        "method": "alpha",
        "seed": 0,
        "recipe": "official",
        "failed": 0,
        "full": True,
        "complete": True,
        "count": BONES.clips,
        "seconds": 70.0,
        "file": "ckpt.npz",
        "mpjpe_mm": 15.2,
        "root_xy_cm": 5.1,
        "delay20_failed": 3,
        "dr_failed": 7,
        "p99_ms": 2.5,
        "joint_deg": 2.0,
        "dr_mpjpe_mm": 17.0,
        "saturation": 0.01,
        "rate": 1.9,
        "secret": "PRIVATE_TEXT",
    }
    point = {"seconds": 25.1, "failed": 1, "mpjpe_mm": 16.7, "clip_id": "PRIVATE_TEXT"}
    speed = {
        "run": row["run"],
        "time_to_coverage_s": None,
        "screen": [point],
        "milestones": {"100": {"seconds": None, "observed_s": 70.0, "status": "unresolved"}},
    }
    return {"scope": BONES.scope, "fixed_budget": [row], "pareto": [row], "speedrun": [speed], "gates": None}


def test_safe_standalone_explorer_preserves_certification_and_frontier(tmp_path):
    from mimicplayground.dashboard import load_group, render

    raw = sample()
    path = tmp_path / "official.json"
    save(path, raw)
    panel = load_group(path)
    assert panel["clips"] == 129514 and panel["cohort"] == "calibration"
    assert panel["fixed"][0]["seconds"] == 70 and panel["pareto"][0]["failed"] == 0
    assert panel["speed"][0]["milestones"]["100"]["status"] == "unresolved"
    assert panel["speed"][0]["screen"][0]["failed"] == 1
    doc = render([panel])
    assert 'id="mplay-data"' in doc and "PRIVATE_TEXT" not in doc
    assert 'src="http' not in doc and "fetch(" not in doc
    assert "fixed_budget.csv" not in doc
    assert "Pareto" in doc and "Speedrun" in doc and "Robustness" in doc
    root = tmp_path / "export"
    root.mkdir()
    (root / "report.html").write_text(render([panel], release=True))
    assert load_group(root) == panel
    assert "fixed_budget.csv" in (root / "report.html").read_text()


def test_html_payload_cannot_end_a_script():
    from mimicplayground.dashboard import group, render

    payload = "</script><script>alert('test')</script>"
    panel = group(sample())
    panel["fixed"][0]["method"] = payload
    doc = render([panel])
    assert payload not in doc
    data = re.search(r'<script type="application/json" id="mplay-data">(.*?)</script>', doc).group(1)
    assert json.loads(data)["groups"][0]["fixed"][0]["method"] == payload


@pytest.mark.parametrize(
    "case",
    [
        "incomplete",
        "wrong_count",
        "missing_speed",
        "mix_recipes",
        "mix_seeds",
        "bad_scope",
        "missing_certification",
        "bad_frontier",
    ],
)
def test_no_cross_protocol_or_spurious_certification(case):
    from mimicplayground.dashboard import group

    data = sample()
    row = data["fixed_budget"][0]
    if case == "incomplete":
        row["complete"] = False
    if case == "wrong_count":
        row["count"] -= 1
    if case == "missing_speed":
        data["speedrun"] = []
    if case in ("mix_recipes", "mix_seeds"):
        data["fixed_budget"].append(
            row | {"run": "beta", **({"recipe": "budget30"} if case == "mix_recipes" else {"seed": 1})}
        )
        data["speedrun"].append(data["speedrun"][0] | {"run": "beta"})
    if case == "bad_scope":
        data["scope"] = "subset"
    if case == "missing_certification":
        data["speedrun"][0]["time_to_coverage_s"] = 70
    if case == "bad_frontier":
        data["pareto"][0] = row | {"failed": 1}
    with pytest.raises(ValueError):
        group(data)


def test_cli_writes_offline_comparison_and_rejects_duplicate_experiments(tmp_path, monkeypatch, capsys):
    import sys

    from mimicplayground import cli

    path = tmp_path / "official.json"
    save(path, sample())
    out = tmp_path / "page.html"
    command = ["mplay", "dashboard", str(path), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", command)
    cli.main()
    assert json.loads(capsys.readouterr().out)["runs"] == 1
    assert 'id="mplay-data"' in out.read_text()
    monkeypatch.setattr(sys, "argv", [*command[:2], str(path), *command[2:]])
    with pytest.raises(ValueError, match="single report"):
        cli.main()
