"""Each offline controller check must exercise the exact public development policy."""

import json
from pathlib import Path

import pytest

from mimicplayground.catalog import BONES
from mimicplayground.nominations import valid_digest
from mimicplayground.sim import PROFILES

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
CHECKS = ROOT / "cpu_replay_v1/controller"


@pytest.mark.parametrize("method", ["mimicnow", "partymimic", "xmimic", "nablamimic"])
def test_offline_controller_uses_the_export_tested_on_bones(method):
    dev = json.loads((ROOT / "g1_dev_v1/bones129k.json").read_text())
    recipe = "budget30" if method == "nablamimic" else "official"
    [run] = [v for v in dev["runs"] if v["seed"] == 1 and v["method"] == method and v["recipe"] == recipe]
    fixture = set()
    for split, n in (("smoke", 4), ("quick", 32)):
        group = json.loads((CHECKS / f"{method}-{recipe}-s1-{split}.json").read_text())
        assert group["diagnostic_only"] is True and group["schema"] == "g1-offline-controller-v1"
        assert group["interface"] == ("residual" if method == "nablamimic" else "standard")
        for k in ("method", "seed", "recipe", "policy_sha256", "checkpoint_sha256", "checkpoint_s"):
            assert group[k] == run[k]
        for k in ("mujoco", "ort", "xml_sha256"):
            assert group[k] == dev[k]
        assert valid_digest(group["check_sha256"])
        fixture.add(group["check_sha256"])
        if split == "smoke":
            assert group["selection"] == {"scope": "smoke", "states": "synthetic-v1", "init": "raw"}
        else:
            selection = group["selection"]
            assert selection["split"] == "quick" and selection["init"] == "p_init"
            assert selection["scope"] == "subset" and selection["protocol"] == BONES.protocol
            assert selection["fixture_sha256"] == dev["fixture_sha256"]
            assert (
                selection["ids_sha256"] == "7c2b092e5608feb3cf2ab23eb97ddf64561ff9b28f9bdbea3ec487efd8b0d5be"
            )
        assert set(group["profiles"]) == set(PROFILES)
        for values in group["profiles"].values():
            assert values["clips"] == n and 0 <= values["failed"] <= n
            assert values["steps"] > 0
    assert len(fixture) == 1
