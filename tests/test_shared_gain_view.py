"""Every row of a shared-gains study must agree with both certified learning curves."""

from copy import deepcopy

import pytest
from test_shared_gains import example

from mimicplayground import final_pairs, shared_gain_view
from mimicplayground.nominal_progress import population
from tools.shared_gains import summarize


@pytest.fixture
def sample(monkeypatch):
    failed, values = example()
    methods = ["first", "second"]
    data = {
        "schema": "g1-shared-gains-v1",
        "scope": "bones129k",
        "recipe": "budget30",
        "diagnostic_only": True,
        "methods": methods,
        "policies_sha256": "b" * 64,
        "minimum_mm": [1, 2, 5],
        "series": [],
        **summarize(failed, values),
    }
    studies = []
    for i, method in enumerate(methods):
        study = {
            "method": method,
            "recipe": "budget30",
            "times": [[1, 2], [2, 3], [3, 4]],
            "seeds": [1, 2, 3],
            "labels": ["First pass", "Last save"],
            "all": population(failed[i], values[i]),
        }
        source = {"scope": data["scope"], "series": [[{"policy_sha256": str(i) * 64}]]}
        studies.append((study, source, {}))
        data["series"].append(deepcopy(source["series"]))

    def resolve(ranked, keys):
        assert keys == [("bones129k", m, "budget30", s) for m in methods for s in (1, 2, 3)]
        return [], "b" * 64, []

    monkeypatch.setattr(final_pairs, "resolve", resolve)
    return data, studies, {"bones129k": {}}


def test_view_reduces_each_table_and_minimizes_embedded_identifiers(sample):
    data, studies, groups = sample
    shared_gain_view.attach(data, studies, groups, {})
    (g,) = groups["bones129k"]["shared_gains"]
    assert g["common"] == 9
    assert g["tables"]["1"] == [[3, 0, 1], [0, 1, 0], [1, 1, 2]]
    assert g["tables"]["2"] == [[1, 1, 0], [1, 3, 1], [0, 0, 2]]
    assert g["tables"]["5"] == [[0, 1, 0], [2, 4, 1], [0, 1, 0]]
    assert g["times"] == [s[0]["times"] for s in studies]
    assert "series" not in g and "policies_sha256" not in g
    with pytest.raises(ValueError):
        shared_gain_view.attach(data, studies, groups, {})


def test_reject_unexpected_content_in_released_metric_arrays(sample):
    data, studies, groups = sample
    data["means"][0]["name"] = "private"
    with pytest.raises(ValueError):
        shared_gain_view.attach(data, studies, groups, {})


@pytest.mark.parametrize(
    "case",
    [
        "shape",
        "float",
        "negative",
        "sum",
        "margins",
        "methods",
        "width",
        "time",
        "save",
        "versions",
        "identity",
        "seeds",
        "recipe",
        "first",
        "means",
        "excluded",
        "clips",
        "scope",
    ],
)
def test_links_two_curves_using_full_certificates_and_nested_thresholds(sample, case):
    data, studies, groups = sample
    if case == "shape":
        data["bins"][2].pop()
    elif case == "float":
        data["bins"][2][0] = 1.0
    elif case == "negative":
        data["bins"][2][0] = -1
    elif case == "sum":
        data["bins"][3][3] += 1
    elif case == "margins":
        data["bins"][3][3] -= 1
        data["bins"][6][6] += 1
    elif case == "methods":
        data["methods"][0] = "second"
    elif case == "width":
        data["minimum_mm"] = [1, 3, 5]
    elif case == "time":
        data["series"][0][0][0]["seconds"] = 77
    elif case == "save":
        studies[1][0]["labels"][0] = "Earlier save"
    elif case == "versions":
        data["policies_sha256"] = "c" * 64
    elif case == "identity":
        data["series"][1][0][0]["policy_sha256"] = "f" * 64
    elif case == "seeds":
        studies[1][0]["seeds"] = [1, 3]
    elif case == "recipe":
        data["recipe"] = "official"
    elif case == "first":
        studies[0][0]["all"]["runs"][0]["failed"][0] = 1
    elif case == "means":
        data["means"][1]["mpjpe_mm"][2][1] += 5
    elif case == "excluded":
        data["means"][0]["root_xy_cm"][0][0] = 1e8
    elif case == "clips":
        data["clips"] += 1
    elif case == "scope":
        studies[1][1]["scope"] = "full323k"
    with pytest.raises(ValueError):
        shared_gain_view.attach(data, studies, groups, {})
