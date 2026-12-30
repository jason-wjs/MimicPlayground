"""A subset can exclude a saved policy. Check the same decisions in its full replay."""

import json
import sys
from itertools import product

import pytest

from mimicplayground import cli, subset_check
from mimicplayground.catalog import BONES
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import save
from mimicplayground.nominations import selection_digest


def observation(failed, *, error=12.0):
    n = 3 if failed else 10
    return {"failed": failed, "steps": n, "progress": n / 10, "mpjpe_mm": error, "root_xy_cm": 1.0}


def case(tmp_path, monkeypatch):
    root = tmp_path / "unpublished"
    (root / "weights").mkdir(parents=True)
    weight = root / "weights/ckpt_000600.npz"
    weight.write_bytes(b"test")
    info = {
        "scope": BONES.scope,
        "method": "xmimic",
        "recipe": "budget30",
        "seed": 3,
        "status": "completed",
        "budget_s": 1800,
        "gpu": "H100 private",
        "commit": "a" * 40,
        "adapter_sha256": "b" * 64,
        "protocol": BONES.protocol,
        "revision": "local-v003",
        "states": "c" * 64,
        "fixture_sha256": "d" * 64,
    }
    save(root / "run.json", info)
    save(root / "checkpoints.json", [{"file": weight.name, "seconds": 36, "sha256": sha(weight)}])
    identity = {k: info[k] for k in ("protocol", "revision", "states", "fixture_sha256")}
    identity.update(init="p_init", scope=BONES.scope, split="full", ids_sha256=selection_digest(range(6)))
    full = {
        **identity,
        "count": 6,
        "policy_sha256": "1" * 64,
        "xml_sha256": "2" * 64,
        "mujoco": "3.7.0",
        "ort": "1.15",
        "profiles": {"nominal": {"failed": 3}},
        "batch": 96,
        "raw": "/private",
    }
    dev = {
        **full,
        "scope": "subset",
        "count": 4,
        "split": "dev",
        "ids_sha256": selection_digest([3, 0, 1, 2]),
        "profiles": {"nominal": {"failed": 2}, "dr": {"failed": 2}, "delay20": {"failed": 2}},
        "batch": 48,
    }
    values = list(product((False, True), repeat=2))
    sample = {i: {p: observation(a) for p in dev["profiles"]} for i, (a, _) in enumerate(values)}
    all_rows = {i: {"nominal": observation(b)} for i, (_, b) in enumerate(values)}
    all_rows[0]["nominal"]["mpjpe_mm"] += 0.25
    all_rows.update({4: {"nominal": observation(True)}, 5: {"nominal": observation(False)}})
    all_bounds = [(i, i * 11, (i + 1) * 11, None) for i in range(6)]

    def selection(store, split, raw):
        if split == "full":
            return identity, all_bounds
        assert split == "dev"
        fixed = identity | {k: dev[k] for k in ("scope", "split", "ids_sha256")}
        return fixed, [all_bounds[i] for i in [3, 0, 1, 2]]

    def evidence(folder, stage, ck, info, *, expected_ids=None):
        if stage == "nominal":
            return full, all_rows
        assert stage in ("dev", "tail", "witness")
        if expected_ids is not None:
            assert expected_ids == set(sample)
        return dev, sample

    monkeypatch.setattr(subset_check, "selection", selection)
    monkeypatch.setattr(subset_check, "replay_evidence", evidence)
    return root, full, dev, all_rows, sample


def test_audit_rebuilds_overlap_without_sharing_private_trajectory_rows(tmp_path, monkeypatch, capsys):
    root, *_ = case(tmp_path, monkeypatch)
    out = tmp_path / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mplay",
            "check-subset",
            str(root),
            "--store",
            str(root),
            "--out",
            str(out),
            "--reference",
            "nominal",
            "--checkpoint",
            "ckpt_000600.npz",
        ],
    )
    cli.main()
    assert json.loads(capsys.readouterr().out)["policies"] == 1
    d = read(out)
    assert d["diagnostic_only"] and not any(
        t in out.read_text() for t in ("/private", "unpublished", '"ids"')
    )
    (result,) = d["runs"]
    assert result["subset_count"] == 4 and result["full_count"] == 6
    assert result["subset_batch"] == 48 and result["full_batch"] == 96
    assert set(result["profiles"]) == {"nominal"}
    a = result["profiles"]["nominal"]
    assert a["both_failed"] == a["both_passed"] == a["subset_only"] == a["full_only"] == 1
    assert a["outside_failed"] == 1
    assert a["step_changes"] == 2 and a["changed"] == 3
    assert a["max_mpjpe_delta_mm"] == 0.25
    assert result["missing_metadata"] == ["check_sha256", "implementation", "numpy"]
    with pytest.raises((ValueError, FileExistsError)):
        cli.main()
    assert read(out) == d


@pytest.mark.parametrize(
    "field",
    ["policy_sha256", "xml_sha256", "ort", "fixture_sha256", "numpy", "implementation", "check_sha256"],
)
def test_audit_requires_the_same_policy_and_simulation_inputs(tmp_path, monkeypatch, field):
    root, full, dev, *_ = case(tmp_path, monkeypatch)
    full[field] = "3" * 64
    dev[field] = "4" * 64
    with pytest.raises(ValueError):
        subset_check.collect([root], root, reference="nominal")


def test_no_count_only_matching_or_double_counting(tmp_path, monkeypatch):
    root, _, _, all_rows, sample = case(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="Duplicate"):
        subset_check.collect([root, root], root, reference="nominal")
    with pytest.raises(ValueError, match="checkpoint"):
        subset_check.collect([root], root, reference="nominal", checkpoint="not-a-save")
    with pytest.raises(ValueError, match="subset"):
        subset_check.collect([root], root, reference="nominal", subset="../dev")
    with pytest.raises(ValueError):
        subset_check.collect([root], root, reference="nominal", subset="witness-../bad")
    all_rows[5]["nominal"]["steps"] = 8
    with pytest.raises(ValueError, match="outcome"):
        subset_check.collect([root], root, reference="nominal")
    all_rows[5]["nominal"]["steps"] = 10
    sample[2]["dr"]["progress"] = 0.5
    with pytest.raises(ValueError, match="outcome"):
        subset_check.collect([root], root, reference="nominal")
    sample[2]["dr"]["progress"] = 0.3
    (root / "weights/ckpt_000600.npz").write_bytes(b"different")
    with pytest.raises(ValueError, match="checkpoint"):
        subset_check.collect([root], root, reference="nominal")


@pytest.mark.parametrize("subset", ["witness", "tail"])
def test_private_selection_requires_the_sorted_id_digest(tmp_path, monkeypatch, subset):
    root, _, dev, *_ = case(tmp_path, monkeypatch)
    dev["split"] = subset
    with pytest.raises(ValueError, match="subset selection"):
        subset_check.collect([root], root, reference="nominal", subset=subset)
    dev["ids_sha256"] = selection_digest(range(4))
    doc = subset_check.collect([root], root, reference="nominal", subset=subset)
    assert doc["subset"] == subset and doc["runs"][0]["profiles"]["nominal"]["both_failed"] == 1


def test_neighbor_witness_comparison_checks_full_batch_and_same_width(tmp_path, monkeypatch):
    root, full, dev, _, sample = case(tmp_path, monkeypatch)
    full["batch"] = 2
    dev.update(split="witness", batch=2, library_batch=2, ids_sha256=selection_digest(range(4)))
    doc = subset_check.collect([root], root, reference="nominal", subset="witness")
    assert doc["runs"][0]["subset_batch"] == doc["runs"][0]["full_batch"] == 2
    full["batch"] = 3
    with pytest.raises(ValueError, match="batch size"):
        subset_check.collect([root], root, reference="nominal", subset="witness")
    full["batch"] = 2
    sample[4] = sample.pop(3)
    dev.update(ids_sha256=selection_digest(sorted(sample)))
    with pytest.raises(ValueError, match="batch"):
        subset_check.collect([root], root, reference="nominal", subset="witness")


def test_optional_parity_identity_is_checked_against_the_actual_export(tmp_path, monkeypatch):
    root, full, dev, *_ = case(tmp_path, monkeypatch)
    path = root / "eval/ckpt_000600.npz/policy.check.npz"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"examples")
    full["check_sha256"] = sha(path)
    record = subset_check.collect([root], root, reference="nominal")
    assert "check_sha256" in record["runs"][0]["missing_metadata"]
    dev["check_sha256"] = full["check_sha256"]
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match="parity"):
        subset_check.collect([root], root, reference="nominal")
