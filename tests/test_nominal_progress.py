"""Population, direction and time checks on complete nominal replays."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mimicplayground import catalog, cli
from mimicplayground import nominal_progress as progress
from mimicplayground.catalog import BONES
from mimicplayground.data import sha
from mimicplayground.evaluate import aggregate, save
from mimicplayground.nominations import selection_digest


def test_an_error_fraction_uses_the_same_motions_for_all_saves_and_seeds():
    failed = np.zeros((3, 3, 10), bool)
    failed[0, 0, [0, 1, 2]] = True
    failed[1, 0, [1, 2]] = True
    failed[2, 0, 2] = True
    failed[1, -1, 3] = True
    failed[2, 1, 4] = True
    measurements = np.zeros((*failed.shape, 2))
    measurements[:, :, :5] = 10000
    for s in range(3):
        measurements[s, :, 5:, 0] = [[7, 7, 7, 7, 7], [4, 4, 6, 6, 7], [3, 5, 4, 6, 7]]
        measurements[s, :, 5:, 1] = np.array([10, 11, 12])[:, None]
    measurements[2, 1:, 5, 0] = [9, 8]
    result = progress.population(failed, measurements)
    assert result["clips"] == 10 and result["common"] == 5
    assert result["initial_failure_counts"] == [7, 1, 1, 1]
    a, b, c = result["runs"]
    assert a["failed"] == [3, 0, 0] and a["recovered"] == [3, 0]
    assert b["lost"] == [0, 1] and c["recovered"] == [1, 1]
    assert a["mpjpe_mm"] == pytest.approx([7, 5.4, 5])
    assert a["root_xy_cm"] == [10, 11, 12]
    assert a["first_fraction"] == pytest.approx(0.8)
    assert a["directions"] == [[2, 1, 1], [0, 1, 0], [0, 0, 0]]
    assert result["always_better"] == 1 and result["always_worse"] == 0
    assert result["better_seed_counts"] == [3, 0, 1, 1]
    assert result["mpjpe_mm"] == pytest.approx([7, 5.4 + 1 / 3, 5 + 1 / 3])
    assert result["first_fraction"] == pytest.approx((7 - 5.4 - 1 / 3) / (7 - 5 - 1 / 3))
    assert result["first_fraction"] != pytest.approx(sum(r["first_fraction"] for r in result["runs"]) / 3)


def test_minimum_size_applies_to_every_seed_and_interval_only_on_shared_completions():
    failures = np.zeros((3, 3, 7), bool)
    failures[0, 1, -1] = True
    values = np.zeros((*failures.shape, 2))
    values[..., 0] = 20 + np.arange(3)[:, None] * np.array([-5, -2, -1, 1, 2, 5, 6])
    values[1, 0, 2, 0] -= 0.01
    values[2, 2, 5, 0] -= 1
    all_three = progress.population(failures, values)
    assert all_three["minimum_mm"] == {"1": [2, 3], "2": [2, 2], "5": [1, 0]}
    assert all_three["always_better"] == all_three["always_worse"] == 3
    first_two = progress.population(failures[:, :2], values[:, :2])
    assert first_two["minimum_mm"]["5"] == [1, 1]
    assert first_two["minimum_mm"]["1"] == [2, 3]
    failures[0, 1, :] = True
    assert progress.population(failures, values)["minimum_mm"] == {"1": [0, 0], "2": [0, 0], "5": [0, 0]}


@pytest.mark.parametrize(
    "values,expected", [([7, 5, 6], 2), ([7, 8, 6], -1), ([7, 5, 7], None), ([7, 5, 8], None)]
)
def test_fraction_does_not_hide_reversals(values, expected):
    failed = np.zeros((1, 3, 2), bool)
    metrics = np.ones((1, 3, 2, 2))
    metrics[0, :, :, 0] = np.array(values)[:, None]
    data = progress.population(failed, metrics)
    assert data["first_fraction"] == data["runs"][0]["first_fraction"] == expected
    assert data["always_better"] == 0


def test_no_shared_success_is_undefined_and_each_pair_uses_its_own_sample():
    failed = np.array([[[True, False, False, False], [False, False, True, False]]])
    metrics = np.arange(16).reshape(1, 2, 4, 2)
    result = progress.population(failed, metrics)
    assert result["common"] == 2 and result["mpjpe_mm"] == [4, 12]
    assert result["runs"][0]["directions"] == [0, 0, 2] and result["always_worse"] == 2
    assert "first_fraction" not in result
    empty = progress.population(failed[:, :, :1], metrics[:, :, :1])
    assert empty["common"] == 0
    assert empty["mpjpe_mm"] == empty["root_xy_cm"] == [None, None]
    assert empty["runs"][0]["recovered"] == [1] and empty["always_better"] == 0


def fake_series(tmp_path, monkeypatch):
    spec = replace(BONES, clips=3, frames=12)
    ident = {
        "protocol": spec.protocol,
        "ids_sha256": "a" * 64,
        "scope": spec.scope,
        "split": "full",
        "init": "p_init",
    }
    monkeypatch.setattr(
        progress, "selection", lambda *_: (ident, [(i, i * 4, (i + 1) * 4, None) for i in range(3)])
    )
    monkeypatch.setattr(progress, "benchmark_inputs", lambda *a: spec)
    meta = {}
    groups = []
    for seed in (1, 2, 3):
        group = []
        for k in range(3):
            root = tmp_path / f"private{seed}"
            path = root / "eval" / f"ckpt_{k:06}.npz" / ("nominal" if k < 2 else "final")
            group.append(path)
            meta[path] = {
                "method": "xmimic",
                "seed": seed,
                "recipe": "budget30",
                "save": k + 1,
                "saves": 3,
                "seconds": 10 * (k + 1) + seed,
                "stage": path.name,
                "checkpoint_sha256": str(k) * 64,
                "policy_sha256": str(k + 1) * 64,
            }
        groups.append(group)

    def series(path, identity, lengths, methods):
        assert len(lengths) == 3 and identity == ident
        runtime = {"ort": "1", "mujoco": "3.7", "xml_sha256": "1" * 64, "fixture_sha256": "2" * 64}
        return meta[path], runtime, np.array([False] * 3), np.ones((3, 2))

    monkeypatch.setattr(progress, "_load", series)
    return groups, meta


def test_ordered_nominal_triples_share_a_training_run_and_are_path_free(tmp_path, monkeypatch):
    groups, _ = fake_series(tmp_path, monkeypatch)
    report = progress.collect(groups, tmp_path)
    assert report["diagnostic_only"] and report["scope"] == "bones129k"
    assert [s[0]["seed"] for s in report["series"]] == [1, 2, 3]
    assert report["all"]["common"] == 3 and "private" not in str(report)
    with pytest.raises(ValueError):
        progress.collect([groups[0], groups[0]], tmp_path)
    with pytest.raises(ValueError):
        progress.collect([groups[0][::-1]], tmp_path)
    with pytest.raises(ValueError):
        progress.collect([groups[1], groups[0][:2]], tmp_path)


@pytest.mark.parametrize("change", ["recipe", "time", "root", "seed", "method", "stage", "duplicate"])
def test_reject_misaligned_series(tmp_path, monkeypatch, change):
    groups, meta = fake_series(tmp_path, monkeypatch)
    point = groups[1][1]
    if change == "root":
        groups[1][1] = Path("other/eval/example/nominal")
        meta[groups[1][1]] = meta[point]
    elif change == "duplicate":
        groups[1][1] = groups[1][0]
    else:
        field, value = {
            "recipe": ("recipe", "official"),
            "time": ("seconds", 7),
            "seed": ("seed", 1),
            "method": ("method", "partymimic"),
            "stage": ("stage", "dev"),
        }[change]
        meta[point][field] = value
    with pytest.raises(ValueError):
        progress.collect(groups, tmp_path)


def test_cross_recipe_pair_requires_two_terminal_saves(tmp_path, monkeypatch):
    groups, metadata = fake_series(tmp_path, monkeypatch)
    terminal = groups[0][-1]
    official = tmp_path / "different/eval/earlier/nominal"
    metadata[official] = metadata[terminal] | {"recipe": "official", "seconds": 30, "stage": "nominal"}
    result = progress.collect([[official, terminal]], tmp_path)
    assert [s["recipe"] for s in result["series"][0]] == ["official", "budget30"]
    with pytest.raises(ValueError):
        progress.collect([[terminal, official]], tmp_path)
    with pytest.raises(ValueError):
        progress.collect([[official, groups[0][1]]], tmp_path)


def test_read_actual_ledger_exports_and_nominal_replays(tmp_path, monkeypatch, capsys):
    root = tmp_path / "private"
    spec = replace(BONES, clips=3, frames=12)
    monkeypatch.setattr(catalog, "DATASETS", (spec,))
    identity = {
        "scope": spec.scope,
        "protocol": spec.protocol,
        "revision": "local-v003",
        "states": "a" * 64,
        "fixture_sha256": "b" * 64,
        "ids_sha256": selection_digest(range(3)),
        "init": "p_init",
        "split": "full",
    }
    monkeypatch.setattr(
        progress, "selection", lambda *_: (identity, [(i, 4 * i, 4 * (i + 1), None) for i in range(3)])
    )
    info = identity | {
        "status": "completed",
        "recipe": "budget30",
        "seed": 1,
        "method": "xmimic",
        "budget_s": 1800,
        "gpu": "H100",
        "commit": "c" * 40,
        "adapter_sha256": "d" * 64,
    }
    (root / "weights").mkdir(parents=True)
    save(root / "run.json", info)
    replays = []
    saves = []
    for j in range(3):
        weight = root / "weights" / f"ckpt_{j:06}.npz"
        weight.write_bytes(bytes([j]))
        record = {"file": weight.name, "seconds": 31 + j, "sha256": sha(weight)}
        saves.append(record)
        p = root / "eval" / weight.name
        dst = p / "nominal"
        dst.mkdir(parents=True)
        replays.append(str(dst))
        (p / "policy.onnx").write_bytes(bytes([9 - j]))
        (p / "policy.check.npz").write_bytes(b"example")
        export = record | {
            "policy_sha256": sha(p / "policy.onnx"),
            "check_sha256": sha(p / "policy.check.npz"),
        }
        save(p / "export.json", export)
        values = [
            {
                "failed": i == j,
                "steps": 2 if i == j else 3,
                "progress": 2 / 3 if i == j else 1,
                "saturation": 0.0,
                "contact_pairs": 0,
                "foot_slide_cm_s": None,
                "mpjpe_mm": 12 - j,
                "root_xy_cm": 3.0,
            }
            for i in range(3)
        ]
        (dst / "clips.jsonl").write_text(
            "".join(json.dumps({"id": i, "nominal": values[i]}) + "\n" for i in (2, 0, 1))
        )
        save(
            dst / "summary.json",
            identity
            | export
            | {
                "count": 3,
                "xml_sha256": "e" * 64,
                "mujoco": "3.7.0",
                "ort": "1",
                "profiles": {"nominal": aggregate(values)},
            },
        )
    save(root / "checkpoints.json", saves)
    result = tmp_path / "summary.json"
    argv = ["mplay", "nominal-progress", "--store", str(tmp_path), "--series", *replays, "--out", str(result)]
    monkeypatch.setattr(sys, "argv", argv)
    cli.main()
    assert json.loads(capsys.readouterr().out)["common"] == 0
    d = json.loads(result.read_bytes())
    assert d["all"]["runs"][0]["lost"] == [1, 1]
    assert "private" not in result.read_text()
    with pytest.raises(ValueError):
        cli.main()
    (Path(replays[0]).parent / "policy.onnx").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Export"):
        progress.collect([list(map(Path, replays))], tmp_path)
