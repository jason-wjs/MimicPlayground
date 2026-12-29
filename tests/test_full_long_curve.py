"""Curve denominators stay fixed across all times and both training libraries."""

import copy
import json
import runpy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.scaling_g1_v1 import build, long_curve

BASE = runpy.run_path(str(Path(__file__).with_name("test_full_long3600.py")))


def _trials(mn, party):
    motions, terminal, identity, checked = BASE["_trials"](mn, party)
    history = {3600: terminal}
    for cut in long_curve.CUTS[:-1]:
        trials = history[cut] = copy.deepcopy(terminal)
        for (method, _, seed, scope, profile), (row, records) in trials.items():
            row.update(BASE["digests"](method, seed, scope, cut))
            row["checkpoint_s"] = cut - 18.0 + seed
            row["updates"] = None if method == "mimicnow" else 7 * cut + seed
            for item in records.values():
                item[profile]["mpjpe_mm"] += (3600 - cut) / 900
            if scope == "full323k" and profile == "dr":
                records[10 * (cut // 900) + seed][profile]["failed"] = True
    return motions, history, identity, checked


def example(mn=(1, 2, 3), party=(1, 2, 3)):
    """Return an anonymous example whose terminal data match test_full_long3600.example."""
    return json.loads(json.dumps(long_curve.report(*_trials(mn, party))))


@pytest.mark.parametrize("mn,party", [((1,), ()), ((), (1, 2)), ((1, 2, 3), (1,)), ((1, 2, 3), (1, 2, 3))])
def test_curve_uses_eight_or_twenty_four_way_support_and_exact_terminal_evidence(mn, party):
    curve, last = example(mn, party), BASE["example"](mn, party)
    assert curve["schema"] == "scaling-g1-long-curve-v1" and curve["study"] == "long3600-history"
    assert curve["cuts"] == [900, 1800, 2700, 3600]
    assert len(curve["rows"]) == 4 * len(last["rows"]) and len(curve["pairs"]) == 4 * len(last["pairs"])
    assert len(curve["matched"]) == 4 * len(last["matched"])
    assert all(row["shared_clips"] == (292 if row["profile"] == "dr" else 296) for row in curve["rows"])
    assert all(row["clips"] == (284 if row["profile"] == "dr" else 296) for row in curve["matched"])
    for section in ("rows", "pairs"):
        for item in curve[section]:
            if item["cut_s"] == 3600:
                shared = {k: v for k, v in item.items() if k != "cut_s" and not k.startswith("shared_")}
                assert sum(all(q[k] == v for k, v in shared.items()) for q in last[section]) == 1
    assert "private-" not in json.dumps(curve)


def test_curve_rejects_missing_profiles_and_handles_empty_success_support():
    motions, history, identity, checked = _trials((1, 2, 3), ())
    key = ("mimicnow", "study", 1, "full323k", "dr")
    for row in history[900][key][1].values():
        row["dr"]["failed"] = True
    result = long_curve.report(motions, history, identity, checked)
    for row in result["rows"]:
        if row["profile"] == "dr" and row["seed"] == 1:
            assert row["shared_clips"] == 0 and row["shared_mpjpe_mm"] is None
    for row in result["matched"]:
        if row["profile"] == "dr":
            assert row["clips"] == 0 and row["mean_root_xy_cm"] is None
    history[2700].pop(key)
    with pytest.raises(ValueError, match="Missing policy"):
        long_curve.report(motions, history, identity, checked)


def _archive(root, dataset, method):
    run = BASE["training"](root, method, dataset)
    last = build.compare.read(run / "checkpoints.json")[-1]
    saves = []
    # The 840s label may only become durable after the first 900-second cut.
    for label, elapsed in [(810, 812.0), (840, 926.0), (1770, 1790.0), (2670, 2672.0)]:
        name = f"at_{label:04d}s.pt" if method == "mimicnow" else f"ckpt_{7 * label:06d}.pt"
        path = run / "weights" / name
        path.write_text("weight" + name + dataset.scope)
        record = {"file": name, "seconds": elapsed, "sha256": build.data.sha(path)}
        saves.append(record)
        export = run / "eval" / name
        export.mkdir()
        (export / "policy.onnx").write_text("policy" + name + dataset.scope)
        (export / "policy.check.npz").write_text("fixture")
        (export / "export.json").write_text(
            json.dumps(
                record
                | {
                    "policy_sha256": build.data.sha(export / "policy.onnx"),
                    "check_sha256": build.data.sha(export / "policy.check.npz"),
                }
            )
        )
    (run / "checkpoints.json").write_text(json.dumps([*saves, last]))
    BASE["archive"](run)
    return run


@pytest.mark.parametrize("method", ["mimicnow", "partymimic"])
def test_last_durable_save_excludes_late_exports_and_checks_earlier_weights(tmp_path, method):
    run = _archive(tmp_path, BASE["FULL"], method)
    observed = long_curve.checkpoints(run, {})
    assert [observed[c][-1]["checkpoint_s"] for c in long_curve.CUTS] == [812.0, 1790.0, 2672.0, 3591.0]
    assert observed[900][-1]["updates"] == (None if method == "mimicnow" else 7 * 810)
    saves = build.compare.read(run / "checkpoints.json")
    with (run / "weights" / saves[0]["file"]).open("a") as f:
        f.write("changed")
    with pytest.raises(ValueError, match="Archived weight"):
        long_curve.checkpoints(run, {})


def test_build_from_quarter_hour_manifest_and_reject_a_swapped_replay(tmp_path, monkeypatch):
    motions, history, identity, _ = _trials((1,), ())
    entries = []
    for dataset in (BASE["BONES"], BASE["FULL"]):
        run = _archive(tmp_path, dataset, "mimicnow")
        indexed = long_curve.checkpoints(run, {})
        replays = {}
        for cut in long_curve.CUTS:
            folder = run / str(cut)
            folder.mkdir()
            replays[str(cut)] = [f"{run.name}/{cut}"]
            header = (
                build.identity("testing")
                | identity
                | {
                    "policy_sha256": indexed[cut][2],
                    "profiles": {p: {} for p in build.PROFILES},
                }
            )
            (folder / "summary.json").write_text(json.dumps(header))
        entries.append({"run": run.name, "replays": replays})
    manifest = tmp_path / "private.json"
    manifest.write_text(json.dumps(entries))

    def evidence(store, folder):
        trials = history[int(folder.name)]
        key = ("mimicnow", "study", 1, folder.parent.name)
        rows = {i: {p: trials[*key, p][1][i][p] for p in build.PROFILES} for i in range(len(motions))}
        return build.compare.read(folder / "summary.json"), motions, rows

    monkeypatch.setattr(build.fb, "evidence", evidence)
    curve = long_curve.generate(manifest, tmp_path)
    assert all(r["checkpoint_s"] == 812 for r in curve["rows"] if r["cut_s"] == 900)
    assert len(curve["pairs"]) == 12 and not curve["complete"] and curve["matched"] == []
    entries[0]["replays"]["900"] = entries[0]["replays"]["1800"]
    manifest.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Incompatible policies"):
        long_curve.generate(manifest, tmp_path)


def test_released_curves_end_at_the_same_linked_policies_as_the_one_hour_report():
    from mimicplayground import long_view

    root = Path(build.__file__).parent
    last, curve = [build.compare.read(root / name) for name in ("long3600.json", "long_curve.json")]
    assert long_view.checked(last, curve)
    for report in (last, curve):
        assert report["complete"] and report["seeds_by_method"] == {
            "mimicnow": [1, 2, 3],
            "partymimic": [1, 2, 3],
        }
        text = json.dumps(report)
        assert not any(key in text for key in ("/", "\\", "@", "GPU-", "cache_sha256", "source_sha256"))
        actors = {}
        for row in report["rows"]:
            key = row["method"], row["seed"], row["training_set"], row.get("cut_s", 3600)
            identity = row["policy_sha256"], row["checkpoint_sha256"], row["updates"], row["checkpoint_s"]
            assert actors.setdefault(key, identity) == identity
        assert len(actors) * len(build.PROFILES) == len(report["rows"])
        assert len({identity[0] for identity in actors.values()}) == len(actors)
    for section in ("rows", "pairs"):
        for row in curve[section]:
            if row["cut_s"] != 3600:
                continue
            shared = {k: v for k, v in row.items() if k != "cut_s" and not k.startswith("shared_")}
            assert sum(all(entry[k] == v for k, v in shared.items()) for entry in last[section]) == 1
