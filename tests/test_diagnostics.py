import json
import sys

import pytest

from mimicplayground import cli
from mimicplayground import diagnostics as diag
from mimicplayground.catalog import BONES
from mimicplayground.data import sha
from mimicplayground.evaluate import save


def fixture(tmp_path, monkeypatch):
    run = tmp_path / "secret-rig"
    (run / "weights").mkdir(parents=True)
    ck = run / "weights/ckpt_000003.pt"
    ck.write_bytes(b"example")
    info = {
        "scope": BONES.scope,
        "recipe": "budget30",
        "method": "mimicnow",
        "seed": 1,
        "protocol": BONES.protocol,
        "gpu": "NVIDIA H100, 81559, GPU-private",
        "budget_s": 1800,
        "status": "completed",
        "states": "b" * 64,
        "fixture_sha256": "c" * 64,
        "revision": "local-v003",
        "commit": "d" * 40,
        "adapter_sha256": "e" * 64,
        "command": ["/private/trainer.py"],
    }
    identity = {k: info[k] for k in ("states", "revision", "fixture_sha256", "protocol")}
    identity.update(scope="subset", init="p_init", ids_sha256="f" * 64, split="dev")
    save(run / "run.json", info)
    save(run / "checkpoints.json", [{"file": ck.name, "seconds": 130.1, "sha256": sha(ck)}])
    (run / "weights/train_log.csv").write_text(
        "iteration,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,pi_gradnorm,sim_rew,it_per_s\n3,10,2.2,3.4,0,0,0,0.599,0.5\n"
    )
    summary = dict(
        **identity,
        count=512,
        policy_sha256="3" * 64,
        xml_sha256="4" * 64,
        mujoco="3.7.0",
        ort="1.20",
        onnx_max_abs_error=1e-6,
        profiles={
            k: {
                "failed": 2,
                "steps": 192500,
                "mpjpe_mm": 20.2,
                "joint_mae_deg": 3,
                "root_xy_cm": 4,
                "progress": 0.98,
                "saturation": 0.2,
                "target_rate_rad_s": 0.53,
                "extra": "/private/path",
            }
            for k in ["nominal", "delay20", "dr"]
        },
    )
    rows = {
        i: {
            p: {"failed": i in failed, "mpjpe_mm": (90 if i in failed else value), "path": "/private/path"}
            for p, failed, value in [("nominal", (0, 1), 14), ("delay20", (1, 2), 16), ("dr", (0, 1), 20)]
        }
        for i in range(512)
    }
    monkeypatch.setattr(diag, "replay_evidence", lambda *args, **kwargs: (summary, rows))
    monkeypatch.setattr(diag, "selection", lambda *args: (identity, [(i, 0, 2, None) for i in range(512)]))
    return run, info, summary


def test_read_only_check_of_a_selection_from_a_larger_release(tmp_path, monkeypatch, capsys):
    run, _, _ = fixture(tmp_path, monkeypatch)
    release = tmp_path / "published.json"
    args = ["mplay", "diagnostics", str(run), "--store", str(tmp_path)]
    out = tmp_path / "rebuilt.json"
    monkeypatch.setattr(sys, "argv", [*args, "--out", str(out)])
    cli.main()
    capsys.readouterr()
    data = json.loads(out.read_bytes())
    data["runs"].insert(0, data["runs"][0] | {"seed": 0})
    save(release, data)
    before = {p: sha(p) for p in tmp_path.rglob("*") if p.is_file()}
    check = [*args, "--expect", str(release)]
    monkeypatch.setattr(sys, "argv", check)
    cli.main()
    assert json.loads(capsys.readouterr().out) == {"matched_runs": 1, "published_runs": 2, "clips": 512}
    assert before == {p: sha(p) for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setattr(sys, "argv", [*check, "--out", str(out)])
    with pytest.raises(SystemExit):
        cli.main()


@pytest.mark.parametrize("error", ["identity", "missing", "duplicate", "type", "metrics", "field", "shape"])
def test_expected_histories_must_match_every_rebuilt_field(tmp_path, monkeypatch, error):
    run, _, _ = fixture(tmp_path, monkeypatch)
    actual = diag.collect([run], tmp_path)
    data = json.loads(json.dumps(actual))
    row = data["runs"][0]
    if error == "identity":
        data["ids_sha256"] = "1" * 64
    elif error == "missing":
        row["seed"] += 1
    elif error == "duplicate":
        data["runs"].append(row)
    elif error == "type":
        row["saved"] = True
    elif error == "metrics":
        row["profiles"]["nominal"]["failed"] += 1
    elif error == "field":
        del row["upstream"]
    else:
        data["runs"] = {}
    with pytest.raises(ValueError, match="diagnostic"):
        diag.check_expected(actual, data)


def test_coverage_joins_only_the_matching_ledger_and_accounts_for_the_dev_failure(tmp_path, monkeypatch):
    import shutil

    run, info, summary = fixture(tmp_path, monkeypatch)
    source = tmp_path / "original"
    shutil.copytree(run, source)
    trace = [{"seconds": 130.1, "failure_floor": 0, "full_nominal": False}]

    def audit(folder, *, reference):
        assert folder == source and reference == summary
        return [dict(r) for r in trace]

    monkeypatch.setattr(diag, "nominal_trace", audit)
    assert "nominal_trace" not in diag.collect([run], tmp_path)["runs"][0]
    row = diag.collect([run], tmp_path, coverage_from=[source])["runs"][0]
    assert row["nominal_trace"] == [trace[0] | {"failure_floor": 2}]
    with pytest.raises(ValueError, match="Duplicate"):
        diag.collect([run], tmp_path, coverage_from=[source, source])
    trace[0]["full_nominal"] = True
    with pytest.raises(ValueError, match="contradicts"):
        diag.collect([run], tmp_path, coverage_from=[source])
    trace[0]["full_nominal"] = False
    save(source / "run.json", info | {"seed": 2})
    with pytest.raises(ValueError, match="matching"):
        diag.collect([run], tmp_path, coverage_from=[source])
    save(source / "run.json", info)
    save(source / "checkpoints.json", [])
    with pytest.raises(ValueError, match="ledger"):
        diag.collect([run], tmp_path, coverage_from=[source])


def test_dashboard_resource_samples_are_optional_and_anonymous(tmp_path, monkeypatch):
    run, info, _ = fixture(tmp_path, monkeypatch)
    assert "gpu_samples" not in diag.collect([run], tmp_path)["runs"][0]
    save(run / "run.json", info | {"started_utc": "1970-01-01T00:01:40Z"})
    save(run / "environment.json", {"variables": {"CUDA_VISIBLE_DEVICES": "2", "HOST": "private"}})
    stream = tmp_path / "samples.csv"
    stream.write_text("99,2,99,80000,700\n105,2,93,60000,500\n245,2,100,71000,750\n")
    result = diag.collect([run], tmp_path, gpu_log=stream, period=10)
    obs = result["runs"][0]["gpu_samples"]
    assert obs["period_s"] == 10 and obs["samples"] == 1 and obs["observed_s"] == 11
    assert obs["utilization_pct"] == 93 and obs["peak_sampled_mib"] == 60000
    assert not any(key in json.dumps(result) for key in ("1970", "private", "CUDA", "secret-rig"))


def test_diagnostic_costs_require_the_same_final_dev_replay(tmp_path, monkeypatch):
    run, _, result = fixture(tmp_path, monkeypatch)
    trace = [{"seconds": 130.1, "failure_floor": 2, "full_nominal": False}]
    cost = {"dev": {"saves": 1}}

    def audit(folder, *, reference, costs, trace):
        assert folder == run and reference == result and costs and trace
        return {
            "nominal_trace": [{"seconds": 130.1, "failure_floor": 2, "full_nominal": False}],
            "subset_costs": cost,
        }

    monkeypatch.setattr(diag, "coverage", audit)
    with pytest.raises(ValueError, match="--coverage-from"):
        diag.collect([run], tmp_path, coverage_costs=True)
    source = run / "eval/ckpt_000003.pt/dev/summary.json"
    source.parent.mkdir(parents=True)
    save(source, result | {"policy_sha256": "f" * 64})
    with pytest.raises(ValueError, match="same final dev"):
        diag.collect([run], tmp_path, coverage_from=[run], coverage_costs=True)
    save(source, result)
    out = diag.collect([run], tmp_path, coverage_from=[run], coverage_costs=True)
    assert out["runs"][0]["subset_costs"] == cost
    assert out["runs"][0]["nominal_trace"] == trace
    assert "private" not in json.dumps(out)


def test_complete_dev_evidence_is_explicitly_unranked_and_private_details_stay_local(tmp_path, monkeypatch):
    run, _, _ = fixture(tmp_path, monkeypatch)
    result = diag.collect([run], tmp_path)
    assert result["diagnostic_only"] is True and result["clips"] == 512
    assert result["scope"] == BONES.scope
    (row,) = result["runs"]
    assert row["checkpoint_s"] == 130.1 and row["profiles"]["nominal"]["failed"] == 2
    assert row["last_logged_iteration"] == 3 and row["saved"] == 1
    assert not any(s in json.dumps(result) for s in ("private", "secret-rig", "ckpt_", "pareto"))
    with pytest.raises(ValueError):
        diag.collect([run, run], tmp_path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("protocol", "other"),
        ("status", "running"),
        ("seed", -1),
        ("scope", "smoke"),
        ("states", "other"),
        ("budget_s", 2000),
        ("timing_eligible", False),
    ],
)
def test_rejects_incompatible_or_incomplete_run(tmp_path, monkeypatch, key, value):
    run, info, _ = fixture(tmp_path, monkeypatch)
    save(run / "run.json", info | {key: value})
    with pytest.raises(ValueError):
        diag.collect([run], tmp_path)


def test_rejects_changed_checkpoint_or_selection(tmp_path, monkeypatch):
    run, _, record = fixture(tmp_path, monkeypatch)
    record["ids_sha256"] = "a" * 64
    with pytest.raises(ValueError):
        diag.collect([run], tmp_path)
    record["ids_sha256"] = "f" * 64
    (run / "weights/ckpt_000003.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        diag.collect([run], tmp_path)


def test_dev_condition_overlap_survives_equal_failure_counts(tmp_path, monkeypatch):
    from mimicplayground.dashboard import dev_groups

    run, _, _ = fixture(tmp_path, monkeypatch)
    data = diag.collect([run], tmp_path)
    pairs = data["runs"][0]["relative_to_nominal"]
    assert pairs["delay20"] == {
        "lost": 1,
        "recovered": 1,
        "common_success": 509,
        "nominal_mpjpe_mm": 14,
        "mpjpe_mm": 16,
    }
    assert pairs["dr"]["common_success"] == 510
    assert pairs["dr"]["lost"] == pairs["dr"]["recovered"] == 0
    file = tmp_path / "report.json"
    save(file, data)
    assert dev_groups([file])[0]["runs"][0]["relative_to_nominal"] == pairs
    for key, value in (
        ("lost", 0),
        ("recovered", 3),
        ("lost", True),
        ("common_success", 510),
        ("mpjpe_mm", -1),
        ("nominal_mpjpe_mm", None),
        ("ids", [1000, 2000]),
    ):
        data["runs"][0]["relative_to_nominal"] = pairs | {"delay20": pairs["delay20"] | {key: value}}
        save(file, data)
        with pytest.raises(ValueError):
            dev_groups([file])


def test_dev_condition_no_common_motion():
    from mimicplayground.conditions import dev_changes

    rows = {
        i: {k: {"failed": k == "nominal", "mpjpe_mm": 4} for k in ("nominal", "delay20", "dr")}
        for i in (24, 50)
    }
    result = dev_changes(rows)
    assert result["delay20"]["common_success"] == 0
    assert result["delay20"]["recovered"] == 2
    assert result["dr"]["mpjpe_mm"] is result["dr"]["nominal_mpjpe_mm"] is None
