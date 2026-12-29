import json
from pathlib import Path

import pytest

from mimicplayground.catalog import BONES
from mimicplayground.evaluate import save


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    import nabla_transition as study

    run = tmp_path / "run"
    weights = run / "weights"
    windows = tmp_path / "windows"
    weights.mkdir(parents=True)
    save(
        run / "run.json",
        {
            "scope": BONES.scope,
            "seed": 0,
            "commit": study.REVISION,
            "started_utc": "1970-01-01T00:00:00Z",
            "private": "exclude-me",
        },
    )
    save(
        weights / "config.json",
        {
            "seed": 0,
            "action_rate_space": "setpoint",
            "ws_swap": 2000,
            "ws_shards": 8,
            "ckpt_every": 250,
        },
    )
    with (weights / "log.jsonl").open("w") as f:
        for i in range(42990, 44501, 10):
            row = {
                **dict.fromkeys(study.TERMS, 0.0),
                "iter": i,
                "wall_s": i * 0.4 + 0.4,
                "actor_loss": -9,
                "critic_loss": 2.5 if i == 43670 else 0.1,
                "grad_norm": 0.1,
                "rew_mean": -1 if i == 43650 else 0,
                "rew/action_rate": -1 if i == 43650 else 0,
                "term_rate": 0.01,
                "engine_diag": {
                    "nonfinite_rows": 0,
                    "nonfinite_cotangent_rows": 0,
                    "replay_mismatch_worlds": 0,
                },
                "env_steps": (i + 1) * 4096 * 64,
                "replay_fill": 4096 * min(1000, 1 + int((i % 2000 + 1) / 0.4)),
                "private": "exclude-me",
            }
            print(json.dumps(row), file=f)
    save_row = json.dumps({"loaded_utc": 17679.1, "wait_s": 0.01, "shards": ["exclude-me"]})
    (weights / "working_sets.jsonl").write_text((save_row + "\n") * 23)
    for u in study.UPDATES:
        folder = windows / f"update-{u}"
        folder.mkdir(parents=True)
        save(folder / "window.json", {"clock": "updates", "files": {"policy.onnx": str(u)}})

    def verify(root, path):
        assert root == run
        u = int(path.name.split("-")[-1])
        return {"updates": u, "trainer_s": 0.4 * u, "observer_s": 0.4 * u + 80}

    monkeypatch.setattr(study, "verify", verify)
    return study, run, windows


def test_shifted_log_alignment_and_anonymous_fields(example):
    study, run, windows = example
    result = study.report(run, windows)
    assert len(result["trace"]) == 151
    assert result["extrema_iterations"]["rew_mean"] == 43650
    assert result["extrema_iterations"]["critic_loss"] == 43670
    assert "exclude-me" not in json.dumps(result)
    event = result["snapshots"][3]
    assert event["updates"] == 44000
    assert event["before"]["iter"] == 43990 and event["before"]["replay_rows"] == 1000
    assert event["after"]["iter"] == 44000 and event["after"]["replay_rows"] == 3


@pytest.mark.parametrize("bad", ["missing", "partial", "inconsistent", "clock", "time"])
def test_reject_misaligned_logs_and_changed_rewards(example, bad):
    study, run, windows = example
    path = run / "weights/log.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    if bad == "missing":
        del rows[2]
    elif bad == "partial":
        rows.pop()
    elif bad == "inconsistent":
        rows[1]["rew_mean"] = -1
    elif bad == "clock":
        rows[1]["wall_s"] -= 1
    else:
        (run / "weights/working_sets.jsonl").write_text('{"loaded_utc": 3, "wait_s": 1}\n' * 23)
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError):
        study.report(run, windows)
