import json

import numpy as np
import pytest

from mimicplayground import train


def _run(root, *, sets=9, period=320, iteration=2620, mismatch=0):
    weights = root / "weights"
    weights.mkdir()
    (weights / "config.json").write_text(json.dumps({"ws_shards": 8, "ws_swap": period, "seed": 2}))
    order = np.random.RandomState(2).permutation(65).tolist()
    with (weights / "working_sets.jsonl").open("w") as stream:
        for i in range(sets):
            indices = (order[(i * 8 + j) % 65] for j in range(8))
            counts = {f"shard_{k:05d}": 1514 if k == 64 else 2000 for k in indices}
            stream.write(json.dumps({"shards": counts}) + "\n")
    row = {
        "iter": iteration,
        "env_steps": (iteration + 1) * 4096 * 64,
        "iter_s": 0.5,
        "actor_loss": -1.0,
        "critic_loss": 2.0,
        "grad_norm": 0.5,
        "grad_norms": [0.5],
        "rew_mean": 0.9,
        "engine_diag": {
            "nonfinite_rows": 0,
            "nonfinite_cotangent_rows": 0,
            "replay_mismatch_worlds": mismatch,
        },
    }
    (weights / "log.jsonl").write_text(json.dumps(row) + "\n")


def test_ninth_handoff_excludes_the_same_update_save(tmp_path):
    _run(tmp_path)
    records = [{"file": "ckpt_002560.npz", "seconds": 1510.0}]
    (tmp_path / "checkpoints.json").write_text(json.dumps(records))
    result = train.training_metrics(tmp_path, "nablamimic")
    assert result["clips_loaded"] == 129514
    assert result["first_all_shards_update"] == 2560
    assert result["first_all_shards_save_s"] is None
    records.append({"file": "ckpt_002624.npz", "seconds": 1544.5})
    (tmp_path / "checkpoints.json").write_text(json.dumps(records))
    assert train.training_metrics(tmp_path, "nablamimic")["first_all_shards_save_s"] == 1544.5


def test_official_short_run_preserves_partial_coverage(tmp_path):
    _run(tmp_path, sets=2, period=2000, iteration=3100)
    result = train.training_metrics(tmp_path, "nablamimic")
    assert result["shards_loaded"] == 16
    assert result["first_all_shards_update"] is result["first_all_shards_save_s"] is None


def test_official_wrap_uses_its_own_handoff_and_save_schedule(tmp_path):
    _run(tmp_path, sets=21, period=2000, iteration=41100)
    records = [
        {"file": "ckpt_016000.npz", "seconds": 8573.0},
        {"file": "ckpt_016250.npz", "seconds": 8710.0},
    ]
    (tmp_path / "checkpoints.json").write_text(json.dumps(records))
    result = train.training_metrics(tmp_path, "nablamimic")
    assert result["first_all_shards_update"] == 16000
    assert result["first_all_shards_save_s"] == 8710.0


def test_timeout_during_exchange_records_availability_only(tmp_path):
    _run(tmp_path, iteration=2550)
    result = train.training_metrics(tmp_path, "nablamimic")
    assert result["first_all_shards_update"] == 2560
    assert result["first_all_shards_save_s"] is None


@pytest.mark.parametrize("failure", ["mismatch", "order", "size", "missing"])
def test_audit_rejects_inconsistent_log(tmp_path, failure):
    _run(tmp_path, sets=8 if failure == "missing" else 9, mismatch=int(failure == "mismatch"))
    if failure in {"order", "size"}:
        path = tmp_path / "weights/working_sets.jsonl"
        rows = list(map(json.loads, path.read_text().splitlines()))
        shards = rows[-1]["shards"]
        key = next(iter(shards))
        if failure == "order":
            shards[key] = shards.pop(key)
        else:
            shards[key] -= 1
        path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="replay mismatch|shard order|Working-set count"):
        train.training_metrics(tmp_path, "nablamimic")
