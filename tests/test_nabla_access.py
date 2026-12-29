"""A policy's opportunities to train depend on the order at its actual save."""

import json
from copy import deepcopy
from itertools import combinations

import numpy as np
import pytest

from mimicplayground import nabla
from mimicplayground import nabla_access as study
from mimicplayground.catalog import BONES
from mimicplayground.compare import IDENTITY
from mimicplayground.data import sha
from mimicplayground.evaluate import save
from mimicplayground.sim import PROFILES


def test_seed_shards_align_with_the_real_shuffled_cache_including_the_short_shard():
    masks = study.membership()
    assert np.bincount(masks, minlength=8).tolist() == [55514, 20000, 14000, 8000, 18000, 4000, 10000, 0]
    for number, (_, indices) in enumerate(nabla.shards(range(BONES.clips))):
        for i in range(3):
            expected = number in np.random.RandomState(i + 1).permutation(65)[:16]
            assert np.all(((masks[indices] & (1 << i)) > 0) == expected)
    for (i, j), size in zip(combinations(range(3), 2), [24000, 28000, 22000], strict=True):
        assert np.count_nonzero((masks & 1 << i > 0) & (masks & 1 << j == 0)) == size


def test_motion_weighting_then_direction_weighting_and_the_third_seed():
    order = np.array([1, 1, 1, 5, 2, 2, 6, 6, 0, 3], dtype=np.uint8)
    # One shared failure and one third-policy failure remove two errors but keep all failure denominators.
    failures = np.array([1, 4, 0, 0, 2, 2, 3, 0, 0, 4])
    trials = []
    for i in range(3):
        x = np.arange(len(order)) * i
        trials.append(({"nominal": np.stack([x, x * 2], axis=1)}, {"nominal": (failures & (1 << i)) > 0}))
    record = study.profile(order, trials, "nominal")
    a, b, c = study.summarize(record)
    assert [a["seeds"], b["seeds"], c["seeds"]] == [[1, 2], [1, 3], [2, 3]]
    left, right = a["directions"]
    assert left == {"count": 4, "failed": [1, 0], "common": 2, "mpjpe_mm": [0, 2.5], "root_xy_cm": [0, 5]}
    assert right == {"count": 4, "failed": [3, 1], "common": 1, "mpjpe_mm": [7, 0], "root_xy_cm": [14, 0]}
    assert a["balanced"] == {"failure_pp": 37.5, "mpjpe_mm": 2.25, "root_xy_cm": 4.5}
    assert c["balanced"]["mpjpe_mm"] is None
    assert c["balanced"]["failure_pp"] is not None


def test_one_empty_direction_has_no_balanced_estimate():
    trials = [({"nominal": np.zeros((2, 2))}, {"nominal": np.zeros(2, bool)}) for _ in range(3)]
    first, *_ = study.summarize(study.profile(np.array([1, 1]), trials, "nominal"))
    assert first["directions"][1]["count"] == 0
    assert all(x is None for x in first["balanced"].values())


@pytest.fixture
def recorded():
    ranked, names = {}, []
    for i, update in enumerate([3000, 2750, 2750]):
        name = f"nablamimic-official-s{i + 1}"
        names.append(name)
        source = {
            "upstream": "b" * 40,
            "adapter_sha256": "c" * 64,
            "nabla_train_sha256": "d" * 64,
            "nabla_adapter_sha256": "e" * 64,
            "nabla_cache_sha256": "f" * 64,
            "policy_sha256": str(i) * 64,
            "checkpoint_sha256": str(i + 3) * 64,
        }
        manifest = dict.fromkeys(IDENTITY, "test") | {
            "scope": BONES.scope,
            "protocol": BONES.protocol,
            "clips": BONES.clips,
            "frames": BONES.frames,
            "recipe": "official",
            "runs": {name: source},
            "gpu": "H100",
            "memory_mib": 81559,
            "driver": "test",
            "budget_s": 1800,
            "ordered_names_sha256": "1" * 64,
            "index_sha256": "2" * 64,
            "rules_sha256": "3" * 64,
        }
        row = {
            "run": name,
            "seed": i + 1,
            "method": "nablamimic",
            "recipe": "official",
            "seconds": 1700 + i,
            "count": BONES.clips,
            "shards_loaded": 16,
            "clips_loaded": 32000,
            "last_logged_iteration": update + 20,
        }
        ranked[BONES.scope, "nablamimic", "official", i + 1] = manifest, row
    totals = {"failure_patterns": [BONES.clips - 1, 1, 0, 0, 0, 0, 0, 0]}
    group = {
        "scope": BONES.scope,
        "recipe": "official",
        "cohort": "comparison",
        "conditions": {
            "repeatability": {
                "nablamimic": {
                    "runs": names,
                    "profiles": {p: deepcopy(totals) for p in PROFILES},
                }
            }
        },
    }
    count = [55514, 20000, 14000, 8000, 18000, 4000, 10000, 0]
    failures = [[n] + [0] * 7 for n in count]
    failures[1][:2] = [19999, 1]
    row = {
        "failures": failures,
        "mpjpe_mm": [[10, 11, 12] for _ in range(7)] + [None],
        "root_xy_cm": [[3, 4, 5] for _ in range(7)] + [None],
    }
    _, stamp = study.policies(ranked, "official")
    data = {
        "schema": study.SCHEMA,
        "recipe": "official",
        "cohort_sha256": stamp,
        "updates": [3000, 2750, 2750],
        "profiles": {p: deepcopy(row) for p in PROFILES},
    }
    return ranked, group, data


def test_attach_to_matching_formal_group_only(recorded, tmp_path):
    ranked, group, data = recorded
    f = tmp_path / "official.json"
    save(f, data)
    other = {"scope": BONES.scope, "recipe": "official", "cohort": "calibration"}
    study.attach([f], ranked, [other, group])
    assert "nabla_access" not in other
    view = group["nabla_access"]
    assert view["updates"] == data["updates"]
    assert len(view["profiles"]["dr"]) == 3
    assert view["profiles"]["nominal"][0]["balanced"]["failure_pp"] == pytest.approx(50 / 24000)
    with pytest.raises(ValueError):
        study.attach([f], ranked, [other, group])


@pytest.mark.parametrize(
    "fault",
    [
        "schema",
        "seed_order",
        "implementation",
        "policy",
        "cohort",
        "profile",
        "missing",
        "negative",
        "boolean",
        "margin",
        "order",
        "nan",
        "spurious",
        "foreign",
        "handoff",
        "late",
        "wrong_amount",
        "recipe",
    ],
)
def test_publication_checks_both_margins_provenance_and_actor_timing(recorded, fault):
    ranked, group, data = recorded
    r = data["profiles"]["dr"]
    manifest, row = next(iter(ranked.values()))
    source = manifest["runs"][row["run"]]
    if fault == "schema":
        data["schema"] += "1"
    if fault == "seed_order":
        group["conditions"]["repeatability"]["nablamimic"]["runs"].reverse()
    if fault == "implementation":
        source["nabla_adapter_sha256"] = "a" * 64
    if fault == "policy":
        source["policy_sha256"] = "8" * 64
    if fault == "cohort":
        data["cohort_sha256"] = "d" * 64
    if fault == "profile":
        del data["profiles"]["delay20"]
    if fault == "missing":
        r["failures"].pop()
    if fault == "negative":
        r["root_xy_cm"][5][1] = -0.1
    if fault == "boolean":
        r["failures"][1][1] = True
    if fault == "margin":
        r["failures"][1][:2] = [20000, 0]
    if fault == "order":
        r["failures"].reverse()
    if fault == "nan":
        r["mpjpe_mm"][0][0] = float("nan")
    if fault == "spurious":
        r["mpjpe_mm"][7] = [1, 2, 3]
    if fault == "foreign":
        r["ids"] = [0]
    if fault == "handoff":
        data["updates"][0] = 2000
    if fault == "late":
        data["updates"][0] = 3250
    if fault == "wrong_amount":
        row["clips_loaded"] -= 1
    if fault == "recipe":
        data["recipe"] = "budget30"
    with pytest.raises(ValueError):
        study.checked(data, ranked, group)


@pytest.fixture
def private_run(recorded, tmp_path):
    ranked, _, _ = recorded
    root = tmp_path / "train"
    w = root / "weights"
    w.mkdir(parents=True)
    manifest, row = next(iter(ranked.values()))
    source = manifest["runs"][row["run"]]
    save(
        root / "run.json",
        {
            **{k: source[k] for k in study.TRACKED},
            **{k: row[k] for k in ("method", "recipe", "seed")},
            "budget_s": 1800,
            "status": "completed",
            "scope": BONES.scope,
            "protocol": BONES.protocol,
            "states": manifest["states"],
            "commit": source["upstream"],
        },
    )
    save(w / "config.json", {"seed": 1, "ws_shards": 8, "ws_swap": 2000, "ckpt_every": 250})
    (w / "log.jsonl").write_text(
        json.dumps(
            {
                "iter": 3020,
                "env_steps": 150000,
                "actor_loss": 0.1,
                "critic_loss": 0.4,
                "grad_norm": 0.1,
                "grad_norms": [0.1],
                "iter_s": 0.6,
                "rew_mean": 1.0,
                "engine_diag": {
                    "replay_mismatch_worlds": 0,
                    "nonfinite_rows": 0,
                    "nonfinite_cotangent_rows": 0,
                },
            }
        )
        + "\n"
    )
    order = np.random.RandomState(1).permutation(65)
    (w / "working_sets.jsonl").write_text(
        "".join(
            json.dumps({"shards": {f"shard_{i:05d}": 2000 for i in order[t : t + 8]}}) + "\n" for t in (0, 8)
        )
    )
    name = "ckpt_003000.npz"
    (w / name).write_bytes(b"actor")
    source["checkpoint_sha256"] = sha(w / name)
    last = {"file": name, "seconds": row["seconds"], "sha256": source["checkpoint_sha256"]}
    save(root / "checkpoints.json", [last])
    folder = root / "eval" / name
    folder.mkdir(parents=True)
    (folder / "policy.onnx").write_bytes(b"policy")
    (folder / "policy.check.npz").write_bytes(b"checks")
    source["policy_sha256"] = sha(folder / "policy.onnx")
    save(
        folder / "export.json",
        last | {"policy_sha256": source["policy_sha256"], "check_sha256": sha(folder / "policy.check.npz")},
    )
    return root, (manifest, row, source), folder


@pytest.mark.parametrize("fault", ["none", "handoff", "seed", "save", "policy", "nonce", "older"])
def test_private_audit_checks_the_actual_shard_order_and_actor(private_run, fault):
    root, policy, folder = private_run
    if fault == "none":
        assert study._source(root, policy) == (3000, folder / "final")
        return
    if fault == "handoff":
        journal = root / "weights/working_sets.jsonl"
        journal.write_text("\n".join(reversed(journal.read_text().splitlines())))
    if fault == "seed":
        config = root / "weights/config.json"
        save(config, json.loads(config.read_text()) | {"seed": True})
    if fault == "save":
        (root / "weights" / folder.name).write_bytes(b"changed")
    if fault == "policy":
        (folder / "policy.onnx").write_bytes(b"changed")
    if fault == "nonce":
        policy[2]["policy_sha256"] = "0" * 64
    if fault == "older":
        with pytest.raises(ValueError):
            study._check_save("official", policy[1], 2750)
        return
    with pytest.raises(ValueError):
        study._source(root, policy)


def test_budget30_actor_has_to_postdate_the_ninth_working_set():
    point = {"shards_loaded": 65, "clips_loaded": BONES.clips, "last_logged_iteration": 2600}
    with pytest.raises(ValueError):
        study._check_save("budget30", point, 2560)
    study._check_save("budget30", point | {"last_logged_iteration": 2620}, 2624)
