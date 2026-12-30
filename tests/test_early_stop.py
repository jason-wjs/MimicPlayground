"""Legacy BONES first-failure jobs can exclude a perfect score and nothing more."""

import json
from pathlib import Path

import pytest

from mimicplayground import boards, coverage_view, evaluate, subset_check
from mimicplayground.catalog import BONES, FULL
from mimicplayground.data import sha
from mimicplayground.nominations import selection_digest


def record(root, ids, failures, *, batch=4, workers=3):
    weights = root / "weights"
    weights.mkdir()
    name = "ckpt_000001.npz"
    (weights / name).write_bytes(b"saved")
    ck = {"seconds": 3.0, "sha256": sha(weights / name), "file": name}
    evaluate.save(root / "checkpoints.json", [ck])
    info = {
        "protocol": BONES.protocol,
        "scope": BONES.scope,
        "method": "xmimic",
        "revision": "local-v003",
        "fixture_sha256": "f" * 64,
        "states": "e" * 64,
        "seed": 2,
        "recipe": "budget30",
        "status": "completed",
        "gpu": "H100",
        "budget_s": 1800,
    }
    evaluate.save(root / "run.json", info)
    path = root / "eval" / name / "witness"
    path.mkdir(parents=True)
    policy, check = path.parent / "policy.onnx", path.parent / "policy.check.npz"
    policy.write_bytes(b"policy")
    check.write_bytes(b"reference")
    evaluate.save(
        path.parent / "export.json", ck | {"policy_sha256": sha(policy), "check_sha256": sha(check)}
    )
    rows = []
    for i in ids:
        length = 150 - i
        steps = length if i not in failures else 10
        rows.append(
            {
                "id": i,
                "nominal": {
                    "failed": i in failures,
                    "steps": steps,
                    "progress": steps / length,
                    "saturation": 0.1,
                    "contact_pairs": 0,
                    "foot_slide_cm_s": None,
                    "mpjpe_mm": 8.0,
                    "joint_mae_deg": 0.5,
                    "target_rate_rad_s": 1.0,
                    "end_effector_mm": 8.0,
                    "root_xy_cm": 1.0,
                },
            }
        )
    (path / "clips.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    meta = {
        **{k: info[k] for k in ("protocol", "revision", "states", "fixture_sha256")},
        "ids_sha256": selection_digest(ids),
        "scope": "subset",
        "split": "witness",
        "init": "p_init",
        "xml_sha256": "c" * 64,
        "count": len(rows),
        "policy_sha256": sha(policy),
        "mujoco": "3.7.0",
        "ort": "1.21.0",
        "onnx_max_abs_error": 0.000001,
        "batch": batch,
        "workers": workers,
        "replay_s": 42.5,
        "profiles": {"nominal": evaluate.aggregate([row["nominal"] for row in rows])},
    }
    evaluate.save(path / "summary.json", meta)
    return path, meta, ck, info


def test_finished_groups_in_arrival_order_can_only_rule_out_perfection(tmp_path):
    ids = [*range(16, 32), *range(16)]
    path, meta, ck, info = record(tmp_path, ids, range(16), batch=16)
    assert boards.evidence(path.parent, "witness", ck, info) == meta
    audit = boards.coverage(tmp_path, trace=True, costs=True)
    assert audit["nominal_trace"] == [{"seconds": 3.0, "failure_floor": 1, "full_nominal": False}]
    assert audit["milestones"]["100"]["status"] == "not_reached"
    assert audit["milestones"]["99.99"]["status"] == "unresolved"
    assert boards.unresolved(tmp_path, "99.99")[0] == [ck["file"]]
    cost = audit["subset_costs"]["early_stop"]
    assert cost["clip_replays"] == 32 and cost["replay_s"] == 42.5
    assert cost["unique_exclusions"] == {"99": 0, "99.9": 0, "99.99": 0, "100": 1}
    assert boards.evidence(path.parent, "witness", ck, info)["profiles"]["nominal"]["failed"] == 16


@pytest.mark.parametrize(
    ("ids", "failures", "change"),
    [
        ([4, 5, 6, 7, 0, 1, 2, 3], [], {}),
        ([4, 5, 6, 7, 0, 1, 2, 3], [5, 2], {}),
        ([4, 5, 6, 7, 0, 1, 2, 3], [2], {"workers": 1}),
        ([4, 5, 6, 7, 0, 1, 2, 3], [2], {"ids_sha256": selection_digest(list(range(8)))}),
        ([4, 7, 6, 5, 0, 1, 2, 3], [2], {}),
        ([4, 5, 6, 7, 0, 1, 2], [1], {}),
        ([4, 5, 6, 7, 0, 1, 2, 3], [2], {"batch": True}),
        ([4, 5, 6, 7, 0, 1, 2, 3], [2], {"workers": 0}),
        ([4, 5, 6, 7, 0, 1, 2, 3], [2], {"workers": 100000}),
        ([4, 5, 6, 7, 0, 1, 2, 3], [2], {"replay_s": 0}),
        ([4, 5, 6, 7, 0, 1, 2, 3], [2], {"baseline_sha256": "e" * 64}),
        ([4, 5, 6, 7, 0, 1, 2, 3], [2], {"nomination_sha256": "e" * 64}),
        ([4, 5, 6, 7, 0, 1, 2, 3], [2], {"witness_split": None}),
        ([4, 5, 6, 7, 0, 1, 2, 3], [2], {"implementation": {}}),
    ],
)
def test_rejects_incomplete_misordered_or_unbound_witnesses(tmp_path, ids, failures, change):
    path, meta, ck, info = record(tmp_path, ids, failures)
    evaluate.save(path / "summary.json", meta | change)
    with pytest.raises(ValueError):
        boards.evidence(path.parent, "witness", ck, info)


def test_short_final_library_batch_can_arrive_first(tmp_path):
    from mimicplayground.early_stop import verify_library

    ids = [12, 13, 4, 5, 6, 7]
    path, meta, ck, info = record(tmp_path, ids, [5])
    _, rows = boards.replay_evidence(path.parent, "witness", ck, info)
    lengths = {i: 150 - i for i in range(14)}
    verify_library(meta, rows, lengths)
    with pytest.raises(ValueError, match="batch"):
        verify_library(meta, rows, lengths | {0: 141})
    with pytest.raises(ValueError, match="outcome"):
        verify_library(meta, rows, lengths | {5: 146})


def test_readers_check_actual_neighbors_even_when_only_an_omitted_duration_changes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1])
    from tools import batch_context

    ids = [12, 13, 4, 5, 6, 7]
    path, meta, ck, info = record(tmp_path, ids, [5])
    _, rows = boards.replay_evidence(path.parent, "witness", ck, info)
    lengths = {i: 150 - i for i in range(14)}

    def evidence(folder, stage, ck, info, **kwargs):
        if stage == "nominal":
            return meta | {"scope": BONES.scope, "split": "full"}, rows
        return boards.replay_evidence(folder, stage, ck, info, **kwargs)

    monkeypatch.setattr(subset_check, "replay_evidence", evidence)

    def measure():
        return subset_check._measure(tmp_path, info, None, "witness", "nominal", {}, lengths, None)[1]

    def private():
        bounds = [(i, 0, length + 1, None) for i, length in lengths.items()]
        return batch_context._read(path.parent, "witness", ck, info, {}, bounds)

    assert measure()["profiles"]["nominal"]["both_failed"] == 1
    assert private()[1][5]["failed"]
    lengths[0] = 141
    for check in (measure, private):
        with pytest.raises(ValueError, match="batch"):
            check()


def test_complete_replay_supersedes_stopped_result_but_preserves_its_work(tmp_path, monkeypatch):
    path, meta, *_ = record(tmp_path, list(range(4)), [2])
    (path.parent / "nominal").mkdir()
    evaluate.save(path.parent / "nominal/summary.json", {})
    original = boards.evidence

    def evidence(folder, stage, *args):
        if stage == "nominal":
            return meta | {"count": BONES.clips, "profiles": {"nominal": {"failed": 0}}}
        return original(folder, stage, *args)

    monkeypatch.setattr(boards, "evidence", evidence)
    result = boards.coverage(tmp_path, trace=True, costs=True)
    assert result["nominal_trace"] == [{"seconds": 3.0, "failure_floor": 0, "full_nominal": True}]
    assert result["subset_costs"]["early_stop"]["unique_exclusions"]["100"] == 0


def test_stopped_replay_is_private_to_bones_and_cannot_replace_a_complete_result(tmp_path):
    path, meta, ck, info = record(tmp_path, list(range(4)), [2])
    path.rename(path.with_name("witness-" + "c" * 64))
    with pytest.raises(ValueError):
        boards.evidence(path.parent, "witness-" + "c" * 64, ck, info)
    path.with_name("witness-" + "c" * 64).rename(path)
    full = {"protocol": FULL.protocol, "index_sha256": "3" * 64, "names_sha256": "2" * 64}
    evaluate.save(path / "summary.json", meta | full)
    with pytest.raises(ValueError):
        boards.evidence(path.parent, "witness", ck, info | full | {"scope": FULL.scope})


@pytest.mark.parametrize("invalid", ["full", "repeat", "lower", "complete", None])
def test_stopped_work_can_be_larger_than_the_fixed_screen(invalid):
    trace = [{"seconds": 3.0, "failure_floor": 16, "full_nominal": False}]
    levels = boards.trace_levels(trace, BONES.scope)
    zeros = dict.fromkeys(levels, 0)
    dev = {
        "saves": 1,
        "clip_replays": 1536,
        "steps": 300000,
        "replay_s": 400.0,
        "min_workers": 1,
        "max_workers": 2,
        "unique_exclusions": zeros,
    }
    stopped = dev | {"clip_replays": 50000, "unique_exclusions": zeros | {"100": 1}}
    data = {"dev": dev, "early_stop": stopped}
    if invalid == "repeat":
        stopped.update(replays=2)
    if invalid == "lower":
        stopped["unique_exclusions"]["99.99"] = 1
    if invalid == "complete":
        stopped.update(clip_replays=BONES.clips)
    if invalid:
        with pytest.raises(ValueError):
            coverage_view.costs(data, trace, levels, FULL if invalid == "full" else BONES)
    else:
        assert coverage_view.costs(data, trace, levels, BONES)["early_stop"]["clip_replays"] == 50000
