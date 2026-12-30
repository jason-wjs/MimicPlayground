"""Faster report assembly must preserve every public byte and validate the same inputs."""

import json
import sys
from dataclasses import replace

import numpy as np
import pytest

from mimicplayground import (
    boards,
    catalog,
    cli,
    compare,
    conditions,
    evaluate,
    pair_decisions,
    replay_columns,
    report,
)
from mimicplayground.data import sha
from mimicplayground.nominations import selection_digest
from mimicplayground.sim import PROFILES

N = 73


def rows(code, n=N, *, failures=True, contact=True):
    random = np.random.default_rng(code)
    clips = {}
    for i in random.permutation(n).tolist():
        values = {}
        for j, p in enumerate(PROFILES):
            slip = contact and (i + code + j) % 3 != 0
            total = 3 + (i % 37)
            fail = failures and ((i * 3 + code + j) % 15 == 1 or i == 6)
            steps = total // 2 if fail else total
            values[p] = {
                "failed": fail,
                "steps": steps,
                "progress": steps / total,
                "mpjpe_mm": random.random() * 10,
                "root_xy_cm": random.random(),
                "end_effector_mm": random.random(),
                "joint_mae_deg": random.random(),
                "saturation": random.random() / 100,
                "target_rate_rad_s": random.random() * 20,
                "contact_pairs": int(slip),
                "foot_slide_cm_s": random.random() if slip else None,
            }
        clips[i] = values
    return clips


@pytest.mark.parametrize("size", [1, 2, 3, 5, 32, 73, 357])
@pytest.mark.parametrize("case", ["paired", "passes", "no_overlap", "no_contact", "one_contact"])
def test_compact_pair_reductions_match_the_standard_report_exactly(size, case):
    left = rows(42, size, contact=case != "no_contact", failures=case != "passes")
    right = rows(57, size, contact=case not in ("no_contact", "one_contact"), failures=case != "passes")
    if case == "no_overlap":
        for row in left.values():
            for trial in row.values():
                trial["failed"] = True
    a, b = replay_columns.pack(left), replay_columns.pack(right)
    for p in PROFILES:
        assert replay_columns.paired(a[p], b[p]) == compare.paired(left, right, p)
    expected = pair_decisions.sample(left)
    for k, v in expected.items():
        np.testing.assert_equal(a["nominal"][k], v)


def record(root, method, seed, n=N):
    code = seed + (35 if method == "xmimic" else 1)
    spec = catalog.BONES
    identity = {
        "protocol": spec.protocol,
        "revision": spec.revision,
        "fixture_sha256": "c" * 64,
        "states": "e" * 64,
    }
    info = identity | {
        "method": method,
        "scope": spec.scope,
        "recipe": "official",
        "seed": seed,
        "status": "completed",
        "gpu": "NVIDIA H100, 81559, private",
        "budget_s": 1800,
        "commit": "a" * 40,
        "adapter_sha256": "9" * 64,
        "party_loader_sha256": None,
    }
    (root / "weights").mkdir(parents=True)
    evaluate.save(root / "run.json", info)
    evaluate.save(root / "environment.json", {"driver": "test"})
    name = "ckpt_000001.npz"
    w = root / "weights" / name
    w.write_text(str(code))
    ck = {"file": name, "seconds": float(code), "sha256": sha(w)}
    evaluate.save(root / "checkpoints.json", [ck])
    base = root / "eval" / name
    base.mkdir(parents=True)
    policy, check = base / "policy.onnx", base / "policy.check.npz"
    policy.write_text(str(code))
    check.write_text(str(code))
    evaluate.save(base / "export.json", ck | {"policy_sha256": sha(policy), "check_sha256": sha(check)})
    for stage, count, profiles in (("final", n, PROFILES), ("latency", 32, ("nominal",))):
        d = base / stage
        d.mkdir()
        samples = rows(code, count)
        summary = identity | {
            "policy_sha256": sha(policy),
            "init": "p_init",
            "ort": "test",
            "mujoco": "test",
            "xml_sha256": "d" * 64,
            "ids_sha256": selection_digest(range(count)),
            "count": count,
            "scope": spec.scope if stage == "final" else "subset",
            "split": "full" if stage == "final" else "quick",
            "batch": 1,
            "workers": 1,
            "replay_s": 8,
            "onnx_max_abs_error": 1e-6,
            "profiles": {p: evaluate.aggregate([s[p] for s in samples.values()]) for p in profiles},
        }
        if stage == "latency":
            steps = summary["profiles"]["nominal"]["steps"]
            np.save(d / "latency_ms.npy", np.ones(steps))
            summary["latency"] = {"samples": steps, "p99_ms": 1.0, "cpu": "cpu", "affinity": [1]}
        evaluate.save(d / "summary.json", summary)
        with (d / "clips.jsonl").open("w") as f:
            for i, trial in samples.items():
                print(json.dumps({"id": i, **{p: trial[p] for p in profiles}}), file=f)
    return base / "final"


@pytest.fixture
def tiny(monkeypatch):
    durations = sum(i % 37 + 4 for i in range(N))
    monkeypatch.setattr(catalog, "DATASETS", (replace(catalog.BONES, clips=N, frames=durations),))
    monkeypatch.setattr(boards, "training_metrics", lambda *args: {})
    monkeypatch.setattr(replay_columns, "limits", lambda: {"available_mib": 32768, "cpus": 4})


def test_compact_report_reads_each_final_once_and_releases_identical_bytes(tmp_path, monkeypatch, tiny):
    roots = [tmp_path / f"{m}-{s}" for m in ("partymimic", "xmimic") for s in (1, 2, 3)]
    paths = [record(root, root.name.split("-")[0], int(root.name[-1])) for root in roots]

    def build(dest, **options):
        data = boards.boards(boards.load_runs(roots, False, **options))
        data["scope"] = catalog.BONES.scope
        report.release(dest, roots, data, "partymimic", paired_conditions=True, **options)
        return json.dumps(data, allow_nan=False), {p.name: p.read_bytes() for p in dest.iterdir()}

    slow = build(tmp_path / "serial")
    observed = []

    def reader(path):
        if path.name == "final":
            observed.append(path)
        return compare.replay(path)

    monkeypatch.setattr(boards, "replay", reader)
    monkeypatch.setattr(conditions, "replay", lambda _: pytest.fail("read final again for conditions"))
    monkeypatch.setattr(report, "compare", lambda *_: pytest.fail("read both finals again for comparison"))
    cache = replay_columns.prepare(roots, 1)
    assert build(tmp_path / "fast", finals=cache) == slow
    assert observed == paths


@pytest.mark.parametrize(
    "filename",
    [
        "summary.json",
        "clips.jsonl",
        "../policy.onnx",
        "../export.json",
        "../../../checkpoints.json",
        "../../../weights/ckpt_000001.npz",
    ],
)
def test_prepared_replays_are_invalidated_by_changed_inputs(tmp_path, tiny, filename):
    path = record(tmp_path, "xmimic", 1)
    prepared = replay_columns.prepare([tmp_path], 1)
    f = path / filename
    f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(ValueError, match="changed"):
        list(boards.load_runs([tmp_path], False, finals=prepared))


@pytest.mark.parametrize("field", ["duration", "selection"])
def test_earlier_pass_still_binds_last_nominal_to_exact_motion_lengths(tmp_path, tiny, field):
    path = record(tmp_path, "xmimic", 1)
    final = replay_columns.prepare([tmp_path], 1)[path]
    summary = compare.read(path / "summary.json")
    common = np.ones(N, dtype=bool)
    args = (path, summary["policy_sha256"], summary, common)
    first = np.zeros((N, 3))
    first[:, 0] = np.arange(N) % 37 + 3
    sample = {}
    standard = conditions.measure(*args, first=first, sample=sample)
    fast = conditions.measure(*args, first=first, columns=final)
    assert fast[0] == standard[0]
    for i in (1, 2):
        for p in PROFILES:
            np.testing.assert_equal(fast[i][p], standard[i][p])
    if field == "duration":
        first[1, 0] += 1
    else:
        final.summary["ids_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        conditions.measure(*args, first=first, columns=final)


def test_resource_limit_prevents_opening_replays(tmp_path, tiny, monkeypatch):
    from mimicplayground.replay_queue import MemoryPressure

    record(tmp_path, "xmimic", 1)
    monkeypatch.setattr(replay_columns, "limits", lambda: {"available_mib": 1, "cpus": 4})
    monkeypatch.setattr(boards, "replay_evidence", lambda *_: pytest.fail("read despite insufficient room"))
    with pytest.raises(MemoryPressure):
        replay_columns.prepare([tmp_path], 1)


@pytest.mark.parametrize("mode", ["no-pair", "smoke", "zero", "no-out", "audit-no-report", "audit-negative"])
def test_reader_options_rejected_before_scanning_run_directories(monkeypatch, capsys, mode):
    if mode.startswith("audit"):
        argv = ["mplay", "audit-replays", "missing", "--final-readers", "1"]
        if mode == "audit-negative":
            argv[-1] = "-1"
            argv.extend(["--reproduce", "missing.json"])
    else:
        argv = ["mplay", "report", "missing", "--final-readers", "0" if mode == "zero" else "2"]
        if mode != "no-out":
            argv.extend(["--out", "unused"])
        if mode != "no-pair":
            argv.append("--paired-conditions")
        if mode == "smoke":
            argv.append("--smoke")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        cli.main()
    assert "--final-readers" in capsys.readouterr().err


def test_report_cli_produces_identical_release_and_rejects_changed_clip_logs(
    tmp_path, tiny, monkeypatch, capsys
):
    a, b = tmp_path / "one", tmp_path / "two"
    path = record(a, "xmimic", 1)
    record(b, "partymimic", 1)

    def build(output, *args):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "mplay",
                "report",
                str(a),
                str(b),
                "--baseline",
                "partymimic",
                "--out",
                str(output),
                "--paired-conditions",
                *args,
            ],
        )
        cli.main()
        return capsys.readouterr().out, {f.name: f.read_bytes() for f in output.iterdir()}

    assert build(tmp_path / "ordinary") == build(tmp_path / "reduced", "--final-readers", "1")
    with (path / "clips.jsonl").open("a") as stream:
        stream.write((path / "clips.jsonl").read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        build(tmp_path / "invalid", "--final-readers", "1")
    assert not (tmp_path / "invalid").exists()


def test_cannot_publish_if_a_file_changes_after_loading(tmp_path, tiny, monkeypatch):
    path = record(tmp_path, "xmimic", 1)
    cache = replay_columns.prepare([tmp_path], 1)
    data = boards.boards(boards.load_runs([tmp_path], False, finals=cache))
    data["scope"] = catalog.BONES.scope

    def render(*a, **kwargs):
        (path / "clips.jsonl").write_text("changed")
        return "unused"

    monkeypatch.setattr(report, "render", render)
    with pytest.raises(ValueError, match="changed"):
        report.release(tmp_path / "out", [tmp_path], data, None, paired_conditions=True, finals=cache)
    assert not (tmp_path / "out").exists()


def test_unknown_payloads_do_not_drop_a_new_metric_silently():
    sample = rows(7)
    sample[4]["dr"]["new_metric"] = 1.0
    with pytest.raises(ValueError, match="Unknown replay fields"):
        replay_columns.pack(sample)
    sample = rows(7)
    sample[4]["dr"]["saturation"] = None
    with pytest.raises(ValueError, match="Missing metric"):
        replay_columns.pack(sample)
