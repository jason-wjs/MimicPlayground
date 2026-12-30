"""Only a complete nominal replay can certify T100. A failing prefix is resumable."""

import json
import sys
from argparse import Namespace
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mimicplayground import boards, catalog, cli, data, early_stop, evaluate, replay_archive, score
from mimicplayground.compare import read, replay
from mimicplayground.data import sha
from mimicplayground.nominations import selection_digest

FILENAME = "ckpt_000001.npz"


def setup_run(path, monkeypatch, spec=catalog.BONES, *, n=9, batch=2, workers=1):
    # Distinct durations plus a tie. Store order is not the replay order.
    lengths = [200, 220, 230, 190, 220, 120, 150, 170, 180][:n]
    tiny = replace(spec, clips=n, frames=sum(lengths) + n)
    monkeypatch.setattr(catalog, "DATASETS", (tiny,))
    train = {
        "scope": spec.scope,
        "protocol": spec.protocol,
        "revision": spec.revision,
        "fixture_sha256": "a" * 64,
        "states": "b" * 64,
    }
    if spec is catalog.FULL:
        train.update(index_sha256="d" * 64, names_sha256="e" * 64)
    meta = dict(train, split="full", init="p_init", ids_sha256=selection_digest(range(n)))
    info = dict(
        train, status="completed", seed=1, recipe="official", method="xmimic", budget_s=1800, gpu="H100"
    )
    evaluate.save(path / "run.json", info)
    weights = path / "weights"
    weights.mkdir()
    (weights / FILENAME).write_bytes(b"weights")
    ck = {"file": FILENAME, "seconds": 1.0, "sha256": sha(weights / FILENAME)}
    evaluate.save(path / "checkpoints.json", [ck])
    out = path / "eval" / FILENAME
    out.mkdir(parents=True)
    xml = path / "model.xml"
    policy, check = out / "policy.onnx", out / "policy.check.npz"
    for item in (xml, policy, check):
        item.write_bytes(item.name.encode())
    evaluate.save(out / "export.json", dict(ck, policy_sha256=sha(policy), check_sha256=sha(check)))

    def selection(store, split, raw):
        assert split == "full" and not raw
        return meta.copy(), [(i, 0, steps + 1, None) for i, steps in enumerate(lengths)]

    args = Namespace(
        run=path,
        store=path / "store",
        xml=xml,
        batch=batch,
        workers=workers,
        select=[FILENAME],
        certify="100",
        fail_fast=True,
        stage="nominal",
        selection=selection,
    )
    return args, out, ck, info, lengths


def simulate(monkeypatch, failures):
    monkeypatch.setattr(evaluate, "Policy", lambda _: Namespace(parity=0.0))
    seen = []

    def batch(job, timings):
        assert not timings and job[-1] == ("nominal",)
        group = []
        for i, start, end, _ in job[-2]:
            seen.append(i)
            length = end - start - 1
            steps = 10 if i in failures else length
            group.append(
                {
                    "id": i,
                    "nominal": {
                        "failed": i in failures,
                        "steps": steps,
                        "progress": steps / length,
                        "saturation": 0,
                        "contact_pairs": 0,
                        "foot_slide_cm_s": None,
                        "mpjpe_mm": 8 + i,
                        "root_xy_cm": 1.0,
                    },
                }
            )
        return group

    monkeypatch.setattr(evaluate, "_batch", batch)
    return seen


@pytest.mark.parametrize("spec", [catalog.BONES, catalog.FULL])
def test_failed_prefix_is_a_separate_one_failure_lower_bound(tmp_path, monkeypatch, spec):
    args, out, ck, info, lengths = setup_run(tmp_path, monkeypatch, spec)
    seen = simulate(monkeypatch, {4, 0})
    assert score.score_run(args)["stopped"]
    assert seen == [2, 1, 4, 0]
    assert not (out / "nominal").exists()
    assert not (out / "final").exists()
    meta, rows = boards.replay_evidence(out, "first-failure", ck, info)
    assert meta["count"] == 4 and meta["profiles"]["nominal"]["failed"] == 2
    assert meta["scope"] == "subset" and meta["batch"] == 2
    assert meta["journal_sha256"] == sha(out / ".nominal.partial/inputs.json")
    assert list(rows) == seen
    early_stop.verify_library(meta, rows, dict(enumerate(lengths)))
    assert list(boards._submissions(out, score.STAGES)) == [("witness", "first-failure")]
    files, _, stages = replay_archive._files(tmp_path)
    assert stages == 1 and f"eval/{FILENAME}/first-failure/clips.jsonl" in files
    assert not any(".partial" in filename for filename in files)
    audit = boards.coverage(tmp_path, costs=True, trace=True)
    assert audit["nominal_trace"] == [{"seconds": 1.0, "failure_floor": 1, "full_nominal": False}]
    assert audit["subset_costs"]["first_failure"]["clip_replays"] == 4
    assert audit["milestones"]["100"]["status"] == "not_reached"
    assert not boards.unresolved(tmp_path, "100")[0]
    with pytest.raises(ValueError, match="full three-profile"):
        list(boards.load_runs([tmp_path], False))
    with pytest.raises(FileExistsError):
        score.score_run(args)
    assert seen == [2, 1, 4, 0]


def test_ordinary_resume_uses_the_original_groups_and_supersedes_the_bound(tmp_path, monkeypatch):
    args, out, _, _, _ = setup_run(tmp_path, monkeypatch)
    seen = simulate(monkeypatch, {4, 0})
    assert score.score_run(args)["stopped"]
    negative = (out / "first-failure/summary.json").read_bytes()
    args.fail_fast = False
    args.resume = True
    args.certify = None
    assert score.score_run(args)["scored"] == 1
    meta, rows = replay(out / "nominal")
    assert meta["resumed_clips"] == 4 and meta["attempts"] == 2
    assert len(rows) == 9 and seen == [2, 1, 4, 0, 3, 8, 7, 6, 5]
    assert (out / "first-failure/summary.json").read_bytes() == negative
    assert not (out / ".nominal.partial").exists()
    audit = boards.coverage(tmp_path, trace=True, costs=True)
    assert audit["nominal_trace"] == [{"seconds": 1.0, "failure_floor": 2, "full_nominal": True}]
    assert audit["subset_costs"]["first_failure"]["unique_exclusions"]["100"] == 0


@pytest.mark.parametrize("failures", [set(), {5}])
def test_success_and_last_short_batch_failure_still_publish_full_nominal(tmp_path, monkeypatch, failures):
    args, out, _, _, _ = setup_run(tmp_path, monkeypatch)
    seen = simulate(monkeypatch, failures)
    assert not score.score_run(args).get("stopped")
    meta, rows = replay(out / "nominal")
    assert set(rows) == set(range(9)) and len(seen) == 9 and meta["scope"] == "bones129k"
    assert meta["profiles"]["nominal"]["failed"] == len(failures)
    assert not (out / "first-failure").exists()
    assert not (out / ".nominal.partial").exists()
    score.score_run(args)
    assert len(seen) == 9


@pytest.mark.parametrize(
    "field,value",
    [
        ("certify", "99.99"),
        ("certify", None),
        ("stage", "final"),
        ("stage", "quick"),
        ("store", None),
        ("batch", 1),
        ("unresolved", "100"),
        ("reuse_nominal", True),
    ],
)
def test_other_uses_fail_before_dispatch(tmp_path, monkeypatch, field, value):
    args, out, _, _, _ = setup_run(tmp_path, monkeypatch)
    seen = simulate(monkeypatch, set())
    setattr(args, field, value)
    with pytest.raises(ValueError):
        score.score_run(args)
    assert not seen and not (out / ".nominal.partial").exists()


@pytest.mark.parametrize(
    "flags", [[], ["--certify", "99.99"], ["--select", "last"], ["--certify", "100", "--batch", "1"]]
)
def test_cli_rejects_unrelated_certifications(monkeypatch, capsys, flags):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mplay",
            "score-run",
            "unused",
            "--python",
            sys.executable,
            "--stage",
            "nominal",
            "--store",
            "unused",
            "--fail-fast",
            *flags,
        ],
    )
    with pytest.raises(SystemExit) as err:
        cli.main()
    assert err.value.code == 2 and "--fail-fast" in capsys.readouterr().err


def test_certify_skips_a_negative_without_confusing_an_unrelated_witness(tmp_path, monkeypatch):
    rows = [{"file": str(i), "seconds": i, "full": i == 4, "failed": 0} for i in range(1, 5)]
    calls = []

    def run(args):
        (name,) = args.select
        calls.append(name)
        root = tmp_path / "eval" / name
        (root / "witness").mkdir(parents=True)
        row = rows[int(name) - 1]
        if name == "1":
            row["failed"] = 1
            return {"stopped": True}
        row.update(full=True, failed=int(name == "2"))
        (root / "nominal").mkdir()
        evaluate.save(root / "nominal/summary.json", {"profiles": {"nominal": {"failed": row["failed"]}}})
        return {"scored": 1}

    monkeypatch.setattr(cli, "load_runs", lambda *a: [[r.copy() for r in rows]])
    monkeypatch.setattr(cli, "score_run", run)
    args = Namespace(run=tmp_path, certify="100", fail_fast=True)
    assert cli.certify(args)["seconds"] == 3
    assert cli.certify(args)["status"] == "certified"
    assert calls == ["1", "2", "3"]


def test_resource_interruption_and_truncated_journal_do_not_publish_evidence(tmp_path, monkeypatch):
    args, out, _, _, _ = setup_run(tmp_path, monkeypatch)
    seen = simulate(monkeypatch, {4})

    def guard():
        if len(seen) >= 2:
            raise InterruptedError("resources")

    args.guard = guard
    with pytest.raises(InterruptedError, match="resources"):
        score.score_run(args)
    assert seen == [2, 1] and not (out / "first-failure").exists()
    (out / ".nominal.partial/00000000.part").write_bytes(b"truncated")
    args.guard = None
    assert score.score_run(args)["stopped"]
    assert seen == [2, 1, 2, 1, 4, 0]


def test_out_of_order_completed_batches_wait_for_the_missing_prefix(tmp_path, monkeypatch):
    args, out, _, _, _ = setup_run(tmp_path, monkeypatch, workers=2)
    seen = simulate(monkeypatch, {4})

    def unordered(jobs, batch, workers, timings, journal, guard):
        jobs = list(jobs)
        for i in (1, 2, 0, 3, 4):
            guard()
            group = batch(jobs[i], timings)
            journal.seal(i, group)
            yield group

    monkeypatch.setattr(evaluate, "run_batches", unordered)
    assert score.score_run(args)["stopped"]
    assert seen == [4, 0, 3, 8, 2, 1]
    assert list(replay(out / "first-failure")[1]) == [2, 1, 4, 0]
    assert read(out / ".nominal.partial/progress.json")["clips"] == 6


@pytest.mark.parametrize(
    "change",
    [
        "rule",
        "shape",
        "regroup",
        "request",
        "journal",
        "runtime",
        "check",
        "digest",
        "source",
        "stage",
        "library",
        "width",
        "wrong_folder",
        "rename",
        "cut",
        "extra",
        "negative",
        "simulation",
    ],
)
def test_corruption_of_a_recorded_prefix_is_rejected(tmp_path, monkeypatch, change):
    args, out, ck, info, lengths = setup_run(tmp_path, monkeypatch)
    simulate(monkeypatch, {4})
    score.score_run(args)
    name = "first-failure"
    folder = out / name
    meta, rows = replay(folder)
    if change == "rule":
        meta["stop_rule"] = "other"
    if change == "shape":
        meta["batch"] = 3
    if change == "regroup":
        meta["batch"] = 4
    if change == "request":
        meta["requested_batch"] = 6
    if change == "journal":
        meta["journal_sha256"] = "a" * 64
    if change == "runtime":
        meta["ort"] = "different"
    if change == "check":
        meta["check_sha256"] = "c" * 64
    if change == "digest":
        meta["ids_sha256"] = "5" * 64
    if change == "source":
        meta["full_ids_sha256"] = "1" * 64
    if change == "stage":
        meta["split"] = "witness"
    if change == "library":
        lengths[5] = 500
        with pytest.raises(ValueError):
            early_stop.verify_library(meta, rows, dict(enumerate(lengths)))
        return
    if change == "width":
        meta["batch"] = True
    if change in ("wrong_folder", "rename"):
        name = "witness" if change == "wrong_folder" else "nominal"
        folder = folder.rename(out / name)
    if change == "cut":
        meta["count"] = 3
    if change == "extra":
        meta["nomination_sha256"] = "e" * 64
    if change == "negative":
        for i, r in rows.items():
            r["nominal"].update(failed=False, steps=lengths[i], progress=1.0)
        (folder / "clips.jsonl").write_text(
            "".join(json.dumps(dict(id=i, **r)) + "\n" for i, r in rows.items())
        )
        meta["profiles"]["nominal"] = evaluate.aggregate([r["nominal"] for r in rows.values()])
    if change == "simulation":
        meta["implementation"].pop("sim.py")
    evaluate.save(folder / "summary.json", meta)
    with pytest.raises(ValueError):
        boards.replay_evidence(out, name, ck, info)


MODEL = Path("external/MimicNow/data/g1_description/g1_29dof.xml")
POLICY = Path("runs/v2/xm.onnx")


@pytest.mark.skipif(not MODEL.is_file() or not POLICY.is_file(), reason="optional G1 and real ONNX policy")
@pytest.mark.parametrize("workers", [1, 2])
def test_real_cpu_prefix_and_recovery_match_an_independent_full_replay(tmp_path, monkeypatch, workers):
    # Synthetic, equal-duration fixtures. Force the first pair to miss height on its first step.
    args, out, ck, info, _ = setup_run(tmp_path, monkeypatch, n=9, workers=workers)
    frames = np.repeat(next(data.examples())[1][None, :, :], 18, axis=0)
    frames[:2, 1:, 2] += 0.7
    args.store.mkdir()
    np.save(args.store / "states.npy", np.concatenate(frames))
    tiny = replace(catalog.BONES, clips=len(frames), frames=len(frames) * 101)
    monkeypatch.setattr(catalog, "DATASETS", (tiny,))
    constraints = args.selection(args.store, "full", False)[0]
    constraints.update(ids_sha256=selection_digest(range(tiny.clips)), states=sha(args.store / "states.npy"))
    info["states"] = constraints["states"]
    evaluate.save(tmp_path / "run.json", info)
    args.selection = lambda *_: (
        constraints.copy(),
        [(i, i * 101, (i + 1) * 101, x[0, 18:47]) for i, x in enumerate(frames)],
    )
    args.xml = MODEL
    onnx = out / "policy.onnx"
    onnx.write_bytes(POLICY.read_bytes())
    onnx.with_suffix(".check.npz").write_bytes(POLICY.with_suffix(".check.npz").read_bytes())
    evaluate.save(
        out / "export.json",
        dict(ck, policy_sha256=sha(onnx), check_sha256=sha(onnx.with_suffix(".check.npz"))),
    )
    assert score.score_run(args)["stopped"]
    meta, rows = boards.replay_evidence(out, "first-failure", ck, info)
    assert list(rows) == [0, 1] and meta["profiles"]["nominal"]["failed"] == 2
    args.workers = 1
    args.fail_fast = False
    args.certify = None
    args.resume = True
    score.score_run(args)
    result, actual = replay(out / "nominal")
    assert result["resumed_clips"] >= 2
    separate = tmp_path / "independent"
    evaluate.evaluate(
        onnx,
        MODEL,
        separate,
        args.store,
        workers=1,
        batch=2,
        profiles=("nominal",),
        prepared=args.selection(),
    )
    normal, expected = replay(separate)
    assert expected == actual and normal["profiles"] == result["profiles"]
    assert all(actual[k] == v for k, v in rows.items())


def queue(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["mplay", "queue", *map(str, args)])
    cli.main()
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    "stage,level,size",
    [
        ("final", "100", 2),
        ("quality", "100", 2),
        ("dev", "100", 2),
        ("nominal", "99.99", 2),
        ("nominal", "100", 1),
        ("nominal", None, 2),
    ],
)
def test_queued_early_stop_requires_the_zero_failure_target(
    tmp_path, monkeypatch, capsys, stage, level, size
):
    setup_run(tmp_path, monkeypatch)
    flags = ["--unresolved", level] if level else []
    with pytest.raises(ValueError, match="--fail-fast"):
        queue(
            monkeypatch,
            capsys,
            "add",
            tmp_path / "q",
            tmp_path,
            "--python",
            sys.executable,
            "--store",
            tmp_path / "store",
            "--stage",
            stage,
            "--batch",
            size,
            "--fail-fast",
            *flags,
        )


def test_queue_checks_saves_until_first_pass_then_rechecks_evidence_on_retry(tmp_path, monkeypatch, capsys):
    from shutil import copytree

    from mimicplayground import replay_queue

    args, out, ck, _, _ = setup_run(tmp_path, monkeypatch)
    failures = {2}
    seen = simulate(monkeypatch, failures)
    simulate_batch = evaluate._batch

    def batch(job, timings):
        if job[1].parent.name != FILENAME:
            failures.clear()
        return simulate_batch(job, timings)

    monkeypatch.setattr(evaluate, "_batch", batch)
    monkeypatch.setattr(replay_queue, "selection", args.selection)
    ledger = [ck]
    for i in (2, 3):
        name = f"ckpt_{i:06d}.npz"
        target = copytree(out, out.with_name(name))
        (tmp_path / "weights" / name).write_bytes(b"weights")
        record = ck | {"seconds": float(i), "file": name}
        ledger.append(record)
        evaluate.save(target / "export.json", read(target / "export.json") | record)
    evaluate.save(tmp_path / "checkpoints.json", ledger)
    folder = tmp_path / "q"
    request = (
        "add",
        folder,
        tmp_path,
        "--store",
        args.store,
        "--xml",
        args.xml,
        "--python",
        sys.executable,
        "--stage",
        "nominal",
        "--unresolved",
        "100",
        "--batch",
        2,
    )
    item = queue(monkeypatch, capsys, *request, "--fail-fast")
    assert item == queue(monkeypatch, capsys, *request, "--fail-fast")
    assert item["job"]["fail_fast"] is True
    assert item["id"] != queue(monkeypatch, capsys, *request)["id"]
    queue(
        monkeypatch,
        capsys,
        "run",
        folder,
        "--workers",
        1,
        "--reserve-cpus",
        0,
        "--reserve-mib",
        1,
        "--worker-mib",
        1,
        "--cache-selections",
        "--limit",
        1,
    )
    job = read(folder / (item["id"] + ".json"))
    assert job["state"] == "done", job.get("error")
    assert job["result"]["stopped"] == 1
    assert job["result"]["scored"] == 2
    assert (out / "first-failure").is_dir()
    assert (out.with_name(ledger[1]["file"]) / "nominal").is_dir()
    assert not (out.with_name(ledger[2]["file"]) / "nominal").exists()
    assert seen == [2, 1, 2, 1, 4, 0, 3, 8, 7, 6, 5]
    assert score.score_run(replay_queue._args(item))["scored"] == 0
    assert queue(monkeypatch, capsys, *request, "--fail-fast", "--select", "next")["state"] == "skipped"


def test_public_coverage_cost_distinguishes_resumable_prefixes_from_legacy_stops():
    from mimicplayground import coverage_view

    for spec in catalog.DATASETS:
        trace = [{"seconds": 3.0, "failure_floor": 1, "full_nominal": False}]
        levels = boards.trace_levels(trace, spec.scope)
        dev = {
            "saves": 1,
            "clip_replays": 1536,
            "steps": 10000,
            "replay_s": 42.0,
            "min_workers": 1,
            "max_workers": 2,
            "unique_exclusions": dict.fromkeys(levels, 0),
        }
        prefix = dev | {"clip_replays": 96, "unique_exclusions": dev["unique_exclusions"] | {"100": 1}}
        costs = {"dev": dev, "first_failure": prefix}
        assert coverage_view.costs(costs, trace, levels, spec)["first_failure"]["clip_replays"] == 96
        prefix["clip_replays"] = spec.clips
        with pytest.raises(ValueError):
            coverage_view.costs(costs, trace, levels, spec)
        prefix["clip_replays"] = 96
        prefix["unique_exclusions"]["99.99"] = 1
        with pytest.raises(ValueError):
            coverage_view.costs(costs, trace, levels, spec)
