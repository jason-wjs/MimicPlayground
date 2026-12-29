import json

import pytest

from mimicplayground import execution, study
from mimicplayground.catalog import FULL
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import SIZES, aggregate, save
from mimicplayground.sim import PROFILES


@pytest.fixture()
def trial(tmp_path, monkeypatch):
    identity = {
        "protocol": FULL.protocol,
        "revision": FULL.revision,
        "fixture_sha256": "1" * 64,
        "states": "2" * 64,
        "names_sha256": "3" * 64,
        "index_sha256": "4" * 64,
    }
    split = dict(**identity, scope="subset", init="p_init", split="dev", ids_sha256="5" * 64)
    ids = (1001, 2002, 3003, 4004)
    monkeypatch.setitem(SIZES, "dev", len(ids))
    monkeypatch.setattr(study, "selection", lambda *args: (split, [(i,) for i in ids]))

    def make(layout, seed=1):
        packed = layout == "compact-qd"
        root = tmp_path / f"secret-run-{layout}-{seed}"
        weights = root / "weights"
        weights.mkdir(parents=True)
        save(weights / "args.json", {"seed": seed, "num_envs": 32, "log_dir": str(weights)})
        save(root / "environment.json", {"python": "version", "driver": "driver", "packages": {}})
        peak = 60000 if packed else 72000
        (root / "gpu.csv").write_text(f"0, 1, 25\n98, {peak}, 400\n" * 150)
        (root / "train.log").write_text(
            f"{layout} frames={FULL.frames} peak_allocated_bytes={peak * 1024 * 1024}\n"
        )
        (weights / "train_log.csv").write_text(
            "iteration,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,pi_gradnorm,sim_rew,it_per_s\n"
            "5000,640000,1,1,2,3,4,5,8.25\n"
        )
        info = dict(
            **identity,
            scope=FULL.scope,
            method="partymimic",
            seed=seed,
            recipe="study",
            training_reference=layout,
            command=["/private/python", "--" + layout],
            budget_s=900,
            timing_eligible=False,
            status="completed",
            gpu="NVIDIA H100, 81559, GPU-private",
            gpu_sample_interval_s=3,
            telemetry=execution.metrics(root / "gpu.csv"),
            commit="e" * 40,
            adapter_sha256="a" * 64,
            party_loader_sha256="b" * 64,
            execution_sha256="c" * 64,
        )
        save(root / "run.json", info)
        ledger = []
        for step, when in [(2000, 505.2), (4000, 752.1), (5000, 890.4)]:
            file = f"ckpt_{step:06d}.pt"
            (weights / file).write_text(f"{layout}-{step}")
            ck = {"file": file, "seconds": when, "sha256": sha(weights / file)}
            ledger.append(ck)
            folder = root / "eval" / file
            dev = folder / "dev"
            dev.mkdir(parents=True)
            (folder / "policy.onnx").write_text(ck["sha256"])
            (folder / "policy.check.npz").write_text("checks")
            policy = sha(folder / "policy.onnx")
            save(
                folder / "export.json",
                ck | {"policy_sha256": policy, "check_sha256": sha(folder / "policy.check.npz")},
            )
            rows = []
            for i in ids:
                failed = i == (ids[1] if packed else ids[0])
                rows.append(
                    {
                        "failed": failed,
                        "steps": 2,
                        "contact_pairs": 2,
                        "progress": 0.4 if failed else 1,
                        "saturation": 0.1,
                        "foot_slide_cm_s": 1,
                        "mpjpe_mm": 90 if failed else 20 + packed,
                        "root_xy_cm": 1,
                        "joint_mae_deg": 2,
                        "target_rate_rad_s": 3,
                    }
                )
            (dev / "clips.jsonl").write_text(
                "".join(
                    json.dumps({"id": i, **dict.fromkeys(PROFILES, row)}) + "\n"
                    for i, row in zip(ids, rows, strict=True)
                )
            )
            save(
                dev / "summary.json",
                dict(
                    **split,
                    mujoco="3.7.0",
                    ort="1.22",
                    xml_sha256="f" * 64,
                    count=len(ids),
                    profiles=dict.fromkeys(PROFILES, aggregate(rows)),
                    policy_sha256=policy,
                    onnx_max_abs_error=2e-6,
                ),
            )
        save(root / "checkpoints.json", ledger)
        return root

    return make


def test_memory_pairs_compare_updates_and_clock_independently(trial, tmp_path):
    fp32, packed = trial("stream-fp32"), trial("compact-qd")
    result = study.collect([packed, fp32], tmp_path, update=4000)
    assert result["diagnostic_only"] and result["contrast"] == "joint_velocity_precision"
    (pair,) = result["pairs"]
    assert pair["seed"] == 1
    assert pair["sampled_mib_saved"] == 12000
    assert pair["fixed_update"]["baseline"]["checkpoint_s"] == 752.1
    assert pair["last_save"]["candidate"]["update"] == 5000
    nominal = pair["fixed_update"]["profiles"]["nominal"]
    assert nominal["common_success"] == 2 and nominal["lost"] == nominal["recovered"] == 1
    assert nominal["paired"]["baseline"]["mpjpe_mm"] == 20
    assert nominal["paired"]["candidate"]["mpjpe_mm"] == 21
    assert all(k not in json.dumps(result) for k in ("private", "secret-run", "ckpt_", "[1001]", "[2002]"))


def test_duration_uses_the_last_durable_save_before_the_cut(trial, tmp_path):
    run = trial("stream-fp32")
    result = study.collect([run], tmp_path, before=[550, 860])
    assert result["contrast"] == "training_duration"
    (pair,) = result["pairs"]
    assert [entry["baseline"]["update"] for entry in pair["prefixes"]] == [2000, 4000]
    assert all(entry["candidate"]["update"] == 5000 for entry in pair["prefixes"])
    for cuts in ([], [400], [890.5], [500, 400], [600, 650], [910]):
        with pytest.raises(ValueError):
            study.collect([run], tmp_path, before=cuts)


def test_many_precision_cuts_share_one_last_save_and_roundtrip_the_cli(trial, tmp_path, monkeypatch):
    import sys

    from mimicplayground import cli

    a, b = trial("stream-fp32"), trial("compact-qd")
    out = tmp_path / "public.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mplay",
            "study",
            str(a),
            str(b),
            "--update",
            "2000",
            "--update",
            "4000",
            "--store",
            str(tmp_path),
            "--out",
            str(out),
        ],
    )
    cli.main()
    report = read(out)
    single = study.collect([a, b], tmp_path, update=4000)
    earlier = study.collect([a, b], tmp_path, update=2000)
    (pair,) = report["pairs"]
    assert pair.pop("earlier_updates") == [{"update": 2000, **earlier["pairs"][0]["fixed_update"]}]
    assert report == single
    assert single == study.collect([a, b], tmp_path, update=[4000])
    assert "private" not in json.dumps(report)


@pytest.mark.parametrize(
    "updates", [[], [True, 4000], [2000, 2000], [2000, 3000], [4000, 2000], [2000, -1], "4000"]
)
def test_precision_cuts_must_be_ordered_and_present_on_both_sides(trial, tmp_path, updates):
    a, b = trial("stream-fp32"), trial("compact-qd")
    with pytest.raises(ValueError):
        study.collect([a, b], tmp_path, update=updates)


def test_duration_rejects_mixed_layouts_and_mislabelled_telemetry(trial, tmp_path):
    left = trial("stream-fp32")
    right = trial("compact-qd", seed=2)
    with pytest.raises(ValueError):
        study.collect([left, right], tmp_path, before=[550])
    info = read(left / "run.json")
    info.pop("party_loader_sha256")
    save(left / "run.json", info)
    with pytest.raises(ValueError):
        study.collect([left], tmp_path, before=[550])


def test_public_comparison_never_includes_arbitrary_clip_metrics(trial, tmp_path):
    run = trial("stream-fp32")
    for dev in (run / "eval").glob("*/dev"):
        rows = [json.loads(row) for row in (dev / "clips.jsonl").read_text().splitlines()]
        summary = read(dev / "summary.json")
        for row in rows:
            for profile in PROFILES:
                row[profile]["private_source_key"] = 1131
                summary["profiles"][profile]["private_source_key"] = 1131
        (dev / "clips.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        save(dev / "summary.json", summary)
    result = study.collect([run], tmp_path, before=[550])
    assert "private_source_key" not in json.dumps(result)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "seed",
        "loader",
        "budget",
        "ranked",
        "gpu",
        "config",
        "trace",
        "ck",
        "layout",
        "selection",
        "runtime",
    ],
)
def test_reject_invalid_pairs(trial, tmp_path, case):
    runs = [trial("stream-fp32"), trial("compact-qd")]
    right = runs[-1]
    folder = right / "eval/ckpt_004000.pt/dev"
    info = read(right / "run.json")
    if case == "missing":
        runs.pop()
    elif case == "config":
        save(right / "weights/args.json", {"seed": 1, "num_envs": 56})
    elif case == "trace":
        (right / "gpu.csv").write_text("99, 80000, 400\n")
    elif case == "ck":
        (right / "weights/ckpt_004000.pt").write_text("edited")
    elif case in {"selection", "runtime"}:
        summary = read(folder / "summary.json")
        summary["ids_sha256" if case == "selection" else "ort"] = "other"
        save(folder / "summary.json", summary)
    else:
        info.update(
            {
                "seed": {"seed": 2},
                "loader": {"party_loader_sha256": "d" * 64},
                "budget": {"budget_s": 1800},
                "ranked": {"timing_eligible": True},
                "gpu": {"gpu": "NVIDIA H100, 81559, GPU-other"},
                "layout": {"training_reference": "stream-fp32"},
            }[case]
        )
        save(right / "run.json", info)
    with pytest.raises(ValueError):
        study.collect(runs, tmp_path, update=4000)
    with pytest.raises(ValueError):
        study.collect(runs, tmp_path, update=1000)


def _switch_outcomes(run, step, failures, profile="nominal"):
    folder = run / f"eval/ckpt_{step:06d}.pt/dev"
    path = folder / "clips.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    for i, row in enumerate(rows):
        bad = i in failures
        row[profile].update(
            failed=bad,
            progress=0.4 if bad else 1,
            steps=1 if bad else 2,
            mpjpe_mm=100 if bad else i,
        )
    # The match must use clip identity, regardless of worker completion order.
    path.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
    summary = read(folder / "summary.json")
    summary["profiles"][profile] = aggregate([r[profile] for r in rows])
    save(folder / "summary.json", summary)


def test_checkpoint_curve_pairs_each_transition_and_uses_a_fixed_success_set(trial, tmp_path):
    from mimicplayground.learning_curve import collect

    a, b = [trial("stream-fp32", seed=i) for i in (0, 1)]
    _switch_outcomes(a, 4000, {1})
    _switch_outcomes(b, 5000, {2}, "dr")
    result = collect([b, a], tmp_path, updates=[2000, 4000, 5000])
    assert result["diagnostic_only"] and result["common_success"] == 1
    assert [item["seed"] for item in result["runs"]] == [0, 1]
    points = result["runs"][0]["points"]
    assert [p["checkpoint_s"] for p in points] == [505.2, 752.1, 890.4]
    assert [p["update"] for p in points] == [2000, 4000, 5000]
    outcomes = [p["profiles"]["nominal"] for p in points]
    assert [p["failed"] for p in outcomes] == [1, 1, 1]
    assert [p["lost"] for p in outcomes] == [None, 1, 1]
    assert [p["recovered"] for p in outcomes] == [None, 1, 1]
    assert [p["shared"]["mpjpe_mm"] for p in outcomes] == [20, 3, 20]
    assert outcomes[1]["shared"]["target_rate_rad_s"] == 3
    assert result["common_steps"] == 2
    assert not any(k in json.dumps(result) for k in ("private", "secret-run", "ckpt_", "1001,", "2002,"))


def test_checkpoint_curve_observer_cuts_preserve_failures_with_no_shared_success(trial, tmp_path):
    from mimicplayground.learning_curve import collect

    run = trial("stream-fp32")
    _switch_outcomes(run, 5000, set(range(4)))
    result = collect([run], tmp_path, before=[600, 900])
    assert result["common_success"] == 0 and result["targets"] == [600, 900]
    assert result["common_steps"] == 0
    a, b = [p["profiles"]["nominal"] for p in result["runs"][0]["points"]]
    assert a["shared"] is None and b["shared"] is None
    assert b["failed"] == 4 and b["lost"] == 3 and b["recovered"] == 0


def test_checkpoint_curve_rejects_shifted_success_lengths_even_when_totals_agree(trial, tmp_path):
    from mimicplayground.learning_curve import collect

    run = trial("stream-fp32")
    path = run / "eval/ckpt_004000.pt/dev/clips.jsonl"
    rows = list(map(json.loads, path.read_text().splitlines()))
    rows[1]["nominal"]["steps"] -= 1
    rows[2]["nominal"]["steps"] += 1
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="length"):
        collect([run], tmp_path, updates=[2000, 4000])


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"updates": [2000]},
        {"updates": [2000, 3000]},
        {"updates": [5000, 4000]},
        {"updates": [2000, 4000], "before": [600, 900]},
        {"before": [100, 900]},
        {"before": [600, 700]},
        {"before": [600, 901]},
        {"updates": [True, 4000]},
    ],
)
def test_checkpoint_curve_refuses_missing_ambiguous_or_repeated_saves(trial, tmp_path, args):
    from mimicplayground.learning_curve import collect

    with pytest.raises(ValueError):
        collect([trial("stream-fp32")], tmp_path, **args)


def test_checkpoint_curve_isolates_implementations_and_checks_each_weight(trial, tmp_path):
    from mimicplayground.learning_curve import collect

    a = trial("stream-fp32")
    for other in (a, trial("compact-qd", seed=2)):
        with pytest.raises(ValueError):
            collect([a, other], tmp_path, updates=[2000, 4000])
    (a / "weights/ckpt_002000.pt").write_text("changed")
    with pytest.raises(ValueError, match="checkpoint"):
        collect([a], tmp_path, updates=[2000, 4000])


def test_checkpoint_curve_cli_stays_diagnostic_for_a_benchmark_run(trial, tmp_path, monkeypatch):
    from mimicplayground.cli import main

    run = trial("stream-fp32")
    info = read(run / "run.json")
    info.update(recipe="budget30", budget_s=1800, timing_eligible=True)
    save(run / "run.json", info)
    out = tmp_path / "curves" / "my-curve.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "mplay",
            "learning-curve",
            str(run),
            "--store",
            str(tmp_path),
            "--before",
            "600",
            "1800",
            "--out",
            str(out),
        ],
    )
    main()
    result = read(out)
    assert result["diagnostic_only"] and result["recipe"] == "budget30"
    assert result["axis"] == "before" and result["observer_limit_s"] == 1800
    assert result["runs"][0]["points"][-1]["checkpoint_s"] == 890.4
    with pytest.raises(FileExistsError):
        main()
    (run / "pilot.txt").touch()
    from mimicplayground.learning_curve import collect

    with pytest.raises(ValueError, match="pilot"):
        collect([run], tmp_path, updates=[2000, 5000])


def test_checkpoint_curve_native_exposes_both_clocks_and_verifies_all_stamps(trial, tmp_path):
    from mimicplayground.learning_curve import collect

    root = trial("stream-fp32")
    info = read(root / "run.json")
    info.update(
        method="nablamimic",
        recipe="native6h",
        training_reference=None,
        budget_s=21600,
        observer_limit_s=22800,
        nabla_adapter_sha256="9" * 64,
        nabla_train_sha256="8" * 64,
        native_wrapper_sha256="7" * 64,
    )
    ledger = read(root / "checkpoints.json")
    stamps = []
    for ck, t in zip(ledger, [15500, 15600, 21601], strict=True):
        old = ck["file"]
        name = old.replace(".pt", ".npz")
        (root / "weights" / old).rename(root / "weights" / name)
        export = (root / "eval" / old).rename(root / "eval" / name) / "export.json"
        ck.update(file=name, seconds=t + 60)
        save(export, read(export) | ck)
        stamps.append(
            {
                "file": name,
                "updates": int(name[5:11]),
                "sha256": ck["sha256"],
                "observer_s": ck["seconds"],
                "trainer_s": t,
            }
        )
    save(root / "checkpoints.json", ledger)
    timeline = root / "native_timeline.json"
    clocks = {"checkpoints": stamps, "final": ledger[-1]["file"], "timing_eligible": False}
    save(timeline, clocks)
    info["native_timeline_sha256"] = sha(timeline)
    save(root / "run.json", info)
    result = collect([root], tmp_path, before=[15600, 21600, 22800])
    assert [p["trainer_s"] for p in result["runs"][0]["points"]] == [15500, 15600, 21601]
    assert result["observer_limit_s"] == 22800 and result["budget_s"] == 21600
    # The second save has trained for 15,600 seconds but takes 15,660 seconds to become available.
    from mimicplayground.curve_view import series

    by_trainer = collect([root], tmp_path, trainer_before=[15500, 15600])
    assert [p["checkpoint_s"] for p in by_trainer["runs"][0]["points"]] == [15560, 15660]
    path = tmp_path / "native.json"
    save(path, by_trainer)
    assert series([path])[0]["axis"] == "trainer_before"
    save(path, by_trainer | {"targets": [15500, 15599]})
    with pytest.raises(ValueError, match="trainer cutoff"):
        series([path])
    with pytest.raises(ValueError, match="clock limit"):
        collect([root], tmp_path, trainer_before=[15500, 21601])
    clocks["checkpoints"][1]["observer_s"] += 1
    save(timeline, clocks)
    with pytest.raises(ValueError, match="timeline"):
        collect([root], tmp_path, updates=[2000, 5000])
    info["native_timeline_sha256"] = sha(timeline)
    save(root / "run.json", info)
    with pytest.raises(ValueError, match="clocks"):
        collect([root], tmp_path, updates=[2000, 5000])


@pytest.fixture
def curve_file(trial, tmp_path):
    from mimicplayground.learning_curve import collect

    path = tmp_path / "curve.json"
    a, b = [trial("stream-fp32", seed=i) for i in (1, 2)]
    _switch_outcomes(a, 4000, {1})
    _switch_outcomes(b, 5000, {2}, "dr")
    report = collect([a, b], tmp_path, updates=[2000, 4000, 5000])
    report["runs"][0]["points"][0]["source"] = "secret-run"
    save(path, report)
    return path


def test_trainer_cuts_are_restricted_to_a_single_native_axis(trial, tmp_path):
    from mimicplayground.learning_curve import collect

    root = trial("stream-fp32")
    with pytest.raises(ValueError, match="trainer clock"):
        collect([root], tmp_path, trainer_before=[600, 1800])
    with pytest.raises(ValueError, match="either|one"):
        collect([root], tmp_path, updates=[2000, 4000], trainer_before=[600, 1800])


@pytest.mark.parametrize("change", ["none", "count", "steps", "values"])
def test_nested_histories_preserve_shared_successes(trial, tmp_path, change):
    from mimicplayground import curve_view, learning_curve

    run = trial("stream-fp32")
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    full = learning_curve.collect([run], tmp_path, updates=[2000, 4000, 5000])
    late = learning_curve.collect([run], tmp_path, updates=[4000, 5000])
    assert late["common_success"] == full["common_success"] > 0
    save(a, full)
    if change == "count":
        late["common_success"] -= 1
    elif change == "steps":
        late["common_steps"] += 1
    elif change == "values":
        late["runs"][0]["points"][0]["profiles"]["dr"]["shared"]["mpjpe_mm"] += 1
    save(b, late)
    for order in ([a, b], [b, a]):
        if change == "none":
            rows = curve_view.series(order)
            assert [r["other_windows"] for r in rows] == [[1], [0]]
        else:
            with pytest.raises(ValueError, match="shared|Shared"):
                curve_view.series(order)


def test_learning_curve_view_preserves_units_and_removes_private_fields(curve_file):
    from mimicplayground.curve_view import series

    (group,) = series([curve_file])
    assert group["title"] == FULL.title
    assert group["targets"] == [2000, 4000, 5000]
    assert group["common_success"] == 1 and group["clips"] == 4
    assert [r["seed"] for r in group["runs"]] == [1, 2]
    row = group["runs"][0]["points"][1]["profiles"]["nominal"]
    assert row["lost"] == row["recovered"] == 1 and row["shared"]["mpjpe_mm"] == 3
    assert "secret-run" not in json.dumps(group) and "sha256" not in json.dumps(group)
    with pytest.raises(ValueError, match="Duplicate"):
        series([curve_file, curve_file])


@pytest.mark.parametrize(
    "change", ["none", "policy", "observer", "update", "implementation", "failed", "transition", "skipped"]
)
def test_learning_curve_matches_overlapping_windows(trial, tmp_path, change):
    from mimicplayground import curve_view, learning_curve

    run = trial("stream-fp32")
    _switch_outcomes(run, 4000, {1})
    path, other = tmp_path / "by-update.json", tmp_path / "by-time.json"
    actual = learning_curve.collect([run], tmp_path, updates=[2000, 4000, 5000])
    save(path, actual)
    report = learning_curve.collect([run], tmp_path, before=[600, 900])
    first, last = report["runs"][0]["points"]
    assert report["common_success"] > actual["common_success"]
    if change == "none":
        save(other, report)
        assert len(curve_view.series([path, other])) == 2
        return
    if change == "policy":
        first["policy_sha256"] = "8" * 64
    elif change == "observer":
        first["checkpoint_s"] += 1
    elif change == "update":
        last["update"] += 1
    elif change == "implementation":
        report["implementation"]["commit"] = "f" * 40
    elif change == "failed":
        first["profiles"]["nominal"]["failed"] = 0
        last["profiles"]["nominal"]["lost"] = 1
    elif change == "transition":
        report = learning_curve.collect([run], tmp_path, before=[600, 800, 900])
        report["runs"][0]["points"][1]["profiles"]["nominal"].update(lost=0, recovered=0)
    elif change == "skipped":
        report["targets"][0] = 800
    save(other, report)
    for order in ([path, other], [other, path]):
        with pytest.raises(ValueError, match="Overlapping"):
            curve_view.series(order)


def test_learning_curve_view_checks_existing_result_for_the_same_policy(trial, tmp_path):
    from mimicplayground import curve_view, learning_curve

    run = trial("stream-fp32")
    info = read(run / "run.json")
    info.update(recipe="official", timing_eligible=True, budget_s=1800)
    save(run / "run.json", info)
    curve = learning_curve.collect([run], tmp_path, before=[600, 1800])
    obs = dict(curve["runs"][0]["points"][-1])
    obs.update(
        method=info["method"],
        seed=info["seed"],
        recipe="official",
        upstream=info["commit"],
        adapter_sha256=info["adapter_sha256"],
    )
    path = tmp_path / "sample.json"
    ref = tmp_path / "summary.json"
    save(path, curve)
    save(ref, curve | {"runs": [obs]})
    assert len(curve_view.series([path], [ref])) == 1
    obs["policy_sha256"] = "e" * 64
    save(ref, curve | {"runs": [obs]})
    with pytest.raises(ValueError, match="Last curve point"):
        curve_view.series([path], [ref])
    obs["checkpoint_s"] -= 1
    save(ref, curve | {"runs": [obs]})
    with pytest.raises(ValueError, match="last development"):
        curve_view.series([path], [ref])


@pytest.mark.parametrize(
    "invalid",
    [
        "timed",
        "recipe",
        "method",
        "update",
        "clock",
        "cuts",
        "first",
        "lost",
        "recover",
        "count",
        "shared",
        "steps",
        "version",
        "profiles",
        "seed",
        "policy",
        "finite",
        "saturation",
    ],
)
def test_learning_curve_view_rejects_contradictions(curve_file, invalid):
    from mimicplayground.curve_view import series

    data = read(curve_file)
    a, b, _ = data["runs"][0]["points"]
    outcome = b["profiles"]["nominal"]
    if invalid == "timed":
        data["diagnostic_only"] = False
    elif invalid == "recipe":
        data["recipe"] = "official"
    elif invalid == "method":
        data["method"] = "secret-run/abc"
    elif invalid == "update":
        b["update"] += 1
    elif invalid == "clock":
        b["checkpoint_s"] = a["checkpoint_s"]
    elif invalid == "cuts":
        data.update(axis="before", targets=[600, 750, 900])
    elif invalid == "first":
        a["profiles"]["nominal"]["lost"] = 1
    elif invalid == "lost":
        outcome["lost"] = 0
    elif invalid == "recover":
        outcome.update(lost=2, recovered=2)
    elif invalid == "count":
        data["common_success"] = 3
    elif invalid == "steps":
        data["common_steps"] = 0
    elif invalid == "shared":
        outcome["shared"] = None
    elif invalid == "version":
        data["schema"] = "next"
    elif invalid == "profiles":
        del a["profiles"]["dr"]
    elif invalid == "seed":
        data["runs"][1]["seed"] = 1
    elif invalid == "policy":
        b["policy_sha256"] = "bad"
    elif invalid == "finite":
        outcome["shared"]["mpjpe_mm"] = -1
    elif invalid == "saturation":
        outcome["shared"]["saturation"] = 1.1
    save(curve_file, data)
    with pytest.raises(ValueError):
        series([curve_file])
