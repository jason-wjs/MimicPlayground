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
