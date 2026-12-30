import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from mimicplayground import boards, data, g1, score, sim, train
from mimicplayground.evaluate import evaluate, save

MN = Path("external/MimicNow")
XML = MN / "data/g1_description/g1_29dof.xml"


def test_bad_index(tmp_path):
    index = tmp_path / "indices"
    index.write_text("0\n0\n")
    with pytest.raises(ValueError, match="unmodified"):
        data.check_index(index)


@pytest.mark.skipif(not MN.exists(), reason="fetch pinned MimicNow first")
def test_datasets():
    assert data.check_index(MN / "configs/bones_seed_paper_129514_indices.txt")["clips"] == 129514


def test_smoke_not_full(tmp_path):
    root = tmp_path / "smoke"
    data.smoke_store(root)
    with pytest.raises(ValueError, match="full pinned"):
        data.library(root)


def test_goals_heading_and_units():
    x = next(data.examples())[1][:11].copy()
    x[:, 3:12] = [0, -1, 0, 1, 0, 0, 0, 0, 1]
    x[:, 1] = np.arange(11)
    x[:, 13] = 1.0
    x[:, 47] = 3
    goals = g1.goal(x).reshape(10, 73)
    np.testing.assert_allclose(goals[:, 0], np.arange(1, 11))
    np.testing.assert_allclose(goals[0, 3:9], [1, 0, 0, 1, 0, 0])
    np.testing.assert_allclose(goals[0, 9:12], [1, 0, 0])
    np.testing.assert_allclose(goals[:, 44], 0.3)


def test_relative_tilt():
    ref = np.zeros(76)
    ref[2] = 0.4
    ref[11] = -0.9
    assert not sim.failed(0.4, -0.9, ref)
    assert sim.failed(0.4, 0, ref)
    assert sim.failed(0.66, -0.9, ref)


def row(t, err=20, fail=0):
    return {
        "run": "r",
        "method": "demo",
        "seed": 0,
        "seconds": t,
        "mpjpe_mm": err,
        "joint_deg": 2,
        "failed": fail,
        "dr_failed": 0,
        "dr_mpjpe_mm": 35,
        "rate": 1,
        "saturation": 0,
    }


def test_speedrun_fixed_and_frontier_are_different():
    rows = [row(10, 12, 1), row(20, 32), row(30), row(40, 25), row(50, 19, 1)]
    scores = boards.boards([rows], {"mpjpe_mm": 25})
    assert scores["speedrun"][0]["time_to_coverage_s"] == 20
    assert scores["speedrun"][0]["time_to_quality_s"] == 30
    assert scores["fixed_budget"] == [rows[-1]]
    assert scores["pareto"] == [rows[1], rows[2]]
    assert boards.boards([[rows[0]]])["speedrun"][0]["time_to_coverage_s"] is None


def test_monitor_accepts_published_files_only(tmp_path):
    cmd = [
        sys.executable,
        "-c",
        """from pathlib import Path
w=Path('weights')
w.mkdir()
(w/'at_0015s_live.pt').touch()
(w/'last.pt').touch()
(w/'ckpt_000001.pt.tmp').touch()
(w/'ckpt_000002.pt').write_bytes(b'abc')
""",
    ]
    got = train.monitor(cmd, tmp_path, tmp_path, os.environ.copy(), 10)
    assert len(got) == 1 and got[0]["file"] == "ckpt_000002.pt"
    assert got[0]["sha256"] == data.sha(tmp_path / "weights/ckpt_000002.pt")


def test_avoid_mixed_runs(tmp_path):
    save(tmp_path / "run.json", {"scope": "smoke", "status": "completed", "budget_s": 1800})
    with pytest.raises(ValueError, match="scope"):
        list(boards.load_runs([tmp_path], False))


def test_deadline(tmp_path):
    cmd = [sys.executable, "-c", "import time; time.sleep(5)"]
    with pytest.raises(RuntimeError, match="No checkpoint"):
        train.monitor(cmd, tmp_path, tmp_path, os.environ.copy(), 0.1)


@pytest.mark.parametrize("name", ["party", "mimicnow"])
def test_replay(tmp_path, name):
    policy = Path("runs/v2") / (name + ".onnx")
    if not policy.exists() or not XML.exists():
        pytest.skip("optional downloaded policy")
    summary = evaluate(policy, XML, tmp_path / "result")
    assert summary["scope"] == "smoke" and summary["count"] == 4
    assert summary["onnx_max_abs_error"] < 1e-4
    assert summary["profiles"]["nominal"]["failed"] == 0
    assert set(summary["profiles"]) == set(sim.PROFILES)
    assert len((tmp_path / "result/clips.jsonl").read_text().splitlines()) == 4


def test_store_validation(tmp_path, monkeypatch):
    import hashlib

    data.smoke_store(tmp_path / "store")
    root = tmp_path / "store"
    manifest = root / "library.json"
    meta = boards.read(manifest)
    for c in meta["motions"]:
        c["source_frames"] = 241
    names = "\n".join(c["name"] for c in meta["motions"]).encode()
    monkeypatch.setattr(data, "NAMES_SHA", hashlib.sha256(names).hexdigest())
    monkeypatch.setattr(data, "CLIPS", 4)
    monkeypatch.setattr(data, "FRAMES", 404)
    meta.update(
        dataset="bones-studio/seed",
        revision=data.REVISION,
        raw_archive_sha256=data.ARCHIVE_SHA,
        control_fps=50,
        motion_count=4,
        states_sha256=data.sha(root / "states.npy"),
    )
    save(manifest, meta)
    _, arr = data.library(root)
    assert isinstance(arr, np.memmap)
    assert arr.shape == (404, 76)
    meta["motions"][1]["start"] += 1
    save(manifest, meta)
    with pytest.raises(ValueError, match="boundaries"):
        data.library(root)
    meta["motions"][1]["start"] -= 1
    meta["states_sha256"] = "wrong"
    save(manifest, meta)
    with pytest.raises(ValueError, match="checksum"):
        data.library(root)


def measurement(failed=False):
    return {
        "failed": failed,
        "steps": 2,
        "progress": 1,
        "saturation": 0,
        "contact_pairs": 0,
        "foot_slide_cm_s": None,
    }


def test_first_failure_preserves_batch_order_and_cannot_certify(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mimicplayground import evaluate as engine

    seen = []
    failed_id = 0

    def batch(job, timings):
        ids = [b[0] for b in job[3]]
        seen.append(ids)
        return [{"id": j, "nominal": measurement(j == failed_id)} for j in ids]

    monkeypatch.setattr(engine, "Policy", lambda _: SimpleNamespace(parity=0))
    monkeypatch.setattr(engine, "_batch", batch)
    monkeypatch.setattr(engine, "CLIPS", 6)
    bounds = [(j, 0, n, None) for j, n in enumerate([4, 5, 3, 7, 5, 2])]
    full = {
        "scope": "bones129k",
        "split": "full",
        "init": "p_init",
        "states": "s",
        "revision": "test",
        "fixture_sha256": "f",
        "ids_sha256": "all",
    }

    def run(label, fast):
        return evaluate(
            __file__,
            __file__,
            tmp_path / label,
            tmp_path,
            batch=2,
            profiles=("nominal",),
            prepared=(full, bounds.copy()),
            fail_fast=fast,
        )

    run("normal", False)
    assert seen == [[3, 1], [4, 0], [2, 5]]
    seen.clear()
    result = run("witness", True)
    assert seen == [[3, 1], [4, 0]]
    assert result["scope"] == "subset" and result["split"] == "witness"
    assert result["profiles"]["nominal"]["failed"] == 1
    assert full["scope"] == "bones129k" and full["ids_sha256"] == "all"
    monkeypatch.setattr(boards, "verified_policy", lambda *_: __file__)
    assert boards.evidence(tmp_path, "witness", {}, full)["count"] < len(bounds)
    result["ids_sha256"] = "all"
    save(tmp_path / "witness/summary.json", result)
    with pytest.raises(ValueError):
        boards.evidence(tmp_path, "witness", {}, full)
    failed_id = None
    seen.clear()
    success = run("pass", True)
    assert seen == [[3, 1], [4, 0], [2, 5]]
    assert success["scope"] == "bones129k" and success["count"] == 6
    with pytest.raises(ValueError, match="nominal"):
        evaluate(__file__, __file__, tmp_path / "invalid", prepared=(full, bounds), fail_fast=True)


def test_parallel_first_failure_and_full_pass(tmp_path, monkeypatch):
    from mimicplayground import evaluate as engine

    policy = Path("runs/v2/mimicnow.onnx")
    if not policy.exists() or not XML.exists():
        pytest.skip("optional downloaded policy")
    monkeypatch.setattr(engine, "CLIPS", 12)
    store = tmp_path / "store"
    data.smoke_store(store)
    identity = {"scope": "bones129k", "split": "full"}
    bounds = [(i, 0, 31, None) for i in range(12)]

    def run(label, fast):
        return evaluate(
            policy,
            XML,
            tmp_path / label,
            store,
            workers=2 if fast else 1,
            batch=2,
            profiles=("nominal",),
            prepared=(identity, bounds.copy()),
            fail_fast=fast,
        )

    complete = run("complete", False)
    assert complete["profiles"]["nominal"]["failed"] == 0
    assert run("certify", True)["profiles"] == complete["profiles"]
    frames = np.load(store / "states.npy", mmap_mode="r+")
    frames[1, 2] += 1
    frames.flush()
    failed = run("miss", True)
    assert failed["split"] == "witness" and failed["count"] == 2
    assert failed["profiles"]["nominal"]["failed"] == 2
    assert run("all", False)["profiles"]["nominal"]["failed"] == 12


def test_score_resumes_after_interrupted_replay(tmp_path, monkeypatch):
    from types import SimpleNamespace

    save(
        tmp_path / "run.json",
        {"method": "partymimic", "status": "completed", "scope": "smoke", "states": "synthetic-v1"},
    )
    weights = tmp_path / "weights"
    weights.mkdir()
    records = []
    for i in (1, 2):
        path = weights / f"ckpt_{i}.pt"
        path.write_bytes(bytes([i]))
        records.append({"file": path.name, "seconds": i, "sha256": data.sha(path)})
    save(tmp_path / "checkpoints.json", records)
    args = SimpleNamespace(
        run=tmp_path,
        store=None,
        python=Path(sys.executable),
        party=None,
        xml=tmp_path / "run.json",
        workers=1,
        batch=4,
        stage="final",
        select=None,
    )
    calls = []

    def run(cmd, **kwargs):
        calls.append(Path(cmd[3]).name)
        Path(cmd[4]).parent.mkdir()
        Path(cmd[4]).touch()
        Path(cmd[4]).with_suffix(".check.npz").touch()

    replays = []

    def replay(policy, xml, out, *args, **kwargs):
        out.mkdir()
        replays.append(policy.parent.name)
        if len(replays) == 2:
            raise InterruptedError
        result = {
            "states": "synthetic-v1",
            "scope": "smoke",
            "init": "raw",
            "policy_sha256": data.sha(policy),
            "xml_sha256": data.sha(xml),
            "profiles": {"nominal": {"failed": 1}},
        }
        save(out / "summary.json", result)
        return result

    monkeypatch.setattr(score.subprocess, "run", run)
    monkeypatch.setattr(score, "evaluate", replay)
    with pytest.raises(InterruptedError):
        score.score_run(args)
    assert score.score_run(args)["scored"] == 2
    assert calls == ["ckpt_1.pt", "ckpt_2.pt"]
    assert replays == ["ckpt_1.pt", "ckpt_2.pt", "ckpt_2.pt"]
    (weights / "ckpt_1.pt").write_bytes(b"modified")
    with pytest.raises(ValueError, match="digest"):
        score.score_run(args)


@pytest.mark.skipif(not XML.exists(), reason="fetch pinned G1 model first")
def test_replay_resets_dynamics_between_profiles():
    class Idle:
        pose = False

        def run(self, inputs):
            return np.zeros((len(inputs["history"]), 29))

    model = sim.build_model(XML)
    ref = next(data.examples())[1][:20]

    def replay(profile):
        result = sim.rollouts(model, Idle(), [(3, ref, ref[0, 18:47])], profile)[3]
        return result

    nominal = replay("nominal")
    randomized = replay("dr")
    assert randomized != nominal
    assert replay("nominal") == nominal
    assert replay("dr") == randomized


def test_batch_goals_respect_clip_boundaries():
    first = next(data.examples())[1][:11]
    second = first.copy()
    second[:, 0] = np.arange(11)
    second[:, 18] = 0.125
    batched = g1.goal(np.stack([first, second]))
    np.testing.assert_array_equal(batched, np.vstack([g1.goal(first), g1.goal(second)]))
    np.testing.assert_array_equal(batched[0].reshape(10, 73)[:, 0], 0)


@pytest.mark.skipif(not XML.exists(), reason="fetch pinned G1 model first")
def test_failure_stops_clip_without_resets():
    class Idle:
        pose = False

        def run(self, inputs):
            return np.zeros((len(inputs["history"]), 29))

    model = sim.build_model(XML)
    ref = next(data.examples())[1][:15].copy()
    initial = ref[0, 18:47]
    jump = ref.copy()
    jump[1:, 2] += 0.9
    clips = [(19, jump, initial), (42, ref, initial)]
    for p in sim.PROFILES:
        results = sim.rollouts(model, Idle(), clips, p)
        assert results[19]["failed"] and results[19]["steps"] == 1
        assert results[19]["progress"] == 1 / 14
        assert results[19]["foot_slide_cm_s"] is None
        assert results[42] == sim.rollouts(model, Idle(), clips[1:], p)[42]


def test_cadence_and_recipe(tmp_path):
    args = (Path("external/MimicNow"), "python", tmp_path, tmp_path, 1, False)
    party = train.command("partymimic", *args)
    assert party[party.index("--iterations") + 1] == "12000"
    xm = train.command("xmimic", *args)
    assert xm[xm.index("--iterations") + 1] == "1150"
    assert "--ckpt_every" not in xm
    extended = train.command("xmimic", *args, "budget30")
    assert extended[extended.index("--ckpt_every") + 1] == "600"
    if (MN / "configs/mimicnow.yaml").exists():
        for recipe, seconds in (("official", "900"), ("budget30", "1800")):
            cmd = train.command("mimicnow", *args, recipe)
            assert cmd[cmd.index("--max-wall-seconds") + 1] == seconds
            times = train.yaml.safe_load((tmp_path / "recipe.yaml").read_text())["checkpoint_seconds"]
            assert times == (train.TIMES if recipe == "official" else list(range(30, 1800, 30)))


def test_clip_weighting_and_missing_contact():
    from mimicplayground.evaluate import aggregate

    row = {"failed": False, "steps": 1, "mpjpe_mm": 10, "foot_slide_cm_s": None}
    result = aggregate([row, row | {"steps": 1000, "mpjpe_mm": 100, "foot_slide_cm_s": 7}])
    assert result["mpjpe_mm"] == 55
    assert result["p95_mpjpe_mm"] == pytest.approx(95.5)
    assert result["contact_clips"] == 1
    assert result["foot_slide_cm_s"] == 7


def test_partial_replay_can_rule_out_but_never_certify():
    miss = row(10, fail=1) | {"full": False, "complete": False}
    clean_subset = row(20) | {"full": False, "complete": False}
    full = row(30)
    assert boards.milestone([miss, full], 0)["seconds"] == 30
    assert boards.milestone([miss, full], 12)["status"] == "unresolved"
    result = boards.milestone([miss, clean_subset, full], 0)
    assert result == {"seconds": None, "observed_s": 30, "status": "unresolved"}
    assert boards.milestone([miss], 0)["status"] == "not_reached"
    assert boards.boards([[miss, clean_subset, full]])["pareto"] == [full]
    observed = {"seconds": 20, "failed": 0, "mpjpe_mm": 17}
    entries = [miss, clean_subset | {"screen": observed}, full]
    ranking = boards.boards([entries])
    assert ranking["speedrun"][0]["screen"] == [observed]
    assert ranking["speedrun"][0]["time_to_coverage_s"] is None
    assert boards.boards([entries]) == ranking


def test_evidence_recomputed_from_steps_and_latency(tmp_path):
    from mimicplayground.compare import replay
    from mimicplayground.evaluate import PROTOCOL, aggregate

    m = measurement()
    path = tmp_path / "clips.jsonl"
    path.write_text(json.dumps({"id": 0, "nominal": m}))
    np.save(tmp_path / "latency_ms.npy", [1.0, 2.0])
    totals = aggregate([m])
    saved = {
        "scope": "subset",
        "protocol": PROTOCOL,
        "count": 1,
        "profiles": {"nominal": totals},
        "latency": {"samples": 2, "p99_ms": 1.99},
    }
    save(tmp_path / "summary.json", saved)
    assert replay(tmp_path)[1][0]["nominal"] == m
    save(tmp_path / "summary.json", saved | {"scope": "bones129k"})
    with pytest.raises(ValueError, match="Incomplete full"):
        replay(tmp_path)
    save(tmp_path / "summary.json", saved)
    np.save(tmp_path / "latency_ms.npy", [1.0, 3.0])
    with pytest.raises(ValueError, match="Latency"):
        replay(tmp_path)
    path.write_text(json.dumps({"id": 0, "nominal": m | {"progress": 0.9}}))
    with pytest.raises(ValueError, match="Invalid measurements"):
        replay(tmp_path)


def test_pairing_excludes_failed_prefixes_and_missing_contact():
    from mimicplayground.compare import paired

    def side(failed, missing):
        return {
            i: {
                "nominal": {
                    "failed": i in failed,
                    "steps": 1,
                    "mpjpe_mm": float(i),
                    "foot_slide_cm_s": None if i in missing else float(i),
                }
            }
            for i in range(6)
        }

    result = paired(side({1, 2}, {0}), side({2, 3}, {4}), "nominal")
    assert (result["common_failed"], result["lost"], result["recovered"]) == ([2], [3], [1])
    assert result["common_success"] == 3
    for m in result["paired"].values():
        assert m["mpjpe_mm"] == 3
        assert m["contact_clips"] == 1
        assert m["foot_slide_cm_s"] == 5


def test_better_mpjpe_can_fail_quality_gate():
    from mimicplayground.compare import regression

    before = {
        "mpjpe_mm": 32,
        "p95_mpjpe_mm": 65,
        "root_xy_cm": 6,
        "saturation": 0.008,
        "target_rate_rad_s": 1,
        "foot_slide_cm_s": 2.1,
    }
    after = before | {"mpjpe_mm": 25, "root_xy_cm": 19, "saturation": 0.072, "foot_slide_cm_s": 8.5}
    nominal = {
        "common_failed": [],
        "lost": [],
        "recovered": [],
        "paired": {"baseline": before, "candidate": after},
    }
    issues = regression(
        {"nominal": nominal, "delay20": nominal | {"lost": list(range(85))}, "dr": nominal}, 1000
    )
    assert set(issues) == {"root_xy_cm", "foot_slide_cm_s", "saturation", "delay20_failure_rate"}


def test_training_diagnostics_reject_invalid_gradients(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    path = weights / "train_log.csv"
    header = "iteration,sim_steps,wm,wm8,pi,v,gn,it_per_s,nonfinite,sim_r,ep_ret\n"
    path.write_text(header + "5,1024,7,2,3,4,5,6,0,nan,nan\n")
    assert train.training_metrics(tmp_path, "xmimic")["logged_steps"] == 1024
    path.write_text(header + "5,1024,7,2,3,4,nan,6,0,nan,nan\n")
    with pytest.raises(ValueError, match="Nonfinite"):
        train.training_metrics(tmp_path, "xmimic")


@pytest.mark.parametrize("method", ["partymimic", "mimicnow"])
def test_training_diagnostics_collection_reward(tmp_path, method):
    weights = tmp_path / "weights"
    weights.mkdir()
    path = weights / "train_log.csv"
    header = "iteration,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,pi_gradnorm,it_per_s,sim_rew\n"
    path.write_text(header + "50,816480,2.2,3.4,0,0,0,0.599,0.5\n")
    assert train.training_metrics(tmp_path, method)["last_logged_iteration"] == 50
    path.write_text(header + "50,816480,2.2,3.4,0,0,0,0.599,nan\n")
    with pytest.raises(ValueError, match="Nonfinite"):
        train.training_metrics(tmp_path, method)


def test_regression_set_preserves_global_ids(tmp_path, monkeypatch):
    xml = tmp_path / "mock.xml"
    xml.touch()
    identity = {"states": "abc", "scope": "bones129k"}
    bounds = [(i, i * 10, i * 10 + 10, None) for i in range(5)]
    monkeypatch.setattr(score, "selection", lambda *args: (identity.copy(), bounds))
    meta = identity | {"xml_sha256": data.sha(xml), "policy_sha256": "x"}
    rows = {i: {"nominal": {"failed": i in {2, 4}}} for i in range(5)}
    monkeypatch.setattr(score, "replay", lambda path: (meta, rows))
    info, selected = score.tail_selection(tmp_path, tmp_path, xml)
    assert info["scope"] == "subset"
    assert [item[0] for item in selected] == [2, 4]
    meta["states"] = "xyz"
    with pytest.raises(ValueError, match="baseline"):
        score.tail_selection(tmp_path, tmp_path, xml)
