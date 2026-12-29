"""Cross-core latency comparisons must use two independent, matching replays."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from mimicplayground import latency_study as study
from mimicplayground.catalog import BONES
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import aggregate, save


def test_published_repeats_use_the_same_twelve_budget30_exports_as_development():
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    data = read(root / "cpu_replay_v1/latency-bones-budget30.json")
    dev = read(root / "g1_dev_v1/bones129k.json")
    assert data["diagnostic_only"] is True and data["clips"] == 32
    assert all(data[k] == dev[k] for k in ("protocol", "fixture_sha256", "xml_sha256", "mujoco", "ort"))
    expected = {
        (r["method"], r["seed"]): (r["policy_sha256"], r["checkpoint_sha256"])
        for r in dev["runs"]
        if r["recipe"] == "budget30" and r["seed"] in {1, 2, 3}
    }
    assert len(data["runs"]) == len(expected) == 12
    for r in data["runs"]:
        assert r["recipe"] == "budget30"
        assert expected.pop((r["method"], r["seed"])) == (r["policy_sha256"], r["checkpoint_sha256"])
        left, right = r["trials"]
        assert left["samples"] == right["samples"]
        assert r["both_below_limit"] == (max(left["p99_ms"], right["p99_ms"]) < data["limit_ms"])
        for t in r["trials"]:
            assert 0 < t["p50_ms"] <= t["p95_ms"] <= t["p99_ms"] <= t["p99_9_ms"] <= t["max_ms"]
            assert max(t["off_cpu_pct"], t["other_pct"]) <= 10
            assert (t["at_or_above_limit"] > 0) == (t["max_ms"] >= data["limit_ms"])


def test_explorer_cross_checks_ranked_latency_against_the_same_public_pair():
    from mimicplayground.dashboard import dev_groups

    root = Path(__file__).resolve().parents[1] / "benchmarks"
    times = root / "cpu_replay_v1/latency-bones-budget30.json"
    dev = root / "g1_dev_v1/bones129k.json"
    data, study_row = read(dev), read(times)["runs"][0]
    key = ("method", "recipe", "seed")
    row = next(r for r in data["runs"] if all(r[k] == study_row[k] for k in key))
    proof = {"p99_ms": [t["p99_ms"] for t in study_row["trials"]]}
    manifest = {**data, "init": "p_init", "runs": {"trial": row | {"latency_pair": proof}}}
    point = {
        "run": "trial",
        "seconds": row["checkpoint_s"],
        "count": BONES.clips,
        "latency_samples": study_row["trials"][0]["samples"],
    }
    for profile, prefix in (("nominal", ""), ("delay20", "delay20_"), ("dr", "dr_")):
        point[prefix + "failed"] = row["profiles"][profile]["failed"]
    point["failed"] = row["nominal_trace"][-1]["failure_floor"]
    ranked = {(data["scope"], *(row[k] for k in key)): (manifest, point)}
    dev_groups([dev], [times], ranked=ranked)
    proof["p99_ms"][1] += 0.1
    with pytest.raises(ValueError, match="latency"):
        dev_groups([dev], [times], ranked=ranked)


def trial(run, core, seconds):
    path = run / "eval/ckpt_002000.pt"
    path.mkdir(parents=True)
    (run / "weights").mkdir()
    source = run / "weights" / path.name
    source.write_bytes(b"private checkpoint")
    info = {
        "scope": BONES.scope,
        "seed": 1,
        "states": "1" * 64,
        "fixture_sha256": "2" * 64,
        "revision": BONES.revision,
        "recipe": "budget30",
        "method": "mimicnow",
        "protocol": BONES.protocol,
        "status": "completed",
        "gpu": "H100 secret",
        "commit": "3" * 40,
        "budget_s": 1800,
        "command": ["/private/path"],
    }
    save(run / "run.json", info)
    ck = {"file": path.name, "seconds": 1718.0, "sha256": sha(source)}
    save(run / "checkpoints.json", [ck])
    for ext in ("onnx", "check.npz"):
        (path / f"policy.{ext}").write_bytes(b"private export")
    hashes = {"policy_sha256": sha(path / "policy.onnx"), "check_sha256": sha(path / "policy.check.npz")}
    save(path / "export.json", ck | hashes)
    trace = path / "latency"
    trace.mkdir()
    identity = {k: info[k] for k in ("protocol", "revision", "states", "fixture_sha256")}
    identity.update(scope="subset", init="p_init", split="quick", ids_sha256="4" * 64)
    clip = {
        "steps": 10,
        "failed": False,
        "progress": 1,
        "saturation": 0,
        "foot_slide_cm_s": None,
        "contact_pairs": 0,
    }
    with (trace / "clips.jsonl").open("w") as f:
        for i in range(32):
            print(json.dumps({"id": i, "nominal": clip}), file=f)
    values = np.array(seconds, dtype=float)
    np.save(trace / "latency_ms.npy", values)
    save(
        trace / "summary.json",
        dict(
            **identity,
            **hashes,
            workers=1,
            batch=1,
            count=32,
            ort="1.32.0",
            mujoco="3.7.0",
            numpy="2.5.5",
            implementation={
                key: "b" * 64 for key in ("sim.py", "g1.py", "evaluate.py", "shards.py", "nabla.py")
            },
            xml_sha256="5" * 64,
            profiles={"nominal": aggregate([clip] * 32)},
            latency={
                "samples": 320,
                "p99_ms": float(np.percentile(values, 99)),
                "affinity": [core],
                "cpu": "Intel",
            },
        ),
    )
    save(
        trace / "isolation.json",
        {
            "schema": "latency-isolation-v2",
            "summary_sha256": sha(trace / "summary.json"),
            "cpu": core,
            "siblings": [core, core + 8],
            "wall_s": 10,
            "thread_s": 10,
            "busy_ticks": [1000, 50],
            "ticks_per_s": 100,
            "other_pct": 5,
            "max_other_pct": 10,
            "off_cpu_pct": 0,
            "max_off_cpu_pct": 10,
        },
    )
    return identity


@pytest.fixture
def pair(tmp_path, monkeypatch):
    a, b = tmp_path / "first", tmp_path / "second"
    identity = trial(a, 1, [1] * 319 + [21])
    trial(b, 2, [2] * 300 + [20] * 20)
    monkeypatch.setattr(study, "selection", lambda *args: (identity, [(i,) for i in range(32)]))
    return a, b


def test_both_distributions_are_preserved_and_no_speed_is_ranked(tmp_path, pair):
    result = study.collect([pair], tmp_path)
    assert result["diagnostic_only"] is True
    assert result["limit_ms"] == 20 and result["clips"] == 32
    [row] = result["runs"]
    assert (row["method"], row["recipe"], row["seed"]) == ("mimicnow", "budget30", 1)
    a, b = row["trials"]
    assert a["p99_ms"] == 1 and a["max_ms"] == 21 and a["at_or_above_limit"] == 1
    assert b["p99_ms"] == 20 and b["at_or_above_limit"] == 20
    assert a["samples"] == b["samples"] == 320
    assert a["p95_ms"] == a["p50_ms"] == 1
    assert row["both_below_limit"] is False
    assert all(s not in json.dumps(result) for s in ("private", "secret", "ckpt_", "affinity", "siblings"))


def test_release_uses_first_guarded_trial_even_when_it_is_slower(tmp_path, pair):
    first, second = pair
    root = tmp_path / "full"
    shutil.copytree(first, root)
    # The private replay directory may predate implementation hashes.
    original = root / "eval/ckpt_002000.pt/latency"
    summary = read(original / "summary.json")
    summary.pop("implementation")
    save(original / "summary.json", summary)
    (original / "isolation.json").unlink()
    sources = study.release_sources([root], [(second, first)], tmp_path)
    measured = sources[root]
    assert measured.folder == second / "eval/ckpt_002000.pt"
    assert measured.latency["p99_ms"] == 20 and measured.latency["affinity"] == [2]
    assert measured.proof["trial"] == "first"
    assert measured.proof["p99_ms"] == [20, 1]
    assert measured.proof["trace_sha256"] == [
        sha(p / "eval/ckpt_002000.pt/latency/latency_ms.npy") for p in (second, first)
    ]
    assert "private" not in json.dumps(measured.proof)
    assert read(original / "summary.json") == summary


@pytest.mark.parametrize("bad", ["missing", "extra", "run", "ledger", "export", "rows", "digest"])
def test_release_rejects_mismatched_latency_campaigns(tmp_path, pair, bad):
    root = tmp_path / "full"
    shutil.copytree(pair[0], root)
    folder = root / "eval/ckpt_002000.pt"
    roots = [root]
    if bad == "missing":
        roots.append(pair[1])
    elif bad == "extra":
        roots.clear()
    elif bad == "run":
        save(root / "run.json", read(root / "run.json") | {"started_utc": "different"})
    elif bad == "ledger":
        save(root / "checkpoints.json", [read(root / "checkpoints.json")[0] | {"seconds": 1718.1}])
    elif bad == "export":
        (folder / "policy.onnx").write_bytes(b"different")
    elif bad == "rows":
        (folder / "latency/clips.jsonl").write_text("{}\n")
    else:
        (root / "weights/ckpt_002000.pt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        study.release_sources(roots, [pair], tmp_path)


def test_release_reports_require_complete_private_pairs(tmp_path, monkeypatch):
    from mimicplayground import cli

    for extra in (
        ["--latency-store", "store"],
        ["--latency-pair", "a", "b"],
        ["--smoke", "--latency-store", "store", "--latency-pair", "a", "b"],
    ):
        command = ["mplay", "report", "a", "--out", str(tmp_path / "release"), *extra]
        monkeypatch.setattr(sys, "argv", command)
        with pytest.raises(ValueError, match="latency"):
            cli.main()


def test_cli_accepts_ordered_pairs_and_does_not_overwrite_audit(tmp_path, pair, monkeypatch):
    from mimicplayground import cli

    out = tmp_path / "public/timing.json"
    args = ["mplay", "latency-study", "--store", tmp_path, "--pair", *pair, "--out", out]
    monkeypatch.setattr(sys, "argv", list(map(str, args)))
    cli.main()
    assert read(out) == study.collect([pair], tmp_path)
    with pytest.raises(FileExistsError):
        cli.main()


@pytest.mark.parametrize("field", ["implementation", "version", "model", "copy", "runtime"])
def test_only_expected_public_runtime_identifiers(tmp_path, pair, field):
    for run in pair:
        path = run / "eval/ckpt_002000.pt/latency"
        report = read(path / "summary.json")
        if field == "implementation":
            report["implementation"]["private.py"] = "/private/archive"
        elif field == "version":
            report["ort"] = "/private/version"
        elif field == "model":
            report["latency"]["cpu"] = "/home/user/machine"
        elif field == "copy":
            report["check_sha256"] = "8" * 64
        elif field == "runtime":
            report["xml_sha256"] = "invalid"
        save(path / "summary.json", report)
        proof = read(path / "isolation.json")
        save(path / "isolation.json", proof | {"summary_sha256": sha(path / "summary.json")})
    with pytest.raises(ValueError):
        study.collect([pair], tmp_path)


@pytest.mark.parametrize(
    "kind",
    [
        "sibling",
        "duplicate",
        "repeated",
        "metadata",
        "samples",
        "binding",
        "engine",
        "batch",
        "guard",
        "overlap",
        "identity",
        "max_limit",
        "weights",
        "motions",
        "wrong_policy",
    ],
)
def test_refuse_incompatible_or_reused_trials(tmp_path, pair, kind):
    a, b = pair
    path = b / "eval/ckpt_002000.pt/latency"
    other = a / "eval/ckpt_002000.pt/latency"
    proof = read(path / "isolation.json")
    report = read(path / "summary.json")
    pairs = [pair]
    if kind == "sibling":
        pairs = [(a, a)]
    if kind == "duplicate":
        pairs.append(pair)
    if kind == "repeated":
        shutil.copyfile(other / "latency_ms.npy", path / "latency_ms.npy")
        report["latency"]["p99_ms"] = 1
    if kind == "metadata":
        save(b / "run.json", read(b / "run.json") | {"seed": 2})
    if kind == "samples":
        np.save(path / "latency_ms.npy", np.ones(320))
    if kind == "binding":
        proof["other_pct"] = 0
    if kind == "engine":
        report["implementation"]["sim.py"] = "a" * 64
    if kind == "batch":
        report["workers"] = 2
    if kind == "overlap":
        proof["siblings"] = [2, 9]
    if kind == "identity":
        report["ids_sha256"] = "0" * 64
    if kind == "max_limit":
        proof["max_off_cpu_pct"] = 80
    if kind == "weights":
        (b / "weights/ckpt_002000.pt").write_bytes(b"other")
    if kind == "motions":
        clips = path / "clips.jsonl"
        clips.write_text(clips.read_text().replace('"id": 31', '"id": 40'))
    if kind == "wrong_policy":
        (path.parent / "policy.onnx").write_bytes(b"unverified")
    save(path / "summary.json", report)
    proof["summary_sha256"] = sha(path / "summary.json")
    save(path / "isolation.json", proof)
    if kind == "guard":
        (path / "isolation.json").unlink()
    with pytest.raises(ValueError):
        study.collect(pairs, tmp_path)
