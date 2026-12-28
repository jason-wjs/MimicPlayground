import csv
import json

import pytest

from mimicplayground import report
from mimicplayground.compare import IDENTITY, improvements
from mimicplayground.evaluate import save


def test_improvements_need_both_accuracy_thresholds_and_resolvable_speed():
    a = {"mpjpe_mm": 25, "target_rate_rad_s": 2, "foot_slide_cm_s": None}
    b = a | {"mpjpe_mm": 24, "target_rate_rad_s": 1.7}
    nominal = {"paired": {"baseline": a, "candidate": b}, "common_failed": [], "recovered": [1], "lost": []}
    before = {"time_to_coverage_s": 100, "resolution_s": 10}
    after = {"time_to_coverage_s": 90, "resolution_s": 2}
    assert improvements({"nominal": nominal}, 100, before, after) == ["coverage", "target_rate_rad_s"]
    b["mpjpe_mm"] = 23
    after["time_to_coverage_s"] = 89
    nominal.update(common_failed=[1, 2], recovered=[3, 4, 5, 6])
    dr = {"common_failed": [10, 11, 12, 13], "recovered": [14], "lost": []}
    assert improvements({"nominal": nominal, "dr": dr}, 1000, before, after) == [
        "dr",
        "mpjpe_mm",
        "target_rate_rad_s",
        "speed",
    ]


def test_majority_improvement_does_not_override_regression():
    pairs = [{"seed": i, "failed": 0, "improved": ["speed"], "regressions": []} for i in (1, 2, 3)]
    assert report.decisions(pairs[:1])["eligible"] is None
    pairs[-1]["improved"] = []
    assert report.decisions(pairs)["eligible"]
    pairs[0]["regressions"] = ["dr_failure_rate"]
    assert not report.decisions(pairs)["eligible"]
    pairs[0].update(regressions=[], failed=1)
    assert not report.decisions(pairs)["eligible"]


def test_public_release_does_not_copy_run_paths_or_clip_ids(tmp_path, monkeypatch):
    roots, fixed, speed = [], [], []
    for method in ("a", "b"):
        root = tmp_path / method
        roots.append(root)
        folder = root / "eval" / "final.pt"
        (folder / "final").mkdir(parents=True)
        (folder / "latency").mkdir()
        save(
            root / "run.json",
            {
                "method": method,
                "seed": 0,
                "commit": "test",
                "command": [str(tmp_path)],
                "gpu": "NVIDIA H100, 81559, GPU-private-device",
                "adapter_sha256": "abc",
                "party_loader_sha256": None,
            },
        )
        save(root / "environment.json", {"driver": "test", "job_name": "private-job"})
        save(folder / "export.json", {"sha256": "abc", "policy_sha256": "def"})
        save(folder / "latency/summary.json", {"latency": {"cpu": "test", "affinity": [1]}})
        save(
            folder / "final/summary.json",
            {k: "test" for k in IDENTITY}
            | {
                "protocol": "boneseed-g1-h100-v1",
                "replay_s": 15,
            },
        )
        fixed.append(
            {
                "run": method,
                "method": method,
                "seed": 0,
                "file": "final.pt",
                "recipe": "official",
                "p99_ms": 4,
                "complete": True,
                "full": True,
                "count": 129514,
                "seconds": 27.2,
                "failed": 0,
                "mpjpe_mm": 16,
                "root_xy_cm": 5,
                "delay20_failed": 9,
                "dr_failed": 12,
            }
        )
        speed.append(
            {"run": method, "time_to_coverage_s": None, "milestones": {"100": {"status": "unresolved"}}}
        )
    diff = {"nominal": {"paired": {}, "common_failed": [], "lost": [], "recovered": [99999]}}
    monkeypatch.setattr(
        report, "compare", lambda a, b: {"profiles": diff, "regressions": [], "count": 129514}
    )
    data = {"scope": "bones129k", "fixed_budget": fixed, "speedrun": speed, "pareto": [], "gates": None}
    out = tmp_path / "public"
    report.release(out, roots, data, "a")
    assert len(list(out.iterdir())) == 6
    assert 'id="mplay-data"' in (out / "report.html").read_text()
    for path in out.iterdir():
        text = path.read_text()
        assert str(tmp_path) not in text and "99999" not in text
        assert "GPU-private-device" not in text and "private-job" not in text
    assert (
        json.loads((out / "paired.json").read_text())["b"]["seeds"][0]["profiles"]["nominal"]["recovered"]
        == 1
    )
    with (out / "speedrun.csv").open() as f:
        assert next(csv.DictReader(f))["t100_status"] == "unresolved"
    with pytest.raises(ValueError, match="fresh"):
        report.release(out, roots, data, "a")
    save(folder / "latency/summary.json", {"latency": {"cpu": "test", "affinity": [2]}})
    with pytest.raises(ValueError, match="affinity"):
        report.release(tmp_path / "mixed", roots, data, "a")


def test_certification_uses_earliest_missing_evidence_and_stops(tmp_path, monkeypatch):
    from argparse import Namespace

    from mimicplayground import cli

    rows = [
        {"file": str(i), "seconds": i, "failed": n, "full": i == 5} for i, n in enumerate((1, 0, 0, 0, 0), 1)
    ]
    calls = []

    def score(args):
        (name,) = args.select
        calls.append(name)
        count = 1 if name == "2" else 0
        folder = args.run / "eval" / name / "nominal"
        folder.mkdir(parents=True)
        save(folder / "summary.json", {"profiles": {"nominal": {"failed": count}}})
        rows[int(name) - 1].update(full=True, failed=count)

    monkeypatch.setattr(cli, "load_runs", lambda *a: [[r.copy() for r in rows]])
    monkeypatch.setattr(cli, "score_run", score)
    args = Namespace(run=tmp_path, certify="100", select=None)
    assert cli.certify(args)["seconds"] == 3
    assert cli.certify(args)["status"] == "certified"
    assert calls == ["2", "3"]
    assert args.select is None


def test_csv_preserves_method_specific_training_metrics(tmp_path):
    report.write_csv(
        tmp_path / "run.csv",
        [
            {"method": "xmimic", "steps": 20},
            {"method": "nablamimic", "steps": 10, "shards_loaded": 65, "clips_loaded": 129514},
        ],
    )
    with (tmp_path / "run.csv").open() as f:
        a, b = csv.DictReader(f)
    assert a["shards_loaded"] == "" and b["clips_loaded"] == "129514"
