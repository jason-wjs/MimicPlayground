"""Account for full-library world-model exams independently of CPU MuJoCo."""

import copy
import json
import runpy
from pathlib import Path

import pytest

from mimicplayground import long_view
from mimicplayground import mimicnow_clock as clock


def event(kind, end, seconds, i):
    if kind == "screen":
        return f"screen evidence at {end} s: {seconds:.1f} s, 5 predicted falls, 0 bins above the near-miss level"
    return (
        f"world-model exam {i} at {end} s ({seconds:.1f} s): 500 clips fail (risk > 0.6), "
        "1 predicted falls; 3300 candidate segments; review 89 segments by level [1], 2 learned"
    )


LOG = [
    "screen evidence from 545.6 s (failing clips 400, peak 900)",
    event("screen", 564, 18.6, 0),
    "state schedule: t1 = 594.6 s (failing clips; failing clips 30, peak 90)",
    event("exam", 618, 23.9, 1),
    event("exam", 703, 24.2, 2),
    "it 3500 | 717 s | wm 0.6",
    event("exam", 787, 23.8, 3),
]


def test_parse_actual_format_and_preserve_rounding():
    values = clock.events("\n".join(LOG), 545.63, 594.62, 820)
    assert values == [["screen", 564, 18.6], ["exam", 618, 23.9], ["exam", 703, 24.2], ["exam", 787, 23.8]]
    assert "predicted" not in json.dumps(values)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        LOG[:-1] + ["world-model exam 3 at 761 s (?)"],
        LOG[:3] + LOG[4:],
        LOG + LOG[-1:],
        [*LOG[:3], event("exam", 620, 25.9, 1), event("exam", 702, 25.2, 2)],
        [*LOG[:3], event("exam", 620, 0.0, 1)],
        LOG + ["screen evidence at 814 s: 11.8 s, 45 predicted falls"],
        [*LOG[:3], event("exam", 592, 24.7, 1)],
        [*LOG[:3], event("exam", 825, 24.7, 1)],
        LOG[1:],
        LOG[:2] + LOG[3:],
    ],
)
def test_reject_missing_inconsistent_or_out_of_order_clocks(bad):
    with pytest.raises(ValueError):
        clock.events("\n".join(bad), 545.63, 594.62, 820)


@pytest.fixture(scope="module")
def sample():
    trial = runpy.run_path(str(Path(__file__).with_name("test_full_long3600.py")))
    last = trial["example"]((1, 2), (1,))
    rows = []
    for row in last["rows"]:
        if row["method"] != "mimicnow" or row["seed"] != 1 or row["profile"] != "nominal":
            continue
        keys = ["training_set", "seed", "checkpoint_s", "updates", "checkpoint_sha256", "policy_sha256"]
        rows.append(
            {k: row[k] for k in keys}
            | {
                "t0_s": 545.63,
                "t1_s": 594.62,
                "trainer_s": 3575.6,
                "median_logged_iters_s": 6.601,
                "peak_allocated_bytes": 18000000000,
                "events": clock.events("\n".join(LOG), 545.63, 594.62, 3575.6),
            }
        )
    return last, {
        "schema": clock.SCHEMA,
        "method": "mimicnow",
        "budget_s": 3600,
        "diagnostic_only": True,
        "rows": rows,
    }


def test_history_may_precede_clock_evidence_without_filling_blanks(sample):
    raw, evidence = copy.deepcopy(sample)
    evidence["rows"][0]["path"] = "/private/trace"
    result = long_view.checked(raw, clock=evidence)
    value = result["mimicnow"]["clocks"][1]["bones129k"]
    assert value["exams"] == 3 and value["exam_s"] == 71.9
    assert value["median_s"] == 23.9 and value["screen_s"] == 18.6
    assert set(result["mimicnow"]["clocks"]) == {1}
    assert "clocks" not in result["partymimic"]
    assert not any(x in json.dumps(result) for x in ("sha256", "/private", "path"))


def test_builder_links_time_costs_to_a_verified_pair(sample, tmp_path):
    from mimicplayground import dashboard

    archive = tmp_path / "scaling_g1_v1"
    archive.mkdir()
    (tmp_path / "official_g1_v1").mkdir()
    ref = Path(__file__).resolve().parents[1] / "benchmarks/official_g1_v1/comparison.json"
    (tmp_path / "official_g1_v1/comparison.json").symlink_to(ref)
    last, clock_data = copy.deepcopy(sample)
    source = archive / "mimicnow_clock.json"
    source.write_text(json.dumps(clock_data))
    inputs = dashboard.release_inputs(tmp_path)
    assert inputs["long_clock"] == source
    out = tmp_path / "check.html"
    with pytest.raises(ValueError, match="long-study"):
        dashboard.build(**inputs, out=out)
    (archive / "long3600.json").write_text(json.dumps(last))
    dashboard.build(**dashboard.release_inputs(tmp_path), out=out)
    result = json.loads(out.read_text().split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
    assert result["long_study"]["mimicnow"]["clocks"]["1"]["full323k"]["exam_s"] == 71.9


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "id",
        "repeat",
        "actor",
        "budget",
        "seed",
        "false_median",
        "zero_seconds",
        "nan",
        "overlap",
        "end",
        "t1",
        "jit",
        "record",
    ],
)
def test_clock_rejects_mismatched_endpoint_or_impossible_log(sample, issue):
    last, d = copy.deepcopy(sample)
    a = d["rows"][0]
    if issue == "missing":
        d["rows"].pop()
    elif issue == "id":
        a["checkpoint_sha256"] = "4" * 64
    elif issue == "repeat":
        d["rows"].append(a)
    elif issue == "actor":
        a["policy_sha256"] = "7" * 64
    elif issue == "budget":
        d["budget_s"] = 900
    elif issue == "seed":
        a["seed"] = True
    elif issue == "false_median":
        a["median_logged_iters_s"] = False
    elif issue == "zero_seconds":
        a["events"][1][2] = 0
    elif issue == "nan":
        a["events"][0][2] = float("nan")
    elif issue == "overlap":
        a["events"][2][1] = 620
    elif issue == "end":
        a["events"][-1][1] = 3581
    elif issue == "t1":
        a["t1_s"] = 600
    elif issue == "jit":
        a["peak_allocated_bytes"] = -1
    elif issue == "record":
        a["events"][-1] = ["stage", 787, 23.8]
    with pytest.raises(ValueError):
        long_view.checked(last, clock=d)


def test_clock_builder_binds_archived_logs_and_excludes_identifiers(tmp_path):
    trial = runpy.run_path(str(Path(__file__).with_name("test_full_long3600.py")))
    from benchmarks.scaling_g1_v1 import exam_time
    from mimicplayground.train import training_metrics

    paths = []
    for dataset in (trial["BONES"], trial["FULL"]):
        run = trial["training"](tmp_path, "mimicnow", dataset)
        paths.append(run)
        with (run / "train.log").open("a") as f:
            f.write("\n".join(LOG))
        trial["modify"](run, "weights/timing.json", t0_s=545.63, t1_s=594.62, peak_torch_allocated_bytes=500)
        trial["modify"](run, "weights/args.json", log_every=50, screen_evidence_every_s=60, certify_at_t1=1)
        (run / "weights/train_log.csv").write_text(
            "iteration,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,pi_gradnorm,sim_rew,it_per_s\n"
            "12000,1600000,1,2,3,4,5,6,6.7\n"
        )
        (run / "training-metrics.json").write_text(json.dumps(training_metrics(run, "mimicnow")))
        trial["archive"](run)
    d = exam_time.generate(paths)
    assert len(d["rows"]) == 2
    assert d["rows"][0]["median_logged_iters_s"] == 6.7
    assert not any(key in json.dumps(d) for key in ("/private", "/source", "GPU-", "predicted"))
    for bad in (paths[:1], [*paths, paths[0]]):
        with pytest.raises(ValueError):
            exam_time.generate(bad)
    with (paths[0] / "weights/train_log.csv").open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="archive"):
        exam_time.generate(paths)
