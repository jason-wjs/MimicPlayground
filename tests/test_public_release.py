import json
from itertools import pairwise
from pathlib import Path
from statistics import median

import pytest

from mimicplayground import dashboard, replay_archive, research_view

COHORTS = Path(__file__).resolve().parents[1] / "benchmarks/scaling_g1_v1/cohorts"


@pytest.fixture(scope="module")
def full_studies():
    root = COHORTS.parents[1]
    starts = root / "g1_starts_v1"
    ranked = {}
    dashboard.load_group(root / "official_g1_v1/comparison.json", ranked=ranked)
    (dev,) = dashboard.dev_groups(
        [root / "g1_dev_v1/full323k.json"],
        ranked=ranked,
        subset_checks=sorted((root / "cpu_replay_v1/subsets").glob("full-*.json")),
        failure_timing=sorted((root / "g1_failure_timing_v1").glob("*.json")),
        nominal_progress=[root / "g1_curves_v1/nominal/xm-full-recipes.json"],
        start_studies=[
            starts / "official.json",
            starts / "budget30.json",
            *sorted((starts / "population").glob("*.json")),
        ],
    )
    return dev


@pytest.mark.parametrize(
    "seed,failed,steps,bones_two,decode_one,decode_two,hour_ratio,clip_ratio",
    [
        (1, 55, 216_153_497, 2, 30, 32, 2.33032124, 5.561795),
        (2, 75, 216_142_874, 0, 33, 44, 10.41622511, 24.85781819),
        (3, 64, 216_155_311, 3, 31, 32, 1.99744417, 4.76725280),
    ],
)
def test_full_xmimic_nominal_failure_timing_matches_recorded_exposure(
    full_studies, seed, failed, steps, bones_two, decode_one, decode_two, hour_ratio, clip_ratio
):
    row = next(
        r
        for r in full_studies["runs"]
        if (r["method"], r["recipe"], r["seed"]) == ("xmimic", "official", seed)
    )
    data = row["failure_timing"]["nominal"]
    assert row["nominal_trace"][-1]["full_nominal"]
    assert row["nominal_trace"][-1]["failure_floor"] == sum(b["failed"] for b in data.values()) == failed
    assert sum(b["steps"] for b in data.values()) == steps
    bones, decode = data["bones_seed"], data["motion_decode"]
    assert bones["windows"][:2] == [[129482, 0], [127923, bones_two]]
    assert decode["windows"][:2] == [[190172, decode_one], [190165, decode_two]]
    assert decode["windows"][-1] == data["100style"]["windows"][-1] == [0, 0]
    assert decode["failed_per_hour"] / bones["failed_per_hour"] == pytest.approx(hour_ratio)
    assert decode["failed"] * bones["clips"] / bones["failed"] / decode["clips"] == pytest.approx(clip_ratio)


@pytest.mark.parametrize(
    ("method", "seed", "steps", "by_source", "early", "late", "short", "starts_at_two_seconds"),
    [
        ("xmimic", 1, 216_153_497, [6, 49, 0], 32, 17, 0, [15, 12, 0, 1]),
        ("xmimic", 2, 216_142_874, [2, 73, 0], 44, 29, 0, [28, 13, 14, 1]),
        ("xmimic", 3, 216_155_311, [8, 56, 0], 32, 24, 0, [17, 12, 2, 1]),
        ("mimicnow", 1, 216_157_703, [10, 80, 0], 5, 75, 0, [4, 2, 0, 1]),
        ("mimicnow", 2, 216_140_908, [21, 129, 0], 16, 113, 0, [11, 5, 3, 0]),
        ("mimicnow", 3, 216_135_775, [11, 106, 0], 38, 68, 0, [23, 13, 2, 1]),
        ("partymimic", 1, 215_828_296, [413, 964, 2], 26, 938, 0, [24, 0, 7, 0]),
        ("partymimic", 2, 215_883_919, [362, 706, 8], 25, 681, 0, [20, 2, 5, 1]),
        ("partymimic", 3, 215_875_346, [384, 800, 2], 22, 778, 0, [22, 3, 3, 0]),
    ],
)
def test_full_replays_use_the_same_denominator_on_both_sides_of_two_seconds(
    full_studies, method, seed, steps, by_source, early, late, short, starts_at_two_seconds
):
    row = next(
        r for r in full_studies["runs"] if (r["method"], r["recipe"], r["seed"]) == (method, "official", seed)
    )
    assert row["nominal_trace"][-1]["full_nominal"]
    assert row["nominal_trace"][-1]["failure_floor"] == sum(by_source)
    table = row["failure_timing"]["nominal"]
    assert sum(block["steps"] for block in table.values()) == steps
    assert [table[source]["failed"] for source in ("bones_seed", "motion_decode", "100style")] == by_source
    decode = table["motion_decode"]
    assert decode["windows"][1] == [190165, early]
    assert decode["later"][1] == late
    assert decode["failed"] == early + late + short
    start = next(
        s
        for s in full_studies["starts"]["official"]["population"]
        if (s["method"], s["seed"]) == (method, seed)
    )
    for horizon in ("25", "50", "100"):
        assert start["windows"][horizon]["disagreements"] == 0
    w = start["windows"]["100"]
    assert w["eligible"] == 190050
    assert [
        w[k] for k in ("failed", "low_failed", "reference_failed", "paired_low_failed")
    ] == starts_at_two_seconds


@pytest.mark.parametrize(
    ("method", "bones", "style", "one", "two", "whole"),
    [
        (
            "xmimic",
            [129502, 10, 0, 2],
            [3753, 0, 0, 0],
            [190133, 11, 1, 27],
            [190113, 23, 2, 27],
            [190058, 79, 6, 29],
        ),
        (
            "mimicnow",
            [129474, 38, 2, 0],
            [3753, 0, 0, 0],
            [190126, 44, 2, 0],
            [190111, 49, 5, 0],
            [189902, 229, 37, 4],
        ),
        (
            "partymimic",
            [128660, 607, 189, 58],
            [3741, 12, 0, 0],
            [190145, 23, 3, 1],
            [190105, 49, 9, 2],
            [188449, 1119, 461, 143],
        ),
    ],
)
def test_full_three_seed_overlap_distinguishes_early_and_late_failures(
    full_studies, method, bones, style, one, two, whole
):
    (row,) = [
        r
        for r in full_studies["runs"]
        if (r["method"], r["recipe"]) == (method, "official") and "failure_overlap" in r
    ]
    counts = row["failure_overlap"]["nominal"]
    assert counts["bones_seed"]["full"] == bones
    assert counts["100style"]["full"] == style
    decode = counts["motion_decode"]
    assert decode["full"] == whole
    assert decode["windows"][:2] == [one, two]
    assert decode["windows"][-1] == [0, 0, 0, 0]
    assert [sum(v) for v in (one, two, whole)] == [190172, 190165, 190172]


@pytest.mark.parametrize(
    ("method", "profile", "histogram", "failures"),
    [
        ("xmimic", "nominal", [323313, 89, 6, 31], [55, 75, 64]),
        ("xmimic", "delay20", [321927, 1084, 301, 127], [529, 845, 693]),
        ("xmimic", "dr", [322916, 372, 96, 55], [241, 247, 241]),
        ("mimicnow", "nominal", [323129, 267, 39, 4], [90, 150, 117]),
        ("mimicnow", "delay20", [321691, 1382, 293, 73], [755, 784, 648]),
        ("mimicnow", "dr", [322496, 782, 126, 35], [396, 386, 357]),
        ("partymimic", "nominal", [320850, 1738, 650, 201], [1379, 1076, 1186]),
        ("partymimic", "delay20", [321535, 1501, 330, 73], [873, 756, 751]),
        ("partymimic", "dr", [321472, 1521, 365, 81], [919, 786, 789]),
    ],
)
def test_full_failure_histograms_match_all_policies(full_studies, method, profile, histogram, failures):
    policies = sorted(
        (r for r in full_studies["runs"] if (r["method"], r["recipe"]) == (method, "official") and r["seed"]),
        key=lambda r: r["seed"],
    )
    assert [r["seed"] for r in policies] == [1, 2, 3]
    (overlap,) = [r["failure_overlap"][profile] for r in policies if "failure_overlap" in r]
    assert [sum(b["full"][i] for b in overlap.values()) for i in range(4)] == histogram
    assert sum(histogram) == 323439
    assert sum(i * n for i, n in enumerate(histogram)) == sum(failures)
    assert [sum(b["failed"] for b in r["failure_timing"][profile].values()) for r in policies] == failures
    for source, counts in overlap.items():
        observed = sum(r["failure_timing"][profile][source]["failed"] for r in policies)
        assert sum(i * n for i, n in enumerate(counts["full"])) == observed


@pytest.mark.parametrize(
    ("method", "changed", "both_failed", "outside_failed"),
    [
        ("xmimic", 45, 0, 194),
        ("mimicnow", 0, 0, 357),
        ("partymimic", 0, 7, 3634),
    ],
)
def test_full_development_subset_reproduces_outcomes_on_shared_motions(
    full_studies, method, changed, both_failed, outside_failed
):
    pairs = {
        r["seed"]: r["sampling"]["nominal"]["agreement"]
        for r in full_studies["runs"]
        if (r["method"], r["recipe"]) == (method, "official") and r["seed"]
    }
    assert pairs.keys() == {1, 2, 3}
    for check in pairs.values():
        assert check["subset_batch"] == check["full_batch"] == 96
        assert check["both_passed"] + check["both_failed"] == 512
        assert check["subset_only"] == check["full_only"] == check["step_changes"] == 0
    assert sum(v["changed"] for v in pairs.values()) == changed
    assert sum(v["both_failed"] for v in pairs.values()) == both_failed
    assert sum(v["outside_failed"] for v in pairs.values()) == outside_failed


def test_full_shared_failures_use_the_same_motion_ids_and_a_common_completion_set(full_studies):
    (row,) = [r for r in full_studies["runs"] if "shared_failures" in r]
    overlap = row["shared_failures"]
    decode = overlap["motion_decode"]
    assert decode["full"][1] == [189519, 25, 19, 5, 584, 3, 15, 2]
    assert [counts[-1] for counts in decode["full"]] == [27, 2, 0]
    assert decode["windows"][1][1] == [190124, 25, 2, 3, 10, 1, 0, 0]
    errors = row["shared_errors"]
    for source, counts in overlap.items():
        assert errors[source]["common_clips"] == counts["full"][0][0]
        assert all(sum(cells) == errors[source]["clips"] for cells in counts["full"])
    library = errors["library"]
    assert library["clips"] == 323439
    assert library["common_clips"] == sum(errors[k]["common_clips"] for k in overlap) == 320644
    for metric, expected in (("mpjpe_mm", [13.59, 20.43, 12.17]), ("root_xy_cm", [6.73, 12.23, 23.27])):
        values = library["common"][metric]
        assert len(values) == 9
        assert [round(median(values[i : i + 3]), 2) for i in (0, 3, 6)] == expected


def test_full_retention_pairs_all_eighteen_policies_but_counts_losses_on_every_bones_motion(full_studies):
    (retention,) = [r["retention"] for r in full_studies["runs"] if "retention" in r]
    assert (retention["common_clips"], retention["clips"]) == (128455, 129514)
    assert retention["lost"] == [6, 2, 8, 10, 21, 11, 364, 277, 311]
    assert retention["recovered"] == [0, 1, 1, 3, 0, 1, 82, 182, 98]
    assert retention["both_failed"] == [0, 0, 0, 0, 0, 0, 49, 85, 73]
    for view, metric, expected in (
        ("common", "mpjpe_mm", [0.544, 1.474, 1.323]),
        ("common", "root_xy_cm", [0.804, 4.169, 3.149]),
        ("all", "mpjpe_mm", [0.565, 1.509, 1.461]),
        ("all", "root_xy_cm", [0.822, 4.230, 3.121]),
    ):
        values = retention[view]
        delta = [a - b for a, b in zip(values["full"][metric], values["bones"][metric], strict=True)]
        assert len(delta) == 9 and min(delta) > 0
        assert [round(sum(delta[i : i + 3]) / 3, 3) for i in (0, 3, 6)] == expected


def test_full_xmimic_budget30_last_save_recovers_every_official_failure_but_loses_a_bones_motion(
    full_studies,
):
    (gain,) = full_studies["progress"]
    assert gain["method"] == "xmimic" and gain["seeds"] == [3]
    assert gain["labels"] == ["Official", "Budget30"]
    (trial,) = gain["all"]["runs"]
    assert trial["failed"] == [64, 1]
    assert trial["lost"] == [1] and trial["recovered"] == [64]
    assert gain["all"]["common"] == 323374
    assert trial["directions"] == [304017, 0, 19357]
    assert trial["mpjpe_mm"] == pytest.approx([13.848783184, 11.335775418])
    assert trial["root_xy_cm"] == pytest.approx([6.877800505, 4.170400782])
    assert gain["all"]["minimum_mm"]["5"] == [28648, 787]
    (policy,) = [
        r for r in full_studies["runs"] if (r["method"], r["seed"], r["recipe"]) == ("xmimic", 3, "budget30")
    ]
    assert policy["coverage"]["100"]["unresolved"] == 6
    assert policy["coverage"]["99.99"]["seconds"] is None
    assert policy["coverage"]["99.99"]["observed_s"] == gain["times"][0][-1]
    timing = policy["failure_timing"]["nominal"]
    for key, source in gain["sources"].items():
        assert source["runs"][0]["failed"][1] == timing[key]["failed"]
    assert timing["bones_seed"]["windows"][:2] == [[129482, 0], [127923, 1]]
    (start,) = full_studies["starts"]["budget30"]["population"]
    assert (start["method"], start["seed"]) == ("xmimic", 3)
    assert all(v["failed"] == v["disagreements"] == 0 for v in start["windows"].values())


def test_full_xmimic_start_population_reconciles_each_seed_with_its_paired_prefixes(full_studies):
    rows = {
        r["seed"]: r["windows"]
        for r in full_studies["starts"]["official"]["population"]
        if r["method"] == "xmimic"
    }
    for seed, low, ref_first, ref_two, total in [(1, 12, 0, 0, 15), (2, 13, 1, 14, 28), (3, 12, 0, 2, 17)]:
        windows = rows[seed]
        for horizon in ("25", "50", "100"):
            view = windows[horizon]
            assert (view["eligible"], view["low"], view["reference"]) == (190050, 4044, 111273)
            assert (view["low_failed"], view["paired_low_failed"], view["disagreements"]) == (low, 1, 0)
        assert windows["25"]["reference_failed"] == ref_first
        assert windows["100"]["reference_failed"] == ref_two
        assert windows["100"]["failed"] == total


def test_early_delay_contrasts_share_the_same_trained_middle_arm_and_final_motions():
    root = COHORTS.parents[1] / "g1_research_v1"
    files = [root / name for name in ("early-delay.json", "early-delay-joint.json")]
    a, b = [json.loads(f.read_bytes()) for f in files]
    sides = [research_view.rows(d) for d in (a, b)]
    assert (a["contrast"], b["contrast"]) == ("delay_randomization", "delay_joint_reward")
    for key in (*research_view.DIGESTS, "iterations", "commit", "mujoco", "ort", "device_matching"):
        assert a[key] == b[key]
    assert a["iterations"] == 3000 and a["device_matching"]["devices"] == 3
    assert len(a["pairs"]) == len(b["pairs"]) == 9
    for x, y in zip(a["pairs"], b["pairs"], strict=True):
        assert x["seed"] == y["seed"] and x["candidate"] == y["baseline"]
    assert all(d["same_cache_start"] for d in sides[0])
    assert all(d["same_cache_start"] == (d["seed"] == 1) for d in sides[1])
    for profile, local, drift in (
        ("nominal", 0.1228, 0.4131),
        ("delay20", -4.3979, -2.9843),
        ("dr", -0.8172, -0.4141),
    ):
        deltas = {}
        for control, joint in zip(*sides, strict=True):
            if control["points"][0]["update"] != 3000:
                continue
            x, y = (d["profiles"][profile] for d in (control, joint))
            assert x["common_success"] == y["common_success"] == 512
            assert x["rows"][1] == y["rows"][0]
            deltas[control["seed"]] = {
                k: y["rows"][1][k] - x["rows"][0][k] for k in ("mpjpe_mm", "root_xy_cm")
            }
        assert set(deltas) == {1, 2, 3}
        assert median(d["mpjpe_mm"] for d in deltas.values()) == pytest.approx(local, abs=0.00005)
        assert median(d["root_xy_cm"] for d in deltas.values()) == pytest.approx(drift, abs=0.00005)


def test_second_h100_evidence_counts_each_saved_policy_once_across_shared_arms():
    root = COHORTS.parents[1] / "g1_research_v1"
    repeats = sorted((root / "repeats").glob("*.json"))
    reports = research_view.series(sorted(root.glob("early-*.json")), repeats)
    seen = {}
    for row in reports:
        for point in row["points"]:
            if point["variant"] == "delay-joint":
                assert "reproduction" not in point
                continue
            key = point["variant"], row["seed"], point["update"]
            item = point["reproduction"]
            assert seen.setdefault(key, item) == item
    assert len(repeats) == 6
    assert seen.keys() == {
        (name, seed, update)
        for name in ("delay-control", "delay")
        for seed in (1, 2, 3)
        for update in (1000, 2000, 3000)
    }
    for case in seen.values():
        assert case["same_policy"] and not case["same_archive"]
        assert case["tensor_count"] == 26 and case["changed_tensors"] == 0
        assert case["export_max_abs_delta"] == 0
        assert all(row["changed_rows"] == 0 for row in case["profiles"].values())
    assert sum(item["native_max_abs_delta"] > 0 for item in seen.values()) == 10
    assert max(item["native_max_abs_delta"] for item in seen.values()) == pytest.approx(0.02402377)


def test_training_inventory_separates_archived_runs_from_the_reservation():
    root = COHORTS.parents[1] / "compute_v1"
    data = json.loads((root / "training.json").read_bytes())
    window = json.loads((root / "reservation.json").read_bytes())["overall"]["training"]["fleet"]
    assert data["runs"] == window["completed_runs"] + 18
    assert data == {
        "schema": "training-inventory-v1",
        "indexed_runs": 47,
        "runs_with_config": 144,
        "files": 9254,
        "bytes": 443052174412,
        "checkpoints": 5530,
        "checkpoint_bytes": 199577792800,
        "runs": 144,
        "inventory_sha256": "f5507739fdbaaae1edc12d55728e0c50e5e7f009b5f69a834101509492427a9d",
    }


@pytest.mark.parametrize(
    "scope,recipe,runs,files,size,stages,dev_replays",
    [
        ("bones129k", "official", 12, 2070, 22_888_706_639, 410, 12),
        ("bones129k", "budget30", 12, 4917, 53_269_731_932, 983, 16),
        ("full323k", "official", 9, 2048, 22_615_558_146, 472, 9),
    ],
)
def test_replay_inventory_covers_the_formal_training_ledgers(
    scope, recipe, runs, files, size, stages, dev_replays
):
    root = COHORTS.parents[1]
    directory = root / (f"{recipe}_g1_v1" if scope == "bones129k" else f"{scope}_{recipe}_g1_v1")
    receipt = directory / "comparison-replays.json"
    data = json.loads(receipt.read_bytes())
    policies = json.loads((directory / "comparison/dataset_manifest.json").read_bytes())["runs"]
    dev = json.loads((root / f"g1_dev_v1/{scope}.json").read_bytes())["runs"]
    formal = [r for r in dev if r["recipe"] == recipe and r["seed"] in (1, 2, 3)]
    assert replay_archive.check_receipt(receipt, policies) == len(formal) == runs
    assert data["checkpoints"] == sum(len(r["nominal_trace"]) for r in formal)
    assert data["files"] == files and data["bytes"] == size and data["replays"] == stages
    assert data["files"] == data["linked_files"] and data["copied_bytes"] == 0
    assert data["stages"]["dev"] == dev_replays >= data["runs"]


def test_official_start_probe_keeps_the_matched_sample_and_one_repeated_failure():
    path = COHORTS.parents[1] / "g1_starts_v1/official.json"
    data = json.loads(path.read_bytes())
    assert data["pairs"] == 733 and data["primary_step"] == 100
    expected = {"mimicnow": [1, 0, 1], "partymimic": [0, 1, 0], "xmimic": [1, 1, 1]}
    for name, counts in expected.items():
        row = data["methods"][name]
        outcomes = [t["steps"]["100"] for t in row["trials"]]
        assert [r["low_only"] for r in outcomes] == counts
        assert all(r["both"] == r["reference_only"] == 0 for r in outcomes)
        assert row["consistent"]["25"]["low_only"] == int(name == "xmimic")


def test_full_results_distinguish_all_motion_failures_from_shared_completion_errors():
    directory = COHORTS.parents[1] / "full323k_official_g1_v1"
    group = dashboard.load_group(directory / "comparison.json")
    table = (directory / "README.md").read_text().lower()
    conditions = group["conditions"]
    assert f"**{conditions['common']:,} motions**" in table
    assert group["clips"] == 323439 and not group["pareto"]
    labels = {"nominal": "nominal", "delay20": "20 ms delay", "dr": "randomized dynamics"}

    def counts(rows, key):
        return " / ".join(f"{r[key]:,}" for r in rows)

    for method in ("xmimic", "mimicnow", "partymimic"):
        runs = sorted((r for r in group["fixed"] if r["method"] == method), key=lambda r: r["seed"])
        assert [r["seed"] for r in runs] == [1, 2, 3]
        time = median(r["seconds"] for r in runs)
        p99 = median(r["p99_ms"] for r in runs)
        failures = " | ".join(counts(runs, k) for k in ("failed", "delay20_failed", "dr_failed"))
        assert f"| {method} | {time:.2f} s | {failures} | {p99:.2f} ms |" in table
        for profile, label in labels.items():
            cells = [conditions["runs"][r["run"]][profile] for r in runs]
            pose = median(c["mpjpe_mm"] for c in cells)
            root = median(c["root_xy_cm"] for c in cells)
            changes = (
                "— | —" if profile == "nominal" else f"{counts(cells, 'lost')} | {counts(cells, 'recovered')}"
            )
            assert f"| {method} | {label} | {pose:.2f} | {root:.2f} | {changes} |" in table


@pytest.mark.parametrize("prefix,tracker", [("xm", "XMimic"), ("mn", "MimicNow"), ("party", "PartyMimic")])
def test_library_results_use_the_six_policy_intersection_and_keep_all_bones_losses(prefix, tracker):
    directory = COHORTS.parents[1] / "g1_library_pairs_v1"
    table = (directory / "README.md").read_text()
    source = f"consistency/{prefix}-official.json"
    study = json.loads((directory / source).read_bytes())
    overlap = study["profiles"]["nominal"]["overlap"]
    common = overlap["failures"][0][0]
    means = []
    for metric in ("mpjpe_mm", "root_xy_cm"):
        bones, full = overlap[metric]
        changes = [b - a for a, b in zip(bones, full, strict=True)]
        assert len(changes) == 3 and min(changes) > 0
        means.append(f"{sum(changes) / 3:.3f}")
    pairs = [
        json.loads((directory / f"{prefix}-official-s{i}.json").read_bytes())["profiles"]["nominal"]
        for i in (1, 2, 3)
    ]
    assert all(p["common"] >= common for p in pairs)
    counts = [" / ".join(str(p[k]) for p in pairs) for k in ("lost", "recovered")]
    cells = [f"[{tracker}]({source})", f"{common:,}", *means, *counts]
    assert f"| {' | '.join(cells)} |" in table


def test_official_table_uses_all_current_policies_for_common_errors_and_only_complete_seed_trios():
    root = COHORTS.parents[1] / "official_g1_v1"
    group = dashboard.load_group(root / "comparison.json")
    data = group["conditions"]
    doc = (root / "README.md").read_text()
    assert f"**{data['common']:,} motions**" in doc
    assert f"**{len(group['fixed'])} final policies**" in doc
    rows = doc.split("| Root drift, cm |\n", 1)[1].split("\n\n", 1)[0].lower().splitlines()[1:]
    expected = []
    for method in {r["method"] for r in group["fixed"]}:
        runs = sorted((r for r in group["fixed"] if r["method"] == method), key=lambda r: r["seed"])
        if [r["seed"] for r in runs] != [1, 2, 3]:
            continue
        cells = [data["runs"][r["run"]]["nominal"] for r in runs]
        failures = " / ".join(f"{r['failed']:,}" for r in runs)
        expected.append(
            f"| {method} | {median(r['seconds'] for r in runs):,.2f} | {failures} | "
            f"{median(c['mpjpe_mm'] for c in cells):.2f} | {median(c['root_xy_cm'] for c in cells):.2f} |"
        )
    assert sorted(rows) == sorted(expected)


@pytest.mark.parametrize("recipe", ["official", "budget30", "full323k_official"])
def test_stress_report_counts_only_nominal_successes_and_preserves_paired_seeds(recipe):
    directory = COHORTS.parents[1] / f"{recipe}_g1_v1"
    report = dashboard.load_group(directory / "comparison.json")
    data = report["conditions"]
    section = (directory / "README.md").read_text().split("## Which failures would", 1)[1]
    table = section.split("| Motions missed at ≥2 seeds |\n", 1)[1].split("\n\n", 1)[0]
    expected = []
    for method, rows in data["stress_overlap"].items():
        runs = data["repeatability"][method]["runs"]
        delay = sum(n * (b & ~c & ~a).bit_count() for a, b, c, n in rows)
        both = sum(n * (b & c & ~a).bit_count() for a, b, c, n in rows)
        dr = sum(n * (c & ~b & ~a).bit_count() for a, b, c, n in rows)
        neither = sum(n * (3 - (a | b | c).bit_count()) for a, b, c, n in rows)
        eligible = delay + both + dr + neither
        assert eligible == 3 * report["clips"] - sum(
            p["failed"] for p in report["fixed"] if p["method"] == method
        )
        assert delay + both == sum(data["runs"][name]["delay20"]["lost"] for name in runs)
        assert dr + both == sum(data["runs"][name]["dr"]["lost"] for name in runs)
        missed = [sum(n for a, b, c, n in rows if (~a & ~b & c) & bit) for bit in (1, 2, 4)]
        assert sum(missed) == dr
        recurring = [(b, n) for a, b, c, n in rows if not a and c.bit_count() >= 2]
        total = sum(n for b, n in recurring)
        lost = sum(n for b, n in recurring if b.bit_count() < 2)
        fraction = f"{100 * dr / (dr + both):.1f}%" if dr + both else "—"
        by_seed = " / ".join(f"{n:,}" for n in missed)
        expected.append(
            f"| {method} | {eligible:,} | {delay:,} | {both:,} | {dr:,} | {neither:,} | "
            f"{fraction} | {by_seed} | {lost:,} / {total:,} |"
        )
    assert expected and sorted(table.lower().splitlines()[1:]) == sorted(expected)


def test_official_robustness_uses_joint_completions_and_counts_switches():
    group = dashboard.load_group(COHORTS.parents[1] / "official_g1_v1/comparison.json")
    data = group["conditions"]
    assert 0 < data["common"] < group["clips"]
    for row in group["fixed"]:
        trial = data["runs"][row["run"]]
        for p in ("delay20", "dr"):
            assert row["failed"] - trial[p]["recovered"] + trial[p]["lost"] == row[p + "_failed"]
    seed = data["runs"]["partymimic-official-s1"]["delay20"]
    assert seed["lost"] == 82 and seed["recovered"] == 83


def test_official_nabla_has_three_formal_seeds_and_distinguishes_failure_and_error_samples():
    root = COHORTS.parents[1] / "official_g1_v1"
    group = dashboard.load_group(root / "comparison.json")
    data = group["conditions"]
    assert len(group["fixed"]) == 12 and len(data["decision_inputs"]) == 6
    assert data["common"] == 118260
    text = (root / "README.md").read_text().split("## NablaMimic\n", 1)[1].split("\n## ", 1)[0]
    trio = sorted((r for r in group["fixed"] if r["method"] == "nablamimic"), key=lambda r: r["seed"])
    assert [r["seed"] for r in trio] == [1, 2, 3]
    assert [r["failed"] for r in trio] == [1819, 2486, 2248]
    for profile, label in (("nominal", "Nominal"), ("delay20", "20 ms delay"), ("dr", "Randomized")):
        prefix = "" if profile == "nominal" else profile + "_"
        losses = " / ".join(f"{r[prefix + 'failed']:,}" for r in trio)
        overall = median(r[prefix + "mpjpe_mm"] for r in trio)
        common = median(data["runs"][r["run"]][profile]["mpjpe_mm"] for r in trio)
        assert f"| {label} | {losses} | {overall:.2f} | {common:.2f} |" in text


def test_mimicnow_budget30_seed_one_retained_its_first_full_pass():
    root = COHORTS.parents[1]
    group = dashboard.load_group(root / "budget30_g1_v1/comparison.json")
    run = "mimicnow-budget30-s1"
    time = next(s for s in group["speed"] if s["run"] == run)
    assert time["time_to_coverage_s"] == pytest.approx(861.5174006)
    pair = group["conditions"]["after_coverage"][run]
    assert (pair["common"], pair["lost"], pair["better"], pair["worse"]) == (129514, 0, 81174, 48340)
    assert pair["mpjpe_mm"] == pytest.approx([21.4313821, 20.1154236])
    assert pair["root_xy_cm"] == pytest.approx([7.1720467, 5.6573380])


def test_budget30_two_tracker_gains_match_the_published_thresholds_and_both_training_histories():
    root = COHORTS.parents[1]
    ranked = {}
    dashboard.load_group(root / "budget30_g1_v1/comparison.json", ranked=ranked)
    curves = root / "g1_curves_v1"
    (dev,) = dashboard.dev_groups(
        [root / "g1_dev_v1/bones129k.json"],
        ranked=ranked,
        nominal_progress=[
            curves / "nominal/xm-bones-covered.json",
            curves / "nominal/mn-bones-covered.json",
            curves / "checks/xm-mn-shared-gains.json",
        ],
    )
    (joint,) = dev["shared_gains"]
    assert joint["methods"] == ["xmimic", "mimicnow"]
    assert (joint["clips"], joint["common"]) == (129514, 129511)
    assert joint["tables"] == {
        "1": [[16280, 64399, 604], [6265, 40952, 709], [83, 211, 8]],
        "2": [[5490, 37117, 62], [5386, 81063, 244], [38, 109, 2]],
        "5": [[565, 2465, 3], [2444, 123978, 20], [7, 29, 0]],
    }
    # Verify the denominators in the written comparison against each collapsed table.
    article = (root.parent / "docs/after-coverage.md").read_text()
    for k, change in [(0, "Lower"), (2, "Higher")]:
        for minimum, cells in joint["tables"].items():
            a, b, both = sum(cells[k]), sum(row[k] for row in cells), cells[k][k]
            either = a + b - both
            assert (
                f"| {change} | {minimum} | {a:,} | {b:,} | {both:,} | {either:,} | "
                f"{both / either:.1%} | {both / a:.1%} | {both / b:.1%} | {a * b / joint['common']:,.2f} |"
            ) in article


def test_twelve_policy_counts_reproduce_the_grouped_expectations():
    root = COHORTS.parents[1]
    curves = root / "g1_curves_v1"
    ranked = {}
    dashboard.load_group(root / "budget30_g1_v1/comparison.json", ranked=ranked)
    (dev,) = dashboard.dev_groups(
        [root / "g1_dev_v1/bones129k.json"],
        ranked=ranked,
        nominal_progress=[
            curves / "nominal/xm-bones-covered.json",
            curves / "nominal/mn-bones-covered.json",
            curves / "checks/xm-mn-shared-gains.json",
        ],
    )
    (report,) = dev["shared_gains"]
    article = (root.parent / "docs/gain-strata.md").read_text()

    def expected(rows):
        total = 0.0
        for group in rows:
            n, a, b, _ = map(sum, zip(*group, strict=True))
            if n:
                total += a * b / n
        return total

    for k in ("5", "2", "1"):
        rows = report["duration_height"][k]["lower"]
        heights = [rows[i::4] for i in range(4)]
        durations = [rows[i : i + 4] for i in range(0, 16, 4)]
        both = sum(r[3] for r in rows)
        all_cells = expected([[r] for r in rows])
        assert (
            f"| {k} mm | {both:,} | {expected([rows]):,.2f} | {expected(heights):,.2f} | "
            f"{expected(durations):,.2f} | {all_cells:,.2f} | {both - all_cells:,.2f} |"
        ) in article
        if k == "5":
            assert list(map(sum, zip(*heights[0], strict=True))) == [5788, 806, 2220, 458]
            assert round(expected([[r] for r in heights[0]]), 2) == 310.08


def test_the_same_three_motions_diverge_only_at_the_reference_seed():
    root = COHORTS.parents[1]
    curves = root / "g1_curves_v1"
    path = curves / "checks/mn-late-failures.json"
    ranked = {}
    dashboard.load_group(root / "budget30_g1_v1/comparison.json", ranked=ranked)
    (dev,) = dashboard.dev_groups(
        [root / "g1_dev_v1/bones129k.json"],
        ranked=ranked,
        nominal_progress=[curves / "nominal/mn-bones-covered.json", path],
    )
    (progress,) = dev["progress"]
    late = progress["late"]
    assert (late["reference_seed"], late["targets"], late["first_pass"]) == (3, 3, 25)
    first, second, third = late["runs"]
    for run in (first, second, third):
        assert len(run["timeline"]) == 36 and sum(t["stage"] == "batch" for t in run["timeline"]) == 34
    assert first["ever_failed"] == second["ever_failed"] == 0
    assert third["ever_failed"] == 3 and third["ever_recovered"] == 1
    points = list(enumerate(third["timeline"], 25))
    assert [(i, r["lost"], r["recovered"]) for i, r in points if r["lost"] or r["recovered"]] == [
        (53, 1, 0),
        (55, 0, 1),
        (58, 2, 0),
        (59, 1, 1),
        (60, 1, 0),
    ]
    assert [i for i, r in points if r["first_failure"]] == [53, 58, 59]
    assert [i for i, r in points if r["suffix_start"]] == [58, 59, 60]
    fresh = json.loads(path.read_bytes())["runs"]
    assert sum(r["steps"] for r in fresh) == 3925337
    assert sum(r["clips"] for r in fresh) == 19584


def test_budget30_mimicnow_first_passes_and_quality_changes_use_the_same_six_policies():
    root = COHORTS.parents[1]
    path = root / "g1_curves_v1/nominal/mn-bones-covered.json"
    ranked = {}
    group = dashboard.load_group(root / "budget30_g1_v1/comparison.json", ranked=ranked)
    (dev,) = dashboard.dev_groups([root / "g1_dev_v1/bones129k.json"], ranked=ranked, nominal_progress=[path])
    (study,) = dev["progress"]
    assert study["labels"] == ["First pass", "Last save"] and study["seeds"] == [1, 2, 3]
    times = {r["run"]: r for r in group["speed"]}
    data = study["all"]
    assert data["clips"] == 129514 and data["common"] == 129511
    assert data["mpjpe_mm"] == pytest.approx([21.65313181, 19.83375204])
    assert data["root_xy_cm"] == pytest.approx([7.71067772, 5.50524503])
    assert data["minimum_mm"] == {"1": [22628, 1321], "2": [10914, 308], "5": [3016, 23]}
    assert (data["always_better"], data["always_worse"]) == (45089, 5348)
    for i, t in enumerate((861.5174006, 750.84157457, 750.50861957)):
        name = f"mimicnow-budget30-s{i + 1}"
        assert times[name]["time_to_coverage_s"] == study["times"][i][0] == pytest.approx(t)
        pair = group["conditions"]["after_coverage"][name]
        lost = (0, 0, 3)[i]
        assert pair["lost"] == lost and pair["common"] == 129514 - lost
        trial = data["runs"][i]
        assert trial["failed"] == [0, lost]
        assert trial["directions"] == [(81171, 106365, 80493)[i], 0, (48340, 23146, 49018)[i]]
        assert 0 <= pair["better"] - trial["directions"][0] <= pair["common"] - data["common"]
        assert 0 <= pair["worse"] - trial["directions"][2] <= pair["common"] - data["common"]
        if lost:
            for metric in ("mpjpe_mm", "root_xy_cm"):
                assert trial[metric] == pytest.approx(pair[metric])


def test_budget30_first_pass_is_distinct_from_the_nominal_quality_gain_at_the_last_save():
    root = COHORTS.parents[1]
    group = dashboard.load_group(root / "budget30_g1_v1/comparison.json")
    times = {r["run"]: r for r in group["speed"]}
    runs = {r["seed"]: times[r["run"]] for r in group["fixed"] if r["method"] == "xmimic"}
    assert runs[1]["milestones"]["99.99"]["status"] == "certified"
    assert runs[1]["milestones"]["99.99"]["seconds"] == runs[1]["time_to_coverage_s"]
    assert runs[2]["milestones"]["99.99"]["status"] == "certified"
    assert runs[2]["milestones"]["99.99"]["seconds"] == pytest.approx(61.65026328)
    assert runs[3]["milestones"]["99.99"]["status"] == "certified"
    assert runs[3]["milestones"]["99.99"]["seconds"] == pytest.approx(61.06689060)
    assert median(r["time_to_coverage_s"] for r in runs.values()) == pytest.approx(87.6964112)
    checks = [
        (
            1,
            61.11122726,
            30.24162257,
            121313,
            8201,
            15.436910,
            12.808402,
            5.114867,
            3.301581,
            -2.297608,
            0.20255494,
        ),
        (
            2,
            112.98329189,
            25.45003989,
            122410,
            7104,
            15.317538,
            12.683586,
            4.723203,
            3.333332,
            -2.373931,
            0.07706705,
        ),
        (
            3,
            87.69641120,
            26.62952060,
            121771,
            7743,
            15.371177,
            12.850583,
            4.850321,
            3.301247,
            -2.247380,
            0.15334809,
        ),
    ]
    for seed, seconds, gap, better, worse, m1, m2, d1, d2, p50, p95 in checks:
        speed = runs[seed]
        name = speed["run"]
        assert speed["time_to_coverage_s"] == pytest.approx(seconds)
        assert speed["resolution_s"] == pytest.approx(gap)
        assert speed["milestones"]["100"]["status"] == "certified"
        assert all(row["run"] != name or row["seconds"] > seconds for row in group["pareto"])
        paired = group["conditions"]["after_coverage"][name]
        assert (paired["common"], paired["lost"]) == (129514, 0)
        assert (paired["better"], paired["worse"]) == (better, worse)
        assert paired["mpjpe_mm"] == pytest.approx([m1, m2])
        assert paired["root_xy_cm"] == pytest.approx([d1, d2])
        assert paired["median_delta_mm"] == pytest.approx(p50)
        assert paired["p95_delta_mm"] == pytest.approx(p95)
        first, last = paired["mpjpe_mm"]
        assert round(100 * (1 - last / first), 1) == (17.0, 17.2, 16.4)[seed - 1]


def test_budget30_xmimic_final_success_does_not_require_a_frontier_entry():
    group = dashboard.load_group(COHORTS.parents[1] / "budget30_g1_v1/comparison.json")
    fixed = sorted((r for r in group["fixed"] if r["method"] == "xmimic"), key=lambda r: r["seed"])
    assert [(r["seed"], r["failed"]) for r in fixed] == [(1, 0), (2, 0), (3, 0)]
    assert all(r["run"] != fixed[2]["run"] for r in group["pareto"])
    profiles = group["conditions"]["repeatability"]["xmimic"]["profiles"]
    for key, expected in (("nominal", (0, 0)), ("delay20", (33, 2)), ("dr", (12, 1))):
        failures = profiles[key]["failure_patterns"]
        assert (sum(failures[1:]), failures[-1]) == expected


@pytest.mark.parametrize(
    "recipe,methods,common,left_only,right_only,both,grid",
    [
        (
            "official",
            ["partymimic", "xmimic"],
            129071,
            441,
            2,
            0,
            [[19922, 28122, 58469], [973, 4775, 11208], [129, 1110, 4363]],
        ),
        (
            "budget30",
            ["mimicnow", "xmimic"],
            129511,
            3,
            0,
            0,
            [[887, 907, 672], [542, 1685, 1533], [2598, 41844, 78843]],
        ),
    ],
)
def test_matched_method_comparisons_keep_their_own_population(
    recipe, methods, common, left_only, right_only, both, grid
):
    group = dashboard.load_group(COHORTS.parents[1] / f"{recipe}_g1_v1/comparison.json")
    pairs = group["conditions"]["method_pairs"]
    (pair,) = [item for item in pairs if item["methods"] == methods]
    nominal = pair["profiles"]["nominal"]
    bins = nominal["failures"]
    assert bins[0][0] == common > group["conditions"]["common"]
    assert sum(row[0] for row in bins[1:]) == left_only
    assert sum(bins[0][1:]) == right_only
    assert sum(sum(row[1:]) for row in bins[1:]) == both
    assert nominal["directions"] == grid


@pytest.mark.parametrize("recipe", ["official", "budget30"])
def test_xmimic_vs_mimicnow_uses_both_directions_and_common_contacts(recipe):
    group = dashboard.load_group(COHORTS.parents[1] / f"{recipe}_g1_v1/comparison.json")
    records = group["conditions"]["decision_inputs"]
    index = next(i for i, s in enumerate(records) if s["methods"] == ["mimicnow", "xmimic"])
    forward, reverse = group["pair_checks"][index]
    expected = ["foot_slide_cm_s", "mpjpe_mm"]
    if recipe == "budget30":
        expected.append("speed")
        times = {x["run"]: x for x in group["speed"]}
        for seed, gap in zip(forward["seeds"], (800.41, 637.86, 662.81), strict=True):
            first, second = (times[f"{method}-budget30-s{seed['seed']}"] for method in ("xmimic", "mimicnow"))
            delta = second["time_to_coverage_s"] - first["time_to_coverage_s"]
            assert round(delta, 2) == gap
            assert delta > max(r["resolution_s"] for r in (first, second))
            assert "speed" in seed["improved"]
    assert forward["majority_improvements"] == expected
    assert reverse["majority_improvements"] == ["delay20", "dr"]
    assert forward["eligible"] is (recipe == "budget30")
    assert reverse["eligible"] is False
    if recipe == "budget30":
        assert [s["common_success"] for s in records[index]["seeds"]] == [129514, 129514, 129511]
        assert [s["contact_clips"] for s in records[index]["seeds"]] == [128733, 128638, 128759]
        assert all(not r["failed"] and not r["regressions"] for r in forward["seeds"])
    else:
        assert all(not d["eligible"] for both in group["pair_checks"] for d in both)


def test_budget30_recommendations_and_nabla_failures_use_three_formal_seeds():
    group = dashboard.load_group(COHORTS.parents[1] / "budget30_g1_v1/comparison.json")
    data = group["conditions"]
    decisions = {
        tuple(row["methods"]): both
        for row, both in zip(data["decision_inputs"], group["pair_checks"], strict=True)
    }
    assert len(decisions) == 6
    assert {k for k, (a, _) in decisions.items() if a["eligible"]} == {
        ("mimicnow", "xmimic"),
        ("nablamimic", "xmimic"),
    }
    assert not any(b["eligible"] for _, b in decisions.values())
    forward, _ = decisions["nablamimic", "xmimic"]
    gains = {"coverage", "delay20", "dr", "foot_slide_cm_s", "mpjpe_mm"}
    assert all(not r["regressions"] and gains.issubset(r["improved"]) for r in forward["seeds"])
    pair = next(p for p in data["decision_inputs"] if p["methods"] == ["nablamimic", "xmimic"])
    assert [s["common_success"] for s in pair["seeds"]] == [128222, 127601, 126867]
    assert [s["contact_clips"] for s in pair["seeds"]] == [127399, 126716, 126395]
    assert data["common"] == 118824
    bins = data["repeatability"]["nablamimic"]["profiles"]["nominal"]["failure_patterns"]
    assert [sum(x for k, x in enumerate(bins) if k.bit_count() == n) for n in range(4)] == [
        125418,
        2801,
        834,
        461,
    ]


@pytest.mark.parametrize(
    "recipe,updates", [("Budget30", [2880, 2880, 2816]), ("Official", [3000, 2750, 2750])]
)
def test_nabla_shard_tables_match_both_directions_and_the_balanced_error(recipe, updates):
    from mimicplayground import nabla_access

    root = COHORTS.parents[1]
    ranked = {}
    group = dashboard.load_group(root / f"{recipe.lower()}_g1_v1/comparison.json", ranked=ranked)
    path = root / f"g1_nabla_access_v1/{recipe.lower()}.json"
    assert path in dashboard.release_inputs(root)["nabla_access"]
    nabla_access.attach([path], ranked, [group])
    assert group["nabla_access"]["updates"] == updates
    profiles = group["nabla_access"]["profiles"]
    for profile, pairs in profiles.items():
        assert [p["seeds"] for p in pairs] == [[1, 2], [1, 3], [2, 3]]
        for p, n in zip(pairs, (24000, 28000, 22000), strict=True):
            a, b = p["directions"]
            assert a["count"] == b["count"] == n
            for key, field, scale in (
                ("failure_pp", "failed", 100 / n),
                ("mpjpe_mm", "mpjpe_mm", 1),
                ("root_xy_cm", "root_xy_cm", 1),
            ):
                delta = sum(d[field][0] - d[field][1] for d in (a, b)) * scale / 2
                assert p["balanced"][key] == pytest.approx(delta)
            if recipe == "Budget30":
                assert a["failed"][0] < a["failed"][1] and b["failed"][0] > b["failed"][1]
        if recipe == "Budget30" and profile == "nominal":
            assert [p["balanced"]["failure_pp"] for p in pairs] == pytest.approx(
                [-51 * 50 / 24000, -52 * 50 / 28000, -19 * 50 / 22000]
            )
    doc = (root.parent / "docs/nabla-access.md").read_text()
    section = doc.split(f"## {recipe} results\n", 1)[1].split("\n## ", 1)[0]

    def signed(value):
        return f"{value:+.3f}".replace("-", "−")

    for i, pair in enumerate(profiles["nominal"]):
        seeds = " and ".join(map(str, pair["seeds"]))
        counts = [" / ".join(f"{n:,}" for n in d["failed"]) for d in pair["directions"]]
        means = [signed(pair["balanced"][k]) for k in ("failure_pp", "mpjpe_mm", "root_xy_cm")]
        changes = [signed(profiles[k][i]["balanced"]["failure_pp"]) for k in ("delay20", "dr")]
        for cells in (counts + means, changes):
            assert f"| {seeds} | {' | '.join(cells)} |" in section


def test_official_repeated_failures_are_final_policy_results_only():
    root = COHORTS.parents[1] / "official_g1_v1"
    group = dashboard.load_group(root / "comparison.json")
    outcomes = group["conditions"]["repeatability"]
    trios = {
        name
        for name in {r["method"] for r in group["fixed"]}
        if {r["seed"] for r in group["fixed"] if r["method"] == name} == {1, 2, 3}
    }
    assert outcomes.keys() == trios
    labels = {"nominal": "Nominal", "delay20": "20 ms delay", "dr": "Randomized"}
    text = (root / "README.md").read_text()
    table = text.split("| Median / P95 range, mm |\n", 1)[1].split("\n\n", 1)[0]
    actual = table.lower().splitlines()[1:]
    expected = []
    for method, repeat in outcomes.items():
        assert repeat["runs"] == [f"{method}-official-s{i}" for i in (1, 2, 3)]
        for profile, label in labels.items():
            data = repeat["profiles"][profile]
            bins = data["failure_patterns"]
            by_count = [sum(n for mask, n in enumerate(bins) if mask.bit_count() == k) for k in (1, 2, 3, 0)]
            counts = " | ".join(f"{n:,}" for n in by_count)
            expected.append(
                f"| {method} | {label.lower()} | {counts} | "
                f"{data['median_span_mm']:.2f} / {data['p95_span_mm']:.2f} |"
            )
    assert sorted(actual) == sorted(expected)
    bins = outcomes["partymimic"]["profiles"]["nominal"]["failure_patterns"]
    assert [sum(x for k, x in enumerate(bins) if k.bit_count() == n) for n in range(4)] == [
        129073,
        329,
        96,
        16,
    ]
    assert outcomes["xmimic"]["profiles"]["dr"]["failure_patterns"][-1] == 3
    assert outcomes["mimicnow"]["profiles"]["delay20"]["failure_patterns"][-1] == 1


def test_official_xmimic_screening_costs_cover_each_save_once_without_certifying_a_pass():
    paths = sorted((COHORTS.parents[1] / "cpu_replay_v1/screening").glob("full-xm-official-s*.json"))
    data = [json.loads(path.read_bytes()) for path in paths]
    assert [d["seed"] for d in data] == [1, 2, 3]
    dev = json.loads((COHORTS.parents[1] / "g1_dev_v1/full323k.json").read_bytes())
    for d in data:
        assert d["schema"] == "g1-coverage-audit-v1" and d["diagnostic_only"] is True
        assert (d["scope"], d["method"], d["recipe"]) == ("full323k", "xmimic", "official")
        assert d["full_nominal"] == 0 and d["saves"] == 23
        assert d["milestones"]["100"]["status"] == "not_reached"
        assert d["milestones"]["99.99"]["status"] == "unresolved"
        row = next(r for r in dev["runs"] if all(r[k] == d[k] for k in ("method", "recipe", "seed")))
        assert row["saved"] == d["saves"] and dev["protocol"] == d["protocol"]
        assert all(point["failure_floor"] > 0 for point in row["nominal_trace"])
        costs = d["subset_costs"]
        assert sum(v["unique_exclusions"]["100"] for v in costs.values()) == d["saves"]
        assert costs["quick"]["clip_replays"] == 23 * 32
        witness = costs["witness"]
        assert witness["unique_exclusions"]["100"] == witness["saves"]
        assert witness["min_workers"] == witness["max_workers"] == 1
        assert witness["clip_replays"] == 16 * witness["saves"]
        assert not any(k in str(d) for k in ("source_motion", "policy.onnx", "ids_sha256", "/tmp/"))
    trials = [d["subset_costs"]["witness"] for d in data]
    assert sum(v["steps"] for v in trials) == 327984
    assert sum(v["replay_s"] for v in trials) == pytest.approx(619.19, abs=0.01)


@pytest.mark.parametrize(("seed", "minimum"), [(1, 35), (2, 40), (3, 34)])
def test_full_xmimic_earlier_saves_rule_out_9999_but_leave_999_open(seed, minimum):
    data = json.loads((COHORTS.parents[1] / "g1_dev_v1/full323k.json").read_bytes())
    row = next(
        r for r in data["runs"] if (r["method"], r["recipe"], r["seed"]) == ("xmimic", "official", seed)
    )
    trace = row["nominal_trace"]
    assert len(trace) == 23
    assert trace[-1]["full_nominal"] and trace[-1]["failure_floor"] == {1: 55, 2: 75, 3: 64}[seed]
    assert all(not p["full_nominal"] and minimum <= p["failure_floor"] <= 323 for p in trace[:-1])
    witness = row["subset_costs"]["witness"]
    assert witness["clip_replays"] >= 20 * 16 + 22 * 81
    assert witness["unique_exclusions"]["99.99"] == 22
    assert witness["unique_exclusions"]["99.9"] == 0


def test_official_full_library_has_a_counterexample_for_every_formal_save():
    data = json.loads((COHORTS.parents[1] / "g1_dev_v1/full323k.json").read_bytes())
    rows = {(r["method"], r["seed"]): r for r in data["runs"] if r["recipe"] == "official" and r["seed"]}
    assert len(rows) == 9 and sum(r["saved"] for r in rows.values()) == 258
    for method, count in (("xmimic", 23), ("mimicnow", 8), ("partymimic", 55)):
        for seed in range(1, 4):
            row = rows[method, seed]
            assert len(row["nominal_trace"]) == row["saved"] == count
            assert all(p["failure_floor"] > 0 for p in row["nominal_trace"])
    for seed, candidates, previous in ((1, 15, 1), (2, 2, 2), (3, 3, 4)):
        witness = rows["partymimic", seed]["subset_costs"]["witness"]
        assert witness["saves"] == 54
        assert witness["replays"] == 54 + candidates
        assert witness["clip_replays"] == 54 * previous + 16 * candidates


def test_budget30_first_witness_round_leaves_unverified_saves_unranked():
    path = COHORTS.parents[1] / "cpu_replay_v1/screening"
    data = [json.loads(p.read_bytes()) for p in sorted(path.glob("full-xm-budget30-s[1-3].json"))]
    assert [d["seed"] for d in data] == [1, 2, 3]
    assert [d["saves"] for d in data] == [67, 67, 66]
    assert [d["milestones"]["100"]["unresolved"] for d in data] == [0, 0, 19]
    assert data[-1]["milestones"]["100"]["next_save_s"] == pytest.approx(1215.61, abs=0.01)
    for d in data:
        assert d["diagnostic_only"] is True and d["full_nominal"] == 0
        assert (d["protocol"], d["method"], d["recipe"]) == ("full323k-g1-h100-v1", "xmimic", "budget30")
        mark = d["milestones"]["100"]
        assert mark["seconds"] is None and mark["observed_s"] is None
        assert mark["status"] == ("unresolved" if d["seed"] == 3 else "not_reached")
        assert d["milestones"]["99.99"]["unresolved"] == d["saves"]
        stats = d["subset_costs"]["witness"]
        assert stats["unique_exclusions"]["100"] == mark["ruled_out"] == d["saves"] - mark["unresolved"]
        assert stats["saves"] == d["saves"] and stats["clip_replays"] == d["saves"] * 16
        assert stats["min_workers"] == stats["max_workers"] == 1
        assert not any(k in str(d) for k in ("source_motion", "policy.onnx", "ids_sha256", "/tmp/"))
    trials = [d["subset_costs"]["witness"] for d in data]
    assert sum(v["steps"] for v in trials) == 2560827
    assert sum(v["replay_s"] for v in trials) == pytest.approx(3395.44, abs=0.01)


def test_seven_new_witness_clips_do_not_certify_the_remaining_budget30_saves():
    directory = COHORTS.parents[1] / "cpu_replay_v1/screening"
    first, second = [
        json.loads((directory / f"full-xm-budget30-s3{suffix}.json").read_bytes())
        for suffix in ("", "-round2")
    ]
    a, b = (d["subset_costs"].pop("witness") for d in (first, second))
    assert first == second and a["saves"] == b["saves"] == 66
    assert b["unique_exclusions"] == a["unique_exclusions"]
    assert b["replays"] - a["saves"] == 19
    assert b["clip_replays"] - a["clip_replays"] == 19 * 7
    assert b["steps"] - a["steps"] == 94848
    assert b["replay_s"] - a["replay_s"] == pytest.approx(184.86, abs=0.01)


def test_full_budget30_replays_cover_six_runs_with_a_22_motion_screen():
    data = json.loads((COHORTS.parents[1] / "g1_dev_v1/full323k.json").read_bytes())
    directory = COHORTS.parents[1] / "cpu_replay_v1/screening"
    expected = {"mimicnow": ("mn", [60, 60, 60], [4, 8, 8]), "partymimic": ("party", [62, 61, 62], [0] * 3)}
    total = 0
    for method, (label, saves, unresolved) in expected.items():
        trials = sorted(
            (
                r
                for r in data["runs"]
                if r["recipe"] == "budget30" and r["method"] == method and r["seed"] in (1, 2, 3)
            ),
            key=lambda r: r["seed"],
        )
        assert [r["seed"] for r in trials] == [1, 2, 3]
        for row, count, left in zip(trials, saves, unresolved, strict=True):
            path = directory / f"full-{label}-budget30-s{row['seed']}.json"
            audit = json.loads(path.read_bytes())
            assert audit["diagnostic_only"] is True and audit["full_nominal"] == 0
            assert (audit["protocol"], audit["scope"]) == (data["protocol"], data["scope"])
            assert (audit["method"], audit["recipe"], audit["seed"]) == (method, "budget30", row["seed"])
            assert audit["saves"] == row["saved"] == len(row["nominal_trace"])
            witness = audit["subset_costs"]["witness"]
            assert witness["saves"] == count
            assert witness["clip_replays"] == 22 * count
            assert witness["min_workers"] == witness["max_workers"] == 1
            assert witness["unique_exclusions"]["100"] == count - left
            assert audit["milestones"]["100"]["unresolved"] == left
            assert audit["milestones"]["99.99"]["unresolved"] == row["saved"]
            assert row["subset_costs"]["witness"]["clip_replays"] >= witness["clip_replays"]
            assert all(witness["unique_exclusions"][target] == 0 for target in ("99", "99.9", "99.99"))
            total += witness["clip_replays"]
    assert total == 8030


def test_official_nabla_candidates_have_replayed_counterexamples_on_bones():
    root = COHORTS.parents[1]
    rows = json.loads((root / "g1_dev_v1/bones129k.json").read_bytes())["runs"]
    group = dashboard.load_group(root / "official_g1_v1/comparison.json")
    speed = {s["run"]: s["milestones"] for s in group["speed"]}
    checks = ((1, 11, 10, 378, 548), (2, 10, 13, 358, 556), (3, 10, 8, 395, 562))
    steps = replays = 0
    for seed, earlier, motions, lo, hi in checks:
        row = next(
            r for r in rows if (r["method"], r["seed"], r["recipe"]) == ("nablamimic", seed, "official")
        )
        trace = row["nominal_trace"]
        assert len(trace) == earlier + 1
        assert trace[-1]["full_nominal"] and trace[-1]["failure_floor"] > 1295
        bounds = [point["failure_floor"] for point in trace[:-1]]
        assert (min(bounds), max(bounds)) == (lo, hi)
        milestones = speed[f"nablamimic-official-s{seed}"]
        assert all(milestones[k]["status"] == "not_reached" for k in ("99.9", "99.99", "100"))
        assert milestones["99"]["status"] == "unresolved"
        witness = row["subset_costs"]["witness"]
        assert witness["saves"] == earlier
        assert witness["clip_replays"] == earlier * (motions + 576)
        assert witness["min_workers"] == witness["max_workers"] == 1
        steps += witness["steps"]
        replays += witness["clip_replays"]
    assert (replays, steps) == (320 + 17_856, 83_189 + 3_338_903)


def test_nabla_budget30_excludes_every_save_at_999_without_assuming_the_outcome_at_99():
    root = COHORTS.parents[1]
    rows = json.loads((root / "g1_dev_v1/bones129k.json").read_bytes())["runs"]
    group = dashboard.load_group(root / "budget30_g1_v1/comparison.json")
    speed = {s["run"]: s["milestones"] for s in group["speed"]}
    checks = ((1, 44, 3, 378, 558), (2, 44, 6, 368, 552), (3, 43, 9, 349, 562))
    steps = replays = 0
    for seed, earlier, motions, lo, hi in checks:
        row = next(
            r for r in rows if (r["method"], r["seed"], r["recipe"]) == ("nablamimic", seed, "budget30")
        )
        trace = row["nominal_trace"]
        assert len(trace) == earlier + 1 and trace[-1]["full_nominal"]
        assert trace[-1]["failure_floor"] == (1292, 1913, 2647)[seed - 1]
        bounds = [point["failure_floor"] for point in trace[:-1]]
        assert (min(bounds), max(bounds)) == (lo, hi)
        milestones = speed[f"nablamimic-budget30-s{seed}"]
        assert all(milestones[k]["status"] == "not_reached" for k in ("99.9", "99.99", "100"))
        assert milestones["99"]["status"] == "unresolved"
        witness = row["subset_costs"]["witness"]
        assert witness["saves"] == earlier and witness["clip_replays"] == earlier * (motions + 576)
        assert witness["min_workers"] == witness["max_workers"] == 1
        steps += witness["steps"]
        replays += witness["clip_replays"]
    assert (replays, steps) == (783 + 75456, 182172 + 13321908)


def test_xmimic_second_timed_save_reached_four_nines_with_two_distinct_misses():
    root = COHORTS.parents[1]
    path = root / "g1_curves_v1/nominal/xm-bones-update1200.json"
    data = json.loads(path.read_bytes())
    (group,) = dashboard.dev_groups([root / "g1_dev_v1/bones129k.json"], nominal_progress=[path])
    (study,) = group["progress"]
    assert study["labels"] == ["Save 2", "Last save"]
    assert study["seeds"] == [1, 2, 3]
    budget = dashboard.load_group(root / "budget30_g1_v1/comparison.json")
    milestones = {r["run"]: r["milestones"] for r in budget["speed"]}
    for s, (first, last) in enumerate(data["series"], 1):
        certified = milestones[f"xmimic-budget30-s{s}"]["99.99"]
        assert certified["status"] == "certified" and certified["seconds"] == first["seconds"]
        assert first["save"] == 2 and last["save"] == last["saves"]
    all_runs = study["all"]
    assert all_runs["initial_failure_counts"] == [129512, 2, 0, 0]
    assert all_runs["common"] == 129512
    assert [r["failed"] for r in all_runs["runs"]] == [[0, 0], [1, 0], [1, 0]]
    assert all_runs["mpjpe_mm"] == pytest.approx([15.6810212834, 12.7805060488])
    assert all_runs["root_xy_cm"] == pytest.approx([5.2529930855, 3.3119473796])
    assert all_runs["minimum_mm"] == {"1": [88160, 408], "2": [51826, 196], "5": [4442, 36]}


def test_xmimic_progress_matches_certified_pairs_and_counts_the_same_motions_across_seeds():
    root = COHORTS.parents[1]
    progress = json.loads((root / "g1_curves_v1/nominal/xm-bones-covered.json").read_bytes())
    comparison = root / "budget30_g1_v1/comparison"
    manifest = json.loads((comparison / "dataset_manifest.json").read_bytes())
    pairs = json.loads((comparison / "conditions.json").read_bytes())["after_coverage"]
    dev = json.loads((root / "g1_dev_v1/bones129k.json").read_bytes())["runs"]
    assert progress["schema"] == "g1-nominal-progress-v1" and progress["diagnostic_only"]
    for key in ("protocol", "scope", "fixture_sha256", "xml_sha256", "mujoco", "ort"):
        assert progress[key] == manifest[key]
    total = progress["all"]
    assert total["clips"] == total["common"] == 129514
    assert len(progress["series"]) == 3
    for seed, (series, run) in enumerate(zip(progress["series"], total["runs"], strict=True), 1):
        name = f"xmimic-budget30-s{seed}"
        row = next(r for r in dev if f"{r['method']}-{r['recipe']}-s{r['seed']}" == name)
        first, last = series
        assert first["seconds"] == manifest["first_passes"][name]["seconds"]
        assert last["seconds"] == row["checkpoint_s"]
        for point, group in zip(series, ("first_passes", "runs"), strict=True):
            assert (point["method"], point["recipe"], point["seed"]) == ("xmimic", "budget30", seed)
            for key in ("checkpoint_sha256", "policy_sha256"):
                assert point[key] == manifest[group][name][key]
            assert row["nominal_trace"][point["save"] - 1]["seconds"] == point["seconds"]
        assert run["failed"] == [0, 0]
        assert run["directions"] == [pairs[name]["better"], 0, pairs[name]["worse"]]
        for key in ("mpjpe_mm", "root_xy_cm"):
            assert run[key] == pytest.approx(pairs[name][key], abs=1e-10)
    counts = total["better_seed_counts"]
    assert counts == [909, 3322, 13677, 111606]
    assert total["minimum_mm"] == {"1": [81285, 302], "2": [42671, 149], "5": [3035, 36]}
    assert sum(counts) == total["common"]
    assert (total["always_worse"], total["always_better"]) == (counts[0], counts[3])
    assert sum(i * n for i, n in enumerate(counts)) == sum(run["directions"][0] for run in total["runs"])


def test_bones_cross_condition_witnesses_account_for_unsuccessful_screening():
    root = COHORTS.parents[1]
    rows = json.loads((root / "g1_dev_v1/bones129k.json").read_bytes())["runs"]
    table = (root / "cpu_replay_v1/README.md").read_text().split("| Original failures |", 1)[1]
    lines = table.split("\n\n", 1)[0].splitlines()[2:]
    extra = [tuple(float(v.replace(",", "")) for v in line.split("|")[1:-1]) for line in lines]
    assert [x[:4] for x in extra] == [(1, 600, 9, 16), (2, 1200, 1, 0), (2, 1800, 2, 2), (3, 600, 6, 16)]
    assert sum(x[4] for x in extra) == 2137289
    assert sum(x[5] for x in extra) == pytest.approx(3986.24, abs=0.02)
    times = []
    for seed, saves in enumerate((67, 66, 66), 1):
        row = next(r for r in rows if (r["method"], r["seed"], r["recipe"]) == ("xmimic", seed, "budget30"))
        witness = row["subset_costs"]["witness"]
        checks = [x for x in extra if x[0] == seed]
        assert witness["saves"] == saves + len(checks)
        assert witness["clip_replays"] == 24 * saves + 1370 * len(checks)
        assert witness["steps"] == 4929 * saves + sum(x[4] for x in checks)
        assert witness["min_workers"] == witness["max_workers"] == 1
        assert witness["unique_exclusions"] == {"99": 0, "99.9": 0, "99.99": int(seed != 2), "100": 0}
        for _, update, old, new, *_ in checks:
            obs = row["nominal_trace"][int(update // 600) - 1]
            assert obs["failure_floor"] >= max(old, new)
            if not obs["full_nominal"]:
                assert obs["failure_floor"] == max(old, new)
        times.append(witness["replay_s"])
    assert sum(times) == pytest.approx(1813.61 + 3986.24, abs=0.01)


def test_full_witness_table_accounts_for_every_round_after_alignment():
    root = COHORTS.parents[1]
    table = (root / "cpu_replay_v1/README.md").read_text().split("| Common motions |", 1)[1]
    lines = table.split("\n\n", 1)[0].splitlines()[2:]
    counts = [tuple(float(v.replace(",", "")) for v in line.strip("|").split("|")) for line in lines]
    assert counts[0][:5] == (27, 39, 0, 39, 176)
    for previous, current in pairwise(counts):
        size, tested, excluded, unresolved, rollouts, steps, seconds = current
        assert size > previous[0] and previous[3] == tested == excluded + unresolved
        assert rollouts == tested * (size - previous[0]) and steps > 0 and seconds > 0
    current = json.loads((root / "g1_dev_v1/full323k.json").read_bytes())["runs"]
    runs = [r for r in current if r["recipe"] == "budget30" and r["seed"]]
    first = []
    for row in runs:
        label = {"xmimic": "xm", "mimicnow": "mn", "partymimic": "party"}[row["method"]]
        suffix = "-round2" if (label, row["seed"]) == ("xm", 3) else ""
        path = root / "cpu_replay_v1/screening" / f"full-{label}-budget30-s{row['seed']}{suffix}.json"
        first.append(json.loads(path.read_bytes()))
    assert len(first) == 9 and sum(t["milestones"]["100"]["unresolved"] for t in first) == 39
    for k, column in (("clip_replays", 4), ("steps", 5), ("replay_s", 6)):
        before = sum(r["subset_costs"]["witness"][k] for r in first)
        after = sum(r["subset_costs"]["witness"][k] for r in runs)
        expected = sum(t[column] for t in counts)
        assert abs((after - before) - expected) <= (0.005 * len(counts) if column == 6 else 0)
    # The screen ended before the complete replay of the last candidate.
    points = [p for r in runs for p in r["nominal_trace"]]
    full = [p for p in points if p["full_nominal"]]
    unresolved = [p for p in points if not p["failure_floor"] and not p["full_nominal"]]
    assert counts[-1][3] == len(unresolved) + len(full) == 7
    assert [p["failure_floor"] for p in full] == [1]
    assert [round(p["seconds"], 2) for p in unresolved] == [
        1215.61,
        1317.99,
        1624.58,
        1650.20,
        1675.83,
        1726.83,
    ]


def test_full_candidates_share_at_least_4598_motion_checks_without_certifying_them():
    root = COHORTS.parents[1]
    rows = json.loads((root / "g1_dev_v1/full323k.json").read_bytes())["runs"]
    formal = [r for r in rows if r["recipe"] == "budget30" and r["seed"]]
    points = [p for r in formal for p in r["nominal_trace"]]
    assert len(points) == 568
    assert sum(p["failure_floor"] > 0 for p in points) == 562
    for method, label, seed, added, remaining in (
        ("mimicnow", "mn", 1, 4 * 16 + 4 * 2 + 4 * 5 + 3 * 9, 0),
        ("mimicnow", "mn", 2, 8 * 16 + 4 * 2 + 2 * 5 + 2 * 9 + 2 * 15 + (4159 - 69), 0),
        ("mimicnow", "mn", 3, 8 * 16 + 6 * 2 + 6 * 5 + 6 * 9 + 6 * 15 + 5 * 19, 0),
        ("xmimic", "xm", 3, 19 * 15 + 17 * 2 + 17 * 5 + 17 * 9 + 8 * 15 + 7 * (4598 - 69), 6),
    ):
        suffix = "-round2" if label == "xm" else ""
        path = root / f"cpu_replay_v1/screening/full-{label}-budget30-s{seed}{suffix}.json"
        initial = json.loads(path.read_bytes())["subset_costs"]["witness"]
        row = next(r for r in rows if (r["method"], r["seed"], r["recipe"]) == (method, seed, "budget30"))
        latest = row["subset_costs"]["witness"]
        assert latest["clip_replays"] >= initial["clip_replays"] + added
        if label == "mn":
            assert row["nominal_trace"][-1]["failure_floor"] >= 1
        unresolved = sum(not p["failure_floor"] and not p["full_nominal"] for p in row["nominal_trace"])
        assert unresolved <= remaining


def test_published_sampling_examples_use_the_actual_failure_counts():
    root = COHORTS.parents[1]
    ranked = {}
    for recipe in ("official", "budget30"):
        dashboard.load_group(root / f"{recipe}_g1_v1/comparison.json", ranked=ranked)
    paths = sorted((root / "g1_dev_v1").glob("*.json"))
    groups = dashboard.dev_groups(paths, ranked=ranked)
    doc = (root / "g1_dev_v1/README.md").read_text()
    shown = doc.split("| Policy and seed | Failed on fixed 512 |", 1)[1].split("\n\n", 1)[0]
    examples = []
    for group in groups:
        for row in group["runs"]:
            if not row.get("sampling"):
                continue
            target = f"#dev/{group['scope']}/{row['recipe']}/{row['seed']}/nominal/failed/sampling"
            prefix = f"{row['method']} {row['recipe']} {row['seed']}]"
            obs = row["sampling"]["nominal"]
            for line in shown.splitlines():
                if target in line and prefix in line.lower():
                    examples.append(line)
                    rates = []
                    for size in ("512", "4096"):
                        p = 100 * obs["probability"][size]
                        rates.append(f"{p:.2f}%" if p < 99.995 else ">99.99%")
                    assert line.endswith(
                        f"| {row['profiles']['nominal']['failed']} | {obs['failed']:,} | "
                        f"{rates[0]} | {rates[1]} | {obs['draw_95']:,} |"
                    )
    assert len(set(examples)) == len(examples) == 5


def test_published_budget_table_and_common_population_follow_all_ranked_seeds():
    root = COHORTS.parents[1] / "budget30_g1_v1"
    report = dashboard.load_group(root / "comparison.json")
    doc = (root / "README.md").read_text()
    data = report["fixed"]
    assert f"**{len(data)} final policies**" in doc
    assert f"**{report['conditions']['common']:,} motions**" in doc
    section = doc.split("Nominal MPJPE, mm |\n", 1)[1].split("\n\n", 1)[0]
    rows = [r.lower() for r in section.splitlines()[1:]]
    assert len(rows) == len(data)
    for r in data:
        assert (
            f"| {r['method']} | {r['seed']} | {r['seconds']:,.2f} | {r['failed']:,} | "
            f"{r['delay20_failed']:,} | {r['dr_failed']:,} | {r['mpjpe_mm']:.2f} |"
        ) in rows


@pytest.mark.parametrize(
    "scope,recipe,folder,latency,clips",
    [
        ("bones129k", "budget30", "budget30_g1_v1", "bones", 129514),
        ("bones129k", "official", "official_g1_v1", "bones", 129514),
        ("full323k", "official", "full323k_official_g1_v1", "full", 323439),
    ],
)
def test_release_uses_the_first_guarded_trial_on_the_exact_policy(scope, recipe, folder, latency, clips):
    root = COHORTS.parents[1]
    path = root / folder / "comparison.json"
    manifest = json.loads((path.with_suffix("") / "dataset_manifest.json").read_bytes())
    timing_path = root / f"cpu_replay_v1/latency-{latency}-{recipe}.json"
    timing = json.loads(timing_path.read_bytes())
    by_run = {(r["method"], r["seed"]): r for r in timing["runs"]}
    ranked = {}
    report = dashboard.load_group(path, ranked=ranked)
    assert report["cohort"] == "comparison" and report["clips"] == clips
    dev = dashboard.dev_groups([root / f"g1_dev_v1/{scope}.json"], [timing_path], ranked=ranked)
    policies = {(r["method"], r["seed"]): r for r in dev[0]["runs"] if r["recipe"] == recipe}
    required = {"xmimic", "mimicnow", "partymimic"}
    if scope == "bones129k":
        required.add("nablamimic")
    expected = {(method, seed) for method in required for seed in (1, 2, 3)}
    assert expected <= {(r["method"], r["seed"]) for r in report["fixed"]}
    assert f"xmimic-{recipe}-s1" in manifest["runs"]
    for row in report["fixed"]:
        key = row["method"], row["seed"]
        proof = manifest["runs"][row["run"]]
        assert all(proof[k] == by_run[key][k] for k in ("checkpoint_sha256", "policy_sha256"))
        trials = by_run[key]["trials"]
        assert proof["latency_pair"]["p99_ms"] == [t["p99_ms"] for t in trials]
        assert row["p99_ms"] == trials[0]["p99_ms"]
        assert row["latency_samples"] == trials[0]["samples"]
        policy = policies[key]
        assert policy["nominal_trace"][-1]["full_nominal"]
        assert policy["matched_full"]["count"] == row["count"] == clips
        for profile, field in (("nominal", "failed"), ("delay20", "delay20_failed"), ("dr", "dr_failed")):
            assert policy["matched_full"][profile]["failed"] == row[field]


def test_full_latency_repeats_use_the_same_saved_policies_as_development():
    root = COHORTS.parents[1]
    timing = root / "cpu_replay_v1/latency-full-official.json"
    (group,) = dashboard.dev_groups([root / "g1_dev_v1/full323k.json"], [timing])
    paired = {(r["method"], r["seed"]): r for r in group["runs"] if "latency_trials" in r}
    for method in ("xmimic", "mimicnow", "partymimic"):
        for seed in (1, 2, 3):
            row = paired[method, seed]
            assert row["recipe"] == "official"
            a, b = row["latency_trials"]
            assert a["samples"] == b["samples"] == 21310
            assert a["at_or_above_limit"] == b["at_or_above_limit"] == 0


def test_recipe_comparisons_bind_both_ranked_saves_and_leave_earlier_policies_alone(tmp_path):
    root = COHORTS.parents[1]
    reports = [root / f"{r}_g1_v1/comparison.json" for r in ("official", "budget30")]
    sources = dashboard.release_inputs(root)
    pairs = sources["recipe_pairs"]
    studies = sources["recipe_consistency"]
    assert root / "g1_recipe_pairs_v1/consistency/xm.json" in studies
    assert root / "g1_recipe_pairs_v1/consistency/mn.json" in studies
    assert root / "g1_recipe_pairs_v1/consistency/party.json" in studies
    out = tmp_path / "recipes.html"
    draws = sources["recipe_draws"]
    assert root / "g1_recipe_pairs_v1/draws/xm.json" in draws
    dashboard.build(reports, out, recipe_pairs=pairs, recipe_consistency=studies, recipe_draws=draws)
    data = json.loads(out.read_text().split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
    for group in data["groups"]:
        matched = [r for r in group["fixed"] if "recipe_pair" in r]
        assert len(matched) == len(pairs)
        row = next(r for r in matched if (r["method"], r["seed"]) == ("xmimic", 1))
        change = row["recipe_pair"]["profiles"]["delay20"]
        assert (change["lost"], change["recovered"], change["common"]) == (16, 54, 129442)
        repeat = row["recipe_pair"]["consistency"]
        assert repeat["nominal"]["common"] == 129512 and repeat["nominal"]["better_all"] == 113848
        assert repeat["dr"]["worse_all"] == 18157 and repeat["dr"]["mixed"] == 44658
        assert repeat["dr"]["minimum_mm"] == {"1": [42150, 9769], "2": [22069, 5324], "5": [2731, 1075]}
        assert repeat["dr"]["groups"]["duration"][0] == [50865, 50842, 706, 461]
        assert repeat["dr"]["groups"]["height"][0] == [5788, 5787, 851, 159]
        assert repeat["dr"]["groups"]["height"][2] == [116770, 116719, 1595, 793]
        study = repeat["dr"]["draws"]
        assert study["paired"] == [[7, 53, 0], [22, 993, 0], [0, 0, 0]]
        assert study["bounds"] == pytest.approx([31 / 1075] * 2)
        assert study["remove"] == 54
        assert study["sensitivity"] == pytest.approx([-22 / 1021, 53 / 1021])
        assert study["repeat"]["classifications"] == [[1075, 0, 0], [0, 1075, 0]]
        assert [study[k]["complete"] for k in ("cases", "controls")] == [1073, 1075]
        assert repeat["delay20"]["lost_any"] == 26 and repeat["delay20"]["reversed"] == 4
        assert all(r["recipe_pair"]["consistency"] == repeat for r in matched if r["method"] == "xmimic")
        mn = [r["recipe_pair"] for r in matched if r["method"] == "mimicnow"]
        assert len(mn) == 3
        for pair in mn:
            nominal = pair["consistency"]["nominal"]
            assert nominal["common"] == 129507 and nominal["better_all"] == 48566
            assert nominal["minimum_mm"]["5"] == [1485, 32]
            assert nominal["groups"]["height"][0] == [5788, 5786, 1177, 21]
            assert pair["consistency"]["delay20"]["reversed"] == 5
        party = {r["seed"]: r["recipe_pair"] for r in matched if r["method"] == "partymimic"}
        assert set(party) == {1, 2, 3}
        nominal = party[3]["profiles"]["nominal"]
        assert (nominal["lost"], nominal["recovered"], nominal["common"]) == (115, 118, 129228)
        repeat = party[3]["consistency"]
        assert repeat["nominal"]["common"] == 128893 and repeat["nominal"]["mixed"] == 95873
        assert repeat["nominal"]["minimum_mm"]["5"] == [224, 58]
        assert repeat["nominal"]["groups"]["height"][0] == [5788, 5357, 204, 51]
        assert [repeat[k]["reversed"] for k in ("nominal", "delay20", "dr")] == [105, 65, 67]
        assert all(pair["consistency"] == repeat for pair in party.values())
        assert all("recipe_pair" not in p for p in group["pareto"])
    with pytest.raises(ValueError, match="Missing a full"):
        dashboard.build(reports[:1], tmp_path / "incomplete.html", recipe_pairs=pairs)


def test_party_history_links_the_same_three_final_policies_despite_development_misses(tmp_path):
    root = COHORTS.parents[1]
    report = root / "official_g1_v1/comparison.json"
    source = root / "g1_curves_v1/party-official-s123.json"
    dest = tmp_path / "party.html"
    dashboard.build([report], dest, curves=[source])
    data = json.loads(dest.read_text().split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
    (curve,) = data["curves"]
    assert (curve["common_success"], curve["common_steps"]) == (495, 179502)
    assert curve["targets"] == [240, 480, 720, 960, 1200, 1800]
    final = [r["points"][-1] for r in curve["runs"]]
    assert [p["profiles"]["nominal"]["failed"] for p in final] == [0, 1, 0]
    assert sum(p["profiles"]["nominal"]["recovered"] for p in final) == 5
    assert sum(p["profiles"]["nominal"]["lost"] for p in final) == 1
    assert [p["matched_full"]["nominal"]["failed"] for p in final] == [131, 267, 171]


def test_history_links_verified_final_and_earlier_frontier_policies(tmp_path):
    root = COHORTS.parents[1]
    report = root / "official_g1_v1/comparison.json"
    group = dashboard.load_group(report)
    earlier_trials = {
        p["seed"]: (p["latency_samples"], round(p["p99_ms"], 3))
        for p in group["pareto"]
        if any(r["run"] == p["run"] and r["seconds"] > p["seconds"] for r in group["fixed"])
    }
    assert earlier_trials == {1: (9413, 5.130), 3: (9413, 5.260)}
    history = json.loads((root / "g1_curves_v1/xm-official-s123.json").read_bytes())
    earlier = history["targets"].index(900)
    last = history["runs"][-1]["points"]

    def matched(tag):
        source, dest = tmp_path / "curve.json", tmp_path / f"{tag}.html"
        source.write_text(json.dumps(history))
        dashboard.build([report], dest, curves=[source])
        data = json.loads(dest.read_text().split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
        (curve,) = data["curves"]
        assert "sha256" not in json.dumps(curve)
        return {p["update"]: p["matched_full"] for p in curve["runs"][-1]["points"] if "matched_full" in p}

    rows = matched("both")
    assert set(rows) == {900, 1150}
    assert rows[900]["count"] == rows[1150]["count"] == 129514
    assert rows[900]["nominal"]["failed"] == 0 and rows[1150]["nominal"]["failed"] == 1
    assert rows[900]["delay20"]["failed"] == 85 and rows[1150]["delay20"]["failed"] == 66
    assert rows[900]["earlier"] and not rows[1150]["earlier"]
    for key in ("policy_sha256", "checkpoint_sha256", "checkpoint_s"):
        original = last[earlier][key]
        last[earlier][key] = original + 0.001 if key == "checkpoint_s" else last[-1][key]
        assert set(matched(key)) == {1150}
        last[earlier][key] = original
    history["xml_sha256"] = "b" * 64
    assert not matched("other-xml")


def test_dev_and_full_rows_link_only_with_identical_policies_and_runtime(tmp_path):
    root = COHORTS.parents[1]
    path = root / "official_g1_v1/comparison.json"
    data = json.loads((root / "g1_dev_v1/bones129k.json").read_bytes())
    row = next(r for r in data["runs"] if (r["method"], r["seed"], r["recipe"]) == ("xmimic", 1, "official"))
    data["runs"] = [row]
    report = next(
        r for r in json.loads(path.read_bytes())["fixed_budget"] if r["run"] == "xmimic-official-s1"
    )

    def link(tag):
        src, dest = tmp_path / "dev.json", tmp_path / f"{tag}.html"
        src.write_text(json.dumps(data))
        dashboard.build([path], dest, diagnostics=[src])
        payload = json.loads(dest.read_text().split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
        return payload["dev"][0]["runs"][0].get("matched_full")

    full = link("original")
    assert full["count"] == 129514
    for p, prefix in (("nominal", ""), ("dr", "dr_"), ("delay20", "delay20_")):
        assert full[p] == {k: report[prefix + k] for k in ("failed", "mpjpe_mm")}
    for source, keys in (
        (row, ["checkpoint_sha256", "policy_sha256", "adapter_sha256", "upstream"]),
        (data, ["fixture_sha256", "xml_sha256", "ort", "mujoco"]),
    ):
        for k in keys:
            saved = source[k]
            source[k] = "other"
            assert link(k) is None
            source[k] = saved
    row.pop("nominal_trace", None)
    with pytest.raises(ValueError, match="Subset costs require checkpoint evidence"):
        link("costs-without-trace")
    row.pop("subset_costs")
    row["checkpoint_s"] -= 0.01
    assert link("different-time") is None
    row["checkpoint_s"] = report["seconds"]
    # Isolate the full vs. development check from the separate paired-condition check.
    row.pop("relative_to_nominal", None)
    row["profiles"]["nominal"]["failed"] = 1
    with pytest.raises(ValueError, match="contradict"):
        link("impossible")


def test_one_command_rebuild_uses_the_public_layout_and_preserves_the_order(tmp_path, monkeypatch, capsys):
    import sys

    from mimicplayground import cli

    root = COHORTS.parents[1]
    out = tmp_path / "offline.html"
    command = ["mplay", "dashboard", "--benchmarks", str(root), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", command)
    cli.main()
    status = json.loads(capsys.readouterr().out)
    doc = json.loads(out.read_text().split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
    assert status["groups"] == len(doc["groups"]) >= 2
    assert [g["cohort"] for g in doc["groups"][:2]] == ["comparison", "calibration"]
    assert all(g["recipe"] == "official" for g in doc["groups"][:2])
    assert len(doc["dev"]) == 2
    cpu = doc["cpu_profiles"]
    assert len(cpu) == len(list((root / "cpu_replay_v1/components").glob("*.json")))
    assert next(r for r in cpu if r["method"] == "xmimic")["steps"] == 186072
    assert all(doc[k] for k in ("paired", "scaling", "cohorts", "studies"))
    with pytest.raises(FileExistsError):
        cli.main()
    for extra in (["run.json"], ["--scaling", "override.json"]):
        monkeypatch.setattr(sys, "argv", [*command, *extra])
        with pytest.raises(ValueError, match="--benchmarks"):
            cli.main()


def test_public_tree_does_not_pick_up_arbitrary_experiment_json(tmp_path):
    root = COHORTS.parents[1]
    scratch = tmp_path / "draft"
    scratch.mkdir()
    (scratch / "comparison.json").write_text("not a public report")
    with pytest.raises(ValueError, match="report"):
        dashboard.release_inputs(tmp_path)
    public = tmp_path / "budget30_g1_v1"
    public.mkdir()
    report = public / "calibration.json"
    report.touch()
    (public / "notes.json").write_text("ignore this")
    assert dashboard.release_inputs(tmp_path)["paths"] == [report]
    inputs = dashboard.release_inputs(root)
    assert inputs["paired"][0] == root / "paired304k_v1/data.json"
    assert inputs["studies"] == sorted((root / "g1_studies_v1").glob("*.json"))
    assert inputs["curves"] == sorted((root / "g1_curves_v1").glob("*.json"))
    assert inputs["research"] == sorted((root / "g1_research_v1").glob("*.json"))


def test_public_aggregates_can_rebuild_the_offline_leaderboard(tmp_path):
    root = Path(__file__).resolve().parents[1] / "benchmarks"
    dest = tmp_path / "index.html"
    release = root / "official_g1_v1"
    result = dashboard.build(
        [release / "comparison.json", release / "calibration.json"],
        dest,
        scaling=root / "scaling_g1_v1/summary.json",
        cohorts=sorted(COHORTS.glob("*.json")),
        studies=sorted((root / "g1_studies_v1").glob("*.json")),
        paired=[root / "paired304k_v1/data.json", root / "paired304k_v1/standing_pd.json"],
        diagnostics=[root / "g1_dev_v1/bones129k.json", root / "g1_dev_v1/full323k.json"],
    )
    assert result["runs"] >= 6 and result["groups"] == 2
    html = dest.read_text()
    payload = json.loads(html.split(dashboard.PLACEHOLDER)[1].split("</script>")[0])
    assert [g["cohort"] for g in payload["groups"]] == ["comparison", "calibration"]
    for group in payload["groups"]:
        assert group["clips"] == 129514
        assert all(row["count"] == group["clips"] for row in group["fixed"])
        assert group["baseline"] == "partymimic"
    assert len(payload["dev"]) == 2
    assert any(s["kind"] == "duration" and s["cut"] == 600 for s in payload["studies"])
    assert payload["paired"]["trials"][0]["recipe"] == "standing-pd"
    assert all(t["native"]["common"] is None for t in payload["paired"]["trials"][0]["rows"])
    held = next(
        c
        for c in payload["cohorts"]
        if c["scope"] == "bones129k" and c["recipe"] == "official" and c["policies"] == 9
    )
    assert [p["shared"] for p in held["profiles"]] == [291, 293, 293]
    assert all(len(p["rows"]) == 3 for p in held["profiles"])
    assert all(len(row["seeds"]) == 3 for row in held["profiles"][0]["rows"])
    full = next(c for c in payload["cohorts"] if c["scope"] == "full323k" and c["recipe"] == "official")
    assert full["policies"] == 9
    assert [p["shared"] for p in full["profiles"]] == [296, 295, 295]
    for profile, failures in zip(full["profiles"], [0, 1, 1], strict=True):
        assert sum(s["failed"] for row in profile["rows"] for s in row["seeds"]) == failures
    assert "Time, pose and drift" in html
    assert not any(x in html for x in ("/home/", "/tmp/", "/data_", ".onnx", "source_motion"))
    assert "matchedSeeds" in html and "comparison" in html


@pytest.mark.parametrize("case", ["missing", "duplicated", "mean", "clips", "selection", "private"])
def test_cross_method_view_requires_the_same_nine_policies_and_motion_selection(tmp_path, case):
    d = json.loads((COHORTS / "bones129k-official.json").read_text())
    if case == "missing":
        d["rows"].pop()
    elif case == "duplicated":
        d["rows"][-1] = d["rows"][0]
    elif case == "mean":
        d["matched"][0]["mean_shared_mpjpe_mm"] += 1
    elif case == "clips":
        d["rows"][0]["shared_clips"] -= 1
    elif case == "selection":
        d["selection_sha256"] = "b" * 64
    else:
        d["rows"][0]["names"] = ["private"]
        d["matched"][0]["source_path"] = "private"
    path = tmp_path / "sample.json"
    path.write_text(json.dumps(d))
    if case == "private":
        assert "private" not in json.dumps(dashboard.cohort_series([path]))
        with pytest.raises(ValueError):
            dashboard.cohort_series([path, path])
    else:
        with pytest.raises(ValueError):
            dashboard.cohort_series([path])


def test_wider_method_intersection_stays_separate_and_requires_all_seeds(tmp_path):
    original = COHORTS / "bones129k-official.json"
    d = json.loads(original.read_text())
    d["methods"].append("nablamimic")
    for key in ("rows", "matched"):
        extra = [r | {"method": "nablamimic"} for r in d[key] if r["method"] == "mimicnow"]
        d[key].extend(extra)
    path = tmp_path / "wider.json"
    path.write_text(json.dumps(d))
    panels = dashboard.cohort_series([path, original])
    assert [p["policies"] for p in panels] == [9, 12]
    assert len(panels[1]["profiles"][0]["rows"]) == 4
    d["rows"].pop()
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        dashboard.cohort_series([original, path])
