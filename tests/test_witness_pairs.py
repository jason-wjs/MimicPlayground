"""Match overlapping witness replays on the same save, independent of row order."""

import json
import shutil
import sys
from pathlib import Path

import pytest

from mimicplayground.catalog import BONES
from mimicplayground.compare import read
from mimicplayground.data import sha
from mimicplayground.evaluate import aggregate, save
from mimicplayground.nominations import SCHEMA, selection_digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import witness_pairs as study


@pytest.fixture
def example(tmp_path, monkeypatch):
    run = tmp_path / "private-run"
    (run / "weights").mkdir(parents=True)
    xml = tmp_path / "robot.xml"
    xml.write_text("test")
    identity = {
        "scope": BONES.scope,
        "protocol": BONES.protocol,
        "revision": "local-v003",
        "states": "a" * 64,
        "fixture_sha256": "b" * 64,
        "init": "p_init",
        "split": "full",
        "ids_sha256": selection_digest(range(5)),
    }
    save(
        run / "run.json",
        identity
        | {
            "method": "xmimic",
            "recipe": "official",
            "seed": 1,
            "status": "completed",
            "budget_s": 1800,
            "gpu": "H100",
            "commit": "1" * 40,
            "adapter_sha256": "2" * 64,
        },
    )
    bounds = [(i, i * 11, i * 11 + 11, None) for i in range(5)]
    monkeypatch.setattr(study, "selection", lambda *_: (identity, bounds))
    small, large = tmp_path / "small.json", tmp_path / "large.json"
    for path, ids in ((small, [1, 3]), (large, [0, 1, 3, 4])):
        save(
            path,
            {
                "schema": SCHEMA,
                "identity": identity,
                "xml_sha256": sha(xml),
                "ids": ids,
                "ids_sha256": selection_digest(ids),
            },
        )

    records = []
    for pos in range(1, 5):
        weight = run / "weights" / f"ckpt_{pos:06}.npz"
        weight.write_text(str(pos))
        record = {"file": weight.name, "seconds": pos, "sha256": sha(weight)}
        records.append(record)
        folder = run / "eval" / weight.name
        folder.mkdir(parents=True)
        policy = folder / "policy.onnx"
        check = folder / "policy.check.npz"
        policy.write_text(str(pos))
        check.write_text("check")
        save(folder / "export.json", record | {"policy_sha256": sha(policy), "check_sha256": sha(check)})
        for path, name, skipped in [(small, "witness", (2, 4)), (large, "witness-" + sha(large), (3, 4))]:
            if pos in skipped:
                continue
            out = folder / name
            out.mkdir()
            listed = read(path)
            failed = [1] if path == small else [0, 3, 4]
            rows = []
            for i in reversed(listed["ids"]):
                steps = 4 if i in failed else 10
                value = {
                    "steps": steps,
                    "failed": i in failed,
                    "progress": steps / 10,
                    "saturation": 0,
                    "contact_pairs": 0,
                    "foot_slide_cm_s": None,
                    "mpjpe_mm": 10 + i + 0.25 * (path == small),
                    "root_xy_cm": 1.0,
                }
                rows.append({"id": i, "nominal": value})
            meta = identity | {
                "scope": "subset",
                "split": "witness",
                "witness_split": "candidates",
                "nomination_sha256": sha(path),
                "ids_sha256": listed["ids_sha256"],
                "batch": 96,
                "xml_sha256": sha(xml),
                "policy_sha256": sha(policy),
                "check_sha256": sha(check),
                "mujoco": "3.7.0",
                "ort": "1.15",
                "count": len(rows),
                "profiles": {"nominal": aggregate([r["nominal"] for r in rows])},
            }
            save(out / "summary.json", meta)
            (out / "clips.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    save(run / "checkpoints.json", records)
    return run, xml, small, large


def test_counts_common_outcomes_separately_from_new_failures(example):
    run, xml, small, large = example
    result = study.collect([run], run, xml, small, large)
    assert result["diagnostic_only"] is True
    assert (result["smaller"], result["larger"]) == (2, 4)
    assert not any(k in json.dumps(result) for k in ('"ids"', "private-run", "ckpt_"))
    (row,) = result["runs"]
    assert (row["saves"], row["only_smaller"], row["only_larger"]) == (4, 1, 1)
    (pair,) = row["pairs"]
    assert (pair["save"], pair["seconds"]) == (1, 1)
    assert pair["both_passed"] == pair["both_failed"] == 0
    assert pair["failed_smaller_only"] == pair["failed_larger_only"] == 1
    assert pair["outside_failed"] == 2
    assert pair["step_changes"] == pair["changed"] == 2
    assert pair["max_mpjpe_delta_mm"] == 0.25
    assert pair["missing_metadata"] == ["implementation", "numpy"]
    with pytest.raises(ValueError, match="Duplicate"):
        study.collect([run, run], run, xml, small, large)


@pytest.mark.parametrize(
    "issue",
    [
        "non_nested",
        "stale_xml",
        "same_list",
        "weights",
        "policy",
        "runtime",
        "ambiguous",
        "selection",
        "wrong_label",
        "no_pairs",
    ],
)
def test_unmatched_or_incompatible_lists_cannot_create_agreement(example, issue):
    run, xml, small, large = example
    folder = run / "eval/ckpt_000001.npz"
    witness = folder / "witness"
    summary = witness / "summary.json"
    if issue == "non_nested":
        save(small, read(small) | {"ids": [1, 2], "ids_sha256": selection_digest([1, 2])})
    elif issue == "stale_xml":
        xml.write_text("other")
    elif issue == "same_list":
        large = small
    elif issue == "weights":
        (run / "weights/ckpt_000001.npz").write_text("other")
    elif issue == "policy":
        (folder / "policy.onnx").write_text("other")
    elif issue == "ambiguous":
        shutil.copytree(witness, folder / ("witness-" + sha(small)))
    elif issue == "selection":
        save(summary, read(summary) | {"ids_sha256": "f" * 64})
    elif issue == "runtime":
        save(summary, read(summary) | {"ort": "other"})
    elif issue == "wrong_label":
        path = folder / ("witness-" + sha(large)) / "summary.json"
        save(path, read(path) | {"nomination_sha256": "d" * 64})
    elif issue == "no_pairs":
        witness.rename(folder / "not_a_replay")
    with pytest.raises(ValueError):
        study.collect([run], run, xml, small, large)
