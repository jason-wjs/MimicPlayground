import hashlib
import json

import pytest


def row(code, i, start=0, subset="motion_decode"):
    return {
        "source_motion": f"set/{i}.motion.npz",
        "motion": f"{code}/{i}-{start}.npz",
        "subset": subset,
        "frames": 51,
        "format": "roto_npz",
        "fps": 30.0,
    }


def record(item, lo=0):
    return {
        "rel_path": item["motion"],
        "subset": item["subset"],
        "source_motion": item["source_motion"],
        "src_frame_start": lo,
        "src_frame_end": lo + 50,
        "frames": 51,
        "status": "ok",
        "binding_sha256": "abc",
    }


def test_index_validates_bindings_and_deduplicates_identical_metadata():
    from mimicplayground.paired import index

    clip = row("a", 0)
    rec = record(clip)
    a = index([clip], [rec, rec], "abc")
    assert len(a) == 1 and next(iter(a)) == ("motion_decode", "set/0.motion.npz", 0, 50)
    for bad in (
        {"src_frame_end": 52},
        {"binding_sha256": "wrong"},
        {"source_motion": "other"},
        {"frames": 11},
        {"status": "failed"},
    ):
        with pytest.raises(ValueError):
            index([clip], [rec, rec | bad], "abc")
    with pytest.raises(ValueError, match="Missing"):
        index([clip], [], "abc")


def test_pair_only_exact_source_intervals_and_hold_out_distinct_sources():
    from mimicplayground.paired import digest_keys, index, intersect

    mappings = []
    for r in ("g", "h", "a"):
        x, y, z = row(r, 1), row(r, 1, 60), row(r, 3, subset="agent_synth")
        mappings.append(index([x, y, z], [record(x), record(y, 60 if r != "a" else 61), record(z)], "abc"))
    common = intersect(mappings)
    assert common == [("motion_decode", "set/1.motion.npz", 0, 50)]
    assert digest_keys(common) == hashlib.sha256(b'["motion_decode","set/1.motion.npz",0,50]').hexdigest()
    with pytest.raises(ValueError, match="overlap"):
        intersect(mappings, excluded={("motion_decode", "set/1.motion.npz")})


def test_private_manifest_can_relocate_without_leaking_ids(tmp_path):
    from mimicplayground.paired import digest_keys, save_manifest
    from mimicplayground.robots import robot

    r = robot("h2")
    source = tmp_path / "inputs" / r.name
    source.mkdir(parents=True)
    a = row("a", 3)
    b = row("b", 5)
    keys = [("motion_decode", i["source_motion"], 0, 50) for i in (a, b)]
    data = save_manifest(
        tmp_path / "local.json", r, source, keys, dict(zip(keys, (a, b), strict=True)), "train"
    )
    assert data["clips"] == 2 and data["selection_sha256"] == digest_keys(keys)
    assert "motion.npz" not in json.dumps(data) and str(tmp_path) not in json.dumps(data)
    out = json.loads((tmp_path / "local.json").read_text())
    assert [e["path"] for e in out["clips"]] == [str(source / e["motion"]) for e in (a, b)]
    with pytest.raises(ValueError, match="path"):
        save_manifest(
            tmp_path / "bad.json", r, source, keys[:1], {keys[0]: a | {"motion": "../outside.npz"}}, "train"
        )


def test_failed_retry_with_no_output_never_replaces_a_valid_result():
    from mimicplayground.paired import index

    clip = row("h", 0)
    valid = record(clip)
    failed = valid | {"status": "error", "frames": None}
    assert index([clip], [failed, valid], "abc") == index([clip], [valid, failed], "abc")
    with pytest.raises(ValueError, match="Missing"):
        index([clip], [failed], "abc")
    with pytest.raises(ValueError):
        index([clip], [failed | {"src_frame_end": 77}, valid], "abc")
