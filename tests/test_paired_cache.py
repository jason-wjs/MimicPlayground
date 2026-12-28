import hashlib
import json

import numpy as np
import pytest

from mimicplayground.data import sha
from mimicplayground.robots import robot


@pytest.mark.parametrize("threads", [2, 4])
def test_live_key_preserves_s0_order_across_parallel_stat_batches(tmp_path, threads):
    from mimicplayground.paired_cache import live_key

    model = robot("h2")
    files = [tmp_path / f"{i}.npz" for i in range(5)]
    for i, f in enumerate(files):
        f.write_bytes(bytes(i + 3))
    rows = [{"path": str(f), "format": "roto_npz"} for f in (files * 241)[::-1]]
    h = hashlib.sha256(f"v=2|dt=0.02|robot={model.name}|J={list(model.joints)}|n=1205\n".encode())
    for f in (files * 241)[::-1]:
        st = f.stat()
        h.update(f"{f}|roto_npz|{st.st_size}|{st.st_mtime_ns}|sha256:\n".encode())
    assert live_key(model, rows, threads) == h.hexdigest()
    rows[0], rows[-1] = rows[-1], rows[0]
    assert live_key(model, rows, threads) != h.hexdigest()
    files[-1].unlink()
    with pytest.raises(FileNotFoundError):
        live_key(model, rows, threads)


@pytest.mark.parametrize("n", [-1, 0, 33])
def test_invalid_stat_concurrency(n):
    from mimicplayground.paired_cache import live_key

    with pytest.raises(ValueError):
        live_key(robot("a3"), [], n)


def sample(tmp_path):
    model = robot("h2")
    rows = []
    records = []
    verified = tmp_path / "checked"
    verified.mkdir()
    for i in range(3):
        rows.append(
            {
                "path": f"/data/{i}.npz",
                "subset": "100style",
                "format": "roto_npz",
                "frames": 4,
                "fps": 30.0,
                "name": str(i),
            }
        )
        records.append({"bytes": 40, "mtime_ns": i, "file_sha256": str(i) * 64, "frames": 6})
    tag = {"batch": 2, "pack": True, "manifest": "immutable"}
    for s in (0, 2):
        parts = records[s : s + 2]
        data = verified / f"{s:06d}.npz"
        np.savez(
            data,
            **{
                k: np.full((6 * len(parts), j), s + 1, dtype=np.float32)
                for k, j in [("root_p", 3), ("q", 29), ("root_quat", 4)]
            },
        )
        data.with_suffix(".json").write_text(
            json.dumps({"first": s, "token": tag, "rows": parts, "sha256": sha(data)})
        )
    proof = {
        "train": tag,
        "train_clips": 3,
        "packed_frames": 18,
        "training_files_sha256": hashlib.sha256(
            "".join(r["file_sha256"] for r in records).encode()
        ).hexdigest(),
    }
    return model, rows, verified, proof


def test_cache_matches_engine_format_and_boundaries_and_detects_corruption(tmp_path):
    from mimicplayground.paired_cache import assemble, verify_generation

    model, rows, verified, proof = sample(tmp_path)
    out = tmp_path / "cache"
    meta = assemble(verified, out, model, rows, proof)
    gen = out / meta["fingerprint"][:16]
    assert meta["lens"] == [6] * 3 and meta["names"] == ["0", "1", "2"] and meta["version"] == 2
    assert np.fromfile(gen / "q.f32", np.float32).reshape(-1, 29)[:, 0].tolist() == [1] * 12 + [3] * 6
    assert verify_generation(gen, meta)["num_frames"] == 18
    with (gen / "q.f32").open("r+b") as f:
        f.write(b"\0\0\0\0")
    with pytest.raises(ValueError, match="checksum"):
        verify_generation(gen, meta)


@pytest.mark.parametrize("kind", ["shard", "token", "files", "length", "engine"])
def test_inconsistent_cache_cannot_be_published(tmp_path, kind):
    from mimicplayground.paired_cache import assemble

    model, rows, verified, proof = sample(tmp_path)
    out = tmp_path / "cache"
    if kind == "shard":
        (verified / "000002.npz").write_bytes(b"changed")
    if kind == "token":
        proof["train"]["manifest"] = "other"
    if kind == "files":
        proof["training_files_sha256"] = "bad"
    if kind == "length":
        rows[1]["frames"] += 10
    with pytest.raises(ValueError):
        assemble(verified, out, model, rows, proof, expected="other" if kind == "engine" else None)
    assert not list(out.glob("*/meta.json"))
