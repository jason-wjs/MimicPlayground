import pytest


def test_aliases_on_one_device_share_a_single_capacity_limit(tmp_path, monkeypatch):
    from mimicplayground import disk_pool

    a, b, pool = [tmp_path / k for k in ("a", "b", "pool")]
    for p in (a, b, pool):
        p.mkdir()
    monkeypatch.setattr(disk_pool, "free_bytes", lambda path: 100 << 20)
    with disk_pool.claim(pool, [(a, 40), (b, 10)], 10, [b]):
        held = disk_pool.active(pool)
        assert len(held) == 1 and held[0]["growth"][str(a.stat().st_dev)] == 50 << 20
        with pytest.raises(OSError, match="space"), disk_pool.claim(pool, [(b, 41)], 0, []):
            pass
        with disk_pool.claim(pool, [(b, 40)], 0, []):
            assert len(disk_pool.active(pool)) == 2
    assert not disk_pool.active(pool)


def test_reservation_lives_through_exec_and_releases_on_exit(tmp_path):
    import subprocess
    import sys

    from mimicplayground import disk_pool

    argv = [
        sys.executable,
        "-m",
        "mimicplayground.cli",
        "storage",
        "reserve",
        "--pool",
        str(tmp_path),
        "--growth-mib",
        str(tmp_path),
        "1",
        "--floor-mib",
        "0",
        "--",
        sys.executable,
        "-c",
        "print('ready',flush=True); input()",
    ]
    with subprocess.Popen(argv, stdout=subprocess.PIPE, stdin=subprocess.PIPE, text=True) as process:
        try:
            assert process.stdout.readline().strip() == "ready"
            assert disk_pool.active(tmp_path)[0]["pid"] == process.pid
        finally:
            process.communicate("\n", timeout=10)
    assert process.returncode == 0 and not disk_pool.active(tmp_path)


def test_shared_cache_publication_is_atomic_and_reusable(tmp_path):
    from mimicplayground.shared_cache import build

    cache = tmp_path / "cache"
    key = {"model": "a"}

    def write(dest):
        assert not cache.exists()
        (dest / "data").write_bytes(b"verified")

    def verify(dest):
        assert (dest / "data").read_bytes() == b"verified"

    def crash(dest):
        raise OSError("store full")

    with pytest.raises(OSError, match="store full"):
        build(cache, key, crash, verify)
    assert not cache.exists()
    assert build(cache, key, write, verify)
    assert not build(cache, key, crash, verify)
    with pytest.raises(ValueError, match="identity"):
        build(cache, {"model": "b"}, write, verify)
    (cache / "data").write_bytes(b"bad")
    with pytest.raises(AssertionError):
        build(cache, key, write, verify)


def test_two_builders_publish_once(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from mimicplayground.shared_cache import build

    start = Barrier(2)
    calls = []

    def write(stage):
        calls.append(stage)
        (stage / "data").write_bytes(b"ready")

    def verify(parent):
        assert (parent / "data").read_bytes() == b"ready"

    def prepare():
        start.wait(timeout=5)
        return build(tmp_path / "cache", {"format": 1}, write, verify)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(prepare) for _ in range(2)]
        assert sorted(f.result() for f in futures) == [False, True]
    assert len(calls) == 1
