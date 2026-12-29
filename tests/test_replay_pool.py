"""Independent CPU queues can agree on one host-wide admission budget."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from mimicplayground import replay_pool as pool


def test_shared_capacity_uses_the_tighter_limit_and_keeps_new_workers_out(tmp_path):
    with pool.claim(tmp_path, 7, 16000, workers=4, worker_mib=3000) as first:
        assert first["workers"] == 4 and first["reserved_mib"] == 12000
        with pool.claim(tmp_path, 7, 16000, workers=7, worker_mib=2000) as second:
            assert second["workers"] == 2
            assert second["previous_workers"] == 4 and second["previous_mib"] == 12000
            with pytest.raises(pool.Busy), pool.claim(tmp_path, 7, 16000, workers=1, worker_mib=1):
                pytest.fail("The shared memory budget has been used")
        with pool.claim(tmp_path, 7, 16000, workers=9, worker_mib=1000) as other:
            assert other["workers"] == 3
            with pytest.raises(pool.Busy), pool.claim(tmp_path, 7, 16000, workers=1, worker_mib=1):
                pytest.fail("All CPU slots have been used")


@pytest.mark.parametrize("workers,mib", [(6, 5000), (7, 6000)])
def test_disagreeing_dispatchers_cannot_bypass_a_live_budget(tmp_path, workers, mib):
    with (
        pool.claim(tmp_path, 7, 5000, workers=1, worker_mib=500),
        pytest.raises(ValueError, match="budget"),
        pool.claim(tmp_path, workers, mib, workers=1, worker_mib=500),
    ):
        pass
    # Re-tuning a quiescent pool never needs a PID or state file cleanup.
    with pool.claim(tmp_path, workers, mib, workers=workers, worker_mib=1) as grant:
        assert grant["workers"] == workers


@pytest.mark.parametrize("bad", [0, -1, 2.5, False])
def test_invalid_budget_is_not_treated_as_unlimited(tmp_path, bad):
    for key in ("cpus", "mib", "workers", "worker_mib"):
        args = {"cpus": 2, "mib": 8000, "workers": 1, "worker_mib": 1000}
        with pytest.raises(ValueError), pool.claim(tmp_path, **(args | {key: bad})):
            pass


def test_claim_is_recovered_after_dispatcher_exits_without_cleanup(tmp_path):
    program = """import os,sys
from pathlib import Path
from mimicplayground.replay_pool import claim
with claim(Path(sys.argv[1]), 4, 8192, workers=3, worker_mib=2048):
    print('held', flush=True)
    sys.stdin.readline()
    os._exit(11)
"""
    env = os.environ | {"PYTHONPATH": str(Path(pool.__file__).resolve().parents[1])}
    with subprocess.Popen(
        [sys.executable, "-c", program, str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
        text=True,
    ) as child:
        assert child.stdout.readline().strip() == "held"
        with pool.claim(tmp_path, 4, 8192, workers=4, worker_mib=2048) as grant:
            assert grant["workers"] == 1
        child.communicate("\n", timeout=15)
        assert child.returncode == 11
    with pool.claim(tmp_path, 4, 8192, workers=4, worker_mib=2048) as grant:
        assert grant["workers"] == 4 and grant["previous_workers"] == 0


def test_pool_uses_per_dispatcher_slots_and_releases_them_on_errors(tmp_path):
    for _ in range(3):
        with (
            pytest.raises(RuntimeError, match="probe"),
            pool.claim(tmp_path, 4, 4000, workers=4, worker_mib=1000) as grant,
        ):
            assert grant["workers"] == 4
            raise RuntimeError("probe")
    assert len(list(tmp_path.iterdir())) <= 2


def test_identical_rollouts_cannot_run_twice_in_one_pool(tmp_path):
    inputs = {"policy": "A", "selection": {"batch": 96, "scope": "full"}}
    clone = {"selection": {"scope": "full", "batch": 96}, "policy": "A"}
    with pool.unique_replay(tmp_path, inputs, ("nominal",)):
        with (
            pytest.raises(pool.Busy, match="nominal"),
            pool.unique_replay(tmp_path, clone, ("dr", "nominal")),
        ):
            pytest.fail("One profile was already running")
        # The failed claim releases any profiles acquired before the collision.
        with (
            pool.unique_replay(tmp_path, inputs, ("delay20", "dr")),
            pool.unique_replay(tmp_path, inputs | {"policy": "B"}, ("nominal",)),
            pool.unique_replay(tmp_path / "other", inputs, ("nominal",)),
            pytest.raises(pool.Busy),
            pool.unique_replay(tmp_path, inputs, ("dr",)),
        ):
            pass
    with pool.unique_replay(tmp_path, clone, ("nominal", "delay20", "dr")):
        pass
    assert not list(tmp_path.rglob("*.active"))


def test_interrupted_replay_lock_does_not_block_a_restart(tmp_path):
    program = """import os,sys
from pathlib import Path
from mimicplayground.replay_pool import unique_replay
with unique_replay(Path(sys.argv[1]), {"key": "same"}, ("nominal",)):
    print("held", flush=True)
    sys.stdin.readline()
    os._exit(17)
"""
    env = os.environ | {"PYTHONPATH": str(Path(pool.__file__).resolve().parents[1])}
    with subprocess.Popen(
        [sys.executable, "-c", program, str(tmp_path)],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        assert child.stdout.readline().strip() == "held"
        with pytest.raises(pool.Busy), pool.unique_replay(tmp_path, {"key": "same"}, ("nominal",)):
            pass
        child.communicate("\n", timeout=15)
        assert child.returncode == 17
    with pool.unique_replay(tmp_path, {"key": "same"}, ("nominal",)):
        pass
    assert not list(tmp_path.rglob("*.active"))
