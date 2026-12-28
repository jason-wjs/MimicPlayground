"""Bounded access to one physical GPU. Data validation happens before admission."""

import csv
import fcntl
import math
import subprocess
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path
from statistics import mean


def configure(parser):
    parser.add_argument("--gpu-lock", type=Path, help="Advisory lock shared by jobs on this physical GPU")
    parser.add_argument("--wait-seconds", type=int, default=0, help="Maximum time to wait after data checks")
    parser.add_argument("--release-by", type=timestamp, help="ISO 8601 expiry including timezone")
    parser.add_argument("--sample-gpu", type=int, help="Record nvidia-smi at this interval in seconds (1–60)")


def timestamp(value):
    """Require a timezone so client and training host cannot disagree about a cutoff."""
    try:
        when = datetime.fromisoformat(value)
        if when.tzinfo is not None:
            return when.timestamp()
    except ValueError:
        pass
    raise ValueError("Use an ISO 8601 release time with timezone")


def device_mib(gpu):
    return int(
        subprocess.check_output(
            ["nvidia-smi", "-i", gpu, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
    )


@contextmanager
def reserve(gpu, budget, *, lock=None, wait=0, deadline=None):
    """Wait at most once per job, never borrow the next reservation's runtime."""
    if wait < 0 or not math.isfinite(wait) or (wait and lock is None):
        raise ValueError("A finite nonnegative wait requires a GPU lock")
    entered = time.monotonic()
    until = entered + wait

    def check_window():
        # Allow for recorder shutdown and the trainer's TERM → KILL grace period.
        if deadline is not None and time.time() + budget + 30 >= deadline:
            raise TimeoutError("The full training budget no longer fits before GPU release")

    with ExitStack() as stack:
        check_window()
        if lock is not None:
            handle = stack.enter_context(lock.open("a"))
            while True:
                check_window()
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    remaining = until - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Timed out waiting for a GPU lock") from None
                    time.sleep(min(remaining, 0.5))
            # Protect against a concurrent process not using the advisory lock.
            # The driver may release the previous process's allocations just
            # after the observer unlocks. Only use the existing wait allowance.
            end = min(until, time.monotonic() + 10)
            while (used := device_mib(gpu)) >= 64:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError(f"GPU {gpu} still has {used} MiB in use")
                time.sleep(min(remaining, 0.5))
                check_window()
            check_window()
        yield time.monotonic() - entered


def metrics(path):
    """Device occupancy is sampled, so the largest observed allocation is a lower bound."""
    busy = []
    peak = invalid = 0
    with path.open() as source:
        for row in csv.reader(source):
            try:
                percent, mib, _ = row
                percent, mib = int(percent), int(mib)
                if not 0 <= percent <= 100 or mib < 0:
                    raise ValueError
            except ValueError:
                invalid += 1
                continue
            busy.append(percent)
            peak = max(mib, peak)
    result = {"samples": len(busy), "invalid_samples": invalid}
    if busy:
        result.update(utilization_mean_pct=mean(busy), peak_sampled_mib=peak)
    return result


@contextmanager
def record(gpu, out, interval):
    if interval is None:
        yield
        return
    if not 1 <= interval <= 60:
        raise ValueError("GPU sample interval must be between 1 and 60 seconds")
    with (out / "gpu.csv").open("x") as csvfile, (out / "gpu.log").open("x") as log:
        cmd = [
            "nvidia-smi",
            "-i",
            gpu,
            "--query-gpu=utilization.gpu,memory.used,power.draw",
            "--format=csv,noheader,nounits",
            "-l",
            str(interval),
        ]
        sampler = subprocess.Popen(cmd, stdout=csvfile, stderr=log)
        try:
            yield
        finally:
            sampler.terminate()
            try:
                sampler.wait(timeout=3)
            except subprocess.TimeoutExpired:
                sampler.kill()
                sampler.wait()
