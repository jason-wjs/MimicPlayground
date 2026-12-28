"""Reserve both SMT siblings and check core activity around a latency replay."""

import fcntl
import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .compare import read
from .data import sha
from .evaluate import save


class Contended(RuntimeError):
    """Retry the whole latency replay when the core is free."""


def siblings(cpu, root=Path("/sys/devices/system/cpu")):
    spec = (root / f"cpu{cpu}/topology/thread_siblings_list").read_text().strip()
    group = set()
    for block in spec.split(","):
        lo, _, hi = block.partition("-")
        group.update(range(int(lo), int(hi or lo) + 1))
    if cpu not in group:
        raise ValueError("Inconsistent CPU topology")
    return tuple(sorted(group))


def busy(cpus, source=Path("/proc/stat")):
    # User and nice already include guest time. Idle and iowait use no core cycles.
    counters = {}
    wanted = {f"cpu{c}" for c in cpus}
    for line in source.read_text().splitlines():
        key, *ticks = line.split()
        if key in wanted and len(ticks) >= 8:
            counters[key] = sum(int(ticks[i]) for i in (0, 1, 2, 5, 6, 7))
    if set(counters) != wanted:
        raise ValueError("Missing CPU counters")
    return tuple(counters[f"cpu{c}"] for c in cpus)


def sample(cpus):
    activity = busy(cpus)
    return time.monotonic(), time.thread_time(), activity


@dataclass(frozen=True)
class Isolation:
    cpu: int
    core: tuple[int, ...]
    max_other_pct: float
    max_off_cpu_pct: float = 10.0

    def start(self):
        if os.sched_getaffinity(0) != {self.cpu}:
            raise ValueError("A latency replay must use the reserved CPU")
        return sample(self.core)

    def _other_pct(self, elapsed, own, delta, hz):
        if (
            not math.isfinite(elapsed)
            or elapsed <= 0
            or not math.isfinite(own)
            or own < 0
            or type(hz) is not int
            or hz <= 0
            or len(delta) != len(self.core)
            or any(type(t) is not int or t < 0 for t in delta)
        ):
            raise ValueError("Invalid CPU counters in latency isolation evidence")
        other = sum(
            max(0, t / hz - (own if c == self.cpu else 0)) for c, t in zip(self.core, delta, strict=True)
        )
        return 100 * other / elapsed

    def finish(self, start, path):
        after, thread, activity = self.start()
        elapsed = after - start[0]
        own = thread - start[1]
        delta = [b - a for a, b in zip(start[2], activity, strict=True)]
        hz = os.sysconf("SC_CLK_TCK")
        pct = self._other_pct(elapsed, own, delta, hz)
        if pct > self.max_other_pct:
            raise Contended(f"Measured {pct:.2f}% other CPU activity on the reserved core")
        off = 100 * max(0, 1 - own / elapsed)
        if off > self.max_off_cpu_pct:
            raise Contended(f"The measurement thread spent {off:.2f}% of the replay off CPU")
        save(
            path / "isolation.json",
            {
                "schema": "latency-isolation-v2",
                "summary_sha256": sha(path / "summary.json"),
                "cpu": self.cpu,
                "siblings": list(self.core),
                "wall_s": elapsed,
                "thread_s": own,
                "busy_ticks": delta,
                "ticks_per_s": hz,
                "other_pct": pct,
                "max_other_pct": self.max_other_pct,
                "off_cpu_pct": off,
                "max_off_cpu_pct": self.max_off_cpu_pct,
            },
        )

    def cached(self, path):
        proof = path / "isolation.json"
        if not proof.is_file():
            raise ValueError("Cached latency lacks isolation evidence")
        record = read(proof)
        if (
            record["schema"] != "latency-isolation-v2"
            or record["cpu"] != self.cpu
            or record["siblings"] != list(self.core)
            or read(path / "summary.json")["latency"]["affinity"] != [self.cpu]
            or record["summary_sha256"] != sha(path / "summary.json")
            or record["other_pct"]
            != self._other_pct(
                record["wall_s"], record["thread_s"], record["busy_ticks"], record["ticks_per_s"]
            )
            or not 0 <= record["other_pct"] <= record["max_other_pct"] <= 100
            or record["other_pct"] > self.max_other_pct
            or record["off_cpu_pct"] != 100 * max(0, 1 - record["thread_s"] / record["wall_s"])
            or not 0 <= record["off_cpu_pct"] <= record["max_off_cpu_pct"] <= 100
            or record["off_cpu_pct"] > self.max_off_cpu_pct
        ):
            raise ValueError("Incompatible latency isolation evidence")


def verify(path):
    """Verify the saved topology and counters on a host other than the test machine."""
    record = read(path / "isolation.json")
    core = record["siblings"]
    if (
        record.get("schema") != "latency-isolation-v2"
        or not isinstance(core, list)
        or any(type(c) is not int or c < 0 for c in core)
        or core != sorted(set(core))
        or type(record["cpu"]) is not int
        or record["cpu"] not in core
    ):
        raise ValueError("Invalid CPU topology in latency isolation evidence")
    Isolation(record["cpu"], tuple(core), record["max_other_pct"], record["max_off_cpu_pct"]).cached(path)


@contextmanager
def reserve(directory, cpu, max_other_pct, max_off_cpu_pct=10.0):
    if any(not math.isfinite(p) or not 0 <= p <= 100 for p in (max_other_pct, max_off_cpu_pct)):
        raise ValueError("Expected CPU activity limits between 0 and 100 percent")
    core = siblings(cpu)
    # Share one directory per host, including across containers with different hostnames.
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / f"cpu{core[0]}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Contended("Physical CPU core already reserved") from exc
        yield Isolation(cpu, core, max_other_pct, max_off_cpu_pct)
