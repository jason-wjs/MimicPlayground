"""A finite, resumable CPU queue with one dispatcher per directory."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import time
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path

from . import latency_guard, quality, replay_pool
from .catalog import BONES
from .compare import read
from .data import sha
from .evaluate import save, selection
from .full import TAXONOMY
from .score import STAGES, score_run

CGROUP = Path("/sys/fs/cgroup")
PATHS = ("run", "store", "python", "party", "xml", "failures_from", "adapter", "reuse_from")
SELECTION_FILES = ("library.json", "states.npy", "evaluation.npz", "selection.json", "index.json", TAXONOMY)


def _store_stamp(store):
    tokens = []
    for name in SELECTION_FILES:
        try:
            st = (store / name).stat()
        except FileNotFoundError:
            tokens.append(None)
        else:
            tokens.append((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    return tuple(tokens)


def verified_selections():
    """Reuse at most two verified views during one drain of a trusted, immutable store."""

    @lru_cache(maxsize=2)
    def checked(store, split, raw, stamp):
        result = selection(store, split, raw)
        if _store_stamp(store) != stamp:
            raise ValueError("Motion store changed during validation")
        return result

    def select(store, split, raw):
        if store is None:
            return selection(None, split, raw)
        store = store.resolve()
        identity, bounds = checked(store, split, raw, _store_stamp(store))
        # The evaluator sorts by clip length. Never change future jobs' input order.
        return dict(identity), list(bounds)

    return select


class MemoryPressure(RuntimeError):
    """Stop dispatching while the next allocation would consume the memory reserve."""


def _cgroups():
    # Container runtimes may expose either a delegated root or a unified host hierarchy.
    for row in Path("/proc/self/cgroup").read_text().splitlines():
        if row.startswith("0::"):
            path = CGROUP / row[3:].lstrip("/")
            if path.is_dir() and ".." not in path.parts:
                while path != CGROUP:
                    yield path
                    path = path.parent
    yield CGROUP


def _cache_credit(cg, current):
    stat = {k: int(v) for k, v in (s.split() for s in (cg / "memory.stat").read_text().splitlines())}
    inactive = min(current, stat.get("inactive_file", 0))
    if "file" not in stat:
        return inactive
    unavailable = sum(stat.get(k, 0) for k in ("shmem", "file_mapped", "file_dirty", "file_writeback"))
    clean = max(0, min(current, stat["file"] - unavailable))
    inactive = min(inactive, clean)
    # A recent sequential scan can leave hundreds of GiB on the active list.
    # Only budget a fraction of the clean remainder when reclaim is not stalling.
    pressure = cg / "memory.pressure"
    if pressure.is_file():
        for line in pressure.read_text().splitlines():
            if line.startswith("some avg10=0.00 "):
                return inactive + min(clean - inactive, stat.get("active_file", 0)) // 8
    return inactive


def limits(root=None, *, host_mib=None, affinity=None):
    """Bound worker estimates by host availability, cgroup limits and reclaim stalls."""
    cpus = affinity if affinity is not None else len(os.sched_getaffinity(0))
    quota_cpus = None
    if host_mib is None:
        host_mib = next(
            int(s.split()[1]) // 1024
            for s in Path("/proc/meminfo").read_text().splitlines()
            if s.startswith("MemAvailable:")
        )
    available = host_mib
    for cg in _cgroups() if root is None else [root]:
        if (cg / "cpu.max").exists():
            quota, period = (cg / "cpu.max").read_text().split()
            if quota != "max":
                count = max(1, int(quota) // int(period))
                quota_cpus = min(quota_cpus or count, count)
        if not (cg / "memory.max").exists():
            continue
        maximum = (cg / "memory.max").read_text().strip()
        if maximum == "max":
            continue
        current = int((cg / "memory.current").read_text())
        reclaim = _cache_credit(cg, current)
        available = min(available, (int(maximum) - current + reclaim) // (1 << 20))
    quota_cpus = quota_cpus or os.cpu_count() or cpus
    return {"cpus": min(cpus, quota_cpus), "quota_cpus": quota_cpus, "available_mib": max(available, 0)}


def capacity(free, *, workers, reserve_cpus, reserve_mib, worker_mib):
    if min(workers, reserve_cpus, reserve_mib) < 0 or worker_mib < 1:
        raise ValueError("Invalid CPU or memory allowance")
    count = min(free["cpus"], max(1, free.get("quota_cpus", free["cpus"]) - reserve_cpus))
    by_memory = (free["available_mib"] - reserve_mib) // worker_mib
    if by_memory < 1:
        raise MemoryPressure("Insufficient memory for one worker and the configured reserve")
    return min(count, workers or count, by_memory)


def admission_limits(options):
    """Optionally apply shared-host ceilings to the dispatcher's own cgroup v2 readings."""
    cap = getattr(options, "max_anon_shmem_slab_mib", None)
    pause = getattr(options, "pause_on_full_psi", False)
    if cap is None and not pause:
        return limits()
    cg = next(_cgroups())
    try:
        free = limits()
        if pause:
            lines = (cg / "memory.pressure").read_text().splitlines()
            (row,) = (line for line in lines if line.startswith("full "))
            avg = float(dict(field.split("=") for field in row.split()[1:])["avg60"])
            if not math.isfinite(avg) or not 0 <= avg <= 100:
                raise ValueError("Invalid full avg60")
            if avg:
                raise MemoryPressure(f"Memory PSI full avg60 is {avg}%")
        if cap is not None:
            stats = dict(line.split() for line in (cg / "memory.stat").read_text().splitlines())
            values = [int(stats[k]) for k in ("anon", "shmem", "slab")]
            if min(values) < 0:
                raise ValueError("Invalid memory.stat counters")
            # Round usage up. Clean page cache cannot offset this separate limit.
            remaining = ((cap << 20) - sum(values)) // (1 << 20)
            if remaining < 1:
                raise MemoryPressure(f"Less than one MiB below the anon + shmem + slab cap of {cap} MiB")
            free = free | {"available_mib": min(free["available_mib"], remaining)}
        return free
    except (OSError, KeyError, ValueError) as e:
        raise MemoryPressure("Missing or invalid cgroup memory readings") from e


def await_memory(minimum_mib, seconds, *, options=None):
    """Allow short page-cache reclamation stalls to clear before blocking a job."""
    if not math.isfinite(seconds) or seconds < 0 or minimum_mib < 0:
        raise ValueError("Use nonnegative memory and a finite wait")
    until = time.monotonic() + seconds
    while True:
        try:
            free = admission_limits(options)
            if free["available_mib"] >= minimum_mib:
                return free
            reason = f"Memory headroom is below {minimum_mib} MiB"
        except MemoryPressure as e:
            reason = str(e)
        remaining = until - time.monotonic()
        if remaining <= 0:
            raise MemoryPressure(reason)
        time.sleep(min(1, remaining))


@contextmanager
def _lock(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield fd
    finally:
        os.close(fd)


def add(args):
    stage, reuse = args.stage, args.reuse_nominal
    gates = getattr(args, "gates", None)
    level = getattr(args, "unresolved", None)
    fast = getattr(args, "fail_fast", False)
    if fast and (stage != "nominal" or level != "100" or args.smoke or args.batch < 2):
        raise ValueError(
            "--fail-fast requires --stage nominal --unresolved 100 with a store and --batch >= 2"
        )
    if getattr(args, "reuse_from", None) and (
        stage not in ("nominal", "final") or reuse or fast or level or args.smoke
    ):
        raise ValueError(
            "--reuse-from requires a real nominal or final job without other reuse or certification"
        )
    if stage == "quality":
        if (
            gates is None
            or args.smoke
            or args.select not in (None, ["next"])
            or level is not None
            or reuse
            or args.failures_from
        ):
            raise ValueError("Use --stage quality with --gates, --store and no other replay selectors")
    elif gates is not None:
        raise ValueError("--gates requires --stage quality")
    if reuse and stage != "final":
        raise ValueError("--reuse-nominal is only available for the final stage")
    if args.batch < 1 or args.stage in ("tail", "witness") and not args.failures_from:
        raise ValueError("Provide a positive batch and a baseline for the tail or witness stage")
    if args.smoke and args.stage != "final":
        raise ValueError("Synthetic runs only support the final smoke check")
    if not (args.run / "run.json").is_file():
        raise ValueError("Submit a run after its training manifest has been created")
    # Resolving the interpreter symlink loses the virtual environment.
    job = {k: str(v.absolute()) for k in PATHS if (v := getattr(args, k, None)) is not None}
    if args.stage == "witness" and args.failures_from.is_file():
        job["nomination_sha256"] = sha(args.failures_from)
    if level is not None:
        if args.stage in ("final", "latency") or args.smoke or level not in BONES.milestones:
            raise ValueError("Use --unresolved only for nominal coverage or subset stages")
        job["unresolved"] = level
    default = ["all"] if args.smoke or level is not None else ["last"]
    selection = args.select or default
    if stage == "quality":
        from .boards import quality_target

        bounds = read(gates)
        if not quality.valid(bounds):
            raise ValueError("Invalid quality gates")
        pending = quality_target(args.run, bounds)
        if not pending:
            args.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            return {"state": "skipped", "reason": "no_unresolved_quality_checkpoint", "quality_gates": bounds}
        filename, stage = pending
        selection = [filename]
        reuse = stage == "final"
        job["quality_gates"] = bounds
    if "next" in selection:
        from .boards import unresolved

        if selection != ["next"] or level is None or args.stage != "nominal":
            raise ValueError("Use --select next alone with --stage nominal and --unresolved")
        # Pin before hashing so a retry keeps the explicit file's identity.
        pending, _ = unresolved(args.run, level)
        if not pending:
            args.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            return {"state": "skipped", "reason": "no_unresolved_checkpoint", "unresolved": level}
        selection = [pending[0]]
    job.update(stage=stage, select=selection, batch=args.batch)
    if fast:
        job["fail_fast"] = True
    if reuse:
        job["reuse_nominal"] = True
    ident = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()
    args.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = args.directory / f"{ident}.json"

    def existing():
        item = read(path)
        if item.get("id") != ident or item.get("job") != job:
            raise ValueError("Queued job differs from the submitted identity")
        return item

    # Publish the immutable job atomically. Adding a duplicate leaves its state untouched.
    if path.exists():
        return existing()
    temp = path.with_suffix(f".{os.getpid()}.new")
    item = {
        "id": ident,
        "job": job,
        "priority": args.priority,
        "submitted": time.time(),
        "state": "queued",
        "attempts": 0,
    }
    save(temp, item)
    try:
        os.link(temp, path)
    except FileExistsError:
        return existing()
    finally:
        temp.unlink(missing_ok=True)
    return item


def _jobs(directory):
    return sorted(
        (read(p) for p in directory.glob("[0-9a-f]" * 64 + ".json")),
        key=lambda j: (j["priority"], j["submitted"]),
    )


def status(directory):
    jobs = _jobs(directory)
    return {"counts": dict(Counter(j["state"] for j in jobs)), "jobs": jobs}


def _args(item):
    job = item["job"]
    paths = {k: Path(job[k]) if k in job else None for k in PATHS}
    return argparse.Namespace(**(job | paths))


def _training_guard(options):
    from .disk_pool import check_floor

    try:
        check_floor()
    except OSError as exc:
        raise replay_pool.Busy(str(exc)) from exc
    for path in getattr(options, "yield_to_training", ()):
        try:
            with path.open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError as exc:
            raise replay_pool.Busy(f"Training lock is busy or unavailable: {path}") from exc


def _execute(item, options, path, select):
    _training_guard(options)
    args = _args(item)
    args.selection = select
    train = read(args.run / "run.json")
    if train["status"] in ("ready", "running", "validating"):
        item["state"] = "waiting"
        return
    if train["status"] != "completed":
        raise ValueError("Training did not complete")
    latency = args.stage == "latency"
    affinity = os.sched_getaffinity(0)
    if latency and options.latency_cpu not in affinity:
        raise ValueError("Choose one available --latency-cpu for latency measurements")
    pause = options.memory_wait_seconds
    minimum = 1 if latency else getattr(options, "min_workers", 1)
    free = await_memory(options.reserve_mib + minimum * options.worker_mib, pause, options=options)
    sample = getattr(options, "cpu_sample", None)
    if sample is None and getattr(options, "sample_seconds", 0):
        from .replay_capacity import admission_sample

        sample = admission_sample(options)
        # Memory can change during the CPU sampling interval.
        free = admission_limits(options)
    if sample is not None:
        if sample["worker_cap"] < minimum:
            reason = sample.get("reason") or (
                "CPU throttled"
                if sample["throttled"]
                else f"CPU sample allows {sample['worker_cap']} workers"
            )
            raise replay_pool.Busy(f"{reason}, need at least {minimum}")
        free = free | {"cpu_sample": sample}
    workers = capacity(
        free,
        workers=options.workers,
        reserve_cpus=options.reserve_cpus,
        reserve_mib=options.reserve_mib,
        worker_mib=options.worker_mib,
    )
    args.workers = 1 if latency else workers
    if sample is not None:
        args.workers = min(args.workers, sample["worker_cap"])
    if args.workers < minimum:
        raise replay_pool.Busy(f"CPU capacity allows {args.workers} workers, need at least {minimum}")
    args.resume = not latency
    args.verify_cached = True

    def guard():
        _training_guard(options)
        await_memory(options.reserve_mib, pause, options=options)

    args.guard = guard
    pool = getattr(options, "pool", None)
    args.replay_pool = pool
    reservation = (
        replay_pool.claim(
            pool,
            options.pool_cpus,
            options.pool_mib,
            workers=args.workers,
            worker_mib=options.worker_mib,
            min_workers=minimum,
        )
        if pool is not None
        else nullcontext()
    )
    with reservation as grant:
        _training_guard(options)
        if grant:
            args.workers = grant["workers"]
            free = free | {"pool": grant}
        _score(item, options, path, args, free, affinity)


def _score(item, options, path, args, free, affinity):
    latency = args.stage == "latency"
    item.pop("error", None)
    item.update(
        state="running",
        attempts=item["attempts"] + 1,
        started=time.time(),
        workers=args.workers,
        resources=free,
    )
    save(path, item)
    try:
        if latency:
            os.sched_setaffinity(0, {options.latency_cpu})
        directory = getattr(options, "latency_lock_dir", None)
        limit = getattr(options, "max_other_cpu_pct", None)
        off_limit = getattr(options, "max_off_cpu_pct", None)
        if latency and directory is None and (limit is not None or off_limit is not None):
            raise ValueError("Use CPU isolation limits with --latency-lock-dir")
        lease = (
            latency_guard.reserve(
                directory,
                options.latency_cpu,
                10.0 if limit is None else limit,
                10.0 if off_limit is None else off_limit,
            )
            if latency and directory is not None
            else nullcontext()
        )
        with lease as args.isolation:
            item["result"] = score_run(args)
        item.update(state="done", finished=time.time())
    finally:
        if latency:
            os.sched_setaffinity(0, affinity)


def _eligible(options, attempted):
    # A prior running record is safe to retry once its dispatcher lock is gone.
    for item in _jobs(options.directory):
        if item["id"] in attempted or item["state"] == "done":
            continue
        if item["state"] != "failed" or options.retry:
            yield item


def _attempt(item, options, select):
    path = options.directory / f"{item['id']}.json"
    for old in ("finished", "error", "result"):
        item.pop(old, None)
    try:
        _execute(item, options, path, select)
    except replay_pool.Duplicate as e:
        item.update(state="blocked", error=str(e))
        save(path, item)
        return False  # Other jobs can use the available capacity.
    except (MemoryPressure, latency_guard.Contended, replay_pool.Busy) as e:
        item.update(state="blocked", error=str(e))
    except Exception as e:  # noqa: BLE001 - isolate backend failures at the job boundary
        item.update(state="failed", error=f"{type(e).__name__}: {e}", finished=time.time())
    save(path, item)
    return item["state"] == "blocked"


def _serial(options):
    attempted = set()
    select = verified_selections() if getattr(options, "cache_selections", False) else selection
    while not options.limit or len(attempted) < options.limit:
        item = next(_eligible(options, attempted), None)
        if item is None or _attempt(item, options, select):
            break
        attempted.add(item["id"])


def validate_resources(options):
    if min(options.workers, options.reserve_cpus, options.reserve_mib) < 0:
        raise ValueError("Invalid CPU or memory allowance")
    duration = getattr(options, "sample_seconds", 0)
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("Use a finite nonnegative sample duration")
    if options.worker_mib < 1:
        raise ValueError("Use a positive --worker-mib estimate")
    cap = getattr(options, "max_anon_shmem_slab_mib", None)
    if cap is not None and cap < 1:
        raise ValueError("Use a positive --max-anon-shmem-slab-mib ceiling")
    pool = getattr(options, "pool", None)
    cpus, mib = getattr(options, "pool_cpus", None), getattr(options, "pool_mib", None)
    if any(v is not None for v in (pool, cpus, mib)) and (
        pool is None or cpus is None or mib is None or cpus < 1 or mib < options.worker_mib
    ):
        raise ValueError("Specify --pool, --pool-cpus and --pool-mib with room for at least one worker")
    parallel = getattr(options, "parallel_jobs", 1)
    if parallel < 1:
        raise ValueError("Use a positive --parallel-jobs count")
    minimum = getattr(options, "min_workers", 1)
    if minimum < 1 or (options.workers and minimum > options.workers):
        raise ValueError("Use a positive --min-workers no larger than the worker cap")
    if pool is not None and minimum > min(cpus, mib // options.worker_mib):
        raise ValueError("The shared pool cannot accommodate --min-workers")


def run_stages(options, stages):
    """Run only these submissions in order, rechecking cached evidence on every retry."""
    validate_resources(options)
    options = argparse.Namespace(**vars(options), directory=options.run / "benchmark-queue")
    options.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _lock(options.directory):
        items = []
        for priority, stage in enumerate(stages):
            request = argparse.Namespace(**vars(options), priority=priority, stage=stage, select=None)
            if stage == "latency":
                request.reuse_from = None
            request.gates = None  # Report limits never narrow the final replay.
            request.reuse_nominal = stage == "final" and options.reuse_nominal
            items.append(add(request))
        for item in items:
            _attempt(item, options, selection)
            if item["state"] != "done":
                stage = item["job"]["stage"]
                raise RuntimeError(
                    f"{stage} replay {item['state']}: {item.get('error', 'training incomplete')}"
                )


def drain(options):
    validate_resources(options)
    with _lock(options.directory) as lock:
        if getattr(options, "parallel_jobs", 1) == 1:
            _serial(options)
        else:
            from .replay_parallel import drain_independent

            drain_independent(options, lock)
    return status(options.directory)


def configure_inputs(c, default_xml):
    c.add_argument("run", type=Path)
    c.add_argument("--python", type=Path, required=True)
    c.add_argument("--xml", type=Path, default=default_xml)
    c.add_argument("--party", type=Path)
    c.add_argument("--adapter", type=Path, help="Trusted external training adapter for export")
    c.add_argument("--batch", type=int, default=96)
    c.add_argument("--reuse-from", type=Path, help="Verified full replay in another copy of this run")
    c.add_argument("--reuse-nominal", action="store_true", help="Verify and reuse a completed nominal stage")
    mode = c.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--store", type=Path)


def configure(sub, default_xml):
    q = sub.add_parser("queue", help="Queue, prioritize and resume CPU replays of timed checkpoints")
    commands = q.add_subparsers(dest="operation", required=True)
    c = commands.add_parser("add", help="Submit a training job after its manifest is ready")
    c.add_argument("directory", type=Path)
    configure_inputs(c, default_xml)
    c.add_argument("--stage", choices=(*STAGES, "quality"), default="final")
    c.add_argument(
        "--fail-fast",
        action="store_true",
        help="For nominal --unresolved 100, stop work on each save after the first failed batch",
    )
    c.add_argument("--gates", type=Path, help="With --stage quality, pin the next nominal or stress replay")
    c.add_argument("--failures-from", type=Path)
    c.add_argument(
        "--select",
        nargs="+",
        help="last, all, checkpoint files, or next for --stage nominal --unresolved or --stage quality",
    )
    c.add_argument(
        "--unresolved",
        choices=tuple(BONES.milestones),
        help="At dispatch, keep only saves still relevant to the first nominal pass (default selection: all)",
    )
    c.add_argument("--priority", type=int, default=50, help="Smaller numbers run first")
    c = commands.add_parser("run", help="Drain ready jobs once, with a single CPU pool")
    c.add_argument("directory", type=Path)
    configure_resources(c)
    c.add_argument(
        "--parallel-jobs", type=int, default=1, help="Share the worker cap across independent runs"
    )
    c.add_argument(
        "--yield-to-training",
        type=Path,
        action="append",
        default=[],
        help="Defer when this pre-created local GPU training lock is held (repeatable)",
    )
    c.add_argument("--retry", action="store_true")
    c.add_argument("--cache-selections", action="store_true", help="Reuse verified immutable local stores")
    c.add_argument("--limit", type=int, default=0, help="Maximum jobs to inspect, 0 drains all ready jobs")
    c = commands.add_parser(
        "reuse-plan", help="Check trusted queues for reusable full replays without dispatching"
    )
    c.add_argument("queues", type=Path, nargs="+")
    c.add_argument("--workers", type=int, default=1)
    c = commands.add_parser("status")
    c.add_argument("directory", type=Path)
    c = commands.add_parser("capacity", help="Inspect CPU and memory limits without reserving workers")
    configure_resources(c, inspect=True)
    c = commands.add_parser("progress", help="Estimate remaining full-library work from private batches")
    c.add_argument("directory", type=Path)
    c.add_argument("additional", metavar="QUEUE", type=Path, nargs="*", help="Other queues on this host")
    c.add_argument("--since", type=Path, help="Measure only work completed since a previous progress JSON")
    c.add_argument("--readers", type=int, default=1, help="Concurrent readers for sealed replay batches")
    c.add_argument(
        "--counters-only", action="store_true", help="Read clip counters without batch checks or projections"
    )
    c.add_argument(
        "--steps-per-core-s", type=float, help="Estimate core hours for single-checkpoint full replays"
    )


def configure_resources(c, *, inspect=False):
    c.add_argument("--workers", type=int, default=0, help="Worker cap, 0 uses available cores")
    c.add_argument(
        "--min-workers", type=int, default=1, help="Minimum workers per replay at admission, except latency"
    )
    c.add_argument("--reserve-cpus", type=int, default=2)
    c.add_argument(
        "--sample-seconds",
        type=float,
        default=0,
        help="Estimate spare CPU from cgroup usage"
        if inspect
        else "Limit new workers by sampled spare CPU after the reserve. Zero disables sampling",
    )
    c.add_argument("--reserve-mib", type=int, default=4096)
    c.add_argument("--worker-mib", type=int, default=1536)
    c.add_argument(
        "--max-anon-shmem-slab-mib",
        type=int,
        help="Additional limit on the sum of cgroup anon, shmem and slab, including worker estimates",
    )
    c.add_argument(
        "--pause-on-full-psi", action="store_true", help="Pause if cgroup memory PSI full avg60 is positive"
    )
    c.add_argument("--pool", type=Path, help="Shared admission directory for queues on this host")
    c.add_argument("--pool-cpus", type=int, help="Concurrent worker limit across this pool")
    c.add_argument("--pool-mib", type=int, help="Total worker memory estimates allowed across this pool")
    if inspect:
        return
    c.add_argument(
        "--memory-wait-seconds", type=int, default=0, help="Wait for memory headroom before blocking"
    )
    c.add_argument("--latency-cpu", type=int)
    c.add_argument("--latency-lock-dir", type=Path, help="Share a physical core lock and verify isolation")
    c.add_argument(
        "--max-off-cpu-pct", type=float, help="Limit replay time off CPU (default 10%% with a lock)"
    )
    c.add_argument(
        "--max-other-cpu-pct", type=float, help="Limit other work per core (default 10%% with a lock)"
    )


def _progress(args, estimate=None):
    from .replay_progress import brief

    readers = getattr(args, "readers", 1)
    counters = getattr(args, "counters_only", False)
    if counters and (getattr(args, "since", None) or readers != 1 or estimate is not None):
        raise ValueError("Omit --since, --steps-per-core-s and extra --readers with --counters-only")
    previous = read(args.since) if getattr(args, "since", None) else None
    options = {"readers": readers, "estimate": estimate, "counters_only": counters}
    if not getattr(args, "additional", None):
        if previous is not None and "jobs" not in previous:
            raise ValueError("Expected a single-queue progress snapshot")
        return brief(status(args.directory), previous, **options)

    paths = [p.resolve() for p in (args.directory, *args.additional)]
    if not all(p.is_dir() for p in paths):
        raise ValueError("Queue directory does not exist")
    if len({p.name for p in paths}) != len(paths):
        raise ValueError("Multiple queues need distinct directory names")
    if previous is not None and "queues" not in previous:
        raise ValueError("Expected a multi-queue progress snapshot")
    totals, queues = Counter(), {}
    for path in paths:
        prior = previous["queues"].get(path.name, {"jobs": []}) if previous is not None else None
        snapshot = brief(status(path), prior, **options)
        totals.update(snapshot["counts"])
        queues[path.name] = snapshot
    return {"counts": dict(totals), "queues": queues}


def queue(args):
    if args.operation == "reuse-plan":
        from .recovery import reuse_plan

        return reuse_plan(args.queues, args.workers)
    if args.operation == "capacity":
        from .replay_capacity import inspect

        return inspect(args)
    if args.operation == "add":
        return add(args)
    if not args.directory.is_dir():
        raise ValueError("Queue directory does not exist")
    if args.operation == "progress":
        from .replay_progress import WorkEstimate

        rate = getattr(args, "steps_per_core_s", None)
        estimate = WorkEstimate(rate) if rate is not None else None
        result = _progress(args, estimate)
        if estimate is not None:
            result["work"] = estimate.summary()
        return result
    return status(args.directory) if args.operation == "status" else drain(args)
