"""Inspect explicit storage roots and replay jobs. These observations never authorize reclamation."""

import os
import stat
from collections import Counter
from pathlib import Path

from . import disk_pool, replay_queue


def configure(sub):
    parser = sub.add_parser("storage", help="Inspect private storage or reserve space for a command")
    operations = parser.add_subparsers(dest="operation", required=True)
    status = operations.add_parser("status", help="Count allocated file bytes and flag unsafe archive links")
    why = operations.add_parser("why", help="List symbolic links and unfinished jobs referring to a path")
    why.add_argument("target", type=Path)
    disk_pool.configure(operations)
    plan = operations.add_parser("plan", help="Review scratch checkpoint duplicates, never remove files")
    plan.add_argument("target", type=Path, help="One completed scratch run")
    plan.add_argument("--archive", type=Path, required=True, help="Matching training archive")
    plan.add_argument("--replay", type=Path, help="Matching replay snapshot under a durable root")
    plan.add_argument("--pool", type=Path, required=True)
    plan.add_argument(
        "--managed",
        action="store_true",
        help="All readers cooperate on this host and all queues and roots are declared",
    )
    for p in (status, why, plan):
        p.add_argument(
            "--scratch", action="append", type=Path, default=[], help="Local run or cache directory"
        )
        p.add_argument("--persistent", action="append", type=Path, default=[], help="Durable directory")
        p.add_argument("--queue", action="append", type=Path, default=[], help="Replay queue to inspect")


def _overlap(a, b):
    return a.is_relative_to(b) or b.is_relative_to(a)


def _roots(args):
    roots = {}
    for role in ("scratch", "persistent"):
        for path in getattr(args, role):
            root = path.resolve(strict=True)
            if not root.is_dir() or path.is_symlink():
                raise ValueError(f"Expected a real storage directory: {path}")
            if roots.get(root) == role:
                continue
            if any(_overlap(root, other) for other in roots):
                raise ValueError("Storage roots overlap. Specify each directory tree once.")
            roots[root] = role
    if not roots:
        raise ValueError("Specify --scratch or --persistent to limit the scan")
    return roots


def _link(path, role, roots):
    # Check the immediate dependency too. A temporary link back to a durable
    # file still leaves a broken archive when its temporary directory goes away.
    first = Path(os.path.abspath(path.parent / os.readlink(path)))
    try:
        end = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return first, None, "unresolved"
    if role == "persistent":
        for dep in (first, end):
            if any(kind == "scratch" and dep.is_relative_to(root) for root, kind in roots.items()):
                return first, end, "scratch_dependency"
        if any(not any(dep.is_relative_to(r) for r in roots) for dep in (first, end)):
            return first, end, "outside"
    return first, end, None


def _raise(error):
    raise error


def _aliases(path):
    # An unresolved loop can still be named directly by a queue entry or a
    # second link. Preserve the literal path when there is no resolved name.
    try:
        return (path.absolute(), path.resolve())
    except (OSError, RuntimeError):
        return (path.absolute(),)


def _queue_references(queues, focus):
    counts, references, checked = Counter(), [], []
    for directory in queues:
        if not directory.is_dir():
            raise ValueError(f"Missing replay queue: {directory}")
        status = replay_queue.status(directory)
        checked.append({"path": str(directory), "counts": status["counts"]})
        for item in status["jobs"]:
            if item["state"] == "done":
                continue
            counts[item["state"]] += 1
            if not focus:
                continue
            fields = []
            for name in replay_queue.PATHS:
                if name in item["job"]:
                    path = Path(item["job"][name])
                    if any(_overlap(p, target) for p in _aliases(path) for target in focus):
                        fields.append(name)
            if fields:
                references.append(
                    {"queue": str(directory), "id": item["id"], "state": item["state"], "fields": fields}
                )
    return checked, dict(counts), references


def _queues(args):
    queues = list(args.queue)
    if args.operation == "plan":
        internal = args.target / "benchmark-queue"
        if os.path.lexists(internal):
            queues.append(internal)
    return list(dict.fromkeys(q.resolve(strict=True) for q in queues))


def inspect(args):
    if args.operation in ("reserve", "capacity"):
        return disk_pool.run(args)
    roots = _roots(args)
    focus = ()
    if args.operation in ("why", "plan"):
        focus = _aliases(args.target)
    queues = _queues(args)
    checked, pending, jobs = _queue_references(queues, focus)
    # Key on device and inode. Allocated size can change during a scan.
    # Remember only multiply linked files to bound memory for large datasets.
    seen, problems = {}, Counter()
    totals = Counter(files=0, logical_bytes=0, symlinks=0, special=0)
    unique = allocated = 0
    entries, examples, links = [], [], []
    for root, role in roots.items():
        counts = Counter(files=0, logical_bytes=0, symlinks=0, special=0)
        local_bytes = 0
        for directory, dirs, files, fd in os.fwalk(root, onerror=_raise, follow_symlinks=False):
            for name in dirs + files:
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                if stat.S_ISDIR(info.st_mode):
                    continue
                if stat.S_ISREG(info.st_mode):
                    counts["files"] += 1
                    counts["logical_bytes"] += info.st_size
                    previous = None
                    if info.st_nlink > 1:
                        inode = (info.st_dev, info.st_ino)
                        previous = seen.get(inode)
                        seen[inode] = root
                    if previous != root:
                        local_bytes += info.st_blocks * 512
                    if previous is None:
                        allocated += info.st_blocks * 512
                        unique += 1
                elif stat.S_ISLNK(info.st_mode):
                    counts["symlinks"] += 1
                    path = Path(directory) / name
                    first, end, issue = _link(path, role, roots)
                    record = {"path": str(path), "to": str(first), "resolved": str(end) if end else None}
                    if issue:
                        problems[issue] += 1
                        if len(examples) < 20:
                            examples.append(record | {"issue": issue})
                    if focus:
                        destinations = (first, end) if end else _aliases(first)
                        if any(_overlap(dep, t) for dep in destinations for t in focus):
                            links.append(record)
                else:
                    counts["special"] += 1
        entries.append({"path": str(root), "role": role, "allocated_bytes": local_bytes, **counts})
        totals.update(counts)
    totals["unique_files"] = unique
    totals["allocated_bytes"] = allocated
    result = {
        "schema": "storage-inventory-v1",
        "read_only": True,
        "scope": "Explicit roots and queues only. Open files, other processes and future reads are unknown.",
        "roots": entries,
        "totals": dict(totals),
        "issues": {"counts": dict(problems), "examples": examples},
        "queues_checked": checked,
        "unfinished_jobs": pending,
    }
    if focus:
        result["references"] = {"target": str(focus[0]), "links": links, "jobs": jobs}
    if args.operation == "plan":
        result.update(_plan(args, roots, result))
    return result


def _plan(args, roots, inventory):
    """Only explicit ledger weights can enter manual review, never a run directory."""
    from copy import copy

    from . import archive, replay_archive
    from .compare import read
    from .data import sha

    src = args.target.resolve(strict=True)
    refs = inventory["references"]
    result = {"decision": "unknown", "review": [], "training_archive": str(args.archive)}

    def within(path, role):
        absolute = path.absolute()
        return absolute == path.resolve(strict=True) and any(
            kind == role and absolute.is_relative_to(root) for root, kind in roots.items()
        )

    if not within(args.target, "scratch"):
        return result | {"decision": "retain", "reason": "Target is not an explicit plain scratch run"}

    def readers():
        return [r for r in disk_pool.active(args.pool) if any(_overlap(src, Path(p)) for p in r["paths"])]

    holders = readers()
    if holders or refs["links"] or refs["jobs"]:
        return result | {
            "decision": "busy",
            "holders": holders,
            "reason": "Queue, link or reservation references the run",
        }
    if not args.managed or inventory["issues"]["counts"]:
        return result | {"reason": "Unknown readers or unsafe archive links"}
    try:
        if not within(args.archive, "persistent"):
            raise ValueError("Expected an independent durable training archive")
        ledger = read(src / "checkpoints.json")
        if not isinstance(ledger, list) or any(
            not isinstance(row, dict)
            or not isinstance(row.get("file"), str)
            or not archive.CKPT.fullmatch(row["file"])
            for row in ledger
        ):
            raise ValueError("Expected a timed checkpoint ledger")
        paths = [src / "weights" / row["file"] for row in ledger]

        durable = [args.archive / "weights" / p.name for p in paths]
        if src.samefile(args.archive) or any(a.samefile(b) for a, b in zip(paths, durable, strict=True)):
            raise ValueError("Archive aliases the only copy")

        def stamps():
            return [
                (s.st_dev, s.st_ino, s.st_ctime_ns, s.st_nlink)
                for s in (
                    p.lstat()
                    for p in [
                        src,
                        args.archive,
                        *paths,
                        *durable,
                        src / "run.json",
                        args.archive / archive.INDEX,
                    ]
                )
            ]

        before = stamps()
        manifest = archive._inventory(src)
        result["training"] = archive.verify(args.archive, expected=manifest)
        result["run_sha256"] = manifest["files"]["run.json"]["sha256"]
        if args.replay:
            if not within(args.replay, "persistent"):
                raise ValueError("Expected a durable replay archive")
            anchor = next(root for root in roots if args.replay.absolute().is_relative_to(root))
            result["replay"] = replay_archive.verify(args.replay, link_root=anchor)
            for name in ("run.json", "checkpoints.json"):
                if sha(args.replay / name) != manifest["files"][name]["sha256"]:
                    raise ValueError("Replay belongs to a different run")
        if (
            read(src / "checkpoints.json") != ledger
            or sha(src / "checkpoints.json") != manifest["files"]["checkpoints.json"]["sha256"]
            or before != stamps()
        ):
            raise ValueError("Training files changed during verification")
        if any(stamp[3] != 1 for stamp in before[2:]):
            raise ValueError("Hard-linked checkpoints require separate review")
        # Links from other sessions can appear without changing the run directory.
        again = copy(args)
        again.operation = "why"
        again.queue = _queues(args)
        latest = inspect(again)
        late = latest["references"]
        holders = readers()
        if late["jobs"] or late["links"] or holders:
            return result | {
                "decision": "busy",
                "holders": holders,
                "references": late,
                "reason": "New references during verification",
            }
        if latest["issues"]["counts"] or before != stamps():
            raise ValueError("Dependencies or training files changed during verification")
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        return result | {"reason": str(exc)}
    return result | {
        "decision": "review",
        "review": [str(p.relative_to(src)) for p in paths],
        "reason": "Matching timed weights only. Recheck all readers before manual action.",
    }
