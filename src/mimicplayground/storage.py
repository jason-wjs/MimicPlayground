"""Inspect explicit storage roots and replay jobs. These observations never authorize reclamation."""

import os
import stat
from collections import Counter
from pathlib import Path

from . import replay_queue


def configure(sub):
    parser = sub.add_parser(
        "storage", help="Inspect private storage and replay references without changing files"
    )
    operations = parser.add_subparsers(dest="operation", required=True)
    status = operations.add_parser("status", help="Count allocated file bytes and flag unsafe archive links")
    why = operations.add_parser("why", help="List symbolic links and unfinished jobs referring to a path")
    why.add_argument("target", type=Path)
    for p in (status, why):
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


def inspect(args):
    roots = _roots(args)
    focus = ()
    if args.operation == "why":
        focus = _aliases(args.target)
    queues = list(dict.fromkeys(q.resolve(strict=True) for q in args.queue))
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
    return result
