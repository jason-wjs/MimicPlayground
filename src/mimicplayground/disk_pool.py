"""Cooperative disk admission for commands sharing a private local pool on one host."""

import argparse
import fcntl
import json
import os
import shutil
import socket
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def configure(operations):
    for name in ("capacity", "reserve"):
        c = operations.add_parser(
            name,
            help="Inspect disk budgets"
            if name == "capacity"
            else "Admit a local command before it acquires resources",
        )
        c.add_argument("--pool", type=Path, required=True, help="Existing private host-local directory")
        c.add_argument("--growth-mib", nargs=2, action="append", metavar=("DIR", "MIB"), required=True)
        c.add_argument(
            "--floor-mib", type=int, required=True, help="Minimum free MiB after outstanding writes"
        )
        if name == "reserve":
            c.add_argument(
                "--protect",
                action="append",
                type=Path,
                default=[],
                help="Additional input tree held by this command",
            )
            c.add_argument("command", nargs=argparse.REMAINDER, help="-- followed by trusted argv")


@contextmanager
def _locked(pool):
    fd = os.open(pool, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _scan(pool):
    records = []
    vacant = None
    for path in pool.glob("mplay-disk-*.slot"):
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd) as stream:
            record = json.load(stream)
            if record.get("host") != socket.gethostname():
                raise ValueError("Disk pool must be local to one host")
            if (
                not isinstance(record.get("growth"), dict)
                or not record["growth"]
                or any(not k.isdecimal() or type(v) is not int or v <= 0 for k, v in record["growth"].items())
                or type(record.get("floor")) is not int
                or record["floor"] < 0
                or not isinstance(record.get("paths"), list)
                or not record["paths"]
                or any(not Path(path).is_absolute() for path in record["paths"])
            ):
                raise ValueError("Invalid local disk reservation")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                records.append(record)
            else:
                vacant = path
    return records, vacant


def active(pool):
    with _locked(pool):
        return _scan(pool)[0]


def free_bytes(path):
    return shutil.disk_usage(path).free


def _budget(records, growth, floor):
    if floor < 0 or not growth:
        raise ValueError("Expected growth budgets and a nonnegative floor")
    amounts = Counter()
    paths = {}
    for root, mib in growth:
        root = Path(root).resolve(strict=True)
        if not root.is_dir() or int(mib) <= 0:
            raise ValueError("Expected an existing directory and positive growth in MiB")
        key = str(root.stat().st_dev)
        amounts[key] += int(mib) << 20
        paths[key] = root
    devices = {}
    for key, path in paths.items():
        others = [r for r in records if key in r["growth"]]
        reserved = sum(r["growth"][key] for r in others)
        margin = max([floor << 20] + [r["floor"] for r in others])
        free = free_bytes(path)
        devices[key] = {
            "free_bytes": free,
            "reserved_bytes": reserved,
            "requested_bytes": amounts[key],
            "floor_bytes": margin,
            "headroom_bytes": free - reserved - margin - amounts[key],
        }
    return devices


@contextmanager
def claim(pool, growth, floor, protect):
    # Keep the file descriptor open across exec. A killed launcher cannot leave a live reservation.
    with ExitStack() as stack:
        with _locked(pool):
            records, vacant = _scan(pool)
            budgets = _budget(records, growth, floor)
            if any(b["headroom_bytes"] < 0 for b in budgets.values()):
                raise OSError("Insufficient disk space after active reservations and floor")
            paths = [Path(p).resolve() for p, _ in growth] + [Path(p).resolve() for p in protect]
            record = {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "paths": list(map(str, paths)),
                "growth": {k: b["requested_bytes"] for k, b in budgets.items()},
                "floor": floor << 20,
            }
            slot = stack.enter_context(
                NamedTemporaryFile(dir=pool, mode="w", prefix=".preparing-disk-", delete=False)
            )
            fcntl.flock(slot, fcntl.LOCK_EX)
            json.dump(record, slot)
            slot.flush()
            os.replace(slot.name, vacant or pool / ("mplay-disk-" + Path(slot.name).name + ".slot"))
        yield slot.fileno()


def run(args):
    if args.operation == "capacity":
        records = active(args.pool)
        devices = _budget(records, args.growth_mib, args.floor_mib)
        return {
            "read_only": True,
            "devices": devices,
            "active": records,
            "fits": all(b["headroom_bytes"] >= 0 for b in devices.values()),
        }
    if len(args.command) < 2 or args.command[0] != "--":
        raise ValueError("Use -- followed by a trusted command")
    with claim(args.pool, args.growth_mib, args.floor_mib, args.protect) as fd:
        os.environ["MPLAY_DISK_FLOOR"] = json.dumps(
            [args.floor_mib << 20, [str(Path(path).resolve()) for path, _ in args.growth_mib]]
        )
        os.set_inheritable(fd, True)
        os.execvp(args.command[1], args.command[1:])


def check_floor():
    """Recheck actual capacity during cooperating replay work."""
    if "MPLAY_DISK_FLOOR" in os.environ:
        floor, paths = json.loads(os.environ["MPLAY_DISK_FLOOR"])
        for path in paths:
            if free_bytes(path) <= floor:
                raise OSError(f"Disk floor reached at {path}")
