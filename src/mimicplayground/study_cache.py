"""Prepare independent copies of the same trusted compiler cache for training studies."""

import argparse
import hashlib
import json
import shutil
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

from .data import sha
from .nominations import valid_digest

TREES = {
    "mimicnow": ("cuda", "mn"),
    "partymimic": ("cuda", "inductor", "triton", "warp"),
    "xmimic": ("cuda", "xmimic", "nablaengine"),
}
RECORD = "cache-start.json"


def _entries(root, name):
    path = root / name
    mode = path.lstat().st_mode
    if stat.S_ISDIR(mode):
        yield (name, "directory", stat.S_IMODE(mode))
        for sub in sorted(path.iterdir()):
            yield from _entries(root, sub.relative_to(root).as_posix())
    elif stat.S_ISREG(mode):
        yield (name, "file", stat.S_IMODE(mode), path.stat().st_size, sha(path))
    else:
        raise ValueError("Cache trees may contain only plain files and directories")


def _record(root, method):
    digest = hashlib.sha256()
    count = size = 0
    for tree in TREES[method]:
        if not (root / tree).is_dir():
            raise ValueError(f"Missing {tree} compiler cache")
        for entry in _entries(root, tree):
            digest.update(json.dumps(entry, separators=(",", ":")).encode() + b"\n")
            if entry[1] == "file":
                count += 1
                size += entry[3]
    if not size:
        raise ValueError("Expected a populated cache")
    return {
        "schema": "study-cache-v1",
        "method": method,
        "files": count,
        "bytes": size,
        "sha256": digest.hexdigest(),
    }


def _checked(path, method):
    result = json.loads(path.read_bytes())
    if (
        not isinstance(result, dict)
        or set(result) != {"schema", "method", "files", "bytes", "sha256"}
        or result["schema"] != "study-cache-v1"
        or method not in TREES
        or result["method"] != method
        or any(type(result[k]) is not int or result[k] < 1 for k in ("files", "bytes"))
        or not valid_digest(result["sha256"])
    ):
        raise ValueError("Invalid study cache record")
    return result


def stage(source, destination, method, *, expected=None):
    """Copy before training. Hash both trees so a stale or incomplete copy cannot start a run."""
    if (
        method not in TREES
        or source.is_symlink()
        or not source.is_dir()
        or destination.resolve().is_relative_to(source.resolve())
    ):
        raise ValueError("Use a supported method and a separate destination outside the cache")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    baseline = _record(source, method)
    if expected is not None and _checked(expected, method) != baseline:
        raise ValueError("Initial cache differs from the frozen record")
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=destination.parent) as temp:
        run = Path(temp) / "stage"
        run.mkdir(mode=0o700)
        cache = run / "cache"
        cache.mkdir(mode=0o700)
        for tree in TREES[method]:
            shutil.copytree(source / tree, cache / tree, symlinks=True)
        if _record(cache, method) != baseline:
            raise ValueError("Cache contents changed during staging")
        (run / RECORD).write_text(json.dumps(baseline, sort_keys=True, indent=2) + "\n")
        run.rename(destination)
    return baseline


def _archived(run, method):
    path = run / RECORD
    manifest = run / "training-archive.json"
    if any(p.is_symlink() or not p.is_file() for p in (path, manifest)):
        raise ValueError("Missing cache evidence in the private archive")
    expected = {"bytes": path.stat().st_size, "sha256": sha(path)}
    index = json.loads(manifest.read_bytes())
    if (
        not isinstance(index, dict)
        or index.get("version") != 1
        or not isinstance(index.get("files"), dict)
        or index["files"].get(RECORD) != expected
    ):
        raise ValueError("Cache record differs from the archived digest")
    return _checked(path, method)


def check_pair(a, b, method):
    """Return only the comparison decision. Cache fingerprints stay private."""
    if a.resolve() == b.resolve() or _archived(a, method) != _archived(b, method):
        raise ValueError("Use two distinct runs with the same initial cache")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--method", choices=TREES, required=True)
    parser.add_argument("--expect", type=Path, help="Refuse a different initial cache")
    args = parser.parse_args(argv)
    print(json.dumps(stage(args.source, args.destination, args.method, expected=args.expect)))


if __name__ == "__main__":
    main()
