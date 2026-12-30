"""Private snapshots of committed replay inputs, exports and measurements."""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from .boards import _submissions, checkpoint_ledger
from .compare import read
from .data import sha
from .nominations import valid_digest
from .score import STAGES

INDEX = "replay-archive.json"
SCHEMA = "mplay-replay-archive-v1"


def _files(root):
    info = read(root / "run.json")
    if info.get("status") != "completed" or (root / "pilot.txt").exists():
        raise ValueError("Expected completed training without a pilot marker")
    saves = checkpoint_ledger(root, info.get("observer_limit_s", info["budget_s"]))
    files = dict.fromkeys(("run.json", "checkpoints.json"))
    for name in ("environment.json", "train.log", "weights/config.json", "weights/args.json"):
        if (root / name).exists():
            files[name] = None
    if info["method"] == "nablamimic":
        files.update(dict.fromkeys(("weights/log.jsonl", "weights/working_sets.jsonl")))
        if any((root / "weights" / k).exists() for k in ("DIVERGED", "HALTED")):
            raise ValueError("NablaMimic training was interrupted")
    else:
        files["weights/train_log.csv"] = None
    stages = 0
    for ck in saves:
        name = ck["file"]
        files["weights/" + name] = ck["sha256"]
        base = f"eval/{name}/"
        folder = root / base
        published = list(_submissions(folder, STAGES))
        if not published:
            continue
        export = read(folder / "export.json")
        if (
            any(export.get(k) != ck[k] for k in ("file", "seconds", "sha256"))
            or export.get("external_adapter_sha256") != info.get("external_adapter_sha256")
            or not all(valid_digest(export.get(k)) for k in ("policy_sha256", "check_sha256"))
        ):
            raise ValueError("Export differs from the training ledger")
        files[base + "export.json"] = None
        files[base + "policy.onnx"] = export["policy_sha256"]
        files[base + "policy.check.npz"] = export["check_sha256"]
        for stage, sub in published:
            entry = base + sub + "/"
            meta = read(root / entry / "summary.json")
            if (
                meta.get("policy_sha256") != export["policy_sha256"]
                or meta.get("check_sha256", export["check_sha256"]) != export["check_sha256"]
                or type(meta.get("count")) is not int
                or meta["count"] < 1
                or (stage == "latency") != ("latency" in meta)
                or sub != stage
                and (
                    not valid_digest(sub.removeprefix("witness-"))
                    or meta.get("nomination_sha256") != sub.removeprefix("witness-")
                )
            ):
                raise ValueError("Invalid replay summary or mismatched export")
            files[entry + "summary.json"] = None
            files[entry + "clips.jsonl"] = None
            if stage == "latency":
                files[entry + "latency_ms.npy"] = None
                if (root / entry / "isolation.json").exists():
                    files[entry + "isolation.json"] = None
            stages += 1
    if not stages:
        raise ValueError("No published replay summaries")
    return files, len(saves), stages


def _stamp(path):
    st = path.stat()
    if not path.is_file() or (path.name == "clips.jsonl" and not st.st_size):
        raise ValueError("Expected a regular file and nonempty replay evidence")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _inventory(root, *, link_root=None, source=False):
    files, checkpoints, stages = _files(root)
    stamps = {name: _stamp(root / name) for name in files}
    records = {}
    for name, expected in files.items():
        path = root / name
        if not source:
            if path.is_symlink() and (
                not link_root or not path.resolve(strict=True).is_relative_to(link_root)
            ):
                raise ValueError("Reused file outside the specified link root")
            if path.parent.resolve() != root / Path(name).parent:
                raise ValueError("Unexpected linked parent directory")
        digest = sha(path)
        if expected is not None and expected != digest:
            raise ValueError("File differs from its recorded checkpoint or export digest")
        records[name] = {"bytes": stamps[name][2], "sha256": digest}
        if not source and path.is_symlink():
            records[name]["linked"] = True
    return {"schema": SCHEMA, "files": records, "checkpoints": checkpoints, "replays": stages}, stamps


def _stable(root, inventory, stamps):
    files, _, _ = _files(root)
    if files.keys() != inventory["files"].keys() or any(_stamp(root / k) != v for k, v in stamps.items()):
        raise ValueError("Published replay inputs changed during the snapshot")


def _report(data, digest):
    files = data["files"].values()
    return {
        "schema": SCHEMA,
        "manifest_sha256": digest,
        "checkpoints": data["checkpoints"],
        "replays": data["replays"],
        "files": len(files),
        "linked_files": sum(bool(f.get("linked")) for f in files),
        "bytes": sum(f["bytes"] for f in files),
        "copied_bytes": sum(f["bytes"] for f in files if not f.get("linked")),
    }


def verify(root, *, link_root=None, expected=None):
    root = root.resolve(strict=True)
    anchor = link_root.resolve(strict=True) if link_root else None
    index = root / INDEX
    if index.is_symlink():
        raise ValueError("Expected a local manifest")
    digest = sha(index)
    if expected is not None and expected != digest:
        raise ValueError("Unexpected replay inventory digest")
    data, stamps = _inventory(root, link_root=anchor)
    _stable(root, data, stamps)
    if data != read(index) or sha(index) != digest:
        raise ValueError("Replay snapshot differs from its manifest")
    return _report(data, digest)


def _reusable(roots, name, record, anchor):
    if anchor:
        for index, root in enumerate(roots):
            candidate = (root / name).resolve()
            if (
                candidate.is_relative_to(anchor)
                and candidate.is_file()
                and candidate.stat().st_size == record["bytes"]
                and (index == 0 or sha(candidate) == record["sha256"])
            ):
                return candidate
    return None


def publish(run, dest, *, link_root=None, reuse=(), max_copy_bytes=None):
    """Only newly created files are written. Existing experiments remain untouched."""
    root = run.resolve(strict=True)
    anchor = link_root.resolve(strict=True) if link_root else None
    copies = [p.resolve(strict=True) for p in reuse]
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if dest.resolve().is_relative_to(root) or any(dest.resolve().is_relative_to(p) for p in copies):
        raise ValueError("Choose a destination outside all input runs")
    if (copies and not anchor) or (anchor and not all(p.is_relative_to(anchor) for p in copies)):
        raise ValueError("Reusing files requires a common persistent link root")
    if max_copy_bytes is not None and max_copy_bytes < 0:
        raise ValueError("Expected a nonnegative copy limit")
    inventory, stamps = _inventory(root, source=True)
    dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        ready = Path(tmp) / "snapshot"
        ready.mkdir(mode=0o700)
        total = 0
        for name, rec in inventory["files"].items():
            out = ready / name
            out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            existing = _reusable([root, *copies], name, rec, anchor)
            if existing:
                out.symlink_to(existing)
                rec["linked"] = True
            else:
                total += rec["bytes"]
                if max_copy_bytes is not None and total > max_copy_bytes:
                    raise ValueError("Replay snapshot would exceed the copy limit")
                shutil.copyfile(root / name, out)
                out.chmod(0o600)
                with out.open("rb") as f:
                    os.fsync(f.fileno())
        _stable(root, inventory, stamps)
        index = ready / INDEX
        with index.open("x") as f:
            json.dump(inventory, f, sort_keys=True, indent=2)
            f.flush()
            os.fsync(f.fileno())
        report = verify(ready, link_root=anchor, expected=sha(index))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        ready.rename(dest)
    return report


def archive(args):
    if args.to:
        if args.expect:
            raise ValueError("--expect is for verification")
        return publish(
            args.run,
            args.to,
            link_root=args.link_root,
            reuse=args.reuse,
            max_copy_bytes=None if args.max_copy_mib is None else args.max_copy_mib * 2**20,
        )
    if args.reuse or args.max_copy_mib is not None:
        raise ValueError("--reuse and --max-copy-mib require a destination")
    return verify(args.run, link_root=args.link_root, expected=args.expect)
