"""Diagnostic checks for trusted external G1 adapters and private BONES candidates."""

import json
import os
import subprocess
import sys
from pathlib import Path

from . import adapter, archive, boards, catalog, controller_check, replay_archive
from .compare import RULES, read
from .data import sha
from .evaluate import selection


def configure(sub, xml):
    commands = sub.add_parser("tracker", help="Check a new external G1 tracker").add_subparsers(
        dest="action", required=True
    )
    for name in ("check", "smoke"):
        c = commands.add_parser(name)
        c.add_argument("method")
        for flag in ("repo", "python", "adapter"):
            c.add_argument("--" + flag, type=Path, required=True)
        c.add_argument("--recipe", choices=("budget30", "official"), default="official")
        c.add_argument("--out", type=Path, required=name == "smoke")
        c.add_argument("--xml", type=Path, default=xml)
        if name == "check":
            c.add_argument("--store", type=Path)
    c = commands.add_parser("candidate")
    c.add_argument("runs", nargs="+", type=Path)
    c.add_argument("--adapter", type=Path, required=True, help="Exact trusted training adapter, only hashed")
    c.add_argument("--snapshots", nargs="+", type=Path, help="One replay snapshot per run in the same order")
    c.add_argument("--link-root", type=Path)


def check(a):
    script = adapter.resolve(a.method, a.adapter)
    compile(script.read_bytes(), str(script), "exec")
    if not a.python.is_file() or not os.access(a.python, os.X_OK):
        raise ValueError("Expected an executable training Python")
    if a.out and (os.path.lexists(a.out) or not os.access(a.out.parent, os.W_OK | os.X_OK)):
        raise ValueError("Choose a fresh output under a writable directory")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=a.repo, text=True).strip()
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=a.repo, check=False).returncode == 0
    if not clean and a.action == "check":
        raise ValueError("Tracked upstream changes would invalidate a real run")
    flash = a.method.startswith("flashmimic")
    if flash and a.recipe != "budget30":
        raise ValueError("FlashMimic requires budget30")
    result = {
        "diagnostic_only": True,
        "method": a.method,
        "recipe": a.recipe,
        "adapter_sha256": sha(script),
        "contract_sha256": sha(Path(adapter.__file__)),
        "commit": commit,
        "tracked_clean": clean,
        "store_checked": False,
    }
    if getattr(a, "store", None):
        inputs, _ = selection(a.store, "quick", False)
        if inputs["protocol"] != catalog.BONES.protocol:
            raise ValueError("External preflight expects full BONES")
        result.update(store_checked=True, states=inputs["states"], fixture_sha256=inputs["fixture_sha256"])
        if flash:
            from . import shared_cache

            cache = a.store / "flashmimic"
            with shared_cache.reader(cache) as cache_root:
                receipt = read(cache_root / "receipt.json")
                if receipt["states"] != result["states"] or receipt["reference"] != sha(
                    cache_root / "reference.npy"
                ):
                    raise ValueError("Invalid FlashMimic reference")
                index = cache_root / shared_cache.INDEX
                result["cache"] = "legacy receipt"
                if os.path.lexists(index):
                    if index.is_symlink():
                        raise ValueError("Unexpected cache identity link")
                    identity = read(index)
                    if (identity["builder"], identity["library"], identity["states"]) != (
                        shared_cache.flash_builder(script),
                        sha(a.store / "library.json"),
                        result["states"],
                    ):
                        raise ValueError("FlashMimic cache differs from builder or input")
                    result["cache"] = "builder and input checked"
    return result


def candidate(roots, digest, snapshots=None, link_root=None):
    if not roots or (link_root and not snapshots):
        raise ValueError("Expected runs and a snapshot for any link root")
    if snapshots is not None and len(roots) != len(snapshots):
        raise ValueError("Supply one snapshot per run")
    versions = {}
    seeds = set()
    runs = []
    family = None
    for i, root in enumerate(roots):
        info = read(root / "run.json")
        seed = info["seed"]
        if type(seed) is not int or seed not in RULES["formal_seeds"] or seed in seeds:
            raise ValueError("Expected distinct formal seeds. Keep calibration separate.")
        seeds.add(seed)
        if info["scope"] != catalog.BONES.scope or (family and family != (info["method"], info["recipe"])):
            raise ValueError("Expected one BONES method and recipe")
        family = info["method"], info["recipe"]
        if family[0].startswith("flashmimic") and family[1] != "budget30":
            raise ValueError("FlashMimic requires budget30")
        adapter.identify(info, versions)
        if info.get("external_adapter_sha256") != digest or info.get("adapter_contract_sha256") != sha(
            Path(adapter.__file__)
        ):
            raise ValueError("Expected the original external adapter and contract")
        gaps = []
        row = {"seed": seed, "gaps": gaps, "run_sha256": sha(root / "run.json")}
        runs.append(row)
        try:
            saves = boards.checkpoint_ledger(root, info["budget_s"])
            row.update(checkpoints=len(saves), last=saves[-1]["file"])
            base = root / "eval" / row["last"]
            for file in (
                "export.json",
                "policy.onnx",
                "policy.check.npz",
                "final/summary.json",
                "latency/summary.json",
            ):
                if not (base / file).is_file():
                    gaps.append("Missing " + file)
            row["training"] = archive.audit([root])
            if snapshots:
                snap = snapshots[i]
                row["snapshot"] = replay_archive.verify(snap, link_root=link_root)
                index = snap / replay_archive.INDEX
                source, stamps = replay_archive._inventory(root, source=True)
                if source["files"] != {
                    name: {"sha256": r["sha256"], "bytes": r["bytes"]}
                    for name, r in read(index)["files"].items()
                }:
                    raise ValueError("Snapshot differs from candidate")
                if sha(index) != row["snapshot"]["manifest_sha256"]:
                    raise ValueError("Snapshot changed during verification")
                replay_archive._stable(root, source, stamps)
        except (OSError, ValueError, KeyError, TypeError) as e:
            gaps.append(str(e))
    missing = sorted(set(RULES["formal_seeds"]) - seeds)
    result = {
        "schema": "g1-tracker-candidate-v1",
        "diagnostic_only": True,
        "method": family[0],
        "recipe": family[1],
        "commit": info["commit"],
        "adapter_sha256": digest,
        "runs": runs,
        "missing_seeds": missing,
        "supplied_runs_verified": False,
        "fixed_budget_verified": False,
        "snapshot_status": "not supplied" if not snapshots else "unverified",
    }
    if not any(row["gaps"] for row in runs):
        try:
            values = list(boards.load_runs(roots, False))
            report = boards.boards(values)
            result.update(
                supplied_runs_verified=True,
                fixed_budget_verified=not missing,
                snapshot_status="matched" if snapshots else "not supplied",
                fixed_budget=report["fixed_budget"],
                milestones={str(r["seed"]): r["milestones"] for r in report["speedrun"]},
                candidate_pareto_count=len(report["pareto"]),
            )
        except (OSError, ValueError, KeyError, TypeError) as e:
            result["evidence_error"] = str(e)
    return result


def run(a):
    if a.action == "candidate":
        return candidate(a.runs, sha(a.adapter), a.snapshots, a.link_root)
    result = check(a)
    result["xml_sha256"] = sha(a.xml)
    if a.action == "check":
        return result
    a.out.mkdir(mode=0o700)
    root = a.out / "run"
    common = ["--python", a.python.absolute(), "--adapter", a.adapter.resolve(), "--smoke"]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    cli = [sys.executable, "-m", "mimicplayground.cli"]
    subprocess.run(
        [*cli, "train", a.method, "--repo", a.repo.resolve(), "--recipe", a.recipe, "--out", root, *common],
        env=env,
        check=True,
        stdout=sys.stderr,
    )
    info = read(root / "run.json")
    if (
        info["external_adapter_sha256"] != result["adapter_sha256"]
        or info["commit"] != result["commit"]
        or info["adapter_contract_sha256"] != result["contract_sha256"]
    ):
        raise ValueError("Adapter or upstream changed after preflight")
    report = subprocess.check_output(
        [*cli, "benchmark", root, "--xml", a.xml, "--workers", "1", *common], env=env
    )
    result["fixed_budget"] = json.loads(report)["fixed_budget"]
    policy = root / "eval" / result["fixed_budget"][0]["file"] / "policy.onnx"
    result["controller"] = controller_check.report(policy, a.xml)
    result["training"] = archive.publish(root, a.out / "training")
    result["replay"] = replay_archive.publish(root, a.out / "replay")
    return result
