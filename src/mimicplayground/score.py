"""Export each timed checkpoint once. Publish only completed replay directories."""

import os
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

from . import adapter, first_failure, replay_pool
from .catalog import FULL, for_scope
from .compare import read, replay
from .data import sha
from .evaluate import evaluate, save, selection
from .nominations import candidates, selection_digest, valid_digest
from .sim import PROFILES

STAGES = {
    "quick": ("quick", ("nominal",)),
    "dev": ("dev", PROFILES),
    "tail": ("tail", ("nominal",)),
    "witness": ("witness", ("nominal",)),
    "screen": ("screen", ("nominal",)),
    "nominal": ("full", ("nominal",)),
    "final": ("full", PROFILES),
    "latency": ("quick", ("nominal",)),
}


def policy_for(args, info, record):
    script = getattr(args, "adapter", None)
    external = info["method"] not in adapter.METHODS
    if script is not None and not external:
        raise ValueError("An external adapter cannot override a built-in method")
    source = args.run / "weights" / record["file"]
    folder = args.run / "eval" / source.name
    if sha(source) != record["sha256"]:
        raise ValueError("Checkpoint digest changed")
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            pending = Path(tmp) / "export"
            policy = pending / "policy.onnx"
            if external:
                cmd = adapter.export(script, args.python, info, source, policy)
            elif info["method"] == "nablamimic":
                cmd = [str(args.python.absolute()), "tools/nabla_export.py", str(source), str(policy)]
            else:
                cmd = [
                    str(args.python.absolute()),
                    "tools/export.py",
                    info["method"],
                    str(source),
                    str(policy),
                ]
                if args.party:
                    cmd.extend(["--party", str(args.party)])
            if external:
                pending.mkdir()
            subprocess.run(
                cmd,
                check=True,
                stdout=sys.stderr,
                env=os.environ | {"CUDA_VISIBLE_DEVICES": ""},
            )
            if external:
                from .sim import Policy

                # Publish the export only after CPU single and batch parity pass.
                adapter.check_fixture(policy.with_suffix(".check.npz"))
                Policy(policy)
                if sha(script) != info["external_adapter_sha256"] or sha(source) != record["sha256"]:
                    raise ValueError("External adapter or checkpoint changed during export")
            save(
                pending / "export.json",
                {
                    **record,
                    **({"external_adapter_sha256": info["external_adapter_sha256"]} if external else {}),
                    "policy_sha256": sha(policy),
                    "check_sha256": sha(policy.with_suffix(".check.npz")),
                },
            )
            pending.rename(folder)
    return verified_policy(folder, record, info)


def verified_policy(folder, record, info=None):
    verified_digest(folder, record, info)
    return folder / "policy.onnx"


def verified_digest(folder, record, info=None):
    """Read both export files once and return the checked ONNX digest for replay matching."""
    manifest = read(folder / "export.json")
    path = folder / "policy.onnx"
    if (
        any(manifest[k] != record[k] for k in ("seconds", "sha256", "file"))
        or (
            info is not None
            and info.get("external_adapter_sha256") != manifest.get("external_adapter_sha256")
        )
        or sha(path) != manifest["policy_sha256"]
        or sha(path.with_suffix(".check.npz")) != manifest["check_sha256"]
    ):
        raise ValueError("Export differs from the timed checkpoint record")
    return manifest["policy_sha256"]


WITNESS_SPLITS = ("quick", "dev", "screen")


def witness_selection(store, source, xml, select, *, expected=None):
    """Nominate clips from a verified subset. Always simulate the selected policy anew."""
    if expected is not None or source.is_file():
        return candidates(store, source, xml, select, expected)
    d, rows = replay(source)
    split = d.get("split")
    if split not in WITNESS_SPLITS or set(d["profiles"]) != set(STAGES[split][1]):
        raise ValueError("Use a quick, dev or screen replay as the witness baseline")
    identity, bounds = select(store, split, False)
    by_id = {item[0]: item for item in bounds}
    if (
        any(d.get(k) != v for k, v in identity.items())
        or d["xml_sha256"] != sha(xml)
        or rows.keys() != by_id.keys()
    ):
        raise ValueError("Witness baseline differs from the selected store, split or XML")
    ids = sorted(i for i, row in rows.items() if row["nominal"]["failed"])
    if not ids:
        raise ValueError("Witness baseline has no nominal failures")
    return identity | {
        "split": "witness",
        "witness_split": split,
        "baseline_sha256": d["policy_sha256"],
        "ids_sha256": selection_digest(ids),
    }, [by_id[i] for i in ids]


def tail_selection(store, source, xml):
    """Use a reference policy's nominal failures as a private regression set."""
    identity, bounds = selection(store, "full", False)
    d, rows = replay(source)
    if (
        any(d.get(k) != v for k, v in identity.items())
        or d["xml_sha256"] != sha(xml)
        or set(rows) != set(range(len(bounds)))
    ):
        raise ValueError("Expected a matching full baseline")
    ids = sorted(i for i, row in rows.items() if row["nominal"]["failed"])
    if not ids:
        raise ValueError("Baseline has no failures")
    identity.update(
        scope="subset",
        split="tail",
        baseline_sha256=d["policy_sha256"],
        ids_sha256=selection_digest(ids),
    )
    return identity, [bounds[i] for i in ids]


def _replay_folder(root, stage, inputs):
    folder = root / stage
    if stage != "witness" or inputs.get("witness_split") != "candidates":
        return folder
    digest = inputs["nomination_sha256"]
    if not valid_digest(digest):
        raise ValueError("Invalid witness list digest")
    # Preserve the original published witness and every subsequent frozen selection.
    extra = root / ("witness-" + digest)
    if extra.exists():
        return extra
    if folder.exists() and read(folder / "summary.json").get("nomination_sha256") != digest:
        return extra
    return folder


def score_run(args):
    fast = getattr(args, "fail_fast", False)
    level = getattr(args, "unresolved", None)
    target = getattr(args, "certify", None)
    if fast and (
        (target, level) not in (("100", None), (None, "100"))
        or args.stage != "nominal"
        or args.store is None
        or args.batch < 2
        or getattr(args, "quality_gates", None) is not None
        or getattr(args, "reuse_nominal", False)
    ):
        raise ValueError("--fail-fast requires a nominal 100% coverage check with --batch >= 2")
    info = read(args.run / "run.json")
    smoke = args.store is None
    if info["status"] != "completed" or (info["scope"] == "smoke") != smoke:
        raise ValueError("Expected completed training with matching scope")
    records = read(args.run / "checkpoints.json")
    if not records:
        raise ValueError("No timed checkpoints")
    subset = args.select or (["all"] if smoke or level is not None else ["last"])
    if subset == ["last"]:
        records = records[-1:]
    elif subset != ["all"]:
        records = [r for r in records if r["file"] in subset]
        if len(records) != len(subset):
            raise ValueError("Unknown or duplicate checkpoint")
    if fast and target and len(records) != 1:
        raise ValueError("Check one candidate at a time for --fail-fast")
    stop_at = None
    bounds = getattr(args, "quality_gates", None)
    if bounds is not None:
        from .boards import quality_target

        # Recheck the pinned stage. A retry cannot follow a moving target to another save.
        if smoke or level is not None or len(records) != 1 or args.stage not in ("nominal", "final"):
            raise ValueError("Expected a single quality replay")
        if quality_target(args.run, bounds) != (records[0]["file"], args.stage):
            return {"run": str(args.run), "stage": args.stage, "scored": 0}
    if level is not None:
        from .boards import unresolved

        if smoke or args.stage in ("final", "latency"):
            raise ValueError("Use --unresolved only for nominal coverage or subset stages")
        names, allowed = unresolved(args.run, level)
        remaining = set(names)
        records = [r for r in records if r["file"] in remaining]
        if not records:
            return {"run": str(args.run), "stage": args.stage, "scored": 0}
        if args.stage == "nominal":
            stop_at = allowed
    split, profiles = STAGES[args.stage]
    if smoke and args.stage != "final":
        raise ValueError("Synthetic runs only support the final smoke check")
    if split in ("tail", "witness") and not args.failures_from:
        raise ValueError(f"Specify --failures-from for the {split} stage")
    select = getattr(args, "selection", selection)
    if split == "tail":
        prepared = tail_selection(args.store, args.failures_from, args.xml)
    elif split == "witness":
        prepared = witness_selection(
            args.store,
            args.failures_from,
            args.xml,
            select,
            expected=getattr(args, "nomination_sha256", None),
        )
    else:
        prepared = select(args.store, split, False)
    # A separate research training recipe can use the same replay protocol.
    if not smoke and prepared[0]["protocol"] != for_scope(info["scope"]).protocol:
        raise ValueError("Store differs from the training scope")
    keys = ("states", "revision", "fixture_sha256")
    if info["scope"] == FULL.scope:
        keys += ("index_sha256", "names_sha256")
    for key in keys:
        if not smoke and prepared[0][key] != info[key]:
            raise ValueError("Store differs from the training manifest")
    workers, batch = (1, 1) if args.stage == "latency" else (args.workers, args.batch)
    library_batch = prepared[0].get("library_batch")
    if library_batch is not None:
        if batch != library_batch:
            raise ValueError("Use the same --batch as the frozen library batch selection")
        # The evaluator otherwise shrinks a batch if too many workers share
        # a small list. Keep the shorter, last library group intact too.
        workers = min(workers, max(1, len(prepared[1]) // batch))
    isolation = getattr(args, "isolation", None) if args.stage == "latency" else None
    donor = getattr(args, "reuse_from", None)
    if donor and (
        smoke
        or args.stage not in ("nominal", "final")
        or fast
        or level
        or target
        or bounds
        or getattr(args, "reuse_nominal", False)
    ):
        raise ValueError(
            "--reuse-from requires a real nominal or final stage without other reuse or certification"
        )
    reused = 0
    stopped = 0
    for scored, record in enumerate(records, 1):
        if (guard := getattr(args, "guard", None)) is not None:
            guard()
        policy = policy_for(args, info, record)
        folder = _replay_folder(policy.parent, args.stage, prepared[0])
        if folder.exists():
            saved = read(folder / "summary.json")
            if library_batch is not None and (
                type(saved.get("batch")) is not int or saved["batch"] != min(batch, len(prepared[1]))
            ):
                raise ValueError("Cached witness uses a different library batch size")
            if isolation is not None:
                isolation.cached(folder)
            if (
                saved["policy_sha256"] != sha(policy)
                or saved["xml_sha256"] != sha(args.xml)
                or any(saved.get(k) != v for k, v in prepared[0].items())
            ):
                raise ValueError("Cached replay and input hashes differ")
            if donor:
                from .recovery import _copies, runtime

                _copies(donor, args.run, record["file"])

                expected = runtime(policy) | {
                    "check_sha256": sha(policy.with_suffix(".check.npz")),
                    "batch": min(batch, (len(prepared[1]) + workers - 1) // workers),
                }
                if any(saved.get(k) != v for k, v in expected.items()):
                    raise ValueError("Different cached runtime or batch")
            if donor or fast or getattr(args, "verify_cached", getattr(args, "resume", False)):
                _, rows = replay(folder)
                if (
                    set(saved["profiles"]) != set(profiles)
                    or rows.keys() != {i for i, *_ in prepared[1]}
                    or ("latency" in saved) != (args.stage == "latency")
                ):
                    raise ValueError("Cached replay has different profiles, clips or latency scope")
                del rows
            if stop_at is not None and saved["profiles"]["nominal"]["failed"] <= stop_at:
                break
            continue
        resume = fast or getattr(args, "resume", False)
        reuse = None
        if donor:
            from .recovery import _publish, reuse_complete

            size = min(batch, (len(prepared[1]) + workers - 1) // workers)
            src, audit = reuse_complete(
                donor, args.run, record["file"], args.stage, prepared, args.xml, size, resume=resume
            )
            if audit["stage"] == args.stage:
                _publish(src, folder, audit)
                reused += len(profiles)
                continue
            reuse = src
            reused += 1
        if args.stage == "final" and getattr(args, "reuse_nominal", False):
            reuse = policy.parent / "nominal"
            if not (reuse / "summary.json").is_file():
                raise ValueError("The requested nominal replay is unavailable")
        pool = getattr(args, "replay_pool", None)
        claim = nullcontext()
        if pool is not None and split == "full" and not smoke:
            # Resolve "last", "next" and filtered lists before claiming work.
            # Copies of a run may have different paths and worker counts.
            inputs = {
                "checkpoint": record,
                "policy": sha(policy),
                "xml": sha(args.xml),
                "selection": prepared[0],
                "batch": batch,
            }
            claim = replay_pool.unique_replay(pool, inputs, profiles[1:] if reuse else profiles)
        staging = nullcontext() if resume else tempfile.TemporaryDirectory(dir=folder.parent)
        with staging as tmp, claim:
            pending = folder if resume else Path(tmp) / "pending"
            if isolation is not None:
                started = isolation.start()
            guard = getattr(args, "guard", None)
            if fast:
                guard = first_failure.FirstFailure(pending, prepared, workers, guard)
            try:
                result = evaluate(
                    policy,
                    args.xml,
                    pending,
                    args.store,
                    workers,
                    split,
                    profiles,
                    batch,
                    prepared=prepared,
                    resume=resume,
                    guard=guard,
                    reuse_nominal=reuse,
                )
            except first_failure.Stopped:
                if not fast:
                    raise
                print(f"{record['file']} first failed batch, stopped", file=sys.stderr, flush=True)
                stopped += 1
                continue
            if result["states"] != info["states"]:
                raise ValueError("Evaluation store differs from training store")
            if isolation is not None:
                isolation.finish(started, pending)
            if not resume:
                pending.rename(folder)
        print(
            f"{record['file']} {args.stage} failed={result['profiles']['nominal']['failed']}",
            file=sys.stderr,
            flush=True,
        )
        if stop_at is not None and result["profiles"]["nominal"]["failed"] <= stop_at:
            break
    return {
        "run": str(args.run),
        "stage": args.stage,
        "scored": scored,
        **({"reused_profiles": reused} if donor else {}),
        **({"stopped": stopped} if fast else {}),
    }
