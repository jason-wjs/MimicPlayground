"""Replay the shortest nominal failure alone and with its full-library neighbors."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from mimicplayground import batch_order, boards, evaluate, nominations, score, subset_check
from mimicplayground.compare import read
from mimicplayground.diagnostics import benchmark_inputs, ledger
from tools.batch_context import runtime


def _copy_links(run, ck, dest):
    """Use existing exports. Isolate every new screen from the original experiment."""
    folder = dest / "eval" / ck["file"]
    folder.mkdir(parents=True)
    for name in ("run.json", "checkpoints.json", "weights"):
        (dest / name).symlink_to((run / name).resolve(strict=True))
    source = run / "eval" / ck["file"]
    for name in ("export.json", "policy.onnx", "policy.check.npz"):
        (folder / name).symlink_to((source / name).resolve(strict=True))
    return folder


def _measure(run, ck, info, store, xml, identity, lengths, env):
    source = run / "eval" / ck["file"]
    full, rows = boards.replay_evidence(source, "final", ck, info)
    if any(full.get(k) != v for k, v in identity.items()) or any(
        full.get(k) != v for k, v in env.items() if k in full or k not in ("numpy", "implementation")
    ):
        raise ValueError("Different final library or replay environment")
    failed = [i for i, row in rows.items() if nominations._failure(row["nominal"], lengths[i])]
    result = {
        **{k: info[k] for k in ("recipe", "method", "seed")},
        "checkpoint_sha256": ck["sha256"],
        "policy_sha256": full["policy_sha256"],
        "batch": full["batch"],
        "full_failed": len(failed),
    }
    if not failed:
        return result
    target = min(failed, key=lambda i: (lengths[i], i))
    with TemporaryDirectory() as temp:
        out = Path(temp)
        folder = _copy_links(run, ck, out)
        for label, width in (("alone", None), ("together", full["batch"])):
            path = out / (label + ".json")
            rec = nominations.freeze(store, xml, [source / "final"], path, 1, library_batch=width)
            data = read(path)
            if data.get("target_ids", data["ids"]) != [target]:
                raise ValueError("Different motion selected from final policy")
            args = argparse.Namespace(
                run=out,
                stage="witness",
                store=store,
                xml=xml,
                workers=1,
                batch=full["batch"],
                failures_from=path,
                nomination_sha256=rec["nomination_sha256"],
                selection=evaluate.selection,
                select=["last"],
            )
            score.score_run(args)
            stage = "witness" if width is None else "witness-" + rec["nomination_sha256"]
            part, sample = boards.replay_evidence(folder, stage, ck, info, expected_ids=set(data["ids"]))
            if part.get("nomination_sha256") != rec["nomination_sha256"] or any(
                part.get(k) != v for k, v in env.items()
            ):
                raise ValueError("Different screen selection or runtime")
            _, missing, metrics = subset_check.compare_replays(folder, part, sample, full, rows, lengths)
            result[label] = metrics["nominal"]
            if width is not None:
                if part.get("library_batch") != width:
                    raise ValueError("Missing reference batch size")
                batch_order.verify(part, sample, lengths)
                result["replayed"] = len(sample)
                result["missing_metadata"] = missing
                result["target"] = subset_check._overlap(
                    {target: sample[target]}, rows, "nominal", len(failed)
                )
    return result


def collect(runs, store, xml):
    identity, bounds = evaluate.selection(store, "full", False)
    lengths = {i: end - start - 1 for i, start, end, _ in bounds}
    del bounds
    env, results, methods = runtime(xml), {}, {}
    for run in runs:
        info = read(run / "run.json")
        benchmark_inputs(run, info, identity, methods.setdefault(info["recipe"], {}))
        key = info["recipe"], info["method"], info["seed"]
        if key in results:
            raise ValueError("Duplicate policy run")
        ck = ledger(run, info["budget_s"])[-1]
        results[key] = _measure(run, ck, info, store, xml, identity, lengths, env)
    return {
        "schema": "g1-neighbor-replay-v1",
        "diagnostic_only": True,
        **env,
        "protocol": identity["protocol"],
        "fixture_sha256": identity["fixture_sha256"],
        "runs": [results[k] for k in sorted(results)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--xml", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(collect(args.runs, args.store, args.xml), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
