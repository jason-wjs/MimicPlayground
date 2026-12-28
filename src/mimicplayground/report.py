"""Release only aggregates. Clip identities and machine-specific paths stay in the run tree."""

import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .catalog import FULL, for_scope
from .compare import CONFIG, IDENTITY, RULES, compare, improvements, read
from .dashboard import group, render
from .data import INDEX_SHA, NAMES_SHA, sha
from .evaluate import save


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def speed_row(row):
    flat = {k: v for k, v in row.items() if k not in ("milestones", "screen")}
    for level, metrics in row["milestones"].items():
        flat.update({f"t{level}_{k}": v for k, v in metrics.items()})
    return flat


def decisions(pairs):
    """Every seed must meet the guards. A majority must improve the same objective."""
    counts = Counter(win for pair in pairs for win in pair["improved"])
    repeatable = sorted(k for k, n in counts.items() if n > len(pairs) / 2)
    formal = sorted(p["seed"] for p in pairs) == RULES["formal_seeds"]
    return {
        "majority_improvements": repeatable,
        "eligible": bool(repeatable) and all(not p["regressions"] and not p["failed"] for p in pairs)
        if formal
        else None,
        "seeds": pairs,
    }


def paired_results(baseline, fixed, speeds, paths):
    by_seed = {(r["method"], r["seed"]): r for r in fixed}
    pairs = {}
    for (method, seed), candidate in sorted(by_seed.items()):
        if method == baseline:
            continue
        before = by_seed[baseline, seed]
        a, b = before["run"], candidate["run"]
        result = compare(paths[a], paths[b])
        profiles = result["profiles"]
        wins = improvements(profiles, result["count"], speeds[a], speeds[b])
        if candidate["p99_ms"] >= RULES["latency_limit_ms"]:
            result["regressions"].append("p99_ms")
        # Replace every list of private motion IDs with its cardinality.
        for p in profiles.values():
            for k in ("common_failed", "recovered", "lost"):
                p[k] = len(p[k])
        pairs.setdefault(method, []).append(
            {
                "seed": seed,
                "failed": candidate["failed"],
                "improved": wins,
                "regressions": result["regressions"],
                "profiles": profiles,
            }
        )
    return {method: decisions(rows) for method, rows in pairs.items()}


def release(out, roots, result, baseline, *, paired_conditions=False):
    if result["scope"] == "smoke" or out.exists():
        raise ValueError("Use a fresh release directory and real runs")
    dataset = for_scope(result["scope"])
    fixed = result["fixed_budget"]
    speeds = {r["run"]: r for r in result["speedrun"]}
    files = {(r["method"], r["seed"]): r for r in fixed}
    paths, provenance, machines = {}, {}, set()
    for root in roots:
        info = read(root / "run.json")
        row = files[info["method"], info["seed"]]
        folder = root / "eval" / row["file"]
        paths[row["run"]] = folder / "final"
        policy = read(folder / "export.json")
        latency = read(folder / "latency/summary.json")["latency"]
        gpu, memory, _ = info["gpu"].split(",")
        driver = read(root / "environment.json")["driver"]
        machines.add((gpu, int(memory), driver, latency["cpu"], tuple(latency["affinity"])))
        provenance[row["run"]] = {
            "upstream": info["commit"],
            "adapter_sha256": info["adapter_sha256"],
            "party_loader_sha256": info["party_loader_sha256"],
            **{
                k: info[k]
                for k in (
                    "nabla_train_sha256",
                    "nabla_adapter_sha256",
                    "nabla_cache_sha256",
                    "full_loader_sha256",
                    "external_adapter_sha256",
                    "adapter_contract_sha256",
                    "training_reference",
                )
                if k in info
            },
            "checkpoint_sha256": policy["sha256"],
            "policy_sha256": policy["policy_sha256"],
            "replay_s": read(folder / "final/summary.json")["replay_s"],
        }
    if len(machines) != 1:
        raise ValueError("Different hardware, latency affinity or drivers")
    gpu, memory, driver, cpu, affinity = machines.pop()
    if baseline and any((baseline, seed) not in files for _, seed in files):
        raise ValueError("Expected a matching baseline for each seed")
    pairs = paired_results(baseline, fixed, speeds, paths) if baseline else {}
    sample = read(paths[fixed[0]["run"]] / "summary.json")
    manifest = {
        **{k: sample[k] for k in IDENTITY},
        "scope": dataset.scope,
        "clips": dataset.clips,
        "frames": dataset.frames,
        "milestones": dataset.milestones,
        "index_sha256": sample["index_sha256"] if dataset is FULL else INDEX_SHA,
        "ordered_names_sha256": sample["names_sha256"] if dataset is FULL else NAMES_SHA,
        "rules_sha256": sha(CONFIG),
        "budget_s": RULES["budget_s"],
        "recipe": fixed[0]["recipe"],
        "gpu": gpu,
        "memory_mib": memory,
        "driver": driver,
        "cpu": cpu,
        "latency_affinity": affinity,
        "baseline": baseline,
        "quality_gates": result["gates"],
        "runs": dict(sorted(provenance.items())),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest = Path(tmp) / "report"
        dest.mkdir()
        save(dest / "dataset_manifest.json", manifest)
        write_csv(dest / "speedrun.csv", [speed_row(r) for r in result["speedrun"]])
        write_csv(dest / "fixed_budget.csv", fixed)
        save(dest / "pareto.json", result["pareto"])
        save(dest / "paired.json", pairs)
        panel = group(result, manifest, pairs)
        if paired_conditions:
            from .conditions import collect

            panel["conditions"] = collect(paths, manifest, {r["run"]: r for r in fixed})
            save(dest / "conditions.json", panel["conditions"])
        (dest / "report.html").write_text(render([panel], release=True))
        dest.rename(out)
