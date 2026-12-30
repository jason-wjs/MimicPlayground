"""Ranks require complete replays. Subsets can only disprove a coverage claim."""

import math

from .compare import IDENTITY, RULES, read, replay
from .data import CLIPS, sha
from .evaluate import PROTOCOL, SIZES, ids_digest
from .score import STAGES, verified_policy
from .train import training_metrics


def evidence(folder, stage, ck, info):
    path = folder / stage
    d, clips = replay(path)
    smoke = info["scope"] == "smoke"
    split, profiles = ("witness", ("nominal",)) if stage == "witness" else STAGES[stage]
    full = split == "full"
    expected = info["scope"] if full else "subset"
    size = 4 if smoke else SIZES.get(split, len(clips))
    if (
        d["scope"] != expected
        or not 0 < d["count"] == size <= CLIPS
        or set(d["profiles"]) != set(profiles)
        or d["states"] != info["states"]
        or d["policy_sha256"] != sha(verified_policy(folder, ck))
        or (
            not smoke
            and (
                d["init"] != "p_init"
                or d["split"] != split
                or any(d[k] != info[k] for k in ("revision", "fixture_sha256"))
            )
        )
    ):
        raise ValueError("Incomplete or incompatible checkpoint evidence")
    if min(clips) < 0 or max(clips) >= CLIPS or (full and set(clips) != set(range(4 if smoke else CLIPS))):
        raise ValueError("Incomplete motion coverage")
    if stage == "witness" and (
        smoke
        or len(clips) >= CLIPS
        or not d["profiles"]["nominal"]["failed"]
        or d["ids_sha256"] != ids_digest(clips)
    ):
        raise ValueError("Invalid early failure evidence")
    return d


def load_runs(roots, smoke):
    identity = None
    seen = set()
    for root in roots:
        info = read(root / "run.json")
        scope = "smoke" if smoke else "bones129k"
        if info["scope"] != scope or info["status"] != "completed" or info["budget_s"] != RULES["budget_s"]:
            raise ValueError(f"Wrong scope, status or budget for {root}")
        if info["protocol"] != PROTOCOL or not smoke and "H100" not in info["gpu"]:
            raise ValueError("Wrong protocol or GPU")
        method, seed, recipe = info["method"], info["seed"], info["recipe"]
        if (method, seed) in seen:
            raise ValueError("Duplicate method and seed")
        seen.add((method, seed))
        rows = []
        for ck in read(root / "checkpoints.json"):
            if not 0 < ck["seconds"] <= info["budget_s"] or rows and ck["seconds"] <= rows[-1]["seconds"]:
                raise ValueError("Inconsistent checkpoint times")
            if sha(root / "weights" / ck["file"]) != ck["sha256"]:
                raise ValueError("Checkpoint digest changed")
            row = {
                "run": f"{method}-{recipe}-s{seed}",
                "method": method,
                "seed": seed,
                "recipe": recipe,
                "file": ck["file"],
                "seconds": ck["seconds"],
                "failed": 0,
                "complete": False,
                "full": False,
            }
            rows.append(row)
            folder = root / "eval" / ck["file"]
            for stage in ("screen", "final", "nominal", "dev", "tail", "quick", "witness"):
                if not (folder / stage / "summary.json").exists():
                    continue
                d = evidence(folder, stage, ck, info)
                tag = (recipe, seed == RULES["calibration_seed"], *(d.get(k) for k in IDENTITY))
                if identity is not None and tag != identity:
                    raise ValueError("Incompatible protocols, recipes or calibration seeds")
                identity = tag
                n = d["profiles"]["nominal"]
                if stage == "screen":
                    row["screen"] = {
                        "seconds": ck["seconds"],
                        "failed": n["failed"],
                        "mpjpe_mm": n["mpjpe_mm"],
                    }
                if stage not in ("final", "nominal"):
                    # Subsets may overlap. The largest witnessed count is a conservative lower bound.
                    row["failed"] = max(row["failed"], 1 if stage == "witness" else n["failed"])
                    continue
                row.update(failed=n["failed"], full=True, count=d["count"])
                if stage == "final":
                    delay, dr = (d["profiles"][k] for k in ("delay20", "dr"))
                    row.update(
                        complete=True,
                        steps=n["steps"],
                        onnx_max_abs_error=d["onnx_max_abs_error"],
                        mpjpe_mm=n["mpjpe_mm"],
                        p95_mpjpe_mm=n["p95_mpjpe_mm"],
                        joint_deg=n["joint_mae_deg"],
                        p95_joint_deg=n["p95_joint_mae_deg"],
                        root_xy_cm=n["root_xy_cm"],
                        p95_root_xy_cm=n["p95_root_xy_cm"],
                        end_effector_mm=n["end_effector_mm"],
                        p95_end_effector_mm=n["p95_end_effector_mm"],
                        progress=n["progress"],
                        delay20_failed=delay["failed"],
                        delay20_steps=delay["steps"],
                        delay20_progress=delay["progress"],
                        delay20_mpjpe_mm=delay["mpjpe_mm"],
                        dr_failed=dr["failed"],
                        dr_steps=dr["steps"],
                        dr_progress=dr["progress"],
                        dr_drop_pp=(n["success"] - dr["success"]) * 100,
                        dr_mpjpe_mm=dr["mpjpe_mm"],
                        saturation=n["saturation"],
                        rate=n["target_rate_rad_s"],
                        foot_slide_cm_s=n["foot_slide_cm_s"],
                        contact_clips=n["contact_clips"],
                    )
                break
        if not rows or not rows[-1]["complete"]:
            raise ValueError("Last eligible checkpoint needs a full three-profile replay")
        if not smoke:
            rows[-1].update(training_metrics(root, method))
            latency = evidence(folder, "latency", ck, info)
            if (
                any(d.get(k) != latency.get(k) for k in IDENTITY)
                or len(latency["latency"]["affinity"]) != 1
                or latency["batch"] != 1
                or latency["workers"] != 1
            ):
                raise ValueError("Latency requires the same protocol and a single pinned CPU")
            rows[-1]["p99_ms"] = latency["latency"]["p99_ms"]
            rows[-1]["latency_samples"] = latency["latency"]["samples"]
        yield rows


def milestone(rows, allowed, gates=None):
    """A subset with k failures proves at least k full failures, never an upper bound."""
    unresolved = False
    for row in rows:
        if row["failed"] > allowed:
            continue
        if not row.get("full", True) or gates and not row.get("complete", True):
            unresolved = True
            continue
        if not gates or all(row[k] <= v for k, v in gates.items()):
            return {
                "seconds": None if unresolved else row["seconds"],
                "observed_s": row["seconds"],
                "status": "unresolved" if unresolved else "certified",
            }
    return {"seconds": None, "observed_s": None, "status": "unresolved" if unresolved else "not_reached"}


def dominates(a, b):
    keys = ("seconds", "mpjpe_mm", "joint_deg", "dr_failed", "dr_mpjpe_mm", "saturation", "rate")
    return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)


def boards(runs, gates=None):
    speed, fixed, passed = [], [], []
    for rows in runs:
        rows = [row.copy() for row in rows]
        curve = [row.pop("screen") for row in rows if "screen" in row]
        last = rows[-1]
        fixed.append(last)
        passed.extend(r for r in rows if r["failed"] == 0 and r.get("complete", True))
        times = {
            k: milestone(rows, 0 if last.get("count") == 4 else v) for k, v in RULES["milestones"].items()
        }
        t = times["100"]["seconds"]
        speed.append(
            {
                "run": last["run"],
                "method": last["method"],
                "seed": last["seed"],
                "time_to_coverage_s": t,
                "resolution_s": t - max((r["seconds"] for r in rows if r["seconds"] < t), default=0)
                if t
                else None,
                "time_to_quality_s": milestone(rows, 0, gates)["seconds"] if gates else None,
                "milestones": times,
                "screen": curve,
            }
        )
    speed.sort(key=lambda x: x["time_to_quality_s" if gates else "time_to_coverage_s"] or math.inf)
    fixed.sort(key=lambda x: (x["failed"], x["mpjpe_mm"]))
    front = [b for b in passed if not any(dominates(a, b) for a in passed)]
    return {"gates": gates, "speedrun": speed, "fixed_budget": fixed, "pareto": front}
