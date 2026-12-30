"""Ranks require complete replays. Subsets can only disprove a coverage claim."""

import math

from . import batch_order, early_stop, quality
from .adapter import identify
from .catalog import BONES, FULL, for_evidence, for_scope
from .compare import IDENTITY, RULES, read, replay
from .data import sha
from .evaluate import SIZES
from .nominations import valid_digest
from .score import STAGES, WITNESS_SPLITS, selection_digest, verified_digest
from .train import CKPT, training_metrics

FRONTIER_METRICS = ("seconds", "mpjpe_mm", "joint_deg", "dr_failed", "dr_mpjpe_mm", "saturation", "rate")


def checkpoint_ledger(root, budget):
    """Validate filenames, observer order and digests before opening any weight."""
    saves, seen = read(root / "checkpoints.json"), set()
    previous = 0
    for ck in saves:
        file = ck["file"]
        if (
            not isinstance(file, str)
            or file in seen
            or not CKPT.fullmatch(file)
            or type(ck["seconds"]) not in (float, int)
            or not previous < ck["seconds"] <= budget
            or not valid_digest(ck["sha256"])
        ):
            raise ValueError("Invalid checkpoint ledger")
        previous = ck["seconds"]
        seen.add(file)
    if not saves:
        raise ValueError("Expected at least one timed checkpoint")
    return saves


def evidence(folder, stage, ck, info, *, expected_ids=None):
    return replay_evidence(folder, stage, ck, info, expected_ids=expected_ids)[0]


def replay_evidence(folder, stage, ck, info, *, expected_ids=None):
    """Return the verified summary and the exact private rows used to check it."""
    path = folder / stage
    d, clips = replay(path)
    if stage.startswith("witness-"):
        digest = stage.removeprefix("witness-")
        if (
            not valid_digest(digest)
            or d.get("witness_split") != "candidates"
            or d.get("nomination_sha256") != digest
        ):
            raise ValueError("Additional witness differs from the frozen selection")
        stage = "witness"
    if stage == "latency" and (path / "isolation.json").exists():
        from .latency_guard import verify

        verify(path)
    smoke = info["scope"] == "smoke"
    dataset = for_evidence(info["scope"], info["protocol"])
    split, profiles = (stage, ("nominal",)) if stage == early_stop.PREFIX else STAGES[stage]
    full = split == "full"
    expected = info["scope"] if full else "subset"
    size = 4 if smoke else dataset.clips if full else SIZES.get(split, len(clips))
    match = ("revision", "fixture_sha256")
    if dataset is FULL:
        match += ("index_sha256", "names_sha256")
    if (
        d["scope"] != expected
        or d["protocol"] != info["protocol"]
        or not 0 < d["count"] == size <= dataset.clips
        or set(d["profiles"]) != set(profiles)
        or d["states"] != info["states"]
        or d["policy_sha256"] != verified_digest(folder, ck, info)
        or (
            not smoke
            and (d["init"] != "p_init" or d["split"] != split or any(d[k] != info[k] for k in match))
        )
    ):
        raise ValueError("Incomplete or incompatible checkpoint evidence")
    if (
        min(clips) < 0
        or max(clips) >= dataset.clips
        or (expected_ids is not None and clips.keys() != expected_ids)
        or (full and set(clips) != set(range(4 if smoke else dataset.clips)))
    ):
        raise ValueError("Incomplete motion coverage")
    if "library_batch" in d and (
        stage != "witness"
        or d.get("witness_split") != "candidates"
        or not batch_order.valid_size(d["library_batch"])
        or type(d.get("batch")) is not int
        or d["batch"] != min(d["library_batch"], len(clips))
        or len(clips) % d["library_batch"] not in (0, dataset.clips % d["library_batch"])
    ):
        raise ValueError("Inconsistent library batch witness")
    if stage == early_stop.PREFIX or stage == "witness" and early_stop.stopped(d):
        if stage == early_stop.PREFIX and (
            smoke or d.get("check_sha256") != sha(folder / "policy.check.npz")
        ):
            raise ValueError("Invalid first-failure export")
        early_stop.verify(d, clips)
    elif stage == "witness":
        source = d.get("witness_split")
        if source == "candidates" and valid_digest(d.get("nomination_sha256")):
            limit = SIZES["screen"]
        else:
            limit = SIZES[source] if source in WITNESS_SPLITS else 0
        if d["count"] > limit or d["ids_sha256"] != selection_digest(sorted(clips)):
            raise ValueError("Inconsistent witness selection")
    return d, clips


def load_runs(roots, smoke, timing_sources=None, *, finals=None):
    """Read complete leaderboard entries, including the last save and its latency test."""
    yield from _load(roots, smoke, require_final=True, timing_sources=timing_sources, finals=finals)


def _submissions(folder, stages):
    for stage in stages:
        if (folder / stage / "summary.json").exists():
            yield stage, stage
        if stage == "witness":
            if (folder / early_stop.PREFIX / "summary.json").exists():
                yield stage, early_stop.PREFIX
            for path in sorted(folder.glob("witness-*/summary.json")):
                yield stage, path.parent.name


def _timing(folder, ck, info, final, row, device):
    """Bind the timed control calls to this exact save and the run's pinned CPU."""
    summary = evidence(folder, "latency", ck, info)
    latency = summary["latency"]
    current = (latency["cpu"], tuple(latency["affinity"]))
    if (
        any(final.get(k) != summary.get(k) for k in (*IDENTITY, "policy_sha256"))
        or len(current[1]) != 1
        or (device is not None and device != current)
        or summary["batch"] != 1
        or summary["workers"] != 1
    ):
        raise ValueError("Latency requires the same policy, protocol and a single pinned CPU")
    row.update(p99_ms=latency["p99_ms"], latency_samples=latency["samples"])
    return current


def _load(roots, smoke, *, require_final, reference=None, costs=False, timing_sources=None, finals=None):
    identity = None
    implementations = {}
    seen = set()
    scope = "smoke" if smoke else None
    family = None
    for root in roots:
        info = read(root / "run.json")
        if scope is None:
            scope = for_scope(info["scope"]).scope
        if info["scope"] != scope or info["status"] != "completed" or info["budget_s"] != RULES["budget_s"]:
            raise ValueError(f"Wrong scope, status or budget for {root}")
        dataset = for_evidence(scope, info["protocol"])
        if not smoke and "H100" not in info["gpu"]:
            raise ValueError("Wrong protocol or GPU")
        method, seed, recipe = info["method"], info["seed"], info["recipe"]
        identify(info, implementations)
        if dataset is FULL and info["revision"] != FULL.revision:
            raise ValueError("Wrong Full-323K revision")
        if (root / "pilot.txt").exists() or info.get("timing_eligible") is False:
            raise ValueError("Exploratory timing is ineligible for the benchmark")
        group = (recipe, seed == RULES["calibration_seed"])
        if family is not None and family != group:
            raise ValueError("Incompatible recipes or calibration seeds")
        family = group
        if (method, seed) in seen:
            raise ValueError("Duplicate method and seed")
        seen.add((method, seed))
        rows = []
        device = None
        ledger = checkpoint_ledger(root, info["budget_s"])
        for ck in ledger:
            if sha(root / "weights" / ck["file"]) != ck["sha256"]:
                raise ValueError("Checkpoint digest changed")
            row = {
                "run": f"{method}-{recipe}-s{seed}",
                "scope": scope,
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
            stages = ("screen", "final", "nominal", "dev", "tail", "witness", "quick")
            if costs:
                # Count already-spent subset work even if a complete replay supersedes it.
                stages = ("screen", "dev", "tail", "witness", "quick", "final", "nominal")
                row["costs"] = {}
            for stage, name in _submissions(folder, stages):
                if finals is not None and stage == "final" and ck is ledger[-1]:
                    d = finals[folder / name].check(folder / name)
                else:
                    d = evidence(folder, name, ck, info)
                if reference is not None and any(d.get(k) != reference.get(k) for k in IDENTITY):
                    raise ValueError("Incompatible nominal and development replay environments")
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
                    # A first-failure job only answered the 100% question.
                    stopped = stage == "witness" and early_stop.stopped(d)
                    failed = 1 if stopped else n["failed"]
                    if costs:
                        key = (
                            "first_failure"
                            if name == early_stop.PREFIX
                            else "early_stop"
                            if stopped
                            else stage
                        )
                        row["costs"].setdefault(key, []).append(_cost(d, failed))
                    # Subsets may overlap. The largest witnessed count is a conservative lower bound.
                    row["failed"] = max(row["failed"], failed)
                    continue
                row.update(failed=n["failed"], full=True, count=d["count"])
                if stage == "nominal" and not row["failed"] and all(k in n for k in quality.NOMINAL.values()):
                    row["nominal_metrics"] = {k: n[v] for k, v in quality.NOMINAL.items()}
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
                    timed = timing_sources[root].folder if timing_sources and ck is ledger[-1] else folder
                    if require_final and not smoke and (timed / "latency/summary.json").is_file():
                        device = _timing(timed, ck, info, d, row, device)
                break
        if not require_final:
            yield rows
            continue
        if not rows[-1]["complete"]:
            raise ValueError("Last eligible checkpoint needs a full three-profile replay")
        if not smoke:
            if "p99_ms" not in rows[-1]:
                raise ValueError("Last eligible checkpoint needs an isolated latency replay")
            rows[-1].update(training_metrics(root, method))
        yield rows


def milestone(rows, allowed, gates=None):
    """A subset with k failures proves at least k full failures, never an upper bound."""
    unresolved = False
    for row in rows:
        if row["failed"] > allowed:
            continue
        meets = quality.verdict(row, gates)
        if meets is None:
            unresolved = True
            continue
        if meets:
            return {
                "seconds": None if unresolved else row["seconds"],
                "observed_s": row["seconds"],
                "status": "unresolved" if unresolved else "certified",
            }
    return {"seconds": None, "observed_s": None, "status": "unresolved" if unresolved else "not_reached"}


def _pending(rows, allowed):
    mark = milestone(rows, allowed)
    stop = mark["observed_s"]
    prior = [row for row in rows if stop is None or row["seconds"] < stop]
    pending = [row for row in prior if row["failed"] <= allowed]
    return mark, len(prior) - len(pending), pending


def unresolved(root, level):
    """Read verified evidence at dispatch, in the same order as the speedrun clock."""
    (rows,) = _load([root], False, require_final=False)
    allowed = for_scope(rows[0]["scope"]).milestones[level]
    _, _, pending = _pending(rows, allowed)
    return [r["file"] for r in pending], allowed


def nominal_trace(root, *, reference=None):
    """Release only timing and nominal evidence. An untested save starts with a zero lower bound."""
    (rows,) = _load([root], False, require_final=False, reference=reference)
    return _trace(rows)


def _trace(rows):
    return [{"seconds": r["seconds"], "failure_floor": r["failed"], "full_nominal": r["full"]} for r in rows]


def trace_levels(trace, scope):
    rows = [{"seconds": r["seconds"], "failed": r["failure_floor"], "full": r["full_nominal"]} for r in trace]
    return _levels(rows, for_scope(scope))


def _levels(rows, spec):
    levels = {}
    for level, allowed in spec.milestones.items():
        mark, ruled_out, pending = _pending(rows, allowed)
        levels[level] = mark | {
            "allowed_failures": allowed,
            "ruled_out": ruled_out,
            "unresolved": len(pending),
            "next_save_s": pending[0]["seconds"] if pending else None,
        }
    return levels


def _cost(result, failed):
    duration, workers = result["replay_s"], result["workers"]
    if (
        type(workers) is not int
        or workers < 1
        or type(duration) not in (int, float)
        or not math.isfinite(duration)
        or duration <= 0
    ):
        raise ValueError("Invalid subset replay cost")
    profiles = result["profiles"]
    return {
        "failed": failed,
        "clip_replays": result["count"] * len(profiles),
        "steps": sum(p["steps"] for p in profiles.values()),
        "replay_s": duration,
        "workers": workers,
    }


def _subset_costs(rows, levels):
    """Count observed work and exclusions that no other stage could establish alone."""
    result = {}
    for stage in sorted({k for row in rows for k in row["costs"]}):
        saves = [row["costs"][stage] for row in rows if stage in row["costs"]]
        trials = [trial for group in saves for trial in group]
        exclusive = {}
        for name, mark in levels.items():
            allowed, stop = mark["allowed_failures"], mark["observed_s"]
            exclusive[name] = sum(
                {k for k, group in row["costs"].items() if any(v["failed"] > allowed for v in group)}
                == {stage}
                for row in rows
                if not row["full"] and (stop is None or row["seconds"] < stop)
            )
        result[stage] = {
            "saves": len(saves),
            **({"replays": len(trials)} if len(trials) != len(saves) else {}),
            **{k: sum(t[k] for t in trials) for k in ("clip_replays", "steps", "replay_s")},
            "min_workers": min(t["workers"] for t in trials),
            "max_workers": max(t["workers"] for t in trials),
            "unique_exclusions": exclusive,
        }
    return result


def quality_target(root, gates):
    """Pin the earliest open checkpoint and the least expensive useful stage."""
    (rows,) = _load([root], False, require_final=False)
    row = quality.target(rows, gates)
    if row is not None:
        return row["file"], "final" if row["full"] else "nominal"
    return None


def coverage(root, *, costs=False, trace=False, reference=None, gates=None):
    """Count only earlier saves that can still change the first observed nominal pass."""
    (rows,) = _load([root], False, require_final=False, costs=costs, reference=reference)
    first = rows[0]
    spec = for_scope(first["scope"])
    levels = _levels(rows, spec)
    details = {}
    if gates is not None:
        pending = quality.target(rows, gates)
        proof = quality.evidence(rows, gates)
        if not trace:
            del proof["checks"]
        stage = None if not pending else "final" if pending["full"] else "nominal"
        details["quality"] = proof | {"gates": gates, "next_stage": stage}
    return {
        "schema": "g1-coverage-audit-v1",
        "diagnostic_only": True,
        "protocol": spec.protocol,
        **{key: first[key] for key in ("scope", "method", "recipe", "seed")},
        "saves": len(rows),
        "full_nominal": sum(row["full"] for row in rows),
        "milestones": levels,
        **details,
        **({"nominal_trace": _trace(rows)} if trace else {}),
        **({"subset_costs": _subset_costs(rows, levels)} if costs else {}),
    }


def dominates(a, b):
    return all(a[k] <= b[k] for k in FRONTIER_METRICS) and any(a[k] < b[k] for k in FRONTIER_METRICS)


def boards(runs, gates=None):
    if gates is not None and not quality.valid(gates):
        raise ValueError("Invalid quality gates")
    speed, fixed, passed = [], [], []
    for rows in runs:
        rows = [row.copy() for row in rows]
        curve = [row.pop("screen") for row in rows if "screen" in row]
        last = rows[-1]
        fixed.append(last)
        passed.extend(r for r in rows if r["failed"] == 0 and r.get("complete", True))
        scope = last.get("scope", BONES.scope)
        levels = {"100": 0} if scope == "smoke" else for_scope(scope).milestones
        times = {k: milestone(rows, v) for k, v in levels.items()}
        t = times["100"]["seconds"]
        proof = quality.evidence(rows, gates) if gates else None
        speed.append(
            {
                "run": last["run"],
                "method": last["method"],
                "seed": last["seed"],
                "time_to_coverage_s": t,
                "resolution_s": t - max((r["seconds"] for r in rows if r["seconds"] < t), default=0)
                if t
                else None,
                "time_to_quality_s": proof["seconds"] if proof else None,
                **({"quality": proof} if proof else {}),
                "milestones": times,
                "screen": curve,
            }
        )
    speed.sort(key=lambda x: x["time_to_quality_s" if gates else "time_to_coverage_s"] or math.inf)
    fixed.sort(key=lambda x: (x["failed"], x["mpjpe_mm"]))
    front = [b for b in passed if not any(dominates(a, b) for a in passed)]
    return {"gates": gates, "speedrun": speed, "fixed_budget": fixed, "pareto": front}
