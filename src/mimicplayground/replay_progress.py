"""Read-only estimates of outstanding full-library CPU replay work."""

import hashlib
import json
import math
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from .catalog import for_evidence
from .compare import read
from .sim import PROFILES


class WorkEstimate:
    """Plan CPU hours across full-library jobs at a user-supplied per-core rate."""

    def __init__(self, rate):
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("Expected a positive finite --steps-per-core-s")
        self.rate = rate
        self.omitted = Counter()
        self.targets = set()
        self.checkpoints = {}
        self.steps = 0

    def add(self, job, row):
        stage = job["stage"]
        if stage not in ("nominal", "final"):
            self.omitted["subset"] += 1
            return
        # A dynamic filter can skip the save until the dispatcher actually
        # starts its journal. Earlier named saves otherwise cost the same as last.
        selection = job.get("select")
        conditional = job.get("unresolved") is not None or job.get("quality_gates") is not None
        if (
            not isinstance(selection, list)
            or len(selection) != 1
            or selection == ["all"]
            or (conditional and (row["state"] != "running" or not row["partial"]))
        ):
            self.omitted["selection"] += 1
            return
        try:
            target, remaining, key, profiles = self._remaining(job, row)
        except (OSError, KeyError, TypeError, IndexError, ValueError):
            self.omitted["unavailable"] += 1
            return
        if target in self.targets:
            raise ValueError("Two queues target the same replay. Use one for the work estimate.")
        self.targets.add(target)
        self.steps += remaining
        row["remaining_steps"] = remaining
        if key:
            self.checkpoints.setdefault(key, []).append((row, profiles))

    @staticmethod
    def _remaining(job, row):
        from .nominations import valid_digest

        run = Path(job["run"]).resolve()
        info = read(run / "run.json")
        if info["status"] != "completed" or info["scope"] in ("smoke", "subset"):
            raise ValueError("No final library selection")
        dataset = for_evidence(info["scope"], info["protocol"])
        ledger = read(run / "checkpoints.json")
        names = [c["file"] for c in ledger]
        name = names[-1] if job["select"] == ["last"] else job["select"][0]
        if (
            not isinstance(name, str)
            or name in ("", ".", "..")
            or Path(name).name != name
            or names.count(name) != 1
        ):
            raise ValueError("Expected one known checkpoint")
        folder = run / "eval" / name
        stage = job["stage"]
        profiles = PROFILES if stage == "final" else ("nominal",)
        if job.get("reuse_nominal"):
            profiles = profiles[1:]
        total = (dataset.frames - dataset.clips) * len(profiles)
        if not profiles:
            raise ValueError("Invalid stage")
        # Advisory only. Avoid reading weights, ONNX files, the store or XML during a progress scan.
        record = ledger[names.index(name)]
        key = None
        if valid_digest(record.get("sha256")):
            fields = info, record, job.get("batch"), job.get("xml")
            key = hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).digest()
        # Dispatch starts before export and store verification. Keep the full
        # budget during that gap, without treating it as observed throughput.
        waiting = (
            row["state"] in ("queued", "running")
            and not row["partial"]
            and not (folder / f".{stage}.partial").exists()
        )
        if (folder / stage).exists():
            raise ValueError("Already published")
        if waiting:
            if row["state"] == "running":
                row["estimate_basis"] = "before_journal"
            return (folder, stage), total, key, profiles
        (obs,) = row["partial"]
        if obs["checkpoint"] != name or obs["total_steps"] != total or tuple(obs["profiles"]) != profiles:
            raise ValueError("Mismatched queue and journal")
        return (folder, stage), total - obs["completed_steps"], key, profiles

    def summary(self):
        groups = 0
        for _, entries in sorted(self.checkpoints.items()):
            counts = Counter(p for _, profiles in entries for p in profiles)
            if not any(n > 1 for n in counts.values()):
                continue
            groups += 1
            for row, profiles in entries:
                if shared := [p for p in profiles if counts[p] > 1]:
                    row["possible_overlap"] = {"group": groups, "profiles": shared}
        return {
            "steps_per_core_s": self.rate,
            **({"possible_overlap_groups": groups} if groups else {}),
            "estimated_jobs": len(self.targets),
            "omitted": dict(self.omitted),
            "remaining_steps": self.steps if self.targets else None,
            "core_hours": self.steps / self.rate / 3600 if self.targets else None,
        }


def read_part(file, token):
    """Read one atomically sealed batch without touching the live journal."""
    tag, _, raw = file.read_bytes().partition(b"\n")
    index = int(file.stem)
    if tag != hashlib.sha256(token + index.to_bytes(8) + raw).hexdigest().encode():
        raise ValueError("Replay part checksum mismatch")
    return index, json.loads(raw), tag


def _batches(files, token, readers):
    """Overlap remote reads, retaining at most one pending batch per reader."""
    if readers == 1:
        for path in files:
            yield read_part(path, token)
        return
    paths = iter(files)
    with ThreadPoolExecutor(max_workers=readers) as pool:
        pending = deque(pool.submit(read_part, p, token) for p in islice(paths, readers))
        while pending:
            batch = pending.popleft().result()
            if (path := next(paths, None)) is not None:
                pending.append(pool.submit(read_part, path, token))
            yield batch


def _completed(files, token, profiles, count, readers=1):
    """Read the frozen journal format. Credit a failed clip's full scheduled length once."""
    seen = set()
    scheduled = executed = 0
    for _, rows, _ in _batches(files, token, readers):
        for row in rows:
            i = row["id"]
            if type(i) is not int or i in seen or not 0 <= i < count or set(row) != {"id", *profiles}:
                raise ValueError("Invalid replay batch selection")
            seen.add(i)
            n = None
            for key in profiles:
                k = row[key]["steps"]
                p = row[key]["progress"]
                if type(k) is not int or not 0 < p <= 1 or k < 1:
                    raise ValueError("Invalid replay progress")
                length = round(k / p)
                if p != k / length or (n is not None and length != n):
                    raise ValueError("Inconsistent replay duration")
                n = length
                scheduled += length
                executed += k
    return len(seen), scheduled, executed


def _check_counters(state, total):
    active = state["active_s"]
    if (
        type(total) is not int
        or any(type(state[k]) is not int for k in ("clips", "parts", "workers", "attempt", "resumed_clips"))
        or not 0 <= state["parts"] <= state["clips"] <= total
        or not 0 <= state["resumed_clips"] <= state["clips"]
        or min(state["workers"], state["attempt"], total) < 1
        or type(active) not in (int, float)
        or not math.isfinite(active)
        or active < 0
    ):
        raise ValueError("Invalid progress counters")


def _listing(path, state):
    """Retry the cheap listing once if a new batch was sealed during the read."""
    for _ in range(2):
        files = list(path.glob("[0-9]" * 8 + ".part"))
        after = read(path / "progress.json")
        if after == state and len(files) == state["parts"]:
            return state, files
        if any(after[k] != state[k] for k in ("attempt", "workers", "resumed_clips")) or any(
            after[k] < state[k] for k in ("active_s", "parts", "clips")
        ):
            break
        state = after
    return state, None


def inspect(path, *, dispatcher=None, readers=1, counters_only=False):
    """Use committed parts only. A single reading can project only a coherent first attempt."""
    manifest = (path / "inputs.json").read_bytes()
    inputs = json.loads(manifest)["inputs"]
    progress = path / "progress.json"
    profiles = [p for p in inputs["profiles"] if p not in inputs.get("reused_profiles", {})]
    try:
        state = read(progress)
    except FileNotFoundError:
        if counters_only:
            # No directory scan to distinguish a new journal from a publication race.
            raise
        # The writer publishes inputs before computing the longest batch.
        # Without a first seal there is no worker clock or usable interval.
        if (
            inputs["split"] != "full"
            or inputs["scope"] in ("smoke", "subset")
            or not profiles
            or any(path.glob("*.part"))
            or progress.exists()
            or (path / "inputs.json").read_bytes() != manifest
        ):
            raise
        dataset = for_evidence(inputs["scope"], inputs["protocol"])
        if inputs["clips"] != dataset.clips:
            raise ValueError("Invalid full replay")
        return {
            "checkpoint": path.parent.name,
            "status": "awaiting_first_batch",
            "profiles": profiles,
            "clips": dataset.clips,
            "total_steps": (dataset.frames - dataset.clips) * len(profiles),
            "last_write_age_s": max(0, time.time() - (path / "inputs.json").stat().st_mtime),
            "completed_clips": 0,
            "completed_steps": 0,
            "executed_steps": 0,
            "work_fraction": 0.0,
            "clip_fraction": 0.0,
            "projected_remaining_s": None,
        }
    files = None
    if counters_only:
        _check_counters(state, inputs["clips"])
    elif inputs["split"] == "full" and inputs["scope"] not in ("smoke", "subset"):
        # Never rescan all checksums just because the writer sealed another batch.
        state, files = _listing(path, state)
    active, clips = state["active_s"], state["clips"]
    info = {
        "checkpoint": path.parent.name,
        "status": "partial",
        "workers": state["workers"],
        "attempt": state["attempt"],
        "active_s": active,
        "last_write_age_s": max(0, time.time() - progress.stat().st_mtime),
        "completed_clips": clips,
        "clips": inputs["clips"],
        "clip_fraction": clips / inputs["clips"],
        "profiles": profiles,
        "work_fraction": None,
        "projected_remaining_s": None,
    }
    if counters_only:
        return info | {"status": "counters_only", "parts": state["parts"]}
    if files is None:
        return info
    dataset = for_evidence(inputs["scope"], inputs["protocol"])
    if not profiles or inputs["clips"] != dataset.clips or not math.isfinite(active):
        raise ValueError("Invalid full replay")
    count, scheduled, executed = _completed(
        files, hashlib.sha256(manifest).digest(), profiles, dataset.clips, readers
    )
    total = (dataset.frames - dataset.clips) * len(profiles)
    if count != clips or scheduled > total or read(progress)["attempt"] != state["attempt"]:
        raise ValueError("Journal coverage mismatch")
    # Recovery can rediscover saved parts after the first new seal. Never count
    # them as additional throughput. Bind both readings to a single worker pool.
    stamp = (dispatcher, path.parent.name, state["attempt"], state["workers"], state["resumed_clips"])
    info.update(
        window_sha256=hashlib.sha256(manifest + json.dumps(stamp).encode()).hexdigest(),
        completed_steps=scheduled,
        executed_steps=executed,
        total_steps=total,
        work_fraction=scheduled / total,
    )
    if state["attempt"] == 1 and not state["resumed_clips"] and active > 0 and executed:
        rate = executed / active
        info.update(steps_per_s=rate, projected_remaining_s=(total - scheduled) / rate, rate_basis="attempt")
    return info


def _interval(obs, previous):
    if previous is None or obs["completed_clips"] <= previous["completed_clips"]:
        return
    elapsed = obs["active_s"] - previous["active_s"]
    steps = obs["executed_steps"] - previous["executed_steps"]
    scheduled = obs["completed_steps"] - previous["completed_steps"]
    if not math.isfinite(elapsed) or elapsed <= 0 or not 0 < steps <= scheduled <= obs["total_steps"]:
        return
    rate = steps / elapsed
    obs.update(
        steps_per_s=rate,
        rate_basis="interval",
        measured_s=elapsed,
        measured_steps=steps,
        projected_remaining_s=(obs["total_steps"] - obs["completed_steps"]) / rate,
    )


def _journals(root, stage, selected):
    pattern = ".witness*.partial" if stage == "witness" else f".{stage}.partial"
    if selected == ["all"]:
        return sorted(root.glob(f"*/{pattern}"))
    # Most live queries target one save. Avoid a metadata lookup for every
    # unrelated checkpoint on a network mount.
    folders = {root / s for s in selected if s not in ("", ".", "..") and Path(s).name == s}
    return sorted(path for folder in folders for path in folder.glob(pattern))


def brief(data, previous=None, *, readers=1, estimate=None, counters_only=False):
    """Expose short local names, leaving motion IDs, directories and commands private."""
    if type(readers) is not int or readers < 1:
        raise ValueError("Expected a positive number of readers")
    jobs = []
    snapshots = {
        p["window_sha256"]: p
        for job in (previous["jobs"] if previous is not None else [])
        if job["state"] == "running"
        for p in job["partial"]
        if "window_sha256" in p
    }
    for item in data["jobs"]:
        if item["state"] == "done":
            continue
        job = item["job"]
        run, stage = Path(job["run"]), job["stage"]
        partial = []
        jobs.append({"run": run.name, "stage": stage, "state": item["state"], "partial": partial})
        if item["state"] not in ("running", "blocked", "failed") or stage == "latency":
            continue
        try:
            selected = job["select"]
            if selected == ["last"]:
                selected = [read(run / "checkpoints.json")[-1]["file"]]
            for path in _journals(run / "eval", stage, selected):
                if stage == "witness":
                    token = job.get("nomination_sha256")
                    if path.name not in (".witness.partial", f".witness-{token}.partial"):
                        continue
                    if read(path / "inputs.json")["inputs"].get("nomination_sha256") != token:
                        continue
                attempt = item.get("attempts", 1)
                obs = inspect(
                    path,
                    dispatcher=(item["id"], attempt, item.get("started")),
                    readers=readers,
                    counters_only=counters_only,
                )
                if previous is not None or item["state"] != "running" or attempt != 1:
                    obs.pop("steps_per_s", None)
                    obs.pop("rate_basis", None)
                    obs["projected_remaining_s"] = None
                if previous is not None and item["state"] == "running":
                    _interval(obs, snapshots.get(obs.get("window_sha256")))
                partial.append(obs)
        except (OSError, ValueError, TypeError, IndexError, KeyError, ArithmeticError):
            # Publication removes the journal immediately. Do not interfere with the writer.
            partial.append({"status": "unavailable"})
    if estimate is not None:
        pending = (item["job"] for item in data["jobs"] if item["state"] != "done")
        for job, row in zip(pending, jobs, strict=True):
            estimate.add(job, row)
    return {"counts": data["counts"], "jobs": jobs}
