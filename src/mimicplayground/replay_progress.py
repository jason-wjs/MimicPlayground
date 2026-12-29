"""Read-only estimates of outstanding full-library CPU replay work."""

import hashlib
import json
import math
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from .catalog import for_evidence
from .compare import read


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


def inspect(path, *, dispatcher=None, readers=1):
    """Use committed parts only. A single reading can project only a coherent first attempt."""
    manifest = (path / "inputs.json").read_bytes()
    inputs = json.loads(manifest)["inputs"]
    progress = path / "progress.json"
    state = read(progress)
    active, clips = state["active_s"], state["clips"]
    profiles = [p for p in inputs["profiles"] if p not in inputs.get("reused_profiles", {})]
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
    if inputs["split"] != "full" or inputs["scope"] in ("smoke", "subset"):
        return info
    dataset = for_evidence(inputs["scope"], inputs["protocol"])
    files = list(path.glob("[0-9]" * 8 + ".part"))
    # Check the short directory listing. Reading all completed batches can
    # take longer than the interval between two seals on a busy machine.
    if len(files) != state["parts"] or read(progress) != state:
        return info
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


def brief(data, previous=None, *, readers=1):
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
            pattern = "*/.witness*.partial" if stage == "witness" else f"*/.{stage}.partial"
            for path in sorted((run / "eval").glob(pattern)):
                if stage == "witness":
                    token = job.get("nomination_sha256")
                    if path.name not in (".witness.partial", f".witness-{token}.partial"):
                        continue
                    if read(path / "inputs.json")["inputs"].get("nomination_sha256") != token:
                        continue
                if selected == ["all"] or path.parent.name in selected:
                    attempt = item.get("attempts", 1)
                    obs = inspect(
                        path, dispatcher=(item["id"], attempt, item.get("started")), readers=readers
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
    return {"counts": data["counts"], "jobs": jobs}
