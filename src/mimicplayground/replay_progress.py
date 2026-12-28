"""Read-only estimates of outstanding full-library CPU replay work."""

import hashlib
import json
import math
import time
from pathlib import Path

from .catalog import for_evidence
from .compare import read


def _completed(files, token, profiles, count):
    """Read the frozen journal format. Credit a failed clip's full scheduled length once."""
    seen = set()
    scheduled = executed = 0
    for file in files:
        tag, _, raw = file.read_bytes().partition(b"\n")
        index = int(file.stem)
        if tag != hashlib.sha256(token + index.to_bytes(8) + raw).hexdigest().encode():
            raise ValueError("Replay part checksum mismatch")
        for row in json.loads(raw):
            i = row["id"]
            if i in seen or not 0 <= i < count or set(row) != {"id", *profiles}:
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


def inspect(path):
    """Use committed parts only. Restrict time projections to coherent first attempts."""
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
    if len(files) != state["parts"]:
        return info
    if not profiles or inputs["clips"] != dataset.clips or not math.isfinite(active):
        raise ValueError("Invalid full replay")
    count, scheduled, executed = _completed(files, hashlib.sha256(manifest).digest(), profiles, dataset.clips)
    total = (dataset.frames - dataset.clips) * len(profiles)
    if count != clips or scheduled > total:
        raise ValueError("Journal coverage mismatch")
    info.update(
        completed_steps=scheduled,
        executed_steps=executed,
        total_steps=total,
        work_fraction=scheduled / total,
    )
    if state["attempt"] == 1 and not state["resumed_clips"] and active > 0 and executed:
        rate = executed / active
        info.update(steps_per_s=rate, projected_remaining_s=(total - scheduled) / rate)
    return info


def brief(data):
    """Expose short local names, leaving motion IDs, directories and commands private."""
    jobs = []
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
            for path in sorted((run / "eval").glob(f"*/.{stage}.partial")):
                if selected == ["all"] or path.parent.name in selected:
                    obs = inspect(path)
                    if item["state"] != "running" or item.get("attempts", 1) != 1:
                        obs.pop("steps_per_s", None)
                        obs["projected_remaining_s"] = None
                    partial.append(obs)
        except (OSError, ValueError, TypeError, IndexError, KeyError, ArithmeticError):
            # Publication removes the journal immediately. Do not interfere with the writer.
            partial.append({"status": "unavailable"})
    return {"counts": data["counts"], "jobs": jobs}
