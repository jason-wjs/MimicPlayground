"""Join a component profile to its exact development policy without publishing paths."""

import math
from statistics import median

from .catalog import for_scope
from .compare import read
from .evaluate import SIZES
from .nominations import valid_digest
from .sim import PROFILES

PHASES = ("integrate", "predict", "control", "observe", "reference", "setup", "metrics", "other")
MATCH = ("protocol", "ids_sha256", "xml_sha256", "mujoco", "ort", "clips")


def _positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def _timing(row):
    steps, clips = row["steps"], row["clips"]
    passes = row["passes"]
    if not passes or len(passes) % 2:
        raise ValueError("Expected paired CPU passes")
    calls = None
    plain, measured = [], []
    for i, p in enumerate(passes):
        instrumented = i % 4 in (1, 2)
        if p["instrumented"] is not instrumented or not all(_positive(p[k]) for k in ("cpu_s", "wall_s")):
            raise ValueError("Invalid order or duration in CPU profile")
        if not instrumented:
            if "components_s" in p or "calls" in p:
                raise ValueError("Unexpected measurements in a plain trial")
            plain.append(p)
            continue
        count, seconds = p["calls"], p["components_s"]
        if (
            count.keys() != set(PHASES) - {"other"}
            or any(type(n) is not int for n in count.values())
            or count["observe"] != steps
            or count["control"] != steps
            or count["integrate"] != 4 * steps
            or count["setup"] != clips
            or count["metrics"] != clips
            or not 0 < count["predict"] == count["reference"] <= steps
            or calls is not None
            and calls != count
            or seconds.keys() != set(PHASES)
            or not all(_positive(t) for t in seconds.values())
            or not math.isclose(sum(seconds.values()), p["cpu_s"], abs_tol=1e-8)
        ):
            raise ValueError("Inconsistent rollout calls or thread CPU times")
        calls = count
        measured.append(p)
    total = sum(p["cpu_s"] for p in measured)
    return {
        "batch": row["batch"],
        "steps": steps,
        "repeats": len(plain),
        "steps_per_s": steps / median(p["wall_s"] for p in plain),
        "cpu_ratio": total / sum(p["cpu_s"] for p in plain),
        "shares": {k: sum(p["components_s"][k] for p in measured) / total for k in PHASES},
    }


def series(paths, diagnostics):
    if not paths:
        return []
    sources = [read(path) for path in diagnostics]
    seen = set()
    rows = []
    for path in paths:
        d = read(path)
        profile = d["profile"]
        key = d["protocol"], d["policy_sha256"], profile
        matches = [
            (data, row)
            for data in sources
            if all(d[k] == data[k] for k in MATCH)
            for row in data["runs"]
            if row["policy_sha256"] == d["policy_sha256"]
        ]
        if (
            d["schema"] != "g1-cpu-breakdown-v1"
            or d["diagnostic_only"] is not True
            or d["selection"] != "dev"
            or d["clips"] != SIZES["dev"]
            or profile not in PROFILES
            or type(d["batch"]) is not int
            or not 1 <= d["batch"] <= d["clips"]
            or any(not valid_digest(d[k]) for k in ("reference_sha256", "timing_sha256", "policy_sha256"))
            or key in seen
            or len(matches) != 1
        ):
            raise ValueError("Expected a unique component profile for a known development run")
        seen.add(key)
        [(data, run)] = matches
        if any(type(d[k]) is not int or d[k] != run["profiles"][profile][k] for k in ("failed", "steps")):
            raise ValueError("Profile outcomes differ from development replay")
        rows.append(
            {
                "library": for_scope(data["scope"]).title,
                **{k: run[k] for k in ("method", "recipe", "seed")},
                "profile": profile,
                **_timing(d),
            }
        )
    return rows
