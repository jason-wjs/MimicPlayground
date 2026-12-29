"""Bind the optional BONES-only NablaMimic comparison to private parity evidence."""

import json
import re
from pathlib import Path

from . import data, full_heldout, nabla_audit

REVISION = "bfbb2a6773b4776c17402a34a93ec7589d9c7c18"
PROFILES = {"nominal": 3, "delay20": 3, "dr": 2}
TOOLS = Path(__file__).resolve().parents[2] / "tools"


def training(run, info, record):
    cfg = json.loads((run / "weights/config.json").read_bytes())
    period, save = {"official": (2000, 250), "budget30": (320, 64)}[info["recipe"]]
    expected = {
        "seed": info["seed"],
        "git_commit": REVISION,
        "git_dirty": False,
        "residual_action": True,
        "anchor_to_decoder": True,
        "obs_mode": "anchor_ori",
        "hist_len": 10,
        "ws_shards": 8,
        "ws_swap": period,
        "ckpt_every": save,
        "horizon": 64,
    }
    ckpt = re.fullmatch(r"ckpt_(\d+)\.npz", record["file"])
    if (
        info["commit"] != REVISION
        or any(cfg.get(k) != v for k, v in expected.items())
        or not ckpt
        or int(ckpt[1]) <= 0
        or int(ckpt[1]) % save
    ):
        raise ValueError("Unexpected NablaMimic revision, recipe or checkpoint")
    stats = nabla_audit.training_metrics(run)
    # Upstream writes its log every ten updates. The observer can see a newer save.
    if not -10 <= stats["last_logged_iteration"] - int(ckpt[1]) <= save:
        raise ValueError("NablaMimic log does not match the last save")
    return stats


def check_errors(report):
    for key in ("jax_action_max_abs", "jax_residual_max_abs"):
        value = report[key]
        if type(value) not in (int, float) or not 0 <= value <= 1e-4:
            raise ValueError("NablaMimic JAX parity failed")


def verify(run, info, record, policy):
    """Recheck the archived weight, controller, profile coverage and private parity artefacts."""
    training(run, info, record)
    verify_probe(record, policy, policy.parent)


def verify_probe(record, policy, folder):
    """The study keeps reference frames in a separate private folder outside the run."""
    report = json.loads((folder / "heldout-parity.json").read_bytes())
    check_errors(report)
    check_errors(json.loads((policy.parent / "jax-parity.json").read_bytes()))
    expected = {
        "selection_sha256": full_heldout.SELECTION_SHA,
        "xml_sha256": full_heldout.XML_SHA,
        "fixture_sha256": full_heldout.FIXTURE_SHA,
        "policy_sha256": data.sha(policy),
        "source_sha256": record["sha256"],
        "private_probe_sha256": data.sha(folder / "heldout-probe.npz"),
        "capture_sha256": data.sha(TOOLS / "full_nabla_probe.py"),
        "verifier_sha256": data.sha(TOOLS / "nabla_parity.py"),
        "decisions": 10,
        "profiles": PROFILES,
    }
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("NablaMimic held-out validation does not match this export")
