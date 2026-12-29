"""Suggest private clips for fresh replays. Never score work from an unfinished journal."""

import hashlib
import json
import os
import re
from collections import Counter
from functools import cache
from tempfile import NamedTemporaryFile

import numpy as np

from .compare import replay
from .data import sha
from .evaluate import SIZES, selection
from .replay_progress import read_part
from .sim import PROFILES

SCHEMA = "mplay-witness-candidates-v1"
PUBLISHED_PROFILES = {
    "quick": ({"nominal"},),
    "screen": ({"nominal"},),
    "dev": (set(PROFILES),),
    "full": ({"nominal"}, set(PROFILES)),
}


def valid_digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def selection_digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def _failure(sample, length):
    steps = sample["steps"]
    if (
        type(sample["failed"]) is not bool
        or type(steps) is not int
        or not 1 <= steps <= length
        or sample["progress"] != steps / length
        or not sample["failed"]
        and steps != length
    ):
        raise ValueError("Invalid replay outcome")
    return sample["failed"]


def _completed(folder, view, xml_digest, from_profile):
    """Accept only published, re-aggregated observations on an exact standard selection."""
    manifest, clips = folder / "summary.json", folder / "clips.jsonl"
    hashes = sha(manifest), sha(clips)
    data, rows = replay(folder)
    split, policy = data.get("split"), data.get("policy_sha256")
    if (
        set(data["profiles"]) not in PUBLISHED_PROFILES.get(split, ())
        or data["xml_sha256"] != xml_digest
        or not valid_digest(policy)
        or (sha(manifest), sha(clips)) != hashes
    ):
        raise ValueError("Expected a stable nominal replay with matching selection and XML")
    identity, bounds = view(split)
    if any(data.get(k) != v for k, v in identity.items()) or rows.keys() != {i for i, *_ in bounds}:
        raise ValueError("Different store, fixture or clip IDs in completed replay")
    if from_profile != "nominal" and set(data["profiles"]) != set(PROFILES):
        raise ValueError("Perturbation nominations require completed three-profile replays")
    # Validate every selected duration, even after another condition supplies a vote.
    profiles = PROFILES if from_profile != "nominal" else ("nominal",)
    failed = set()
    for i, start, end, _ in bounds:
        for profile in profiles:
            if _failure(rows[i][profile], end - start - 1) and from_profile in ("any", profile):
                failed.add(i)
    return {
        "policy_sha256": policy,
        "summary_sha256": hashes[0],
        "clips_sha256": hashes[1],
        "split": split,
        "parts": 0,
    }, failed


def _source(folder, identity, ordered, xml_digest):
    manifest = (folder / "inputs.json").read_bytes()
    data = json.loads(manifest)
    meta, size = data["inputs"], data["size"]
    profiles, policy = meta["profiles"], meta["policy_sha256"]
    if (
        any(meta.get(k) != v for k, v in identity.items())
        or meta["clips"] != len(ordered)
        or meta["xml_sha256"] != xml_digest
        or profiles not in (["nominal"], list(PROFILES))
        or "reused_profiles" in meta
        or not valid_digest(policy)
        or type(size) is not int
        or size < 1
    ):
        raise ValueError("Expected a matching full replay with fresh nominal batches")
    token = hashlib.sha256(manifest).digest()
    snapshot = hashlib.sha256()
    failed = set()
    # Fix the file list once. New seals can safely arrive during the scan.
    files = sorted(folder.glob("[0-9]" * 8 + ".part"))
    for file in files:
        index, rows, tag = read_part(file, token)
        expected = ordered[index * size : (index + 1) * size]
        if not expected or len(rows) != len(expected):
            raise ValueError("Unexpected replay batch size or index")
        snapshot.update(tag)
        for row, (i, start, end, _) in zip(rows, expected, strict=True):
            if set(row) != {"id", *profiles} or type(row["id"]) is not int or row["id"] != i:
                raise ValueError("Replay part differs from the evaluation order")
            if _failure(row["nominal"], end - start - 1):
                failed.add(i)
    if not files or (folder / "inputs.json").read_bytes() != manifest:
        raise ValueError("Expected a stable journal with at least one sealed batch")
    return {
        "policy_sha256": policy,
        "inputs_sha256": token.hex(),
        "parts_sha256": snapshot.hexdigest(),
        "parts": len(files),
    }, failed


def freeze(store, xml, sources, out, limit, *, exclude=(), from_profile="nominal"):
    """One vote per policy. Prefer shorter clips at equal votes to bound CPU cost."""
    if not 1 <= limit <= SIZES["screen"]:
        raise ValueError("Limit must be between 1 and 4096")
    if from_profile not in (*PROFILES, "any"):
        raise ValueError("Unknown failure nomination profile")
    provenance = {} if from_profile == "nominal" else {"from_profile": from_profile}
    identity, bounds = selection(store, "full", False)

    @cache
    def view(split):
        if split == "full":
            return identity, bounds
        selected, entries = selection(store, split, False)
        if any(
            selected.get(k) != v for k, v in identity.items() if k not in ("scope", "split", "ids_sha256")
        ):
            raise ValueError("Store changed between selections")
        return selected, entries

    ordered = sorted(bounds, key=lambda b: b[1] - b[2])
    xml_digest = sha(xml)
    votes, policies = Counter(), {}
    for source in sources:
        if (source / "summary.json").is_file():
            audit, failed = _completed(source, view, xml_digest, from_profile)
        else:
            if from_profile != "nominal":
                raise ValueError("Perturbation nominations require completed replays")
            audit, failed = _source(source, identity, ordered, xml_digest)
        key = audit["policy_sha256"]
        if key in policies:
            raise ValueError("Use distinct source policies")
        policies[key] = audit
        votes.update(failed)
    if not votes:
        condition = "" if from_profile == "any" else f" {from_profile}"
        raise ValueError(f"No{condition} failures in verified sources")
    prior, dropped = set(), 0
    for path in exclude:
        digest, data = _read_list(path)
        old = _verified_ids(data, identity, bounds, xml_digest)
        prior.add(digest)
        for i in old:
            if votes.pop(i, 0):
                dropped += 1
    if not votes:
        raise ValueError("No remaining candidates after excluding prior lists")
    lengths = {i: end - start for i, start, end, _ in bounds if i in votes}
    ids = sorted(sorted(votes, key=lambda i: (-votes[i], lengths[i], i))[:limit])
    payload = {
        "schema": SCHEMA,
        "identity": identity,
        "xml_sha256": xml_digest,
        "sources": [policies[k] for k in sorted(policies)],
        **provenance,
        **({"excluded_sha256": sorted(prior)} if prior else {}),
        "ids": ids,
        "ids_sha256": selection_digest(ids),
    }
    return {
        **_publish(out, payload),
        **provenance,
        **({"excluded": dropped} if prior else {}),
        "policies": len(policies),
        "parts": sum(p["parts"] for p in policies.values()),
    }


def _publish(out, payload):
    """Install one complete private list without replacing a previous selection."""
    raw = json.dumps(payload, allow_nan=False, sort_keys=True).encode() + b"\n"
    out.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
    with NamedTemporaryFile(dir=out.parent) as temp:
        temp.write(raw)
        temp.flush()
        os.fsync(temp.fileno())
        os.link(temp.name, out)
    return {"candidates": len(payload["ids"]), "nomination_sha256": hashlib.sha256(raw).hexdigest()}


def freeze_starts(store, xml, discovery, out, limit, *, exclude=()):
    """Select full references by starting state alone. Only fresh rollouts can rule out a save."""
    from . import full, start_probe

    if type(limit) is not int or not 1 <= limit <= SIZES["screen"]:
        raise ValueError("Limit must be between 1 and 4096")
    identity, bounds = selection(store, "full", False)
    if identity["scope"] != full.SCOPE or identity["protocol"] != full.PROTOCOL:
        raise ValueError("Low-start selection requires a verified Full-323K library")
    xml_digest = sha(xml)
    discovery_digest, original = _read_list(discovery)
    source_ids = _verified_ids(original, identity, bounds, xml_digest)
    prior, used = set(), set()
    for path in exclude:
        digest, data = _read_list(path)
        used.update(_verified_ids(data, identity, bounds, xml_digest))
        prior.add(digest)
    motions = json.loads((store / "library.json").read_bytes())["motions"]
    drop = {motions[i].get("source_sha256") for i in source_ids}
    states = np.load(store / "states.npy", mmap_mode="r", allow_pickle=False)
    speed, low, _ = start_probe.start_bands(motions, states[[b[1] for b in bounds]])
    eligible = set()
    for i in np.flatnonzero(low & (speed <= start_probe.SLOW_MPS)).tolist():
        m = motions[i]
        if (
            m.get("subset") == "motion_decode"
            and m["resampled_frames"] >= start_probe.FRAMES
            and m["source_sha256"] not in drop
        ):
            eligible.add(i)
    if not eligible - used:
        raise ValueError("No remaining low starts after exclusions")
    ids = sorted(sorted(eligible - used, key=lambda i: (motions[i]["resampled_frames"], i))[:limit])
    payload = {
        "schema": SCHEMA,
        "identity": identity,
        "xml_sha256": xml_digest,
        "selection": "motion-decode-slow-low-v1",
        "discovery_sha256": discovery_digest,
        "excluded_sha256": sorted(prior),
        "ids": ids,
        "ids_sha256": selection_digest(ids),
    }
    return {
        **_publish(out, payload),
        "eligible": len(eligible),
        "excluded": len(eligible & used),
        "planned_steps": sum(motions[i]["resampled_frames"] - 1 for i in ids),
    }


def _read_list(source, expected=None):
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("Nominations changed after submission")
    return digest, json.loads(raw)


def _verified_ids(data, identity, bounds, xml_digest):
    ids = data["ids"]
    if (
        data.get("schema") != SCHEMA
        or data["identity"] != identity
        or data["xml_sha256"] != xml_digest
        or not isinstance(ids, list)
        or not 1 <= len(ids) <= SIZES["screen"]
        or any(type(i) is not int or not 0 <= i < len(bounds) for i in ids)
        or sorted(set(ids)) != ids
        or data["ids_sha256"] != selection_digest(ids)
    ):
        raise ValueError("Invalid candidates or different store, fixture or XML")
    return ids


def candidates(store, source, xml, select, expected):
    """The frozen file selects motions only. Current bounds provide all initial states."""
    digest, data = _read_list(source, expected)
    identity, bounds = select(store, "full", False)
    ids = _verified_ids(data, identity, bounds, sha(xml))
    chosen = [bounds[i] for i in ids]
    if [b[0] for b in chosen] != ids:
        raise ValueError("Expected canonical full-store motion order")
    return identity | {
        "scope": "subset",
        "split": "witness",
        "witness_split": "candidates",
        "nomination_sha256": digest,
        "ids_sha256": data["ids_sha256"],
    }, chosen
