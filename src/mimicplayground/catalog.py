"""The two versioned G1 training sets use disjoint leaderboard identities."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Dataset:
    scope: str
    protocol: str
    clips: int
    frames: int
    dataset: str
    revision: str
    title: str

    @property
    def milestones(self):
        # Use integer arithmetic so the boundary clip can never round into a pass.
        return {"99": self.clips // 100, "99.9": self.clips // 1000, "99.99": self.clips // 10000, "100": 0}


BONES = Dataset(
    "bones129k",
    "boneseed-g1-h100-v1",
    129514,
    47333530,
    "bones-studio/seed",
    "2f59b2077b9da34dd4e43618e705c7cb962c9a66",
    "BONES-SEED",
)
FULL = Dataset(
    "full323k",
    "full323k-g1-h100-v1",
    323439,
    216506882,
    "mimicplayground/full323k",
    "full323k-v1",
    "Full-323K",
)
DATASETS = (BONES, FULL)


def for_scope(scope):
    for spec in DATASETS:
        if scope == spec.scope:
            return spec
    raise ValueError(f"Unknown benchmark scope {scope!r}")


def for_store(meta):
    for spec in DATASETS:
        if meta["dataset"] == spec.dataset:
            return spec
    raise ValueError("Unknown motion store")


def for_evidence(scope, protocol):
    """Smoke and private subsets must never be promoted to full coverage."""
    for spec in DATASETS:
        if protocol == spec.protocol and (
            scope in (spec.scope, "subset") or scope == "smoke" and spec is BONES
        ):
            return spec
    raise ValueError("Invalid replay scope or protocol")
