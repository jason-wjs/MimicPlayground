import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("change", [None, "goal", "names", "qpos"])
def test_cpu_loader_covers_the_wraparound_and_detects_drift(tmp_path, monkeypatch, change):
    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    import nabla_loader_check

    monkeypatch.setitem(
        sys.modules, "nablamimic.motion_lib", SimpleNamespace(KEYS=["qpos"], MotionLibrary=SimpleNamespace)
    )
    shards = [f"s{i}" for i in range(9)]
    for i, name in enumerate(shards):
        np.savez(
            tmp_path / f"{name}.npz",
            names=[name],
            starts=[0],
            lengths=[1],
            qpos=np.full((1, 2), i, dtype=np.float32),
        )
    order = np.random.RandomState(3).permutation(len(shards))

    def upstream(names, capacity):
        arr = np.array([[shards.index(k)] * 2 for k in names], dtype=np.float32)
        if change == "qpos" and names[0] == shards[order[-1]]:
            arr = arr.astype(np.float64)
        return SimpleNamespace(
            names=list(reversed(names)) if change == "names" else names,
            qpos=arr,
            starts=np.arange(capacity),
            last=np.arange(capacity),
            fps=50,
            bodies=["pelvis"],
            upstream=True,
        )

    def goals(lib, q0):
        return lib.qpos + int(change == "goal" and getattr(lib, "upstream", False))

    library = SimpleNamespace(
        shards=shards,
        clips={k: {"shard": k, "offset": 0, "length": 1} for k in shards},
        root=tmp_path,
        fps=50,
        bodies=["pelvis"],
        working_set=upstream,
        capacity=lambda width: width,
    )
    if change:
        with pytest.raises(ValueError, match=change):
            nabla_loader_check.check(library, ["qpos"], goals, 3, 2)
    else:
        result = nabla_loader_check.check(library, ["qpos"], goals, 3, 2)
        assert result["shards"][1][0] == shards[order[-1]]
        assert result["shards"][0][:-1] == result["shards"][1][1:]
        assert len(result["verified"]) == 2
        with pytest.raises(ValueError, match="first pass"):
            nabla_loader_check.check(library, ["qpos"], goals, 3, 3)
