import copy
import gc
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("tools").resolve()))
    import nabla_probe_binding

    return nabla_probe_binding


class TrackingEnv:
    TABLES = ("positions", "goals")

    def __init__(self):
        self.positions = np.array([1.0, 2.0])
        self.goals = np.array([3.0, 4.0])

    def tables(self):
        return {k: getattr(self, k) for k in self.TABLES}

    def bind(self, tables):
        other = copy.copy(self)
        for k in self.TABLES:
            setattr(other, k, tables[k])
        return other


def test_only_the_first_identity_binding_views_the_environment(probe):
    class Trial(probe.ProbeBinding, TrackingEnv):
        pass

    env = Trial()
    # A transformed call can occur before the one-shot initialization probe.
    explicit = env.tables() | {"positions": env.positions.copy()}
    regular = env.bind(explicit)
    assert regular is not env and regular.positions is explicit["positions"]
    current = env.bind(env.tables())
    assert current is env
    later = env.bind(env.tables())
    assert later is not env
    env.positions = np.array([5.0, 6.0])
    np.testing.assert_array_equal(later.positions, [1.0, 2.0])
    rebound = env.bind(env.tables())
    assert rebound is not env and rebound.positions is env.positions


def test_probe_does_not_hold_replaced_arrays(probe):
    class Trial(probe.ProbeBinding, TrackingEnv):
        pass

    env = Trial()
    previous = weakref.ref(env.goals)
    initialized = env.bind(env.tables())
    np.testing.assert_array_equal(initialized.goals, [3.0, 4.0])
    env.goals = np.ones(2)
    gc.collect()
    assert previous() is None


def test_experimental_entry_is_pinned_and_scoped(probe, monkeypatch):
    monkeypatch.setattr(probe.subprocess, "check_output", lambda *a, **kw: "other")
    with pytest.raises(ValueError, match="pinned"):
        probe.main()

    train = SimpleNamespace(TrackingEnv=TrackingEnv)
    monkeypatch.setitem(sys.modules, "nablamimic", SimpleNamespace(train=train))

    def launch():
        assert issubclass(train.TrackingEnv, probe.ProbeBinding)
        raise RuntimeError("training stopped")

    monkeypatch.setitem(sys.modules, "nabla_train", SimpleNamespace(main=launch))
    monkeypatch.setattr(
        probe.subprocess, "check_output", lambda *a, **kw: "bfbb2a6773b4776c17402a34a93ec7589d9c7c18"
    )
    monkeypatch.setattr(probe.subprocess, "run", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="training stopped"):
        probe.main()
    assert train.TrackingEnv is TrackingEnv
