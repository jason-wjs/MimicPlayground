import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from test_paired_cache import sample

from mimicplayground import paired_train
from mimicplayground.data import sha
from mimicplayground.paired_cache import assemble
from mimicplayground.robots import robot


def fixture(tmp_path, monkeypatch):
    r, rows, verified, proof = sample(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    engine = tmp_path / "s0_train/engines/partymimic"
    engine.mkdir(parents=True)
    (engine / "motion.py").write_text("# engine")
    proof["train"].update(spec=r.spec_sha256, resampler=sha(engine / "motion.py"))
    proof.update(protocol=r.protocol, overlap=0)
    for f in verified.glob("*.json"):
        block = json.loads(f.read_text())
        f.write_text(json.dumps(block | {"token": proof["train"]}))
    meta = assemble(verified, data / "h2-cache", r, rows, proof)
    folder = data / "h2-verified"
    folder.mkdir()
    (folder / "verification.json").write_text(json.dumps(proof))
    monkeypatch.setattr(paired_train, "manifest", lambda *a: (rows, "immutable"))
    monkeypatch.setattr(paired_train, "COUNT", 3)
    return data, r, rows, meta


def test_preflight_verifies_data_and_every_cache_row(tmp_path, monkeypatch):
    data, r, rows, meta = fixture(tmp_path, monkeypatch)
    out = paired_train.preflight(data, r, tmp_path)
    assert out["fingerprint"] == meta["fingerprint"] and out["num_frames"] == 18
    rows[1]["weight"] = 0.5
    with pytest.raises(ValueError):
        paired_train.preflight(data, r, tmp_path)
    rows[1].pop("weight")
    gen = data / "h2-cache" / meta["fingerprint"][:16]
    meta["lens"][1:] = [5, 7]
    (gen / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        paired_train.preflight(data, r, tmp_path)


def test_cache_binding_will_not_fall_back_to_unverified_files(tmp_path, monkeypatch):
    data, r, rows, meta = fixture(tmp_path, monkeypatch)
    generation = data / "h2-cache" / meta["fingerprint"][:16]
    motion = SimpleNamespace(
        MotionLib=SimpleNamespace(
            from_manifest=lambda *a, **kw: SimpleNamespace(
                cache_gen_dir=generation, compact=True, lazy_fk=True, num_frames=18, names=meta["names"]
            )
        ),
        CACHE_VERSION=2,
        CONTROL_DT=0.02,
    )
    paired_train.bind(motion, rows, r, generation)
    inputs = [[row["path"] for row in rows], ["roto_npz"] * 3, r.name, r.joints, [None] * 3]
    assert motion._cache_fingerprint(*inputs) == meta["fingerprint"]
    for i, changed in enumerate((inputs[0][::-1], ["other"] * 3, "g1", r.joints[::-1], ["x"] * 3)):
        with pytest.raises(ValueError):
            motion._cache_fingerprint(*(inputs[:i] + [changed] + inputs[i + 1 :]))
    for fn in (motion._load_in_memory_to_device, motion._stream_build_cache):
        with pytest.raises(RuntimeError):
            fn()


@pytest.mark.parametrize("name,original,contacts", [("h2", 500, 160), ("a3", 600, 192), ("g1", 500, 128)])
def test_simulation_binding_changes_only_the_constraint_capacity(name, original, contacts, capsys):
    @dataclass(frozen=True)
    class Config:
        njmax: int
        nconmax: int
        physics: object

    r = robot(name)
    spec = SimpleNamespace(name=r.name)
    before = Config(original, contacts, object())
    env = SimpleNamespace(make_sim=lambda r: before)
    paired_train.bind_simulation(env, r)
    cfg = env.make_sim(spec)
    assert cfg.njmax == 1536 and cfg.nconmax == contacts
    assert before.njmax == original and before.physics is cfg.physics
    assert capsys.readouterr().out.count(paired_train.capacity_line(r)) == 1
    with pytest.raises(ValueError, match="robot"):
        env.make_sim(SimpleNamespace(name="another"))
    other = SimpleNamespace(make_sim=lambda r: Config(2, contacts, object()))
    paired_train.bind_simulation(other, r)
    with pytest.raises(ValueError, match="capacity"):
        other.make_sim(spec)


def test_paired_s0_timing_requires_the_requested_end_and_the_validated_generation(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "train_log.csv").write_text(
        "iteration,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,pi_gradnorm,sim_rew,it_per_s\n"
        "12000,4444,0.1,0.2,-3.1,0.1,0.5,1.3,23\n"
    )
    (weights / "last.pt").touch()
    r = robot("a3")
    stamp = {"robot": r.name, "simulation_capacity": paired_train.simulation_capacity(r)}
    (tmp_path / "run.json").write_text(json.dumps(stamp))
    body = "motion: 303789 clips, 123 frames, compact=True, lazy_fk=True, 35.0 GB\n"
    message = paired_train.capacity_line(r) + "\n"
    (tmp_path / "train.log").write_text(body + message)
    save = [{"file": "ckpt_012000.pt"}]
    got = paired_train.validate(tmp_path, save, 12000, 123)
    assert got["last_logged_iteration"] == 12000
    with pytest.raises(ValueError):
        paired_train.validate(tmp_path, save, 12000, 124)
    with pytest.raises(ValueError):
        paired_train.validate(tmp_path, save, 80, 123)
    for warning in (
        "nefc overflow - please increase njmax to 737",
        "njmax_nnz overflow - please increase njmax_nnz to 321",
        "broadphase overflow - please increase nconmax to 192 or naconmax to 8193",
        "nacon overflow - please increase nconmax to 192 or naconmax to 8193",
    ):
        (tmp_path / "train.log").write_text(body + message + warning)
        with pytest.raises(ValueError, match="overflow"):
            paired_train.validate(tmp_path, save, 12000, 123)
    for bad in ("", message + message, message.replace("1536", "512")):
        (tmp_path / "train.log").write_text(body + bad)
        with pytest.raises(ValueError, match="capacity"):
            paired_train.validate(tmp_path, save, 12000, 123)
    (tmp_path / "train.log").write_text(body + message)
    stamp["simulation_capacity"]["nconmax"] = 1
    (tmp_path / "run.json").write_text(json.dumps(stamp))
    with pytest.raises(ValueError, match="capacity"):
        paired_train.validate(tmp_path, save, 12000, 123)


def test_bound_recipe_rejects_changed_s0_flags():
    base = ["--robot", "unitree_h2", "--iterations", "12000", "--interface", "sparse5", "--seed", "2"]
    paired_train.check_recipe(base, "unitree_h2", 12000, 2)
    for other in (
        ["--pipeline"],
        ["--init", "x"],
        ["--resume", "x"],
        ["--seed", "3"],
        ["--seed=3"],
        ["--init=x"],
    ):
        with pytest.raises(ValueError):
            paired_train.check_recipe(base + other, "unitree_h2", 12000, 2)


def test_training_refuses_a_source_change_between_preflight_and_run(tmp_path):
    s0 = tmp_path / "s0"
    for name in paired_train.ENGINE:
        path = s0 / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("code")
    expected = paired_train.sources(s0)
    paired_train.check_sources(s0, expected)
    (s0 / "s0_train/curricula/presets.py").write_text("changed")
    with pytest.raises(ValueError, match="S0"):
        paired_train.check_sources(s0, expected)


def test_incomplete_s0_cache_is_rejected_before_the_upstream_start(tmp_path, monkeypatch):
    data, r, _, meta = fixture(tmp_path, monkeypatch)
    directory = data / "h2-cache" / meta["fingerprint"][:16]
    proof = json.loads((directory / "audit.json").read_text())
    proof["sha256"].pop("q")
    (directory / "audit.json").write_text(json.dumps(proof))
    with pytest.raises(ValueError):
        paired_train.preflight(data, r, tmp_path)
