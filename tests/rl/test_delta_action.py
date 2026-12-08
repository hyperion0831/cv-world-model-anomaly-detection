"""Increment actions are the ONLY policy interface (2026-11-19): rl/dice/delta_action.py, the checks of rl/dice/agents.py, the
converter's and the recorder's side. CPU only, no world model.

The env side with a world model loaded is in tests/env/test_reach_clip.py, tests/rl/test_wm_env_shared.py and
tests/rl/test_wm_batch.py (step() = increments, step_abs() = the teleop's absolute command, step() without a spec refuses);
outputs/diagnostics/delta_action_20261119/code/checks/ holds the full-episode equivalence checks (an increment-driven episode
equals the episode driven by the absolute targets the increments stand for).
run: PYTHONPATH=<repo>:<repo>/external/dice-rl python -m pytest -q tests/rl/test_delta_action.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "external" / "dice-rl")]

from rl.dice import delta_action as DA  # noqa: E402

INLINE = dict(kind="delta", task="pusht", dims=[0, 1, 2, 3], scale=[0.1] * 4, clip=1.0)


def _dataset(d: Path, norm_step: float = 0.1, n: int = 30, seed: int = 1):
    """A tiny PushT increment dataset written the way rl/dice/convert.py writes one."""
    rng = np.random.default_rng(seed)
    states = rng.uniform(-0.6, 0.6, (n, 4)).astype(np.float32)
    keys = rng.choice([-0.05, 0.0, 0.05], (n, 4))                             # the teleop's 0.05 step per axis
    spec, ref, units = DA.task_layout("pusht", norm_step=norm_step)
    acts, stats = DA.convert_arrays(states, states + keys, spec, ref)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "train.npz", states=states, actions=acts.astype(np.float32), rewards=np.zeros(n, np.float32),
             terminals=np.zeros(n, np.float32), images=np.zeros((n, 3, 8, 8), np.uint8), traj_lengths=np.array([18, n - 18]))
    DA.write_meta(d, spec, "pusht", units, "test", stats)
    return states, keys, acts, spec


# ---- the arithmetic ----------------------------------------------------------------------------------------------------------
def test_spec_round_trip_clip_and_json():
    sp = DA.DeltaSpec(dims=(0, 1, 4), scale=(0.03, 0.04, 0.05))
    rng = np.random.default_rng(0)
    ref, d = rng.uniform(-0.8, 0.8, (50, 6)), rng.uniform(-1, 1, (50, 6))
    a = sp.to_abs(d, ref)
    assert np.allclose(a[:, [2, 3, 5]], d[:, [2, 3, 5]]) and np.allclose(sp.to_delta(a, ref), d)   # other dims stay absolute
    big = np.zeros(6); big[0], big[4] = 3.0, -7.0
    assert np.allclose(sp.to_abs(big, np.zeros(6))[[0, 4]], [0.03, -0.05])     # the increment is clipped to +-1
    assert DA.DeltaSpec.from_json(json.loads(json.dumps(sp.to_json()))) == sp
    with pytest.raises(ValueError):
        DA.DeltaSpec(dims=(0, 0), scale=(1, 1))



def test_the_boundary_has_no_default():
    with pytest.raises(ValueError, match="no default"):
        DA.task_layout("pusht")
    with pytest.raises(ValueError, match="expected"):
        DA.task_layout("nope", norm_step=0.1)
    with pytest.raises(SystemExit):                                           # the migration CLI too
        DA.main(["--src", "a", "--out", "b", "--task", "pusht"])


def test_load_spec_forms(tmp_path):
    _dataset(tmp_path / "ds")
    want = DA.DeltaSpec(dims=(0, 1, 2, 3), scale=(0.1,) * 4)
    assert DA.load_spec(tmp_path / "ds") == want                              # the dataset dir
    assert DA.load_spec(str(tmp_path / "ds" / "delta_meta.json"), task="pusht") == want
    assert DA.load_spec(INLINE, task="pusht") == want                         # the inline form (a cfg saved in a checkpoint)
    from omegaconf import OmegaConf
    assert DA.load_spec(OmegaConf.create({"x": INLINE}).x) == want            # ... as omegaconf hands it to an env
    assert DA.inline_spec(tmp_path / "ds") == INLINE
    assert DA.load_spec(None) is None and DA.load_spec("") is None            # not given: the env's step() refuses
    with pytest.raises(ValueError, match="made for task"):
        DA.load_spec(tmp_path / "ds", task="lp")                              # a PushT file on another env
    with pytest.raises(FileNotFoundError):
        DA.load_spec(tmp_path / "missing")
    with pytest.raises(RuntimeError, match="increments only"):
        DA.require_spec(None, "an env")


# ---- datasets ----------------------------------------------------------------------------------------------------------------
def test_convert_arrays_clips_and_reports(tmp_path):
    states, keys, acts, spec = _dataset(tmp_path / "ds")
    assert np.allclose(acts, keys / 0.1, atol=1e-6)                           # a 0.05 key step is 0.5
    meta = json.loads((tmp_path / "ds" / "delta_meta.json").read_text())
    assert meta["task"] == "pusht" and meta["stats"]["rows_clipped"] == 0 and meta["units"] == {"step_normalised_units": 0.1}
    _s, _k, acts2, _sp = _dataset(tmp_path / "tight", norm_step=0.04)         # a boundary below the key step: every move clipped
    assert np.abs(acts2).max() == 1.0
    m2 = json.loads((tmp_path / "tight" / "delta_meta.json").read_text())
    assert m2["stats"]["rows_clipped"] == int((np.abs(keys) > 0).any(1).sum())
    DA.check_dataset(tmp_path / "ds", spec, "t")
    with pytest.raises(ValueError, match="was made with"):
        DA.check_dataset(tmp_path / "tight", spec, "t")
    (tmp_path / "old").mkdir()
    with pytest.raises(ValueError, match="not an increment dataset"):
        DA.check_dataset(tmp_path / "old", spec, "t")


def test_migration_of_an_absolute_dataset(tmp_path):
    rng = np.random.default_rng(3)
    n = 20
    states = rng.uniform(-0.6, 0.6, (n, 4)).astype(np.float32)
    keys = rng.choice([-0.05, 0.0, 0.05], (n, 4))
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    np.savez(src / "train.npz", states=states, actions=(states + keys).astype(np.float32), rewards=np.zeros(n, np.float32),
             terminals=np.zeros(n, np.float32), images=np.zeros((n, 3, 8, 8), np.uint8), traj_lengths=np.array([12, 8]))
    (src / "convert_meta.json").write_text("{}\n")
    assert DA.main(["--src", str(src), "--out", str(out), "--task", "pusht", "--norm-step", "0.1"]) == 0
    assert np.allclose(np.load(out / "train.npz")["actions"], keys / 0.1, atol=1e-5)
    assert (out / "convert_meta.json").exists() and DA.load_spec(out, task="pusht").scale == (0.1,) * 4
    with pytest.raises(SystemExit):                                           # an increment dataset is not migrated twice
        DA.main(["--src", str(out), "--out", str(tmp_path / "again"), "--task", "pusht", "--norm-step", "0.1"])


def test_converter_requires_the_boundary_and_refuses_no_shift(monkeypatch, capsys):
    from rl.dice import convert
    monkeypatch.setattr(sys, "argv", ["convert", "--runs", "x", "--out", "y"])
    with pytest.raises(SystemExit) as e:
        convert.main()
    assert e.value.code == 2 and "--norm_step" in capsys.readouterr().err
    monkeypatch.setattr(sys, "argv", ["convert", "--runs", "x", "--out", "y", "--norm_step", "0.1", "--no_shift"])
    with pytest.raises(SystemExit, match="no_shift"):
        convert.main()


# ---- the record of what a policy was trained with ------------------------------------------------------------------------------
def test_records_of_bc_and_rl_runs(tmp_path):
    _s, _k, _a, spec = _dataset(tmp_path / "ds")
    run = tmp_path / "bc_run"
    ck = run / "checkpoint" / "state_10.pt"
    ck.parent.mkdir(parents=True)
    ck.write_bytes(b"")
    with pytest.raises(ValueError, match="absolute targets"):                 # a BC run without a record = an old checkpoint
        DA.spec_of_bc_ckpt(ck)
    with pytest.raises(ValueError, match="absolute targets"):
        DA.check_bc_run(ck, spec, "finetune")
    assert DA.spec_of_bc_ckpt(ck, tmp_path / "ds") == INLINE                  # an evaluator's --delta-action
    assert DA.record_run(run, tmp_path / "ds") == run / "delta_meta.json"
    assert DA.spec_of_bc_ckpt(ck) == INLINE
    DA.check_bc_run(ck, spec, "finetune")
    with pytest.raises(ValueError, match="was trained with"):
        DA.check_bc_run(ck, DA.DeltaSpec(dims=(0, 1, 2, 3), scale=(0.05,) * 4), "finetune")
    from omegaconf import OmegaConf
    assert DA.spec_of_rl_cfg(OmegaConf.create({"env": {"specific": {"delta_action": INLINE}}}), "ck") == INLINE
    with pytest.raises(ValueError, match="absolute targets"):                 # an RL checkpoint saved before 2026-11-19
        DA.spec_of_rl_cfg(OmegaConf.create({"env": {"specific": {"goal": "g"}}}), "ck")


def test_agents_refuse_anything_but_increments(tmp_path):
    from omegaconf import OmegaConf
    import rl.dice.agents as A
    _dataset(tmp_path / "ds")
    (tmp_path / "abs").mkdir()
    mk = lambda **sp: OmegaConf.create({"env": {"specific": dict(goal="g", **sp)}})      # noqa: E731
    with pytest.raises(ValueError, match="increments only"):                  # the cfg names no delta_action
        A._check_delta_cfg(mk(), tmp_path / "ds", "BC pretrain")
    with pytest.raises(ValueError, match="not an increment dataset"):         # an absolute-target dataset
        A._check_delta_cfg(mk(delta_action=str(tmp_path / "ds")), tmp_path / "abs", "BC pretrain")
    # BC: the record lands in the run directory
    A._check_delta_cfg(mk(delta_action=str(tmp_path / "ds" / "delta_meta.json")), tmp_path / "ds", "BC pretrain",
                       record_dir=str(tmp_path / "bc_run"))
    assert json.loads((tmp_path / "bc_run" / "delta_meta.json").read_text())["task"] == "pusht"
    # RL: the frozen BC must carry the same record; the numbers replace the path in the cfg
    ck = tmp_path / "bc_run" / "checkpoint" / "state_10.pt"
    cfg = mk(delta_action=str(tmp_path / "ds"))
    A._check_delta_cfg(cfg, tmp_path / "ds", "finetune", base_policy=str(ck), inline=True)
    assert OmegaConf.to_container(cfg.env.specific.delta_action) == INLINE
    A._check_delta_cfg(cfg, tmp_path / "ds", "finetune", base_policy=str(ck), inline=True)    # a cfg that already is inline
    with pytest.raises(ValueError, match="absolute targets"):                 # a BC trained before 2026-11-19
        A._check_delta_cfg(mk(delta_action=str(tmp_path / "ds")), tmp_path / "ds", "finetune",
                           base_policy=str(tmp_path / "old_bc" / "checkpoint" / "state_10.pt"), inline=True)


# ---- envs that need no world model -------------------------------------------------------------------------------------------
def test_wm_env_constructor_side():
    from rl.dice.robotwin_wm_wrapper import RoboTwinWMWrapper
    from rl.dice.wm_wrapper import IWSPushTWMWrapper
    goal = "repro_assets/goals/sim_centre_cw90_goal.pt"
    e = IWSPushTWMWrapper(goal=goal, device="cpu", load_wm=False, delta_action=INLINE)       # spaces only
    assert e._delta == DA.DeltaSpec(dims=(0, 1, 2, 3), scale=(0.1,) * 4)
    assert IWSPushTWMWrapper(goal=goal, device="cpu", load_wm=False)._delta is None
    with pytest.raises(ValueError, match="made for task"):
        IWSPushTWMWrapper(goal=goal, device="cpu", load_wm=False, delta_action=dict(INLINE, task="lp"))
    with pytest.raises(ValueError, match="exceed"):
        IWSPushTWMWrapper(goal=goal, device="cpu", load_wm=False, delta_action=dict(INLINE, dims=[0, 1, 2, 7]))
    with pytest.raises(ValueError, match="axis-angle"):                       # the bottle needs its axis-angle layout (action_rep)
        RoboTwinWMWrapper(device="cpu", load_wm=False, delta_action=INLINE)


# ---- the tools around the policy ---------------------------------------------------------------------------------------------
def test_the_recorder_drives_the_env_with_absolute_commands():
    """collect/teleop_wm.py jogs an ABSOLUTE target; it must use the env's step_abs, never the policy's step()."""
    src = (REPO / "collect" / "teleop_wm.py").read_text()
    assert "self.env.step_abs(self.cmd)" in src and "self.env.step(" not in src


def test_real_robot_runners_refuse_an_increment_policy(tmp_path):
    """They send the policy's output as absolute targets and were not converted: an increment policy must not run there."""
    pytest.importorskip("cv2")
    sys.path.insert(0, str(REPO / "scripts" / "data_collection"))
    try:
        import pusht_bc_policy_aloha as B
    except Exception as e:                                                    # the robot-side imports of the module
        pytest.skip(f"real-robot runner not importable here: {e}")
    cfg = tmp_path / "bc_cfg.yaml"
    cfg.write_text("env:\n  specific:\n    goal: g\n    delta_action: /somewhere/delta_meta.json\nmodel: {}\n")
    with pytest.raises(SystemExit, match="increments"):
        B.BCPolicy(str(tmp_path / "bc.pt"), str(cfg), {}, None, device="cpu")
