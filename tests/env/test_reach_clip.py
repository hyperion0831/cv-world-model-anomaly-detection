"""env/reach_clip.py: the collector controller's workspace box, applied to every command of
every dream env (ALWAYS ON since 2026-09-26).

  1. the box is the controller's own: reach_clip_world == trajectory_to_joint_actions'
     target_xy_clip on random targets 1.5x the action cube (MuJoCo executor; skipped without it)
  2. reach_clip_norm: in-box arms pass through bit for bit, out-of-box arms land on the box
     boundary, idempotent
  3. reach_box_norm (the per-dimension form the batched DreamWMEnv uses) is the same
     projection as reach_clip_norm, to 1e-12
  4. ACTION_BOXES: the sim affine (json == sim ckpt) is the controller box, an unregistered
     affine raises. CHANGED (2026-11-12): the camera-1 model's "real" entry is replaced by the
     OURS affine ("ours_merged" = repro_assets/pusht_real_action_normalizer.json), box = its
     [-1, 1] cube; the real model outputs/pusht_real is refused in its own units, and in the
     policy units its whole cube lies inside the model's [-1, 1] training range
  5. IWSPushTWMWrapper: `reach_clip` kwarg is refused, an unregistered affine is refused, and
     step() reports the clipped command as `state` (needs the sim WM checkpoint + CUDA); the
     real stack (real ckpt + policy units + the ours_medium_up11 bank) constructs and clips to
     the policy cube, and the dream consumes the command converted to the model's units
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.pop("PYOPENGL_PLATFORM", None)

from env.pusht_assets import ActionNormalizer                                    # noqa: E402
from env.reach_clip import (ACTION_BOXES, BOX_X, BOX_Y, SIM_NORMALIZER, WORLD_T_BASES,   # noqa: E402
                            reach_box_norm, reach_clip_norm, reach_clip_world, registered_box)

REPO = Path(__file__).resolve().parents[2]
NORM = ActionNormalizer.load(REPO / SIM_NORMALIZER)
# CHANGED (2026-11-12): the real model is outputs/pusht_real, driven in the OURS policy units
REAL_CKPT = REPO / "outputs/pusht_real/checkpoints/pusht_real.ckpt"
REAL_PN = "repro_assets/pusht_real_action_normalizer.json"
REAL_BANK = REPO / "repro_assets/reset_sets/ours_medium_up11_bank/manifest.json"


def _base_xy(a_norm):
    w = NORM.unnormalize(a_norm)
    return np.stack([(np.linalg.inv(WORLD_T_BASES[i]) @ np.array([w[2 * i], w[2 * i + 1], 0.02, 1.0]))[:2]
                     for i in range(2)])


def _inside(a_norm):
    return np.array([(BOX_X[0] <= p[0] <= BOX_X[1]) and (BOX_Y[0] <= p[1] <= BOX_Y[1]) for p in _base_xy(a_norm)])


def test_box_is_the_controllers_own():
    try:
        from env.fast_executor import FastExecutor
        from env.sim_pusht_executor import trajectory_to_joint_actions
    except Exception as e:                                       # no MuJoCo stack here
        pytest.skip(f"MuJoCo executor unavailable: {e}")
    ex = FastExecutor(seed=0)
    assert float(np.abs(WORLD_T_BASES - ex.world_t_bases).max()) == 0.0
    q14 = ex._task.get_qpos(ex._physics)[:14].copy()
    rng = np.random.default_rng(0)
    lo, hi = NORM.unnormalize(-1.5 * np.ones(4)), NORM.unnormalize(1.5 * np.ones(4))
    W = rng.uniform(np.minimum(lo, hi), np.maximum(lo, hi), size=(2000, 4))
    d = max(float(np.abs(trajectory_to_joint_actions(w, ex.world_t_bases, ex.kin_helper, q14, np.zeros(6),
                                                     0.1, 50, 10, 10.0, 0.04)[1] - reach_clip_world(w)).max())
            for w in W)
    assert d < 1e-12, f"max |diff| vs controller target_xy_clip {d:.1e} m"


def test_norm_clip_properties():
    rng = np.random.default_rng(1)
    A = np.clip(rng.uniform(-1.3, 1.3, size=(20000, 4)), -1, 1)
    out = np.stack([reach_clip_norm(a, NORM) for a in A])
    inside = np.stack([_inside(a) for a in A])                                    # (n, 2) per arm
    same = np.stack([(out[:, 2 * i:2 * i + 2] == A[:, 2 * i:2 * i + 2]).all(1) for i in range(2)], 1)
    assert inside.any() and (~inside).any()
    assert same[inside].all(), "in-box arms must pass through bit for bit"
    assert (~same[~inside]).all(), "out-of-box arms must move"
    bo = np.stack([_base_xy(o) for o in out])
    tol = 1e-9
    assert ((bo[..., 0] >= BOX_X[0] - tol) & (bo[..., 0] <= BOX_X[1] + tol)
            & (bo[..., 1] >= BOX_Y[0] - tol) & (bo[..., 1] <= BOX_Y[1] + tol)).all()
    assert max(float(np.abs(reach_clip_norm(o, NORM) - o).max()) for o in out[:2000]) == 0.0   # idempotent


def test_per_dimension_box_equals_projection():
    lo, hi = reach_box_norm(NORM)
    assert (lo < hi).all() and (lo > -1).all() and (hi < 1).all()   # strictly inside the action cube
    rng = np.random.default_rng(2)
    A = np.clip(rng.uniform(-1.3, 1.3, size=(20000, 4)), -1, 1)
    ref = np.stack([reach_clip_norm(a, NORM) for a in A])
    got = np.clip(A, lo, hi)
    assert float(np.abs(ref - got).max()) < 1e-12
    t = torch.clamp(torch.as_tensor(A, dtype=torch.float64), torch.as_tensor(lo), torch.as_tensor(hi))
    assert float(np.abs(t.numpy() - got).max()) == 0.0


def test_registry_sim_is_the_controller_box_and_matches_the_sim_ckpt():
    assert registered_box(NORM)["name"] == "sim"
    from rl.dice.wm_wrapper import WM_CKPT
    if (REPO / WM_CKPT).exists():                       # the json affine is the sim ckpt's own
        assert registered_box(ActionNormalizer.from_ckpt(REPO / WM_CKPT))["name"] == "sim"
    other = ActionNormalizer(tuple(s * 1.05 for s in NORM.scale), tuple(NORM.offset))
    with pytest.raises(ValueError, match="no training-time action range registered"):
        registered_box(other)
    with pytest.raises(ValueError, match="registered"):
        reach_box_norm(other)


# CHANGED (2026-11-12): the OURS entry replaces the camera-1 model's "real" entry
def test_registry_ours_is_the_policy_cube():
    """The policy units of the real model are registered as "ours_merged" with box "cube"; the
    json the env loads holds exactly the registered numbers; the camera-1 entry is gone."""
    ours = ActionNormalizer.load(REPO / REAL_PN)
    e = registered_box(ours)
    assert e["name"] == "ours_merged" and e["box"] == "cube"
    lo, hi = reach_box_norm(ours)
    assert np.array_equal(lo, -np.ones(4)) and np.array_equal(hi, np.ones(4))
    assert np.allclose(ours.scale, e["scale"], atol=1e-9) and np.allclose(ours.offset, e["offset"], atol=1e-9)
    assert [x["name"] for x in ACTION_BOXES] == ["sim", "ours_merged"]


@pytest.mark.skipif(not REAL_CKPT.exists(), reason="real WM checkpoint not on this machine")
def test_registry_real_model_needs_the_policy_units():
    """The real model's own affine is not registered (it must be driven in the policy units);
    that affine maps its input_stats min/max to exactly -1/+1 (its [-1, 1] training range), and
    the whole policy cube lies inside that range, so the model-side clip never fires."""
    import torch
    real = ActionNormalizer.from_ckpt(REAL_CKPT)
    with pytest.raises(ValueError, match="no training-time action range registered"):
        registered_box(real)
    sd = torch.load(REAL_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    mn = sd["normalizer.params_dict.action.input_stats.min"].numpy()
    mx = sd["normalizer.params_dict.action.input_stats.max"].numpy()
    assert np.allclose(real.normalize(mn), -1.0, atol=1e-5) and np.allclose(real.normalize(mx), 1.0, atol=1e-5)
    ours = ActionNormalizer.load(REPO / REAL_PN)
    corners = np.array(np.meshgrid(*[[-1.0, 1.0]] * 4)).reshape(4, -1).T
    m = real.normalize(ours.unnormalize(corners))
    assert m.min() >= -1 - 1e-9 and m.max() <= 1 + 1e-9, (m.min(0), m.max(0))


def _wrapper_available():
    try:
        from rl.dice.wm_wrapper import WM_CKPT
    except Exception:
        return False
    return torch.cuda.is_available() and (REPO / WM_CKPT).exists()


SIM_BANK = REPO / "repro_assets/reset_sets/centre_task1_bc50_bank/manifest.json"   # CHANGED (2026-09-27): resets need a bank
SIM_GOAL = "repro_assets/goals/sim_centre_cw90_goal.pt"
REAL_GOAL = "repro_assets/goals/ours_medium_up11_goal.pt"            # CHANGED (2026-11-12)


@pytest.mark.skipif(not (_wrapper_available() and SIM_BANK.exists()),
                    reason="needs CUDA, the sim WM checkpoint and the centre1 start bank")
def test_wrapper_always_clips(tmp_path):
    from rl.dice.wm_wrapper import IWSPushTWMWrapper
    kw = dict(start_bank=str(SIM_BANK), goal=SIM_GOAL, device="cuda:0")
    with pytest.raises(TypeError, match="reach_clip"):                       # the old flag is refused
        IWSPushTWMWrapper(reach_clip=True, **kw)
    with pytest.raises(TypeError, match="reach_clip"):
        IWSPushTWMWrapper(reach_clip=False, **kw)
    other = tmp_path / "other_affine.json"
    other.write_text(json.dumps({"scale": [s * 1.05 for s in NORM.scale], "offset": list(NORM.offset)}))
    with pytest.raises(ValueError, match="registered"):                      # an unregistered affine is refused
        IWSPushTWMWrapper(normalizer=str(other), **kw)
    # CHANGED (2026-11-19): the box is a property of the ABSOLUTE command -> step_abs (the teleop's entry); the policy's
    # step() takes increments only, and its target goes through the same box
    env = IWSPushTWMWrapper(max_episode_steps=8, delta_action=dict(kind="delta", task="pusht", dims=[0, 1, 2, 3], scale=[0.1] * 4, clip=1.0), **kw)
    env.reset()
    raw_out = np.array([-1.0, -1.0, 1.0, 1.0])                              # both arms outside the box
    ob, _, _, _ = env.step_abs(raw_out)
    want = reach_clip_norm(raw_out, NORM)
    assert not np.array_equal(want, raw_out)
    assert np.allclose(ob["state"], want.astype(np.float32))
    assert np.allclose(env._ah[-1].cpu().numpy(), want.astype(np.float32))   # the WM consumed the clipped one
    raw_in = np.full(4, 0.02)                                                # inside the box
    ob, _, _, _ = env.step_abs(raw_in)
    assert np.array_equal(ob["state"], raw_in.astype(np.float32))
    # an increment from there: +-1.0 = one boundary (0.1), 3.0 is clipped to it; the target passes the same box
    ob2, _, _, _ = env.step(np.array([1.0, -1.0, 3.0, 0.0]))
    want2 = reach_clip_norm(np.clip(raw_in + 0.1 * np.array([1.0, -1.0, 1.0, 0.0]), -1.0, 1.0), NORM)
    assert np.allclose(ob2["state"], want2.astype(np.float32), atol=1e-6)
    env.close() if hasattr(env, "close") else None
    bare = IWSPushTWMWrapper(max_episode_steps=8, **kw)                      # no delta_action: reset works, step refuses
    bare.reset()
    with pytest.raises(RuntimeError, match="increments only"):
        bare.step(np.zeros(4))
    bare.close() if hasattr(bare, "close") else None


@pytest.mark.skipif(not (torch.cuda.is_available() and REAL_CKPT.exists() and REAL_BANK.exists()),
                    reason="needs CUDA, the real WM checkpoint and the ours_medium_up11 start bank")
def test_wrapper_real_model_runs_with_its_training_range():
    """CHANGED (2026-11-12): the real-domain stack (outputs/pusht_real + the OURS policy units + the
    ours_medium_up11 bank) constructs, its box is the policy cube, a command beyond it is clipped to
    the cube, `state` is in the policy units and the dream consumes the command in the model's units."""
    from rl.dice.wm_wrapper import IWSPushTWMWrapper
    env = IWSPushTWMWrapper(wm_ckpt=str(REAL_CKPT), normalizer="ckpt", policy_normalizer=REAL_PN,
                            start_bank=str(REAL_BANK), goal=REAL_GOAL, cv_preset="REAL", device="cuda:0",
                            max_episode_steps=8)
    assert np.array_equal(env._reach_lo, -np.ones(4)) and np.array_equal(env._reach_hi, np.ones(4))
    ob = env.reset(options={"reset_idx": 0})
    assert np.abs(ob["state"]).max() <= 1.0 + 1e-6                          # achieved history, policy cube
    assert np.allclose(ob["state"], env._from_model(env._ah[-1].cpu().numpy().astype(np.float64)), atol=1e-6)
    ob, _, _, _ = env.step_abs(np.array([2.0, -2.0, 2.0, -2.0]))             # CHANGED (2026-11-19): absolute -> step_abs
    assert np.array_equal(ob["state"], np.array([1.0, -1.0, 1.0, -1.0], np.float32))
    assert np.allclose(env._ah[-1].cpu().numpy(), env._to_model(np.array([1.0, -1.0, 1.0, -1.0])), atol=1e-6)
    ob, _, _, _ = env.step_abs(np.full(4, 0.5))
    assert np.array_equal(ob["state"], np.full(4, 0.5, np.float32))
    assert np.allclose(env._ah[-1].cpu().numpy(), env._to_model(np.full(4, 0.5)), atol=1e-6)
    env.close() if hasattr(env, "close") else None
