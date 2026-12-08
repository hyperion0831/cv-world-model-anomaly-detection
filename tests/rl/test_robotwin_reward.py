"""rl/dice/robotwin_wm_wrapper.py reward_source="estimator" (code review H3, 2026-09-27).

  1. score_frame / goal_distance (numpy only): zero reward on RoboTwin's success region, negative outside; the
     plausibility gate credits a moved bottle only at the gripper and scores an implausible reading as the
     resting bottle; gate off scores the raw reading
  2. (CUDA + the RoboTwin WM ckpt, cache and estimator) estimator mode: reward finite and <= 0, info carries
     the score fields, one episode-log row at the cap; a stray foundation_reward
     and an unknown reward_source are refused before the WM loads; the DICE shim builds a BATCHED venv (n=2)
     over ONE shared model and estimator whose batcher served dream/decode/est; a venv built without the WM
     stays unbatched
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

from rl.dice.robotwin_reward import (CARRY_MAX_DEFAULT, GOAL_SCALE_DEFAULT, MOVE_TOL_DEFAULT,   # noqa: E402
                                     goal_distance, score_frame)

REPO = Path(__file__).resolve().parents[2]
P = dict(carry_max=CARRY_MAX_DEFAULT, move_tol=MOVE_TOL_DEFAULT, goal_scale=GOAL_SCALE_DEFAULT)


# 1 ------------------------------------------------------------------------------------------
def test_score_frame_geometry():
    rest = np.array([0.0, 0.0, 0.75])
    goal = np.array([-0.20, 0.0, 0.95])                      # inside {x < -0.15, z > 0.90}
    assert goal_distance(goal) == 0.0
    assert goal_distance(rest) == pytest.approx(np.hypot(0.15, 0.15))
    # bottle on the region and at the gripper: raw + gated success, reward exactly 0
    s = score_frame(goal, goal + np.array([0.0, 0.0, 0.05]), rest, gate=True, **P)
    assert s["success_raw"] and s["success_gated"] and s["success"] and s["plausible"] and s["reward"] == 0.0
    # bottle on the region but 50 cm from the gripper: raw yes, gated no; gate ON scores the RESTING bottle
    # (neutral, never a penalty), gate OFF credits the reading
    far = goal + np.array([0.5, 0.0, 0.0])
    on = score_frame(goal, far, rest, gate=True, **P)
    off = score_frame(goal, far, rest, gate=False, **P)
    assert on["success_raw"] and not on["success_gated"] and not on["plausible"] and not on["success"]
    assert on["reward"] == pytest.approx(-goal_distance(rest) / GOAL_SCALE_DEFAULT) and on["d_goal_raw"] == 0.0
    assert off["success"] and off["reward"] == 0.0 and off["d_goal"] == 0.0
    # a reading within move_tol of the resting place needs no gripper nearby
    near = rest + np.array([0.01, 0.0, 0.0])
    s2 = score_frame(near, far, rest, gate=True, **P)
    assert s2["plausible"] and not s2["success_raw"]
    assert s2["reward"] == pytest.approx(-goal_distance(near) / GOAL_SCALE_DEFAULT) and s2["reward"] < 0


# 2 ------------------------------------------------------------------------------------------
def _stack_available():
    try:
        from rl.dice.robotwin_wm_wrapper import DEFAULTS
        from collect.teleop_ee8_wm import DEFAULT_ESTIMATOR
    except Exception:
        return False
    # CHANGED (2026-09-27): resets come from the default start bank, not the cache
    return (torch.cuda.is_available() and (REPO / DEFAULTS["wm_ckpt"]).exists()
            and (REPO / DEFAULTS["start_bank"]).exists()
            and (REPO / DEFAULT_ESTIMATOR).exists())


needs_stack = pytest.mark.skipif(not _stack_available(),
                                 reason="needs CUDA, the RoboTwin WM ckpt, its start bank and the bottle-pose estimator")

SCORE_KEYS = ("reward", "success_raw", "success_gated", "plausible", "d_ee", "moved", "d_goal", "d_goal_raw",
              "pos", "up", "ee")


@needs_stack
def test_estimator_mode_env(tmp_path):
    from rl.dice.robotwin_wm_wrapper import RoboTwinWMWrapper
    log = tmp_path / "ep.jsonl"
    env = RoboTwinWMWrapper(device="cuda:0", episode_cap=5, reward_source="estimator", plausibility_gate=False,
                            episode_log=str(log), env_tag="t")
    try:
        obs = env.reset(options={"reset_idx": 0})
        assert env._pos_rest.shape == (3,)
        rews = []
        for t in range(1, 6):
            obs, r, done, info = env.step_abs(obs["state"])             # hold the pose (CHANGED 2026-11-19: step_abs)
            rews.append(r)
            assert all(k in info for k in SCORE_KEYS) and info["reward"] == r
            assert np.isfinite(r) and r <= 0.0 and info["t"] == t
            assert done == (t == 5)
        rows = [json.loads(x) for x in log.read_text().splitlines()]
        assert len(rows) == 1 and env.n_episodes_done == 1
        assert rows[0]["steps"] == 5 and rows[0]["ended"] == "cap" and rows[0]["tag"] == "t" and rows[0]["gate"] is False
        assert rows[0]["ret"] == pytest.approx(sum(rews), abs=1e-3)
    finally:
        env.close()


@needs_stack
def test_estimator_mode_refusals():
    from rl.dice.robotwin_wm_wrapper import RoboTwinWMWrapper
    with pytest.raises(ValueError, match="foundation_reward is set"):
        RoboTwinWMWrapper(device="cuda:0", load_wm=False, reward_source="estimator",
                          foundation_reward={"task": "x", "socket": "/nonexistent.sock"})
    with pytest.raises(ValueError, match="reward_source="):
        RoboTwinWMWrapper(device="cuda:0", load_wm=False, reward_source="cv")


def _venv(n: int = 2, cap: int = 12, **spec):
    import rl.dice.agents as A
    wrappers = {"multi_step": {"n_obs_steps": 1, "n_action_steps": 4, "max_episode_steps": cap,
                               "reset_within_step": True, "gamma": 0.99}}
    shape_meta = {"obs": {"state": {"shape": [8]}, "rgb": {"shape": [3, 128, 128]}}, "action": {"shape": [8]}}
    return A._make_async_wm_sync("robotwin-ee8-wm-v0", env_type=None, num_envs=n, asynchronous=True,
                                 max_episode_steps=cap, wrappers=wrappers, robomimic_env_cfg_path=None,
                                 shape_meta=shape_meta, use_image_obs=True, render=False, render_offscreen=False,
                                 obs_dim=8, action_dim=8, episode_cap=cap, **spec)


@needs_stack
def test_shim_batches_the_robotwin_venv():
    v = _venv(reward_source="estimator", plausibility_gate=False)
    try:
        b = v._wm_batcher
        assert set(b.runners) == {"dream", "decode", "est"}
        envs = [e.unwrapped for e in v.envs]
        assert len({id(e.model) for e in envs}) == 1 and len({id(e.est) for e in envs}) == 1   # shared
        for e in envs:
            assert e._wm_batcher is b
        v.reset_arg([{"reset_idx": i} for i in range(v.num_envs)])
        # CHANGED (2026-11-19): policies act in increments only and this env's quaternion action has no increment layout
        # (rl/dice/robotwin_wm_wrapper.py), so its policy step -- the only thing a venv calls -- refuses. The batched
        # calls of this domain are no longer reachable through the venv; step_abs on one env still works.
        with pytest.raises(NotImplementedError, match="not wired"):
            envs[0].step(np.zeros(8))
    finally:
        v.close()


@needs_stack
def test_shim_leaves_a_venv_without_the_wm_alone():
    v = _venv(load_wm=False)                                          # the BC pretrain agent's venv
    try:
        assert not hasattr(v, "_wm_batcher")
        assert all(e.unwrapped.model is None for e in v.envs)
    finally:
        v.close()
