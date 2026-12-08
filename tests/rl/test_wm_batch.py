"""rl/dice/wm_batch.py: cross-env batching of world-model calls (landed 2026-09-26; the ONLY venv
path since 2026-09-27, resets from a start bank only).

  1. WMBatcher: n worker threads' submissions are served by ONE runner call per kind, results
     come back in slot order, an exception in the runner reaches every waiting thread, and
     the batcher is idle again afterwards
  2. install_batched_step on a fake sync venv: step_wait gathers per-env results in order
  3. (CUDA + sim WM ckpt + centre1 start bank) the DICE shim builds a batched venv with no
     switch at all, its chunk rewards are finite and the batcher saw one call per chunk with
     n_envs items; the retired `batch_wm` key is refused; the wrapper refuses the retired
     reset kwargs and a bank recorded around another goal
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.pop("PYOPENGL_PLATFORM", None)

from rl.dice.wm_batch import WMBatcher, install_batched_step     # noqa: E402

REPO = Path(__file__).resolve().parents[2]


# 1 ------------------------------------------------------------------------------------------
def test_batcher_batches_in_slot_order():
    calls = []

    def add_one(payloads):
        calls.append(list(payloads))
        return [p + 1 for p in payloads]

    b = WMBatcher({"inc": add_one})
    n = 6
    out = [None] * n

    def worker(slot):
        b.tls.worker = True
        try:
            out[slot] = b.submit("inc", slot, slot * 10)
        finally:
            b.leave()

    b.begin(n)
    ths = [threading.Thread(target=worker, args=(s,)) for s in reversed(range(n))]
    [t.start() for t in ths]; [t.join(5) for t in ths]
    assert out == [s * 10 + 1 for s in range(n)]
    assert len(calls) == 1 and calls[0] == [s * 10 for s in range(n)]      # one call, slot order
    assert b.n_calls["inc"] == 1 and b.n_items["inc"] == n
    assert b.active == 0 and not b.pending


def test_batcher_runner_error_reaches_every_thread():
    def boom(payloads):
        raise RuntimeError("runner boom")

    b = WMBatcher({"k": boom})
    n, errs = 3, []

    def worker(slot):
        try:
            b.submit("k", slot, None)
        except RuntimeError as e:
            errs.append(str(e))
        finally:
            b.leave()

    b.begin(n)
    ths = [threading.Thread(target=worker, args=(s,)) for s in range(n)]
    [t.start() for t in ths]; [t.join(5) for t in ths]
    assert errs == ["runner boom"] * n and b.active == 0 and not b.pending


def test_batcher_leave_releases_partial_batch():
    """An env that finishes its step without submitting (e.g. done early) must not stall the others."""
    b = WMBatcher({"k": lambda ps: [p * 2 for p in ps]})
    b.begin(2)
    res = {}

    def submitter():
        res["v"] = b.submit("k", 0, 21)
        b.leave()

    t = threading.Thread(target=submitter); t.start()
    b.leave()                                              # the other env leaves without a request
    t.join(5)
    assert res["v"] == 42 and not t.is_alive()


# 2 ------------------------------------------------------------------------------------------
class _FakeEnv:
    def __init__(self, i):
        self.i = i

    def step(self, action):
        b = self._wm_batcher
        v = b.submit("k", self._wm_slot, float(action)) if b.in_worker() else float(action)
        return {"x": np.array([v], np.float32)}, v, False, False, {"slot": self._wm_slot}


class _FakeVenv:
    def __init__(self, n):
        from gym import spaces
        self.num_envs, self.copy = n, False
        self.envs = [_FakeEnv(i) for i in range(n)]
        self.single_observation_space = spaces.Dict({"x": spaces.Box(-1e9, 1e9, (1,), np.float32)})
        self.observations = {"x": np.zeros((n, 1), np.float32)}
        self._rewards, self._terminates, self._truncates = np.zeros(n), np.zeros(n, bool), np.zeros(n, bool)
        self._actions = None


def test_install_batched_step_gathers_in_env_order():
    n = 4
    v = _FakeVenv(n)
    b = WMBatcher({"k": lambda ps: [p + 100 for p in ps]})
    install_batched_step(v, v.envs, b)
    v._actions = [float(i) for i in range(n)]
    obs, rew, te, tr, infos = v.step_wait()
    assert rew.tolist() == [100.0, 101.0, 102.0, 103.0] and [i["slot"] for i in infos] == [0, 1, 2, 3]
    assert np.allclose(obs["x"].reshape(-1), [100, 101, 102, 103])
    assert b.n_calls["k"] == 1 and b.n_items["k"] == n
    v._wm_pool.shutdown()


# 3 ------------------------------------------------------------------------------------------
BANK = REPO / "repro_assets/reset_sets/centre_task1_bc50_bank/manifest.json"
GOAL = "repro_assets/goals/sim_centre_cw90_goal.pt"
EASY_BANK = REPO / "repro_assets/reset_sets/rot180tele_bc20_bank/manifest.json"


def _stack_available():
    try:
        import torch
        from rl.dice.wm_wrapper import WM_CKPT
    except Exception:
        return False
    return torch.cuda.is_available() and (REPO / WM_CKPT).exists() and BANK.exists()


needs_stack = pytest.mark.skipif(not _stack_available(),
                                 reason="needs CUDA, the sim WM checkpoint and the centre1 start bank")


def _venv(n: int = 2, goal: str = GOAL, **spec):
    import rl.dice.agents as A
    wrappers = {"multi_step": {"n_obs_steps": 1, "n_action_steps": 4, "max_episode_steps": 40,
                               "reset_within_step": True, "gamma": 0.99}}
    shape_meta = {"obs": {"state": {"shape": [4]}, "rgb": {"shape": [3, 128, 128]}}, "action": {"shape": [4]}}
    return A._make_async_wm_sync("iws-pusht-wm-v0", env_type=None, num_envs=n, asynchronous=True,
                                 max_episode_steps=40, wrappers=wrappers, robomimic_env_cfg_path=None,
                                 shape_meta=shape_meta, use_image_obs=True, render=False, render_offscreen=False,
                                 obs_dim=4, action_dim=4, goal=goal, episode_cap=40, batch_wm_cv_workers=0, **spec)


@needs_stack
def test_shim_always_batches_and_steps():
    # no switch: batched is the only path. CHANGED (2026-11-19): step() takes increments; zeros hold the pose
    v = _venv(start_bank=str(BANK), delta_action=dict(kind="delta", task="pusht", dims=[0, 1, 2, 3], scale=[0.1] * 4, clip=1.0))
    try:
        b = v._wm_batcher
        assert b is not None and set(b.runners) == {"dream", "decode"}         # cv_workers=0: CV stays in-thread
        for e in v.envs:
            assert e.unwrapped._wm_batcher is b
        v.reset_arg([{"reset_idx": i} for i in range(v.num_envs)])
        tot = np.zeros(v.num_envs)
        for _ in range(3):
            _, r, te, tr, infos = v.step(np.zeros((v.num_envs, 4, 4), np.float32))
            assert np.all(np.isfinite(r)) and len(infos) == v.num_envs
            tot += np.asarray(r)
        assert b.n_calls["dream"] == 12 and b.n_items["dream"] == 12 * v.num_envs   # 3 chunks x 4 steps
        assert b.n_calls["decode"] == 12 and b.n_items["decode"] == 12 * v.num_envs
        assert np.all(tot < 0)                                                      # CV rewards, not zeros
    finally:
        v.close()


@needs_stack
def test_shim_refuses_the_retired_switch():
    with pytest.raises(ValueError, match="batch_wm was removed"):
        _venv(start_bank=str(BANK), batch_wm="auto")


@needs_stack
def test_wrapper_refuses_retired_reset_kwargs_and_foreign_bank():
    from rl.dice.wm_wrapper import IWSPushTWMWrapper
    for bad in ({"reset_set": "repro_assets/reset_sets/centre_task1_bc50.json"},
                {"start_noise_px": 5.0}, {"start_pool_size": 8}, {"initial_hdf5": "x.hdf5"}):
        with pytest.raises(TypeError, match=next(iter(bad))):
            IWSPushTWMWrapper(start_bank=str(BANK), goal=GOAL, device="cuda:0", **bad)
    with pytest.raises(TypeError, match="start_bank"):                            # the bank is required
        IWSPushTWMWrapper(goal=GOAL, device="cuda:0")
    if EASY_BANK.exists():                                                          # bank goal != env goal
        with pytest.raises(ValueError, match="recorded around goal"):
            IWSPushTWMWrapper(start_bank=str(EASY_BANK), goal=GOAL, device="cuda:0")
