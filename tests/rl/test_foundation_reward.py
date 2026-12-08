"""rl/reward: the zero-shot foundation reward interface (2026-09-26).

  1. protocol: ping / score round trip through a real unix socket, clips of unequal length,
     a scorer exception comes back as FoundationRewardError and the connection survives,
     a missing server is refused at construction
  2. cfg parsing: task required, unknown keys refused, defaults, DictConfig accepted
  3. tracker: query on every `query_every`-th step and on the terminal step, reward = progress
     difference between queries (0 elsewhere), clips are uniform prefix samples of at most
     `window` frames with first and last frame, success head -> rm_success
  4. build_tracker: bad reward_source / stray foundation_reward / no server all raise
  5. IWSPushTWMWrapper (CUDA + sim WM ckpt): cv default leaves no trace of the interface;
     foundation mode swaps the reward and keeps the CV criterion; no server -> raises
     BEFORE the world model loads
  6. RoboTwinWMWrapper (its ckpt + data): success head ends the episode with the bonus
"""
from __future__ import annotations

import os
import threading
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.pop("PYOPENGL_PLATFORM", None)

from rl.reward.protocol import FoundationRewardClient, FoundationRewardError, serve_in_thread   # noqa: E402
from rl.reward.tracker import (FoundationRewardTracker, build_tracker, parse_foundation_cfg,   # noqa: E402
                               prefix_indices)

REPO = Path(__file__).resolve().parents[2]


def _frame(v: int, h: int = 8, w: int = 8) -> np.ndarray:
    """A frame whose every pixel is v: the scorer below reads the time index back out of it."""
    return np.full((h, w, 3), v, np.uint8)


class RecordingScorer:
    """progress of frame k = its pixel value / 255; success = 1.0 when the clip has >= succ_at frames."""

    def __init__(self, succ_at: int | None = None, fail: bool = False):
        self.calls: list[list[tuple[int, int, int]]] = []       # per call: (n_frames, first_px, last_px)
        self.succ_at, self.fail = succ_at, fail
        self.lock = threading.Lock()

    def __call__(self, clips):
        with self.lock:
            self.calls.append([(int(f.shape[0]), int(f[0, 0, 0, 0]), int(f[-1, 0, 0, 0])) for f, _ in clips])
        if self.fail:
            raise RuntimeError("scorer boom")
        out = []
        for f, _task in clips:
            prog = f[:, 0, 0, 0].astype(np.float32) / 255.0
            succ = np.full(f.shape[0], 1.0 if (self.succ_at is not None and f.shape[0] >= self.succ_at) else 0.0,
                           np.float32)
            out.append((prog, succ))
        return out


@pytest.fixture
def server(tmp_path):
    sock = str(tmp_path / "rm.sock")
    scorer = RecordingScorer()
    th, stop = serve_in_thread(sock, scorer)
    yield sock, scorer
    stop.set()
    th.join(timeout=5)


# 1 ------------------------------------------------------------------------------------------
def test_protocol_roundtrip(server):
    sock, scorer = server
    c = FoundationRewardClient(sock)
    assert c.backend == "test"
    clips = [(np.stack([_frame(0), _frame(10), _frame(20)]), "task a"), (np.stack([_frame(7)]), "task b")]
    res = c.score(clips)
    assert len(res) == 2 and res[0]["progress"].shape == (3,) and res[1]["progress"].shape == (1,)
    assert np.allclose(res[0]["progress"], np.array([0, 10, 20]) / 255.0)
    assert scorer.calls[-1] == [(3, 0, 20), (1, 7, 7)]
    assert c.score([]) == []
    with pytest.raises(ValueError, match="uint8"):
        c.score([(np.zeros((2, 4, 4, 3), np.float32), "x")])
    c.close()


def test_scorer_error_is_reported_and_connection_survives(tmp_path):
    sock = str(tmp_path / "rm.sock")
    scorer = RecordingScorer(fail=True)
    th, stop = serve_in_thread(sock, scorer)
    try:
        c = FoundationRewardClient(sock)
        with pytest.raises(FoundationRewardError, match="scorer boom"):
            c.score([(np.stack([_frame(1)]), "t")])
        scorer.fail = False
        assert c.score([(np.stack([_frame(1)]), "t")])[0]["progress"].shape == (1,)   # same connection
        c.close()
    finally:
        stop.set(); th.join(timeout=5)


def test_missing_server_is_refused(tmp_path):
    with pytest.raises(FoundationRewardError, match="no reward server socket"):
        FoundationRewardClient(str(tmp_path / "absent.sock"))


# 2 ------------------------------------------------------------------------------------------
def test_parse_cfg():
    with pytest.raises(ValueError, match="task"):
        parse_foundation_cfg({})
    with pytest.raises(ValueError, match="needs env.specific.foundation_reward"):
        parse_foundation_cfg(None)
    with pytest.raises(ValueError, match="unknown keys"):
        parse_foundation_cfg({"task": "t", "lam": 1})
    d = parse_foundation_cfg({"task": "push it"})
    assert d["query_every"] == 4 and d["window"] == 16 and d["success_bonus"] == 0.0 \
        and d["success_threshold"] is None and d["socket"].endswith(".sock")
    from omegaconf import OmegaConf
    d2 = parse_foundation_cfg(OmegaConf.create({"task": "t", "success_threshold": 0.5, "query_every": 2}))
    assert d2["success_threshold"] == 0.5 and d2["query_every"] == 2


# 3 ------------------------------------------------------------------------------------------
def test_prefix_indices():
    assert prefix_indices(5, 16).tolist() == [0, 1, 2, 3, 4]
    idx = prefix_indices(100, 16)
    assert idx[0] == 0 and idx[-1] == 99 and len(idx) == 16 and (np.diff(idx) > 0).all()


def test_tracker_schedule_and_delta(server):
    sock, scorer = server
    tr = FoundationRewardTracker(FoundationRewardClient(sock), task="t", query_every=4, window=6,
                                 success_threshold=0.5)
    info0 = tr.reset(_frame(0))
    assert info0["fr_queried"] and tr.progress == 0.0 and tr.n_queries == 1
    rewards, queried = [], []
    for t in range(1, 11):                                 # frame t carries pixel value 10*t
        r, info = tr.step(_frame(10 * t), done=(t == 10))
        rewards.append(r); queried.append(info["fr_queried"])
    assert queried == [False, False, False, True, False, False, False, True, False, True]
    assert np.allclose(rewards, [0, 0, 0, 40 / 255, 0, 0, 0, 40 / 255, 0, 20 / 255])
    assert tr.n_queries == 4 and np.isclose(tr.progress, 100 / 255)
    # clips: uniform prefix samples, <= window frames, first (0) and last frame always present
    assert scorer.calls[0] == [(1, 0, 0)]                  # reset: the single start frame
    assert scorer.calls[1] == [(5, 0, 40)]                 # t=4: 5 frames <= window 6
    assert scorer.calls[2] == [(6, 0, 80)]                 # t=8: 9 frames -> 6
    assert scorer.calls[3] == [(6, 0, 100)]                # t=10: 11 frames -> 6
    assert not tr.rm_success                               # success head 0 < 0.5
    tr.close()


def test_tracker_success_head(server):
    sock, scorer = server
    scorer.succ_at = 3                                      # clips with >= 3 frames are "successes"
    tr = FoundationRewardTracker(FoundationRewardClient(sock), task="t", query_every=2, window=16,
                                 success_threshold=0.5, success_bonus=2.0)
    tr.reset(_frame(0))
    assert not tr.rm_success
    tr.step(_frame(1), done=False)
    _, info = tr.step(_frame(2), done=False)               # 3-frame clip -> success 1.0
    assert info["fr_queried"] and tr.rm_success and info["fr_success"] and tr.success_bonus == 2.0
    tr.close()


# 4 ------------------------------------------------------------------------------------------
def test_build_tracker_validation(tmp_path):
    assert build_tracker("cv", None, allowed=("cv", "foundation")) is None
    with pytest.raises(ValueError, match="accepts"):
        build_tracker("robometer", None, allowed=("cv", "foundation"))
    with pytest.raises(ValueError, match="drop one"):
        build_tracker("cv", {"task": "t"}, allowed=("cv", "foundation"))
    with pytest.raises(FoundationRewardError, match="no reward server"):
        build_tracker("foundation", {"task": "t", "socket": str(tmp_path / "none.sock")},
                      allowed=("cv", "foundation"))


# 5 ------------------------------------------------------------------------------------------
def _pusht_available():
    try:
        import torch
        from rl.dice.wm_wrapper import WM_CKPT
    except Exception:
        return False
    return torch.cuda.is_available() and (REPO / WM_CKPT).exists()


# CHANGED (2026-09-27): the WM env resets from a start bank only
PUSHT_BANK = str(REPO / "repro_assets/reset_sets/centre_task1_bc50_bank/manifest.json")
PUSHT_GOAL = "repro_assets/goals/sim_centre_cw90_goal.pt"
# CHANGED (ADDED 2026-11-19): the policy's step() takes increments only (rl/dice/delta_action.py); the inline form of a spec
PUSHT_DELTA = dict(kind="delta", task="pusht", dims=[0, 1, 2, 3], scale=[0.1] * 4, clip=1.0)


@pytest.mark.skipif(not (_pusht_available() and os.path.exists(PUSHT_BANK)),
                    reason="needs CUDA, the sim WM checkpoint and the centre1 start bank")
def test_pusht_wrapper_cv_default_has_no_interface_trace(tmp_path):
    from rl.dice.wm_wrapper import IWSPushTWMWrapper
    for kw in ({}, {"reward_source": "cv"}):
        env = IWSPushTWMWrapper(start_bank=PUSHT_BANK, goal=PUSHT_GOAL, device="cuda:0", max_episode_steps=4,
                                delta_action=PUSHT_DELTA, **kw)                # CHANGED (2026-11-19): step() takes increments
        env.reset()
        _, r, _, info = env.step(np.zeros(4))
        assert env._fr is None and env._fr_frame is None and env.reward_source == "cv"
        assert "cv_reward" not in info and not any(k.startswith("fr_") for k in info)
        assert np.isfinite(r)
        env.close()
    with pytest.raises(ValueError, match="drop one"):
        IWSPushTWMWrapper(start_bank=PUSHT_BANK, goal=PUSHT_GOAL, device="cuda:0", foundation_reward={"task": "t"})


@pytest.mark.skipif(not (_pusht_available() and os.path.exists(PUSHT_BANK)),
                    reason="needs CUDA, the sim WM checkpoint and the centre1 start bank")
def test_pusht_wrapper_foundation_mode(tmp_path):
    from rl.dice.wm_wrapper import IWSPushTWMWrapper
    sock = str(tmp_path / "rm.sock")
    with pytest.raises(FoundationRewardError, match="no reward server"):      # before the WM loads
        IWSPushTWMWrapper(start_bank=PUSHT_BANK, goal=PUSHT_GOAL, device="cuda:0", reward_source="foundation",
                          foundation_reward={"task": "push", "socket": sock})

    class CountScorer:                                      # progress = frames in clip / 16
        def __call__(self, clips):
            return [(np.arange(1, f.shape[0] + 1, dtype=np.float32) / 16.0, np.zeros(f.shape[0], np.float32))
                    for f, _ in clips]
    th, stop = serve_in_thread(sock, CountScorer())
    try:
        env = IWSPushTWMWrapper(start_bank=PUSHT_BANK, goal=PUSHT_GOAL, device="cuda:0",
                                max_episode_steps=6, goal_overlay=True, delta_action=PUSHT_DELTA,
                                reward_source="foundation",
                                foundation_reward={"task": "push", "socket": sock, "query_every": 2, "window": 16})
        assert env._fr is not None and env._fr.client.backend == "test"
        env.reset()
        assert env._fr_frame is not None and env._fr_frame.dtype == np.uint8 \
            and env._fr_frame.shape == (128, 128, 3) and np.isclose(env._fr.progress, 1 / 16)
        rewards, flags, cvs = [], [], []
        for t in range(1, 7):
            _, r, done, info = env.step(np.zeros(4))
            rewards.append(r); flags.append(info["fr_queried"]); cvs.append(info["cv_reward"])
            assert "success" in info and "box_dist" in info                 # CV criterion still reported
            assert done == (t == 6 or info["success"])
            if done:
                break
        assert flags == [False, True, False, True, False, True]
        assert np.allclose(rewards, [0, 2 / 16, 0, 2 / 16, 0, 2 / 16])      # P_t = (t+1)/16 at queries
        assert all(np.isfinite(cvs)) and any(abs(c) > 0 for c in cvs)       # CV reward kept, non-trivial
        # the clean frame goes to the model even with the goal overlay drawn on the observation
        assert not np.array_equal(env._fr_frame, env._rgb) or not env.goal_overlay
        env.close()
        assert env._fr is None
    finally:
        stop.set(); th.join(timeout=5)


# 6 ------------------------------------------------------------------------------------------
def _robotwin_available():
    try:
        import torch
        from rl.dice.robotwin_wm_wrapper import DEFAULTS
    except Exception:
        return False
    return (torch.cuda.is_available() and (REPO / DEFAULTS["wm_ckpt"]).exists()
            and (REPO / DEFAULTS["start_bank"]).exists())        # CHANGED (2026-09-27): the default bank


@pytest.mark.skipif(not _robotwin_available(), reason="needs CUDA, the RoboTwin WM ckpt and its start bank")
def test_robotwin_wrapper_foundation_mode(tmp_path):
    from rl.dice.robotwin_wm_wrapper import RoboTwinWMWrapper
    sock = str(tmp_path / "rm.sock")
    scorer = RecordingScorer(succ_at=5)                     # 5-frame clip (t=4) -> success 1.0
    th, stop = serve_in_thread(sock, scorer)
    try:
        env = RoboTwinWMWrapper(device="cuda:0", episode_cap=20, reward_source="foundation",
                                foundation_reward={"task": "pick up the bottle", "socket": sock,
                                                   "query_every": 4, "success_threshold": 0.5,
                                                   "success_bonus": 3.0})
        env.reset(options={"reset_idx": 0})
        assert env._fr.n_queries == 1
        out = []
        for t in range(1, 21):
            _, r, done, info = env.step_abs(np.zeros(8))                    # CHANGED (2026-11-19): step_abs
            out.append((t, r, done, info["success"], info["fr_queried"]))
            if done:
                break
        assert [o[0] for o in out] == [1, 2, 3, 4]                          # ended at the first query
        # bonus paid on top of the progress increment P_4 - P_0 (the scorer's pixel/255 of each query's last
        # frame; CHANGED 2026-09-27: it can be negative on the bank's draw 0, so it is computed, not assumed >= 0)
        inc = (scorer.calls[1][0][2] - scorer.calls[0][0][2]) / 255.0
        assert out[-1][2] and out[-1][3] and out[-1][4] and abs(out[-1][1] - (3.0 + inc)) < 1e-5
        assert all(o[1] == 0.0 and not o[2] for o in out[:-1])
        assert scorer.calls[-1][0][0] == 5                                     # prefix of 5 frames
        env.close()
    finally:
        stop.set(); th.join(timeout=5)
    env2 = RoboTwinWMWrapper(device="cuda:0", episode_cap=3, load_wm=False)   # default path untouched
    assert env2._fr is None and env2.reward_source == "none"
