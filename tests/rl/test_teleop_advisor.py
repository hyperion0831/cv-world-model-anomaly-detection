"""rl/reward/teleop_advisor.py + prompts.py: the live Robometer panel of the teleop tools (2026-10-15), against a real unix-socket server with
a recording scorer (no model, no GPU):
  1. prompts: every task has the paper's wrong_task control, the first entry is the default, a custom prompt goes first, unknown tasks raise
  2. the worker scores the newest prefix first, back-fills the grid t0 + k*every, and sends clips of at most `window` frames that
     are uniform prefix samples (first and last included)
  3. reward = progress difference between consecutive scored prefixes; a reset drops the take and a result that arrives after a reset
  4. cycle_prompt re-scores the same take under the new text; toggle off stops querying; a missing server is a message, not an exception
  5. panel: None while off, a BGR image of the requested height while on
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from rl.reward.prompts import TASK_PROMPTS, prompt_key, prompts_for
from rl.reward.protocol import serve_in_thread
from rl.reward.teleop_advisor import RewardAdvisor


def _frame(v: int) -> np.ndarray:
    return np.full((8, 8, 3), v, np.uint8)


class Scorer:
    """progress of the clip = pixel value of its last frame / 255, success = 1 when that value >= 200; records (task, n_frames, first, last)."""

    def __init__(self, delay: float = 0.0):
        self.calls, self.lock, self.delay = [], threading.Lock(), delay

    def __call__(self, clips):
        if self.delay:
            time.sleep(self.delay)
        out = []
        for f, task in clips:
            with self.lock:
                self.calls.append((task, int(f.shape[0]), int(f[0, 0, 0, 0]), int(f[-1, 0, 0, 0])))
            p = f[:, 0, 0, 0].astype(np.float32) / 255.0
            out.append((p, (f[:, 0, 0, 0] >= 200).astype(np.float32)))
        return out


@pytest.fixture()
def server(tmp_path):
    sc = Scorer()
    sock = str(tmp_path / "s.sock")
    th, stop = serve_in_thread(sock, sc)
    yield sock, sc
    stop.set()


def _wait(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_prompts():
    for k, v in TASK_PROMPTS.items():
        assert v[-1][0] == "wrong_task", k
        assert len({n for n, _ in v}) == len(v), k
    assert prompt_key("ours_medium") == "pusht_real_medium" and prompt_key("medium") == "pusht_medium"
    # CHANGED (2026-11-12): real_centre1 is gone; the up11 tasks of collect/teleop_wm.py (no "_v2s") use the real medium prompts
    for t in ("ours_medium_up11", "ours_medium_up11_train30", "ours_medium_up11_lora"):
        assert prompt_key(t) == "pusht_real_medium", t
    for t in ("real_centre1",):
        with pytest.raises(KeyError):
            prompt_key(t)
    from collect.teleop_wm import TASKS                     # every teleop task has a prompt list
    assert all(prompt_key(t) for t in TASKS)
    # PushT: the overlay wording names the green T outline, the position-only wording must not; the scene follows the domain
    assert "green" in prompts_for("medium")[0][1] and "green" not in prompts_for("medium", goal_overlay=False)[0][1]
    assert "wooden" in prompts_for("medium")[0][1] and "orange" in prompts_for("ours_medium_v2")[0][1] and "180" in prompts_for("ours_medium")[0][1]
    assert "90 degrees clockwise" in prompts_for("easy")[0][1] and "90 degrees clockwise" in prompts_for("pusht_real_easy")[0][1]   # CHANGED (2026-11-12)
    assert prompts_for("robotwin_adjust_bottle")[0][0] == "explicit_grasp"
    c = prompts_for("medium", "  push it  ")
    assert c[0] == ("custom", "push it") and c[1][0] == "describe"
    with pytest.raises(KeyError):
        prompts_for("no_such_task")


def test_newest_first_backfill_and_clips(server):
    sock, sc = server
    adv = RewardAdvisor("robotwin_adjust_bottle", sock, window=4, every=3)
    adv.reset([_frame(10), _frame(20)])                     # t0 = 2
    for v in range(30, 130, 10):
        adv.push(_frame(v))                                 # N = 12
    adv.enable()
    assert adv.wait_idle(10.0)
    sn = adv.snapshot()
    assert sn["n"] == sorted({12, 11, 8, 5, 2}), sn["n"]    # the grid t0, t0+every, ... plus the live length N
    n_frames = [c[1] for c in sc.calls]
    assert max(n_frames) == 4 and min(n_frames) == 2        # window 4, the prefix of 2 frames is sent whole
    last = [c for c in sc.calls if c[2] == 10][-1]          # every clip starts at frame 0 and ends at the prefix's last frame
    assert all(c[2] == 10 for c in sc.calls)
    # progress = last frame value / 255; the prefix of length 12 ends at the frame with value 120
    assert sn["progress"][-1] == pytest.approx(120 / 255, abs=1e-6)
    assert sn["success"][-1] == 0.0 and sn["latency"] is not None
    # reward = difference of consecutive scored prefixes
    assert sn["reward"][0] == 0.0
    assert sn["reward"][1:] == pytest.approx([a - b for a, b in zip(sn["progress"][1:], sn["progress"][:-1])])
    adv.close()


def test_reset_prompt_toggle(server, tmp_path):
    sock, sc = server
    adv = RewardAdvisor("pusht_medium", sock, window=8, every=1)
    adv.reset([_frame(50)])
    msg = adv.toggle()
    assert msg.startswith("robometer ON") and adv.enabled
    adv.push(_frame(250))
    assert adv.wait_idle(10.0)
    sn = adv.snapshot()
    assert sn["n"] == [1, 2] and sn["success"][-1] == 1.0
    p = adv.panel(300)
    assert p is not None and p.shape == (300, 300, 3) and p.dtype == np.uint8
    # a prompt switch re-scores the whole take under the new text
    n_before = len(sc.calls)
    adv.cycle_prompt()
    assert adv.wait_idle(10.0) and adv.snapshot()["n"] == [1, 2]
    assert len(sc.calls) == n_before + 2
    assert {c[0] for c in sc.calls[n_before:]} == {adv.prompts[1][1]}
    # reset drops everything
    adv.reset([_frame(5)])
    assert adv.snapshot()["n"] == []
    assert adv.wait_idle(10.0) and adv.snapshot()["n"] == [1]
    # off -> no more queries, no panel
    assert adv.toggle() == "robometer OFF" and adv.panel(300) is None
    n_off = len(sc.calls)
    adv.push(_frame(60))
    time.sleep(0.4)
    assert len(sc.calls) == n_off
    adv.close()


def test_result_after_reset_is_dropped(tmp_path):
    sc = Scorer(delay=0.5)
    sock = str(tmp_path / "s.sock")
    th, stop = serve_in_thread(sock, sc)
    try:
        adv = RewardAdvisor("pusht_easy", sock, window=4, every=1)
        adv.reset([_frame(100)])
        adv.enable()
        assert _wait(lambda: adv.snapshot()["inflight"] == 1)   # the model is busy with take 1
        adv.reset([_frame(7), _frame(8)])                       # take 2 starts while it is
        assert adv.wait_idle(10.0)
        sn = adv.snapshot()
        assert sn["n"] == [2] and sn["progress"][0] == pytest.approx(8 / 255, abs=1e-6)   # nothing of take 1 leaked in
        adv.close()
    finally:
        stop.set()


def test_no_server_is_a_message(tmp_path):
    adv = RewardAdvisor("robotwin_adjust_bottle", str(tmp_path / "nothing.sock"), connect_timeout=0.2)
    msg = adv.toggle()
    assert "no server" in msg and not adv.enabled
    assert adv.panel(200) is not None                          # the error stays visible on the panel
    adv.close()
