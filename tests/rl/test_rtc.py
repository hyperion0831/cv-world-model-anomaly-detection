"""rl/dice/rtc.py: the real-time chunking schedule, checked against the specification of 2026-10-15
(predict 4, execute 2, re-query, execute the old chunk's 3rd step, blend the 4th 50/50 with the new chunk's 2nd),
and rl/dice/evaluate_wm.run_episode driving a fake env with it. No GPU, no checkpoint."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rl.dice.rtc import ChunkExecutor, latency_summary, measure_latency  # noqa: E402


def _chunk(q: int, horizon: int = 4) -> np.ndarray:
    """Chunk of query q: row i encodes (q, i) so a blend is recognisable."""
    return np.array([[q, i] for i in range(horizon)], np.float64)


class _Policy:
    def __init__(self, horizon: int = 4):
        self.calls, self.horizon = 0, horizon

    def __call__(self, obs):
        c = _chunk(self.calls, self.horizon)
        self.calls += 1
        return c


def test_plain_chunking_is_the_old_behaviour():
    pol = _Policy()
    ex = ChunkExecutor(horizon=4, exec_steps=None)
    assert not ex.rtc and ex.period == 4
    out = [ex.act(None, pol) for _ in range(10)]
    assert pol.calls == 3                                   # steps 0, 4, 8
    for t, a in enumerate(out):
        assert a.tolist() == [t // 4, t % 4]
    assert ex.config()["mode"] == "chunk"


def test_rtc_schedule_matches_the_spec():
    pol = _Policy()
    ex = ChunkExecutor(horizon=4, exec_steps=2, blend=0.5)
    assert ex.rtc and ex.period == 2 and ex.new_weights == (0.0, 0.5)
    out, log = [], []
    for _ in range(8):
        out.append(ex.act(None, pol))
        log.append(dict(ex.last))
    # queries at steps 0, 2, 4, 6
    assert pol.calls == 4
    assert [r["queried"] for r in log] == [True, False] * 4
    A, B, C, D = (_chunk(q) for q in range(4))
    expect = [A[0], A[1],                     # first chunk: executed as predicted
              A[2], 0.5 * A[3] + 0.5 * B[1],  # B queried at t+2: old step, then the 50/50 overlap
              B[2], 0.5 * B[3] + 0.5 * C[1],
              C[2], 0.5 * C[3] + 0.5 * D[1]]
    for a, e in zip(out, expect):
        assert np.allclose(a, e), (a, e)
    assert [r["w_new"] for r in log] == [1.0, 1.0] + [0.0, 0.5] * 3
    # the query's wall time is reported on the step that made it, NaN otherwise
    assert all(np.isfinite(r["infer_ms"]) == r["queried"] for r in log)
    # the blended row really is half-way between the two chunks' rows for that step
    assert out[3].tolist() == [0.5, 2.0]      # (0+1)/2 query index, (3+1)/2 row index


def test_new_mode_uses_the_new_chunk_alone_on_the_overlap():
    pol = _Policy()
    ex = ChunkExecutor(horizon=4, exec_steps=2, blend=0.5, mode="new")
    assert ex.new_weights == (0.0, 1.0) and ex.config()["stitch"] == "new" and ex.config()["blend"] == 1.0
    out = [ex.act(None, pol) for _ in range(6)]
    A, B, C = (_chunk(q) for q in range(3))
    expect = [A[0], A[1], A[2], B[1], B[2], C[1]]     # the latency step is still the old chunk's; then 100% new
    for a, e in zip(out, expect):
        assert np.allclose(a, e), (a, e)
    assert ChunkExecutor(4, 2, 0.5).config()["stitch"] == "blend"
    assert ChunkExecutor(4, None).config()["stitch"] is None
    with pytest.raises(ValueError):
        ChunkExecutor(4, 2, mode="average")


def test_reset_forgets_the_previous_chunk():
    pol = _Policy()
    ex = ChunkExecutor(4, 2, 0.5)
    for _ in range(3):
        ex.act(None, pol)
    ex.reset()
    a = ex.act(None, pol)
    assert ex.last["queried"] and ex.last["w_new"] == 1.0
    assert a.tolist() == [2, 0]               # the 3rd query, executed unblended


def test_blend_and_exec_steps_are_validated():
    with pytest.raises(ValueError):
        ChunkExecutor(4, 3)                   # 2 * 3 > 4: prev[3 + 2] would not exist
    with pytest.raises(ValueError):
        ChunkExecutor(4, 2, blend=1.5)
    ChunkExecutor(8, 4, 0.5)                  # general n: weights (0, b, b, b)
    assert ChunkExecutor(8, 4, 0.3).new_weights == (0.0, 0.3, 0.3, 0.3)


def test_query_too_short_is_refused():
    ex = ChunkExecutor(4, 2)
    with pytest.raises(ValueError):
        ex.act(None, lambda o: np.zeros((2, 4)))


def test_latency_benchmark_and_summary():
    calls = []

    def slow(obs):
        calls.append(1)
        import time
        time.sleep(0.002)
        return np.zeros((4, 4))

    b = measure_latency(slow, None, n=5, warmup=2)
    assert len(calls) == 7 and b["n"] == 5 and b["min_ms"] >= 2.0 and b["mean_ms"] <= b["max_ms"]
    s = latency_summary([30.0, float("nan"), 50.0, None], [40.0, 20.0, 130.0, 90.0], cycle_ms=100.0)
    assert s["n_queries"] == 2 and s["infer_ms_mean"] == 40.0 and s["infer_ms_max"] == 50.0
    assert s["busy_ms_max"] == 130.0 and s["overrun_cycles"] == 1
    assert latency_summary([], [], 100.0)["infer_ms_mean"] is None


# ---- rl/dice/evaluate_wm.run_episode with a fake env and a fake model ----

class _FakeEnv:
    """Records the actions it is stepped with; never succeeds; info in the wrapper's format."""

    def __init__(self):
        self.goal, self.actions = {}, []

    def reset(self, options=None):
        self.actions = []
        return {"rgb": np.zeros((128, 128, 3), np.uint8), "state": np.zeros(4, np.float32)}

    def step(self, a):
        self.actions.append(np.asarray(a, np.float64).copy())
        info = dict(pos_err=float("nan"), ang_err=float("nan"), theta_deg=float("nan"))
        return self.reset_obs(), 0.0, False, info

    def reset_obs(self):
        return {"rgb": np.zeros((128, 128, 3), np.uint8), "state": np.zeros(4, np.float32)}


class _FakeModel:
    def __init__(self):
        self.calls = 0

    def __call__(self, cond):
        import torch
        q = self.calls
        self.calls += 1
        traj = np.stack([np.full(4, q + 0.1 * i) for i in range(4)])     # row i of query q = q + 0.1 i

        class _S:
            trajectories = torch.from_numpy(traj[None]).float()
        return _S()


def test_run_episode_rtc_executes_the_schedule():
    pytest.importorskip("torch")
    from rl.dice.evaluate_wm import run_episode
    env, model = _FakeEnv(), _FakeModel()
    e = run_episode(model, env, act_steps=4, max_steps=6, device="cpu", rtc_exec=2, rtc_blend=0.5)
    assert e["steps"] == 6 and e["policy_calls"] == 3 and e["rtc"]["mode"] == "rtc"
    got = [a[0] for a in env.actions]
    expect = [0.0, 0.1, 0.2, 0.5 * 0.3 + 0.5 * 1.1, 1.2, 0.5 * 1.3 + 0.5 * 2.1]
    assert np.allclose(got, expect), (got, expect)
    # plain chunking: 2 calls for 6 steps, rows in order
    env, model = _FakeEnv(), _FakeModel()
    e = run_episode(model, env, act_steps=4, max_steps=6, device="cpu")
    assert e["policy_calls"] == 2 and e["rtc"]["mode"] == "chunk"
    assert np.allclose([a[0] for a in env.actions], [0.0, 0.1, 0.2, 0.3, 1.0, 1.1])
