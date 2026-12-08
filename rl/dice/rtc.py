"""Real-time chunking (RTC) at inference: overlap consecutive action chunks instead of running each to its end.

WHY (2026-10-15, user: "避免chunk之间jumpy的情况，变得更smooth")
  A chunked policy (horizon H = 4 here) executed open loop for all H steps and only then re-queried shows a
  visible jump at every chunk boundary: the new chunk starts from a fresh observation and does not continue the
  old one. Real-time chunking (Black et al., "Real-Time Execution of Action Chunking Flow Policies", 2025)
  re-queries before the old chunk runs out and stitches the two in their overlap. This is the inference-only
  variant the user specified -- the checkpoints are untouched, only the execution schedule changes -- and it is
  shared by the world-model evaluators (rl/dice/evaluate_wm.py, evaluate_residual.py) and the real-ALOHA rollouts
  (scripts/data_collection/pusht_{bc,rl}_policy_aloha.py, scripts/inference/aloha/pusht_policy_aloha.py).

THE SCHEDULE (H = 4, exec_steps n = 2, blend = 0.5; chunk A queried at obs_t covers t .. t+3)
  t      A[0]                      the first chunk is executed as predicted
  t+1    A[1]
  t+2    A[2]                      B = query(obs_{t+2}) is made HERE, but the OLD chunk's step is executed: B[0]
                                   is dropped (the one step of latency the schedule tolerates)
  t+3    0.5 * A[3] + 0.5 * B[1]   the overlap: both chunks predicted this step
  t+4    B[2]                      C = query(obs_{t+4}); again the old chunk's step
  t+5    0.5 * B[3] + 0.5 * C[1]
  ...
  Every chunk after the first contributes 1/2 + 1 + 1/2 steps; a query every n = 2 steps; the executed trajectory
  never switches from one chunk to the next in a single step.

  In general a cycle is n steps and at cycle step j the action is
      (1 - w_j) * prev[n + j] + w_j * new[j],     w = (0, w, w, ...)
  w_0 = 0 (the old chunk alone, the latency step); w_j>0 depends on the STITCH MODE (2026-10-17, user: two modes
  selectable by flag):
      mode="blend"   w = blend (default 0.5): the overlap step is the average of the two chunks' predictions
      mode="new"     w = 1.0: the overlap step is the new chunk's prediction alone (0% old, 100% new); the old
                     chunk is then used for its latency step only, and its last H - n - 1 rows are never executed
  It needs H >= 2 n so prev[n + j] exists for every j < n. exec_steps=None is plain chunking (query every H steps,
  execute all H) -- the behaviour of every evaluation and rollout before 2026-10-15 -- so one object serves all
  modes and the callers' loops stay identical.

WHAT IS NOT HERE
  No inpainting / guidance of the new chunk towards the old one (the paper's mechanism): the policy is called
  exactly as before and the stitching is a fixed convex blend. The policy's `state` input is whatever the caller
  feeds it (on the robot: the command actually sent, i.e. the blended one).
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np


class ChunkExecutor:
    """Turn a chunk-predicting policy into a per-step action source, with or without real-time chunking.

    act(obs, query) returns the action for this step; `query(obs) -> (>= horizon, A)` is called only at cycle
    starts. `last` describes the step just served (queried, cycle_pos, w_new, infer_ms = the query's wall time,
    NaN on a step without one) for the callers' logs.
    """

    MODES = ("blend", "new")

    def __init__(self, horizon: int, exec_steps: int | None = None, blend: float = 0.5, mode: str = "blend"):
        self.horizon = int(horizon)
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}")
        self.exec_steps = None if not exec_steps else int(exec_steps)
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        self.mode = mode
        # the weight of the NEW chunk on the overlap steps: the flag's value in "blend" mode, 1 in "new" mode
        self.blend = 1.0 if mode == "new" else float(blend)
        if self.exec_steps is not None:
            if self.exec_steps < 1 or 2 * self.exec_steps > self.horizon:
                raise ValueError(f"RTC needs 1 <= exec_steps <= horizon / 2 (prev[exec_steps + j] must exist for "
                                 f"every j < exec_steps); got exec_steps={self.exec_steps}, horizon={self.horizon}")
            if not 0.0 <= self.blend <= 1.0:
                raise ValueError(f"blend must be in [0, 1], got {blend}")
            self.new_weights = (0.0,) + (self.blend,) * (self.exec_steps - 1)
        else:
            self.new_weights = None
        self.reset()

    @property
    def rtc(self) -> bool:
        return self.exec_steps is not None

    @property
    def period(self) -> int:
        """Steps between two policy queries."""
        return self.exec_steps if self.rtc else self.horizon

    def reset(self) -> None:
        """Forget both chunks (episode start): the next act() queries and executes the new chunk unblended."""
        self._prev: np.ndarray | None = None
        self._cur: np.ndarray | None = None
        self._k = 0
        self.last = dict(queried=False, cycle_pos=0, w_new=1.0, infer_ms=float("nan"))

    def act(self, obs, query: Callable[[object], np.ndarray]) -> np.ndarray:
        queried, infer_ms = False, float("nan")
        if self._k == 0:
            t0 = time.perf_counter()
            chunk = np.asarray(query(obs), np.float64)
            infer_ms = (time.perf_counter() - t0) * 1000.0     # the policies return numpy: includes the device sync
            if chunk.ndim != 2 or chunk.shape[0] < self.horizon:
                raise ValueError(f"query must return (>= {self.horizon}, A), got shape {chunk.shape}")
            self._prev, self._cur = self._cur, chunk[:self.horizon].copy()
            queried = True
        j = self._k
        if not self.rtc or self._prev is None:
            a, w = self._cur[j], 1.0
        else:
            w = self.new_weights[j]
            a = (1.0 - w) * self._prev[self.exec_steps + j] + w * self._cur[j]
        self._k = (j + 1) % self.period
        self.last = dict(queried=queried, cycle_pos=j, w_new=float(w), infer_ms=infer_ms)
        return np.array(a, np.float64)

    def config(self) -> dict:
        """What to record next to the results."""
        return dict(horizon=self.horizon, exec_steps=(self.exec_steps or 0), blend=(self.blend if self.rtc else None),
                    stitch=(self.mode if self.rtc else None), mode=("rtc" if self.rtc else "chunk"))

    def describe(self) -> str:
        if not self.rtc:
            return f"chunk: query every {self.horizon} steps, execute all {self.horizon}"
        overlap = ("the new chunk alone" if self.mode == "new" else f"{self.blend:.2f} new + {1 - self.blend:.2f} old")
        return (f"rtc/{self.mode}: chunk {self.horizon}, query every {self.exec_steps} steps, cycle step 0 = old chunk, "
                f"then {overlap}")


def measure_latency(query: Callable[[object], np.ndarray], obs, n: int = 20, warmup: int = 3) -> dict:
    """Wall time of `query(obs)` in ms: `warmup` untimed calls first (CUDA context, cuDNN autotune -- the first call
    of a policy takes ~0.3 s), then `n` timed ones. The policies return numpy, so every call includes the device
    sync. Run once at start-up, before the robot loop, so a too-slow policy is known before it drives the robot."""
    for _ in range(int(warmup)):
        query(obs)
    ms = []
    for _ in range(int(n)):
        t0 = time.perf_counter()
        query(obs)
        ms.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(ms, np.float64)
    return dict(n=int(n), mean_ms=float(a.mean()), p95_ms=float(np.percentile(a, 95)),
                max_ms=float(a.max()), min_ms=float(a.min()))


def latency_summary(infer_ms, busy_ms, cycle_ms: float) -> dict:
    """Per-episode: the queries' wall time (from ChunkExecutor.last["infer_ms"]) and the control loop's busy time per
    cycle (obs -> command sent -> display, before the sleep) against the cycle length. overrun_cycles counts the
    cycles whose busy time exceeded the cycle: their command was sent late (RealAlohaEnv drops a command whose
    target time has passed, CommandPath.send warns)."""
    q = np.asarray([x for x in infer_ms if x is not None and np.isfinite(x)], np.float64)
    b = np.asarray([x for x in busy_ms if x is not None and np.isfinite(x)], np.float64)
    return dict(n_queries=int(q.size),
                infer_ms_mean=(round(float(q.mean()), 1) if q.size else None),
                infer_ms_p95=(round(float(np.percentile(q, 95)), 1) if q.size else None),
                infer_ms_max=(round(float(q.max()), 1) if q.size else None),
                busy_ms_mean=(round(float(b.mean()), 1) if b.size else None),
                busy_ms_max=(round(float(b.max()), 1) if b.size else None),
                overrun_cycles=int((b > float(cycle_ms)).sum()))


__all__ = ["ChunkExecutor", "measure_latency", "latency_summary"]
