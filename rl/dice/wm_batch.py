"""Cross-env batching of world-model calls for the in-process (sync) WM vector env.

CHANGED (ADDED 2026-09-18, user: "把pushT的这部分也改一下"). Performance only. Landed 2026-09-26 behind
env.specific.batch_wm; since 2026-09-27 (user: "强制batch处理 ... 不保留串行代码") it is the ONLY way
rl.dice.agents._make_async_wm_sync steps the PushT WM venv -- the switch is gone and refused. Every
env resets from a start bank (rl/dice/wm_wrapper.py), an index lookup, so resets are thread-safe.

WHY
  SyncVectorEnv steps the n envs one after another, and every env step is a chain of batch-1 GPU calls
  (dynamics + decode). outputs/diagnostics/gpu_util_bottleneck_dice_finetune_20260901_zh.md (L1) measured
  collection at 72-84% of the finetune wall-clock for exactly this reason.

HOW
  install_batched_step() replaces venv.step_wait with their SyncVectorEnv.step_wait body
  (external/dice-rl/env/gym_utils/sync_vector_env.py:137-157) run with one thread per env. Inside a worker
  thread, an env hands each GPU call to WMBatcher.submit(kind, slot, payload); once every still-active env
  has handed in its request (a barrier), the requests of each kind run as ONE batched call, ordered by env
  slot. Everything else of the env step (CV pose, reward, overlay, episode logic, MultiStepFull, resets)
  runs unchanged in the env's own thread, so CPU work of different envs overlaps.

  Semantics: the same functions on the same inputs; only the grouping of the stochastic samplers' noise
  draws changes (one draw for the batch instead of n draws), so per-sample noise differs from the serial
  path while its distribution does not. With n_envs == 1 the batched path is bit-identical to the serial
  one (same calls, same shapes, same RNG order) -- checked in the worktree validation.

  Precedent: the RoboTwin RL env (outputs/diagnostics/overnight_20260918/code/rl/robotwin_rl_env.py,
  WMBatcher) -- same barrier, generalised here to caller-supplied runners.
"""
from __future__ import annotations

import logging
import threading
from copy import deepcopy
from typing import Callable

import numpy as np
import torch

log = logging.getLogger(__name__)


class WMBatcher:
    """Barrier that turns n threads' single-sample GPU calls into one batched call per kind.

    runners: kind -> fn(list_of_payloads) -> list_of_results (same order, same length).
    """

    def __init__(self, runners: dict[str, Callable[[list], list]]):
        self.runners = dict(runners)
        self.cond = threading.Condition()
        self.pending: list = []
        self.active = 0
        self.tls = threading.local()
        self.n_calls = {k: 0 for k in self.runners}
        self.n_items = {k: 0 for k in self.runners}

    def in_worker(self) -> bool:
        return bool(getattr(self.tls, "worker", False))

    def begin(self, n: int) -> None:
        with self.cond:
            assert self.active == 0 and not self.pending, (self.active, len(self.pending))
            self.active = int(n)

    def leave(self) -> None:
        with self.cond:
            self.active -= 1
            self._maybe_run()

    def submit(self, kind: str, slot: int, payload):
        req = dict(kind=kind, slot=int(slot), payload=payload, done=False, result=None, exc=None)
        with self.cond:
            self.pending.append(req)
            self._maybe_run()
            while not req["done"]:
                self.cond.wait()
        if req["exc"] is not None:
            raise req["exc"]
        return req["result"]

    def _maybe_run(self) -> None:          # called with self.cond held
        if self.pending and len(self.pending) >= self.active:
            batch, self.pending = self.pending, []
            try:
                self._run(batch)
            except BaseException as exc:   # noqa: BLE001 -- surfaced in every waiting thread
                for r in batch:
                    r["exc"] = exc
            for r in batch:
                r["done"] = True
            self.cond.notify_all()

    @torch.no_grad()
    def _run(self, batch: list) -> None:
        for kind, fn in self.runners.items():
            rs = sorted([r for r in batch if r["kind"] == kind], key=lambda r: r["slot"])
            if not rs:
                continue
            out = fn([r["payload"] for r in rs])
            assert len(out) == len(rs), (kind, len(out), len(rs))
            self.n_calls[kind] += 1
            self.n_items[kind] += len(rs)
            for r, o in zip(rs, out):
                r["result"] = o
        unknown = {r["kind"] for r in batch} - set(self.runners)
        if unknown:
            raise KeyError(f"no runner for {sorted(unknown)}")


def step_all(pool, batcher: WMBatcher, envs: list, actions: list) -> list:
    """One env.step per env, each in a pool thread flagged as a batcher worker, under one barrier of
    len(envs); results in env order, an exception in any env re-raised here. CHANGED (2026-09-27): the body
    of install_batched_step's step_wait, shared with rl/dice/wm_rollout.py (the evaluators' lock-step loop)."""
    b = batcher

    def _work(env, action):
        b.tls.worker = True
        try:
            return env.step(action)
        finally:
            b.tls.worker = False
            b.leave()

    b.begin(len(envs))
    futs = [pool.submit(_work, env, action) for env, action in zip(envs, actions)]
    return [f.result() for f in futs]


def install_batched_step(venv, envs: list, batcher: WMBatcher) -> None:
    """Replace venv.step_wait by their SyncVectorEnv.step_wait run with one thread per env.

    envs: the UNWRAPPED envs in venv order; each gets `batcher` (its routing hooks read env._wm_batcher)
    and its slot index. Results are gathered in env order; an exception in any env is re-raised here.
    """
    from concurrent.futures import ThreadPoolExecutor
    from gym.vector.utils import concatenate

    for i, e in enumerate(envs):
        e._wm_batcher, e._wm_slot = batcher, i
    pool = ThreadPoolExecutor(max_workers=venv.num_envs, thread_name_prefix="wmenv")

    # ---- their SyncVectorEnv.step_wait (sync_vector_env.py:137-157); CHANGED: env.step runs in the pool ----
    def _step_wait():
        res = step_all(pool, batcher, list(venv.envs), list(venv._actions))
        observations, infos = [], []
        for i, (observation, r, te, tr, info) in enumerate(res):
            venv._rewards[i], venv._terminates[i], venv._truncates[i] = r, te, tr
            observations.append(observation)
            infos.append(info)
        venv.observations = concatenate(venv.single_observation_space, observations, venv.observations)
        return (deepcopy(venv.observations) if venv.copy else venv.observations, np.copy(venv._rewards),
                np.copy(venv._terminates), np.copy(venv._truncates), infos)

    venv.step_wait = _step_wait
    venv._wm_pool = pool
    venv._wm_batcher = batcher
    log.info(f"[wm_batch] batched WM stepping ON for {venv.num_envs} envs: kinds {sorted(batcher.runners)}")


__all__ = ["WMBatcher", "install_batched_step", "step_all"]
