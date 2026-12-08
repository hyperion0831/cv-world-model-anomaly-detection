"""Lock-step rollout of B world-model envs with their dream / decode / estimator calls batched (2026-09-27).

=== REFERENCE === outputs/diagnostics/overnight_20260918/code/rl/eval_rl_wm.py run_batch (the RoboTwin RL
evaluator's loop) and rl/dice/wm_batch.py install_batched_step (the venv's step_wait). Same barrier, same
thread pool, no MultiStep wrapper: the evaluators step the envs themselves, one policy chunk at a time,
and read every inner step's info.

    envs = [make_wm_env(env_id, **spec) for _ in range(B)]           # one shared core (env/wm_core.py)
    with LockstepRunner(envs, cv_workers=0) as run:
        obs = run.reset([{"reset_idx": k} for k in ks])              # per-env reset options
        for chunk in ...:                                            # (B, act_steps, A) from the policy
            for j in range(act_steps):
                results = run.step(chunk[:, j])                      # [(obs, reward, done, info)] in env order

Semantics as in the venv: the same functions on the same inputs, one batched call per kind per step; a
domain that seeds its calls gets one combined seed per batch (env/wm_core.combine_seeds).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from rl.dice.wm_batch import WMBatcher, step_all


class LockstepRunner:
    def __init__(self, envs: list, cv_workers: int = 0) -> None:
        envs = [getattr(e, "unwrapped", e) for e in envs]
        if not envs:
            raise ValueError("no envs")
        if len({id(e.core) for e in envs}) != 1:
            raise ValueError("lock-step rollout needs one shared world model for all envs")
        self.envs = envs
        self.batcher = WMBatcher(envs[0].batch_runners(cv_workers=cv_workers))
        for i, e in enumerate(envs):
            e._wm_batcher, e._wm_slot = self.batcher, i
        self.pool = ThreadPoolExecutor(max_workers=len(envs), thread_name_prefix="wmenv")

    def reset(self, options: list) -> list:
        """Sequential resets (a bank lookup + one decode each); returns the observations in env order."""
        return [e.reset(options=o) for e, o in zip(self.envs, options)]

    def step(self, actions) -> list:
        """One inner step of every env, batched; returns [(obs, reward, done, info)] in env order."""
        actions = np.asarray(actions)
        assert actions.shape[0] == len(self.envs), (actions.shape, len(self.envs))
        return step_all(self.pool, self.batcher, self.envs, [actions[i] for i in range(len(self.envs))])

    def close(self) -> None:
        self.pool.shutdown()
        for e in self.envs:
            e._wm_batcher, e._wm_slot = None, 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


__all__ = ["LockstepRunner"]
