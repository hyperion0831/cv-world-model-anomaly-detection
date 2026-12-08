"""Hydra ``_target_`` entry points. No behaviour of their own.

=== REFERENCE === external/dice-rl/agent/pretrain/train_flow_matching_img_agent.py and
external/dice-rl/agent/finetune/... — both subclassed unchanged.

These exist for one reason: ``script/run.py`` does
``hydra.utils.get_class(cfg._target_)(cfg).run()``, so whatever class the config names is
the first of our code to execute. Pointing ``_target_`` here guarantees
``rl.dice.register`` has run — and therefore our wrapper is in their ``wrapper_dict`` —
before ``PreTrainAgent.__init__`` reaches ``make_async``.

If a subclass here ever grows a method, that is a divergence from upstream and belongs in
the divergence list in README.md.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# TF32 matmul: pure speed for the 1024^3 critic/actor MLPs (the finetune loop's wall-clock
# is ~85% gradient updates). ~1e-3 relative numerics, no algorithmic change; conv TF32 is
# already torch's default. Applies to every run that imports this module (all our runs do).
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DICE_ROOT = REPO_ROOT / "external" / "dice-rl"
for p in (str(REPO_ROOT), str(DICE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rl.dice import register            # noqa: E402,F401  — import IS the registration

from agent.pretrain.train_flow_matching_img_agent import (   # noqa: E402  (theirs)
    TrainFlowMatchingImgAgent,
)


# ── make_async shim: the WM env id must never be built in forked workers ──
#
# Their TrainAgent.__init__ (agent/finetune/train_agent.py:54-58, :95-99) hardcodes
# asynchronous=True. AsyncVectorEnv forks, and the world model needs the parent's CUDA
# context — a forked construction hangs or crashes. make_async itself already supports
# asynchronous=False (SyncVectorEnv). This shim flips that one flag for OUR WM env id
# only, at the name their module resolves make_async through; every other env id passes
# straight through, and external/dice-rl stays byte-identical on disk.

import agent.finetune.train_agent as _their_train_agent      # noqa: E402  (theirs)

_their_make_async = _their_train_agent.make_async


def _make_async_wm_sync(env_name, *args, **kwargs):
    # CHANGED (2026-09-15): the RoboTwin WM id (rl/dice/robotwin_wm_wrapper.py) is in-process too;
    # CHANGED (2026-09-27): both ids are subclasses of rl/dice/wm_env.WMEnvBase and get the same treatment
    if env_name not in register.WM_ENV_IDS:
        return _their_make_async(env_name, *args, **kwargs)
    # CHANGED (2026-09-27, user: "强制batch处理 ... 不保留串行代码"): batched stepping is the only
    # WM venv path (rl/dice/wm_batch.py). The 2026-09-18/26 switch env.specific.batch_wm
    # (auto|true|false) is gone and refused, so an old cfg fails here instead of being read as "auto".
    if "batch_wm" in kwargs:
        raise ValueError("env.specific.batch_wm was removed on 2026-09-27: batched stepping is always "
                         "on for the WM envs; delete the key")
    # CHANGED (ADDED 2026-09-18): CV worker processes for batched stepping; -1 = one per env, 0 = CV in the env threads
    cv_workers = int(kwargs.pop("batch_wm_cv_workers", -1))
    kwargs["asynchronous"] = False
    venv = _their_make_async(env_name, *args, **kwargs)

    # Their SyncVectorEnv.seed (env/gym_utils/sync_vector_env.py:81) starts with
    # `super().seed(...)`, which the installed gym's VectorEnv no longer has — the sync
    # path is stale upstream, same vintage as their commented-out pusht wrappers. Rebind
    # the instance's seed to the remainder of their own method body, verbatim.
    def _seed(seed=None):
        if seed is None:
            seed = [None for _ in range(venv.num_envs)]
        if isinstance(seed, int):
            seed = [seed + i for i in range(venv.num_envs)]
        assert len(seed) == venv.num_envs
        for env, single_seed in zip(venv.envs, seed):
            env.seed(single_seed)

    # reset_arg / reset_one_arg are AsyncVectorEnv-only extensions (their
    # async_vector_env.py:687-705); mirror their semantics over the in-process envs.
    import numpy as _np

    def _reset_arg(options_list, **kwargs):
        results = [e.reset(options=o) for e, o in zip(venv.envs, options_list)]
        obs = [r[0] if isinstance(r, tuple) else r for r in results]
        if isinstance(obs[0], _np.ndarray):
            return _np.stack(obs)
        assert isinstance(obs[0], dict)
        return obs

    def _reset_one_arg(env_ind, options=None):
        r = venv.envs[env_ind].reset(options=options)
        return r[0] if isinstance(r, tuple) else r

    venv.seed = _seed
    venv.reset_arg = _reset_arg
    venv.reset_one_arg = _reset_one_arg
    _install_batching(venv, cv_workers)                # CHANGED (2026-09-18; always since 2026-09-27)
    return venv


# CHANGED (ADDED 2026-09-18, one function for both domains since 2026-09-27): performance only -- one thread
# per env, the envs' dream / decode calls batched through their shared world model (env/wm_core.py caches one
# per process, so env 0's core serves all), the estimator through the domain's est_runner (PushT: the CV
# labeler's spawn pool when cv_workers > 0; RoboTwin: the bottle-pose net, always). A venv built WITHOUT the
# world model (load_wm=False: the BC pretrain agent's never-rolled venv) has nothing to batch and is left as
# their SyncVectorEnv.
def _install_batching(venv, cv_workers: int = -1) -> None:
    from rl.dice.wm_batch import WMBatcher, install_batched_step
    envs = [getattr(e, "unwrapped", e) for e in venv.envs]
    if any(e.core is None for e in envs):
        log.info(f"[wm_batch] venv of {venv.num_envs} built without the world model (load_wm=False): "
                 "nothing to batch")
        return
    if len({id(e.core) for e in envs}) != 1:
        raise ValueError("batched stepping needs one world model for all envs "
                         "(same wm_ckpt / run_cfg / device / deterministic)")
    cv_workers = venv.num_envs if cv_workers < 0 else cv_workers
    install_batched_step(venv, envs, WMBatcher(envs[0].batch_runners(cv_workers=cv_workers)))


if _their_train_agent.make_async is not _make_async_wm_sync:  # idempotent
    _their_train_agent.make_async = _make_async_wm_sync

# CHANGED (ADDED 2026-09-14): the same shim for their PRETRAIN agent. Its __init__
# (agent/pretrain/train_agent.py:154) also hardcodes asynchronous=True; a REAL-domain BC run
# names the WM env id (there is no MuJoCo env for that domain), and a forked worker cannot
# build the world model. Every non-WM env id passes straight through, as above.
import agent.pretrain.train_agent as _their_pretrain_agent    # noqa: E402  (theirs)

if _their_pretrain_agent.make_async is not _make_async_wm_sync:  # idempotent
    _their_pretrain_agent.make_async = _make_async_wm_sync


from agent.finetune.train_distill_residual_flow_img_agent import (  # noqa: E402  (theirs)
    TrainDistillResidualFlowImgAgent,
)


# CHANGED (ADDED 2026-11-19; user: "彻底删除之前的绝对值方法，只保留跟dice rl一样的增量")
def _check_delta_cfg(cfg, data_dir, who: str, base_policy=None, record_dir=None, inline: bool = False) -> None:
    """BC and RL train on INCREMENT actions only (rl/dice/delta_action.py, module text there):
      * the cfg names the dataset's delta_meta.json as env.specific.delta_action -- every env built from the cfg converts with it;
      * the dataset the run trains on was made with the same numbers (a dataset converted before 2026-11-19 holds absolute
        targets, has no delta_meta.json and is refused);
      * RL (`base_policy`): the frozen BC was trained with them too (its run's record);
      * BC (`record_dir`): the record is written into the run directory, next to .hydra;
      * RL (`inline`): the path in the cfg is replaced by the numbers, so the cfg saved inside the checkpoints carries them."""
    from omegaconf import open_dict
    from rl.dice import delta_action as DA
    sp = cfg.env.get("specific", None)
    src = sp.get("delta_action", None) if sp is not None else None
    if src is None:
        raise ValueError(f"{who}: env.specific.delta_action is not set -- {DA.REMOVED}")
    spec = DA.load_spec(src)
    if not data_dir:
        raise ValueError(f"{who}: no dataset directory to check the increments against")
    DA.check_dataset(data_dir, spec, who)
    if base_policy is not None:
        DA.check_bc_run(base_policy, spec, who)
    if record_dir is not None:
        DA.record_run(record_dir, src)
    if inline:
        with open_dict(cfg):
            cfg.env.specific.delta_action = DA.inline_spec(src)
    log.info(f"[delta] {who}: increment actions {spec.to_json()}; the training data in {data_dir} were made with them")


class IWSDistillResidualFlowImgAgent(TrainDistillResidualFlowImgAgent):
    """DICE residual-flow finetuning inside the world model.

    DIVERGENCE (optional, cfg.resume_from): see __init__.
    """

    def __init__(self, cfg):
        # CHANGED (2026-09-26, one finetune cfg): the BC checkpoint's own pretrain cfg
        # (../.hydra/config.yaml, loaded by their __init__) resolves its data paths through
        # ${oc.env:IWS_DICE_DATA_DIR}. The task recipe knows that directory (cfg.dice_data_dir),
        # so export it here instead of requiring every launch script to remember it.
        dd = cfg.get("dice_data_dir", None)
        if dd:
            prev = os.environ.get("IWS_DICE_DATA_DIR")
            if prev and prev != str(dd):
                log.warning(f"IWS_DICE_DATA_DIR={prev} overridden by cfg.dice_data_dir={dd}")
            os.environ["IWS_DICE_DATA_DIR"] = str(dd)
        # CHANGED (ADDED 2026-11-19): increments only -- the expert data and the frozen BC were made / trained with the
        # env's own delta_action; the numbers go into the cfg the checkpoints save
        if not cfg.get("base_policy_path", None):
            raise ValueError("finetune: base_policy_path is not set")
        _check_delta_cfg(cfg, dd, "finetune", base_policy=str(cfg.base_policy_path), inline=True)
        super().__init__(cfg)
        # DIVERGENCE (optional, cfg.resume_from): continue a finished run from its saved
        # checkpoint. Their own load() (train_distill_residual_flow_agent.py:1078) reads
        # checkpoint['replay_buffer'], but save_model (:1056) never writes it -- the
        # upstream resume path cannot work as shipped. Restore what the file actually
        # contains (model, both optimizers, schedulers); the online buffer starts empty,
        # exactly like step 0 of a fresh run.
        rs = cfg.get("resume_from", None)
        if rs:
            ck = torch.load(str(rs), map_location=self.device, weights_only=False)
            self.model.load_state_dict(ck["model_state_dict"])
            self.actor_optimizer.load_state_dict(ck["actor_optimizer_state_dict"])
            self.critic_optimizer.load_state_dict(ck["critic_optimizer_state_dict"])
            if "actor_scheduler_state_dict" in ck and self.actor_scheduler is not None:
                self.actor_scheduler.load_state_dict(ck["actor_scheduler_state_dict"])
            if "critic_scheduler_state_dict" in ck and self.critic_scheduler is not None:
                self.critic_scheduler.load_state_dict(ck["critic_scheduler_state_dict"])
            log.info(f"[resume] model/optimizers/schedulers restored from {rs} "
                     f"(saved step {ck.get('step', '?')}); replay buffer starts empty")

        # DIVERGENCE (logging only, cfg.progress_every; CHANGED ADDED 2026-09-27 from the 2026-09-18 RoboTwin
        # research agent, made domain-agnostic): wandb is null in every iws cfg, so their loss dict is never
        # written anywhere. Every `progress_every` env-chunk steps one line goes to <logdir>/progress.jsonl
        # and the hydra log -- step, steps/s, the last gradient step's losses and Q stats, buffer size,
        # expert ratio, finished episodes and how many of them ended in the env's `success`, GPU memory.
        # Nothing it computes feeds back into training. 0 = off.
        self._progress_every = int(cfg.get("progress_every", 0))
        self._progress_path = os.path.join(self.logdir, "progress.jsonl")
        self._last_loss = None
        self._t_start = self._t_last = time.time()
        self._step_last = 0
        self._cum = dict(episodes=0, success=0)
        self._win = dict(episodes=0, success=0)
        self._win_rewards = []

    def collect_transition(self, obs_venv, action_venv, noise_venv, reward_venv,
                           done_venv, next_obs_venv, info_venv=None):
        out = super().collect_transition(obs_venv, action_venv, noise_venv,
                                         reward_venv, done_venv, next_obs_venv,
                                         info_venv)
        self._progress_tick(reward_venv, done_venv, info_venv)     # CHANGED (ADDED 2026-09-27): logging only
        return out

    # ---- progress log (logging only; see __init__) ----
    def update_networks(self, training_step: int = 0):
        out = super().update_networks(training_step)
        if out is not None:
            self._last_loss = out
        return out

    @staticmethod
    def _last_flag(v) -> bool:
        """The env's `success` after MultiStep, which appends one value per inner step; the last one counts."""
        a = np.asarray(v).reshape(-1)
        return bool(a[-1]) if a.size else False

    def _progress_tick(self, reward_venv, done_venv, info_venv) -> None:
        if self._progress_every <= 0:
            return
        try:                                                   # logging must never kill training
            self._win_rewards.append(float(torch.as_tensor(reward_venv).float().mean().item()))
            done = np.asarray(done_venv.cpu() if torch.is_tensor(done_venv) else done_venv).reshape(-1)
            for i in range(min(self.n_envs, done.size)):
                if done[i]:
                    s = int(self._last_flag(info_venv[i].get("success", False))) if info_venv is not None else 0
                    for d in (self._cum, self._win):
                        d["episodes"] += 1
                        d["success"] += s
            step = self.current_training_step + 1              # the loop increments after collect_transition
            if step % self._progress_every == 0:
                self._log_progress(step)
        except Exception as exc:                               # noqa: BLE001
            log.warning(f"[progress] logging failed: {exc!r}")

    def _log_progress(self, step: int) -> None:
        import json
        now = time.time()
        rec = dict(step=step, env_steps=step * self.n_envs * self.act_steps, wall_s=round(now - self._t_start, 1),
                   chunk_steps_per_s=round((step - self._step_last) / max(1e-6, now - self._t_last), 3),
                   reward_chunk_mean=round(float(np.mean(self._win_rewards)), 4) if self._win_rewards else None,
                   buffer=int(self.replay_buffer.get_total_transitions()),
                   online_episodes=int(self.replay_buffer.num_episodes),
                   ep_window=self._win["episodes"], success_window=self._win["success"],
                   ep_total=self._cum["episodes"], success_total=self._cum["success"],
                   gpu_alloc_gb=round(torch.cuda.memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None)
        if self._last_loss is not None:
            ld, ratio = self._last_loss
            for k in ("critic_loss", "actor_total", "actor_bc_loss", "actor_q_loss", "current_q_mean",
                      "pretrained_q_mean", "q_advantage_mean", "better_than_expert_percentage",
                      "actor_grad_norm", "critic_grad_norm", "q_analysis/overestimation_mean",
                      "q_analysis/online_reward", "q_analysis/offline_reward"):
                if k in ld:
                    v = ld[k]
                    v = float(v.item()) if torch.is_tensor(v) else float(v)
                    rec[k.replace("q_analysis/", "qa_")] = round(v, 5)
                    if not np.isfinite(v):
                        rec["NONFINITE"] = True
            rec["expert_ratio"] = round(float(ratio), 4)
        with open(self._progress_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log.info("[progress] " + " ".join(f"{k}={v}" for k, v in rec.items()))
        self._t_last, self._step_last = now, step
        self._win = dict(episodes=0, success=0)
        self._win_rewards = []


class IWSFlowMatchingImgAgent(TrainFlowMatchingImgAgent):
    """Flow-matching BC pretraining on the IWS PushT demonstrations.

    DIVERGENCE (the only one): ``val_freq``. Theirs is hardcoded to 100 at
    ``train_flow_matching_img_agent.py:60``, out of hydra's reach. Measured here, one eval
    rollout costs 223 s against a 0.46 s training epoch, so 200 of them would be 12.4 h of a
    15 h run -- and every one of them prints ``success rate 0.0000`` by construction, because
    their criterion is ``reward >= best_reward_threshold_for_success`` while our reward is a
    negative position+angle penalty. Nothing else consumes the number: there is no early
    stopping. The rollouts are still worth keeping occasionally as a liveness check (policy
    emitting NaN, env dead), just not 200 times.

    Real evaluation is the box criterion -- position error <= 4 px AND angle error <= 6 deg at
    the same step (env/pusht_assets.py; CHANGED 2026-09-14, MPD retired) -- measured by replaying
    the policy in MuJoCo (rl/dice/evaluate.py) or in the world model (rl/dice/evaluate_wm.py).
    """

    def __init__(self, cfg):
        # CHANGED (ADDED 2026-11-19): increments only -- the dataset is an increment dataset made with the cfg's
        # env.specific.delta_action; the record goes into the run directory (the evaluators and a later RL run read it)
        _check_delta_cfg(cfg, Path(str(cfg.train_dataset_path)).parent, "BC pretrain", record_dir=str(cfg.logdir))
        super().__init__(cfg)
        self.val_freq = int(cfg.train.get("val_freq", 2000))


__all__ = ["IWSFlowMatchingImgAgent"]
