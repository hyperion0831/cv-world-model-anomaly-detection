"""Evaluate a BC checkpoint on the real criterion: the box (pos <= 4 px AND ang <= 6 deg).

CHANGED (2026-09-14, user "以后全部使用box"): MPD <= 5 px is retired everywhere; it is no
longer computed, printed or stored. Success is the box criterion, and the continuous
"how close" number is the box DISTANCE max(pos/4px, ang/6deg), where <= 1.0 is success.

=== REFERENCE === external/dice-rl/agent/pretrain/train_flow_matching_img_agent.py:94-146
The rollout loop below is their eval block, transcribed: same `policy(cond=cond)` call, same
`permute(0,1,4,2,3)` for rgb, same `output[:, :act_steps]`, same
`step_count < max_steps // horizon_steps` bound. Nothing about the policy differs.

WHY THIS FILE EXISTS
  Their in-training eval prints `success rate = sum(reward >= best_reward_threshold_for_success)`.
  Our reward is a negative position+angle penalty, so that comparison is identically false and
  the printed number is always 0.0000 regardless of how good the policy is. The criterion we
  actually care about is the box, which the wrapper already computes and puts in
  `info["pos_err"]` / `info["ang_err"]` / `info["box_dist"]`.

WHAT IT ADDS BEYOND A BOOLEAN
  * per-episode box distance and the pos/ang errors behind it, not just success/failure, so
    a policy that is close reads differently from one that is lost
  * `--act-steps` and `--weights {model,ema}` sweeps, both inference-time knobs that need no
    retraining
  * checkpoint sweeps, because the paper's own Fig 4 says the last checkpoint is not the one
    to finetune from
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")   # forked workers cannot allocate an EGL context

REPO = Path(__file__).resolve().parent.parent.parent
DICE = REPO / "external" / "dice-rl"
for p in (str(REPO), str(DICE)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("DPPO_LOG_DIR", str(REPO / "outputs/dice"))

import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402
import hydra                                                  # noqa: E402
from omegaconf import OmegaConf                               # noqa: E402


def build(cfg, n_envs, device):
    """Model + vectorised env, exactly as PreTrainAgent builds them."""
    import rl.dice.register  # noqa: F401  registers the wrapper and the gym id
    from env.gym_utils import make_async

    model = hydra.utils.instantiate(cfg.model).to(device)
    # CHANGED (ADDED 2026-08-23): escape hatch for hosts where AsyncVectorEnv's fork
    # deadlocks. On the 128-core robo01, forking after torch/OpenMP have built their
    # core-count-sized thread pools reliably hangs: the parent blocks in
    # unix_stream_data_wait on the worker pipe while every worker sleeps at ~0% CPU
    # (observed 27 min with no progress; capping OMP/MKL/LP threads cut the worker
    # thread count 209 -> 139 but did NOT fix it). SyncVectorEnv never forks. Unset
    # (the default) keeps asynchronous=True, so every existing caller is bit-identical.
    _sync = os.environ.get("IWS_EVAL_SYNC_VENV", "").lower() in ("1", "true", "yes")
    venv = make_async(
        cfg.env.name,
        env_type=cfg.env.get("env_type", None),
        num_envs=n_envs,
        asynchronous=not _sync,
        max_episode_steps=cfg.env.max_episode_steps,
        wrappers=cfg.env.get("wrappers", None),
        robomimic_env_cfg_path=None,
        shape_meta=cfg.get("shape_meta", None),
        use_image_obs=cfg.env.get("use_image_obs", False),
        render=False,
        render_offscreen=False,
        normalization_path=None,
        obs_dim=cfg.obs_dim,
        action_dim=cfg.action_dim,
        **cfg.env.specific,
    )
    if _sync:
        # reset_arg / reset_one_arg are AsyncVectorEnv-only extensions (their
        # async_vector_env.py:687-705) and every evaluator drives the fixed reset set
        # through reset_arg. Mirror their semantics over the in-process envs, exactly as
        # rl/dice/agents.py:_make_async_wm_sync already does for the WM env id.
        def _reset_arg(options_list, **kwargs):
            results = [e.reset(options=o) for e, o in zip(venv.envs, options_list)]
            obs = [r[0] if isinstance(r, tuple) else r for r in results]
            if isinstance(obs[0], np.ndarray):
                return np.stack(obs)
            assert isinstance(obs[0], dict)
            return obs

        def _reset_one_arg(env_ind, options=None):
            r = venv.envs[env_ind].reset(options=options)
            return r[0] if isinstance(r, tuple) else r

        venv.reset_arg = _reset_arg
        venv.reset_one_arg = _reset_one_arg
    return model, venv


def _key_from_info(info, key, n_envs):
    """Pull a per-env scalar out of whatever shape the vector env hands back.

    MultiStep returns `dict_take_last_n(self.info, n_obs_steps)` (multi_step.py:173), so each
    value is already a length-n_obs_steps sequence, and the vector env then stacks over envs.
    Rather than pin one shape, take the last scalar of whatever arrives.

    CHANGED (2026-09-14, user): was `_mpd_from_info`; MPD no longer exists, the keys read
    here are the wrapper's `pos_err` / `ang_err`.
    """
    def last_scalar(v):
        a = np.asarray(v, dtype=np.float64).reshape(-1)
        return float(a[-1]) if a.size else np.nan

    if isinstance(info, dict) and key in info:
        v = info[key]
        if isinstance(v, np.ndarray) and v.shape and v.shape[0] == n_envs:
            return np.array([last_scalar(x) for x in v])
        return np.full(n_envs, last_scalar(v))
    if isinstance(info, (list, tuple)) and len(info) == n_envs:
        return np.array([last_scalar(d.get(key, np.nan)) if isinstance(d, dict) else np.nan
                         for d in info])
    return np.full(n_envs, np.nan)


@torch.no_grad()
def rollout(model, venv, cfg, n_envs, act_steps, device, reset_idxs=None):
    """One batch of n_envs episodes from the fixed start pose -- or, with `reset_idxs`
    (CHANGED 2026-08-19), env k from draw reset_idxs[k] of the wrapper's reset set
    (per-env reset(options={'reset_idx'}) via their reset_arg). Returns per-episode records."""
    # DIVERGENCE from their :110, deliberately. Theirs bounds the loop by
    # `max_steps // horizon_steps`, which is only right when act_steps == horizon_steps. With
    # act_steps=2 it would execute 12*2 = 24 environment steps against a 50-step episode and
    # score the policy as failing for lack of time. Bound by what is actually executed.
    max_iter = int(np.ceil(cfg.env.max_episode_steps / act_steps))

    if reset_idxs is None:
        obs = venv.reset()
    else:
        obs = venv.reset_arg([{"reset_idx": int(i)} for i in reset_idxs])
        if not isinstance(obs, dict):          # per-env dicts over the pipe -> reset() layout
            obs = {k: np.stack([np.asarray(o[k], dtype=np.float32) for o in obs])
                   for k in obs[0]}
    done = np.zeros(n_envs, dtype=bool)
    # CHANGED (2026-09-14, user): `best` is the smallest BOX DISTANCE seen
    # (max(pos/4px, ang/6deg); <= 1.0 is success). MPD is gone.
    best = np.full(n_envs, np.inf)
    done_at = np.full(n_envs, -1)
    # box criterion pos<=4px & ang<=6deg at the same step, scored against each env's
    # OWN goal (info goal_*, varies under reset_set)
    from rl.dice.evaluate_wm import BOX_ANG_TOL, BOX_POS_TOL
    pos_err = np.full(n_envs, np.nan)
    ang_err = np.full(n_envs, np.nan)
    box_hit = np.zeros(n_envs, dtype=bool)
    box_hit_at = np.full(n_envs, -1)
    goal = None

    model.eval()
    for it in range(max_iter):
        cond = {}
        for key in ("rgb", "state"):
            x = torch.from_numpy(np.asarray(obs[key])).float().to(device)
            if key == "rgb" and x.ndim == 5:
                x = x.permute(0, 1, 4, 2, 3)          # (N,T,H,W,C) -> (N,T,C,H,W), theirs :116
            cond[key] = x
        traj = model(cond=cond).trajectories.cpu().numpy()
        obs, _reward, terminated, truncated, info = venv.step(traj[:, :act_steps])

        # CHANGED (2026-09-14, user): decomposed errors come straight off the wrapper
        _k = lambda key: _key_from_info(info, key, n_envs)      # noqa: E731
        cx, cy, th = _k("cx"), _k("cy"), _k("theta_deg")
        gcx, gcy, gth = _k("goal_cx"), _k("goal_cy"), _k("goal_theta_deg")
        pe = np.hypot(cx - gcx, cy - gcy)
        ae = np.abs((th - gth + 180.0) % 360.0 - 180.0)
        bd = np.maximum(pe / BOX_POS_TOL, ae / BOX_ANG_TOL)
        live = ~done
        impr = live & np.isfinite(bd) & (bd <= best)
        best[impr] = bd[impr]
        pos_err[impr] = pe[impr]
        ang_err[impr] = ae[impr]
        hit = live & ~box_hit & np.isfinite(bd) & (bd <= 1.0)
        box_hit_at[hit] = (it + 1) * act_steps
        box_hit |= hit

        newly = live & (terminated | truncated)
        done_at[newly] = it + 1
        done |= terminated | truncated
        if done.all():
            break

    return dict(best_box=best, done_at=done_at,
                success=box_hit,                            # CHANGED (2026-09-14): box IS success
                pos_err=pos_err, ang_err=ang_err,
                box_success=box_hit, box_hit_at=box_hit_at)


def evaluate(ckpt, weights, n_episodes, n_envs, act_steps, device, cfg, model, venv,
             reset_set_n=None):
    sd = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(sd[weights])

    recs = {k: [] for k in ("best_box", "done_at", "success",
                            "pos_err", "ang_err", "box_success", "box_hit_at")}
    for batch in range(int(np.ceil(n_episodes / n_envs))):
        # CHANGED (2026-08-19): fixed reset set -> episode b*n_envs+k realises draw of
        # that index (same assignment as evaluate_residual.eval_mujoco)
        idxs = None if reset_set_n is None else \
            [(batch * n_envs + k) % reset_set_n for k in range(n_envs)]
        r = rollout(model, venv, cfg, n_envs, act_steps, device, reset_idxs=idxs)
        for k in recs:
            recs[k].append(r[k])
    out = {k: np.concatenate(v)[:n_episodes] for k, v in recs.items()}

    b = out["best_box"]
    finite = b[np.isfinite(b)]
    return dict(
        checkpoint=str(ckpt), epoch=int(sd.get("epoch", -1)), weights=weights,
        act_steps=act_steps, n=len(b),
        success_rate=float(out["success"].mean()),
        best_box_median=float(np.median(finite)) if finite.size else float("nan"),
        best_box_p25=float(np.percentile(finite, 25)) if finite.size else float("nan"),
        best_box_min=float(finite.min()) if finite.size else float("nan"),
        best_box=[round(float(x), 3) for x in b],
        reset_set_n=reset_set_n,          # CHANGED (2026-08-19): None = fixed start/goal
        # box criterion (pos<=4px & ang<=6deg at the same step, any step)
        box_success=int(out["box_success"].sum()),
        box_success_rate=float(out["box_success"].mean()),
        box_hits=[bool(x) for x in out["box_success"]],
        pos_err_all=[round(float(x), 2) for x in out["pos_err"]],
        ang_err_all=[round(float(x), 2) for x in out["ang_err"]],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", default=["ema"], choices=["model", "ema"])
    ap.add_argument("--act-steps", nargs="+", type=int, default=[4])
    ap.add_argument("--flow-steps", type=int, default=None,
                    help="override the Euler integration steps at INFERENCE only. Training "
                         "used cfg.flow_steps=10; raising it costs nothing but sampling time "
                         "and can sharpen the action, which matters here because the box "
                         "distance distribution sits right on the 1.0 threshold.")
    ap.add_argument("--n-episodes", type=int, default=8)
    ap.add_argument("--n-envs", type=int, default=8)
    # CHANGED (ADDED 2026-08-20): wrapper-level per-episode step cap (mirrors
    # evaluate_residual --mj-episode-cap). Default None keeps the wrapper's 50-step
    # campaign standard; make_async never forwards max_episode_steps to the wrapper.
    ap.add_argument("--mj-episode-cap", type=int, default=None)
    # CHANGED (2026-09-27): no default -- the task's pretrain cfg (rl/dice/cfg/pretrain/<family>/)
    ap.add_argument("--cfg", required=True,
                    help="the task's pretrain cfg: names the env/goal/model dims and the "
                         "MuJoCo reset set (rl/dice/cfg/pretrain/iws_pusht_{centre1,rot180tele}/...)")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="override cfg.env.max_episode_steps (campaign horizon: 150)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    # CHANGED (ADDED 2026-08-19): fixed reset set (env/reset_sets.py JSON); episode i ->
    # draw i. Default: cfg.env.specific.reset_set if present; "none" forces the fixed reset.
    ap.add_argument("--reset-set", default=None)
    # CHANGED (2026-08-20): disable the env's early stop so the full horizon is rolled
    ap.add_argument("--no-early-stop", action="store_true")
    # CHANGED (ADDED 2026-11-19): policies act in increments only (rl/dice/delta_action.py). Default: the record each
    # checkpoint's BC run wrote (<run>/delta_meta.json)
    ap.add_argument("--delta-action", default=None,
                    help="the dataset's delta_meta.json (or its dir); default: <run>/delta_meta.json of each checkpoint")
    args = ap.parse_args()

    from rl.dice.delta_action import spec_of_bc_ckpt                     # CHANGED (ADDED 2026-11-19)
    try:
        dspecs = [spec_of_bc_ckpt(ck, args.delta_action) for ck in args.checkpoints]
    except (ValueError, FileNotFoundError) as e:
        ap.error(str(e))
    if any(d != dspecs[0] for d in dspecs):
        ap.error("the checkpoints were trained with different increments; evaluate them separately")

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(args.cfg)
    cfg.env.specific.delta_action = dspecs[0]      # CHANGED (ADDED 2026-11-19): the env converts with the BC's own numbers
    print(f"[eval] increment actions: {dspecs[0]}")
    if args.max_steps is not None:
        cfg.env.max_episode_steps = int(args.max_steps)
    reset_set = args.reset_set if args.reset_set is not None \
        else cfg.env.specific.get("reset_set", None)
    if reset_set in ("none", "null", ""):
        reset_set = None
    reset_set_n = None
    if reset_set is not None:
        from env.reset_sets import ResetSet
        reset_set_n = len(ResetSet.load(reset_set))
        print(f"[eval] reset set: {reset_set} ({reset_set_n} draws; episode i -> draw i)")
    elif cfg.env.specific.get("start_bank", None):     # CHANGED (ADDED 2026-09-14)
        # a recorded start bank is enumerated exactly like a reset set (episode i -> draw i)
        from env.start_bank import StartBank
        reset_set_n = len(StartBank.load(cfg.env.specific.start_bank))
        print(f"[eval] start bank: {cfg.env.specific.start_bank} ({reset_set_n} draws; episode i -> draw i)")
    cfg.env.specific.reset_set = reset_set
    if args.mj_episode_cap is not None:
        cfg.env.specific.episode_cap = int(args.mj_episode_cap)
        cfg.env.max_episode_steps = max(int(cfg.env.max_episode_steps),
                                        int(args.mj_episode_cap))
    if args.no_early_stop:
        # CHANGED (2026-09-14): zero tolerances -> box_dist inf -> nothing ever terminates
        cfg.env.specific.box_pos_tol = 0.0
        cfg.env.specific.box_ang_tol = 0.0

    model, venv = build(cfg, args.n_envs, args.device)
    if args.flow_steps is not None:
        model.flow_steps = args.flow_steps
        print(f"flow_steps overridden for inference: {cfg.flow_steps} -> {args.flow_steps}")
    results = []
    try:
        for ck in args.checkpoints:
            for w in args.weights:
                for a in args.act_steps:
                    r = evaluate(Path(ck), w, args.n_episodes, args.n_envs, a,
                                 args.device, cfg, model, venv, reset_set_n=reset_set_n)
                    results.append(r)
                    print(f"ep{r['epoch']:>6}  {w:<5} act{a}  "
                          f"box {r['box_success']}/{r['n']} ({r['success_rate']:.2f})  "
                          f"boxdist med {r['best_box_median']:6.2f} "
                          f"p25 {r['best_box_p25']:6.2f} min {r['best_box_min']:6.2f}  "
                          f"pos med {np.nanmedian(r['pos_err_all']):5.2f}px "
                          f"ang med {np.nanmedian(r['ang_err_all']):5.2f}deg", flush=True)
    finally:
        venv.close()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
