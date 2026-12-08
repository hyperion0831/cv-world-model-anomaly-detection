"""Evaluate a DICE residual-flow checkpoint (model_step_N.pth) in MuJoCo or the WM.

CHANGED (2026-09-14, user "以后全部使用box"): success is the box criterion (pos <= 4 px AND
ang <= 6 deg at the same step, any step). MPD <= 5 px is retired and no longer computed;
the continuous number is the box DISTANCE max(pos/4px, ang/6deg), <= 1.0 being a success.

=== REFERENCE === external/dice-rl/agent/finetune/train_distill_residual_flow_img_agent.py
  :296-347  _extract_visual_features_from_obs   (transcribed below, verbatim semantics)
  :348-380  get_action                          (strategies: max_q_min / standard)
  :438-479  _get_flow_action_for_eval           (--strategy base: frozen BC prior alone)

No agent or training state is involved: their save_model stores the RESOLVED train
config inside the checkpoint, so the model is instantiated from the checkpoint itself
and the frozen base policy rides along in model_state_dict.

WHY MID-TRAINING MuJoCo NUMBERS ARE REPORT-ONLY
  Checkpoint SELECTION stays on the WM (the training domain) — picking by MuJoCo score
  would select on the test domain and break symmetry with the BC baseline. This tool
  exists to draw the transfer curve, not to pick the winner.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")

REPO = Path(__file__).resolve().parent.parent.parent
DICE = REPO / "external" / "dice-rl"
for p in (str(REPO), str(DICE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402
import hydra                                                  # noqa: E402
from omegaconf import OmegaConf                               # noqa: E402


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _cond_from_obs(obs: dict, device: str) -> dict:
    """(n_envs, [cond_steps,] ...) numpy obs -> their cond dict. REFERENCE :306-331."""
    state = obs["state"]
    rgb = obs["rgb"]
    if not isinstance(state, torch.Tensor):
        state = torch.from_numpy(np.asarray(state)).float().to(device)
    if not isinstance(rgb, torch.Tensor):
        rgb = torch.from_numpy(np.asarray(rgb)).float().to(device)
    if state.ndim == 2:
        state = state.unsqueeze(1)
    if rgb.ndim == 4:
        rgb = rgb.unsqueeze(1)
    if rgb.shape[-1] % 3 == 0:                     # channel-last -> channel-first
        rgb = rgb.permute(0, 1, 4, 2, 3)
    return {"state": state, "rgb": rgb}


@torch.no_grad()
def residual_action(model, obs, strategy: str, act_steps: int, step: int,
                    num_samples: int, device: str) -> np.ndarray:
    cond = _cond_from_obs(obs, device)
    if strategy == "base":                          # REFERENCE :438-479
        samples = model.pretrained_flow_policy(cond=cond)
        return samples.trajectories.cpu().numpy()[:, :act_steps]

    # REFERENCE :332-346: visual features from the frozen prior's encoder, tiled over
    # cond_steps, concatenated [state | visual].
    vis = model.pretrained_flow_policy.network.extract_visual_features(cond)
    state = cond["state"]
    vis = vis.unsqueeze(1).repeat(1, state.shape[1], 1) if state.shape[1] > 1 \
        else vis.unsqueeze(1)
    aug = torch.cat([state, vis], dim=-1)

    if strategy == "standard":                      # REFERENCE :372-379
        noise = torch.randn(aug.shape[0], model.horizon_steps, model.action_dim,
                            device=device)
        action = model.get_action(aug, noise)
    else:                                           # REFERENCE :365-371 (max_q_min etc.)
        action, _noise = model.get_exploration_action(
            aug, num_samples=num_samples, exploration_strategy=strategy,
            training_step=step)
    return action.cpu().numpy()[:, :act_steps]


def load_model(ckpt_path: Path, device: str):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = hydra.utils.instantiate(cfg.model).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, int(ck.get("step", -1))


# CHANGED (ADDED 2026-09-27, code review M3)
def training_cap(ckpt_path: Path) -> int:
    """The episode cap the checkpoint was trained with, from the finetune cfg their save_model stores in it
    ('config', train_distill_residual_flow_agent.py:1163): env.specific.episode_cap (the WM wrapper's cap,
    = env.max_episode_steps in rl/dice/cfg/finetune/ft.yaml), else env.max_episode_steps."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cap = OmegaConf.select(cfg, "env.specific.episode_cap", default=None)
    if cap is None:
        cap = OmegaConf.select(cfg, "env.max_episode_steps", default=None)
    if cap is None:
        raise KeyError(f"{ckpt_path}: its config has neither env.specific.episode_cap nor env.max_episode_steps")
    return int(cap)


# ── backends ──────────────────────────────────────────────────────────────


def eval_wm(model, step, strategy, n_episodes, act_steps, max_steps,
            num_samples, device, env, rtc_exec=None, rtc_blend=0.5, rtc_mode="blend"):
    from rl.dice.evaluate_wm import run_episode  # reuse the sentinel-tracking loop

    class _Policy:                                  # adapt to run_episode's model(...) call
        def __call__(self, cond):
            rgb = cond["rgb"].permute(0, 1, 3, 4, 2).cpu().numpy()  # back to HWC
            obs = {"rgb": rgb[0], "state": cond["state"].cpu().numpy()[0]}
            a = residual_action(model, obs, strategy, act_steps, step,
                                num_samples, device)

            class _S:
                trajectories = torch.from_numpy(a)
            return _S()

    eps = []
    for i in range(n_episodes):
        torch.manual_seed(i)
        np.random.seed(i)
        # CHANGED (2026-09-27): the env resets from its start bank only; episode i realises
        # draw i (fixed, enumerable)
        ropt = {"reset_idx": i}
        # the episode records the step it first entered the box (box_hit_at) -> success
        # at any shorter cap, from this one run.
        # rtc_exec = real-time chunking (rl/dice/rtc.py); None = every chunk executed to its end
        e = run_episode(_Policy(), env, act_steps, max_steps, device, reset_options=ropt,
                        rtc_exec=rtc_exec, rtc_blend=rtc_blend, rtc_mode=rtc_mode)
        e["reset_idx"] = env.last_reset_idx
        eps.append(e)
    return eps


# CHANGED (ADDED 2026-09-27): the RoboTwin WM evaluation, moved from outputs/diagnostics/overnight_20260918/
# code/rl/eval_rl_wm.py (the 2026-09-18/21 campaigns' evaluator): every draw of each start bank, B episodes
# in lock step with the world-model calls batched (rl/dice/wm_rollout.py), run to the cap (done is IGNORED so
# held@cap is measured), every frame scored by the estimator, success = ANY frame (raw and gated both).
# Policy noise: residual_action draws from the global torch RNG, which the env reseeds every call, so a
# rollout is a function of (policy seed, k, batch layout).
ROBOTWIN_SEED_MULT = 100003


def _run_batch_robotwin(model, envs, ks, seed, strategy, cap, act_steps, num_samples, device, step):
    """Roll len(ks) episodes in lock step; returns one record per episode (eval_rl_wm.run_batch)."""
    from rl.dice.robotwin_reward import EpisodeRecord
    from rl.dice.wm_rollout import LockstepRunner
    B = len(ks)
    with LockstepRunner(envs[:B]) as run:
        obs = run.reset([{"reset_idx": k} for k in ks])
        torch.manual_seed(seed * ROBOTWIN_SEED_MULT + ks[0])
        per = [EpisodeRecord(cap) for _ in range(B)]
        t = 0
        while t < cap:
            o = {"state": np.stack([x["state"] for x in obs]), "rgb": np.stack([x["rgb"] for x in obs])}
            chunk = residual_action(model, o, strategy, act_steps, step, num_samples, device)   # (B, act_steps, A)
            for j in range(chunk.shape[1]):
                if t >= cap:
                    break
                res = run.step(chunk[:, j])
                t += 1
                for i, (ob, r, _done, info) in enumerate(res):     # done is IGNORED: run to the cap
                    obs[i] = ob
                    per[i].add(t, r, info)
    return [p.summary(k, e._ep, seed) for p, e, k in zip(per, envs, ks)]


def eval_wm_robotwin(model, step, strategy, act_steps, cap, num_samples, device, spec: dict, banks: list,
                     seeds: list, batch: int, ckpt: str) -> list:
    from rl.dice import register
    recs = []
    for bank in banks:
        kw = dict(spec)
        kw.update(start_bank=str(bank), episode_cap=10 ** 6, episode_log=None, device=device)
        envs = [register.make_wm_env(register.ENV_ID_ROBOTWIN_WM, **kw) for _ in range(batch)]
        name = Path(bank).parent.name
        n = envs[0].n_starts
        try:
            for seed in seeds:
                for i0 in range(0, n, batch):
                    ks = list(range(i0, min(n, i0 + batch)))
                    for e in envs:
                        e.seed(seed * ROBOTWIN_SEED_MULT + 7)
                    rs = _run_batch_robotwin(model, envs, ks, seed, strategy, cap, act_steps, num_samples, device, step)
                    for r in rs:
                        r.update(starts=name, step=step, strategy=strategy, ckpt=str(ckpt))
                        print(f"  {name} k={r['k']:2d} ep={r['cache_ep']:5d} seed={seed} raw={int(r['success_raw'])}"
                              f"@{r['first_raw']:3d} gated={int(r['success_gated'])}@{r['first_gated']:3d} "
                              f"held raw/gated {int(r['held_raw'])}/{int(r['held_gated'])} d_ee@raw {r['d_ee_first_raw']} "
                              f"impl {r['n_implausible']} ret {r['ret']}", flush=True)
                    recs += rs
        finally:
            for e in envs:
                e.close()
    return recs


# the 2026-09-18/21 RoboTwin campaigns trained with the research directory's gym id (RoboTwinRLWrapper = the
# main-repo env with reward_source="estimator"); their checkpoints evaluate through the same env
RESEARCH_ENV_IDS = {"robotwin-ee8-wm-rl-v0": ("robotwin-ee8-wm-v0", {"reward_source": "estimator"})}


def _wm_env_id(ck_cfg) -> str:
    env_id = str(ck_cfg.env.name)
    return RESEARCH_ENV_IDS.get(env_id, (env_id, None))[0]


def _wm_env_spec(ck_cfg, env_id: str, start_bank: str | None) -> dict:
    """The env.specific block the checkpoint was trained with, as constructor kwargs: keys the env no longer
    accepts are dropped with a warning (an old checkpoint), the shim's own key and the training log path too."""
    from rl.dice import register
    spec = OmegaConf.to_container(ck_cfg.env.specific, resolve=True)
    if str(ck_cfg.env.name) in RESEARCH_ENV_IDS:
        for k, v in RESEARCH_ENV_IDS[str(ck_cfg.env.name)][1].items():
            spec.setdefault(k, v)
    removed = (__import__("rl.dice.wm_wrapper", fromlist=["REMOVED_KWARGS"]).REMOVED_KWARGS
               if env_id == register.ENV_ID_WM else
               __import__("rl.dice.robotwin_wm_wrapper", fromlist=["REMOVED_KWARGS"]).REMOVED_KWARGS)
    for k in ("batch_wm_cv_workers", "episode_log", "keep_clean_rgb"):   # keep_clean_rgb: checkpoints of the previous code base
        spec.pop(k, None)
    stale = sorted(k for k in spec if k in removed)
    for k in stale:
        spec.pop(k)
    if stale:
        print(f"[eval] WARNING: the checkpoint's env.specific carries retired keys {stale}; dropped "
              f"(pass --start-bank if the checkpoint predates the start bank)")
    if start_bank:
        spec["start_bank"] = str(start_bank)
    if not spec.get("start_bank"):
        raise SystemExit("--env wm needs a start bank: --start-bank <manifest.json>")
    return spec


def _venv_reset(venv, idxs):
    """venv.reset(), or -- with a reset set -- per-env reset(options={'reset_idx': i})
    through their AsyncVectorEnv.reset_arg, restacked into reset()'s layout."""
    if idxs is None:
        return venv.reset()
    obs = venv.reset_arg([{"reset_idx": int(i)} for i in idxs])
    if isinstance(obs, dict):
        return obs
    # reset_arg returns per-env dicts over the pipe (rgb uint8); reset() returns the
    # shared-memory layout (float32, same values) -- match it
    return {k: np.stack([np.asarray(o[k], dtype=np.float32) for o in obs]) for k in obs[0]}


def _info_key(info, key, n_envs):
    """Per-env scalar for `key` out of the vector env's info; NaN where absent.
    Same shape gymnastics as evaluate._key_from_info."""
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


from rl.dice.evaluate_wm import BOX_POS_TOL, BOX_ANG_TOL  # noqa: E402  (shared criterion)


def eval_mujoco(model, step, strategy, n_episodes, act_steps, max_steps,
                num_samples, device, venv, n_envs, goal, reset_set_n=None):
    gth = float(np.degrees(np.arctan2(goal["sin_theta"], goal["cos_theta"])))
    max_iter = int(np.ceil(max_steps / act_steps))
    eps = []
    for batch in range(int(np.ceil(n_episodes / n_envs))):
        torch.manual_seed(batch)
        np.random.seed(batch)
        # CHANGED (2026-08-19): fixed reset set -> env k of batch b realises draw
        # b*n_envs+k, so n_episodes <= |set| enumerates the set once, in order.
        idxs = None
        if reset_set_n is not None:
            idxs = [(batch * n_envs + k) % reset_set_n for k in range(n_envs)]
        obs = _venv_reset(venv, idxs)
        done = np.zeros(n_envs, dtype=bool)
        best = np.full(n_envs, np.inf)
        pos_err = np.full(n_envs, np.nan)
        ang_err = np.full(n_envs, np.nan)
        # box criterion. box_hit_at is the first step inside the box, i.e. the step the
        # episode is scored a success at. Success early-terminates the episode, so ONE run
        # at the longest cap answers every shorter cap exactly:
        # success@C = #{episodes with 0 < box_hit_at <= C}. Same trajectories for every
        # cap, so the horizon comparison carries no sampling noise (evaluate*.py is
        # unseeded; measured run-to-run spread is +-1-2/32).
        box_hit = np.zeros(n_envs, dtype=bool)
        box_hit_at = np.full(n_envs, -1)
        for it in range(max_iter):
            act = residual_action(model, obs, strategy, act_steps, step,
                                  num_samples, device)
            obs, _r, terminated, truncated, info = venv.step(act)
            cx = _info_key(info, "cx", n_envs)
            cy = _info_key(info, "cy", n_envs)
            th = _info_key(info, "theta_deg", n_envs)
            # CHANGED (2026-08-19): per-env goal from info (varies under reset_set);
            # falls back to the cfg goal where the wrapper does not report one
            gcx = _info_key(info, "goal_cx", n_envs)
            gcy = _info_key(info, "goal_cy", n_envs)
            gth_e = _info_key(info, "goal_theta_deg", n_envs)
            gcx = np.where(np.isfinite(gcx), gcx, goal["cx"])
            gcy = np.where(np.isfinite(gcy), gcy, goal["cy"])
            gth_e = np.where(np.isfinite(gth_e), gth_e, gth)
            # CHANGED (2026-09-14, user): box distance replaces MPD as `best`
            pe = np.hypot(cx - gcx, cy - gcy)
            ae = np.abs((th - gth_e + 180.0) % 360.0 - 180.0)
            bd = np.maximum(pe / BOX_POS_TOL, ae / BOX_ANG_TOL)
            upd = ~done & np.isfinite(bd) & (bd < best)
            best[upd] = bd[upd]
            pos_err[upd] = pe[upd]
            ang_err[upd] = ae[upd]
            hit = ~done & ~box_hit & np.isfinite(bd) & (bd <= 1.0)
            box_hit_at[hit] = (it + 1) * act_steps
            box_hit |= hit
            done |= terminated | truncated
            if done.all():
                break
        eps.extend({"best_box": float(b), "pos_err": float(p), "ang_err": float(a),
                    "theta_jumps": 0, "steps": max_steps,
                    "box_success": bool(h), "box_hit_at": int(ha),   # -1 = never in the box
                    "reset_idx": (None if idxs is None else int(idxs[k]))}
                   for k, (b, p, a, h, ha) in enumerate(
                       zip(best, pos_err, ang_err, box_hit, box_hit_at)))
    return eps[:n_episodes]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--env", choices=("mujoco", "wm"), required=True)
    ap.add_argument("--strategy", default="max_q_min",
                    help="max_q_min (their evaluate_strategy) | standard | base")
    ap.add_argument("--n-episodes", type=int, default=8)
    ap.add_argument("--n-envs", type=int, default=8, help="mujoco backend only")
    ap.add_argument("--act-steps", type=int, default=4)
    # CHANGED (2026-09-27, code review M3): no fixed default (was 150). Absent, the cap is the checkpoints'
    # own training cap read from their saved config (env.specific.episode_cap, else env.max_episode_steps:
    # centre1 250, rot180tele 400), so an evaluation cannot silently truncate episodes; given explicitly the
    # flag behaves exactly as before.
    ap.add_argument("--max-steps", type=int, default=None,
                    help="episode cap; default: the checkpoints' training cap (training_cap)")
    ap.add_argument("--num-exploration-samples", type=int, default=16)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    # CHANGED (ADDED 2026-08-16): override the module-level pretrain cfg (goal
    # overlay / env block follow it). Replaces the scratchpad eval_mj_ft wrapper.
    # CHANGED (2026-09-27): no default -- the task's pretrain cfg (what ft.yaml's
    # eval_at_ckpt.pretrain_cfg names): env/goal/model dims and the MuJoCo reset set
    # CHANGED (2026-09-27): required for the MuJoCo backend only; the WM backend builds the env of either
    # domain from the checkpoint's own saved config (env.name + env.specific)
    ap.add_argument("--pretrain-cfg", default=None,
                    help="mujoco backend: rl/dice/cfg/pretrain/iws_pusht_{centre1,rot180tele}/pre_flow_matching_mlp_img.yaml")
    # CHANGED (ADDED 2026-09-27): the RoboTwin WM protocol (eval_wm_robotwin)
    ap.add_argument("--batch", type=int, default=10, help="wm backend, RoboTwin: episodes rolled in lock step")
    ap.add_argument("--seeds", default="0", help="wm backend, RoboTwin: policy seeds, comma-separated")
    ap.add_argument("--gate", choices=("cfg", "on", "off"), default="cfg",
                    help="wm backend, RoboTwin: the plausibility gate (cfg = as trained; the 2026-09-18 evaluator forced on)")
    # CHANGED (ADDED 2026-08-18): MuJoCo per-episode step cap. CHANGED (2026-09-27, M3): default None
    # now means "the same cap as --max-steps" (was: the wrapper's 50-step default, which only the
    # 2026-08 numbers used); explicit values behave as before.
    ap.add_argument("--mj-episode-cap", type=int, default=None,
                    help="mujoco backend: the wrapper's own cap (default: = --max-steps)")
    # CHANGED (2026-08-19): the env terminates an episode as soon as it enters the box.
    # --no-early-stop disables that termination (episodes run to the step cap), which is
    # what the smallest-box-distance statistic wants; success itself is unaffected.
    ap.add_argument("--no-early-stop", action="store_true")
    # CHANGED (ADDED 2026-08-19): fixed reset set (env/reset_sets.py JSON). Episode i
    # realises draw i (start + goal), in both backends. Default: the pretrain cfg's
    # env.specific.reset_set if present, else the historical single fixed start/goal.
    # "none" forces the fixed reset even when the cfg names a set.
    ap.add_argument("--reset-set", default=None, help="mujoco backend only")
    # CHANGED (ADDED 2026-09-27): the WM env resets from a start bank only (rl/dice/wm_wrapper.py).
    # Default: the cfg's env.specific.start_bank (the finetune cfg's task bank, or a real-domain
    # cfg's); a sim pretrain cfg names a reset set instead, so pass the bank baked from it.
    ap.add_argument("--start-bank", default=None,
                    help="wm backend: env/start_bank.py manifest.json (default: cfg env.specific.start_bank)")
    # CHANGED (ADDED 2026-11-20): evaluate in a dream WITH a local controller (rl/dice/local_ctrl.py) that the checkpoint's own
    # cfg does not carry -- or without the one it carries ("null"). Default: the checkpoint's env.specific as it is.
    ap.add_argument("--local-ctrl", default=None,
                    help="wm backend: JSON for env.specific.local_ctrl, e.g. '{\"kind\": \"mujoco_pusht\", ...}' or 'null'")
    # real-time chunking (rl/dice/rtc.py), PushT WM backend; 0 = off
    ap.add_argument("--rtc-exec", type=int, default=0, help="wm backend (PushT): RTC steps between queries (0 = off)")
    ap.add_argument("--rtc-blend", type=float, default=0.5, help="RTC, mode blend: weight of the NEW chunk in the overlap")
    ap.add_argument("--rtc-mode", choices=("blend", "new"), default="blend",
                    help="RTC: overlap step = blend of both chunks (blend) or the new chunk alone (new)")
    args = ap.parse_args()
    if args.rtc_exec and args.env != "wm":
        ap.error("--rtc-exec is implemented for the PushT world-model backend only (--env wm)")

    # CHANGED (ADDED 2026-11-19): policies act in increments only (rl/dice/delta_action.py); the numbers each checkpoint
    # was trained with are in the cfg saved inside it. A checkpoint without them was trained on absolute targets.
    from rl.dice.delta_action import spec_of_rl_cfg
    try:
        dspecs = [spec_of_rl_cfg(torch.load(ck, map_location="cpu", weights_only=False)["config"], ck)
                  for ck in args.checkpoints]
    except ValueError as e:
        ap.error(str(e))
    if any(d != dspecs[0] for d in dspecs):
        ap.error("the checkpoints were trained with different increments; evaluate them separately")
    print(f"[eval] increment actions: {dspecs[0]}")

    # CHANGED (2026-09-27, M3): the cap comes from the checkpoints themselves unless given
    if args.max_steps is None:
        caps = {training_cap(Path(ck)) for ck in args.checkpoints}
        if len(caps) != 1:
            ap.error(f"the checkpoints were trained with different caps {sorted(caps)}; pass --max-steps")
        args.max_steps = caps.pop()
        print(f"[eval] max steps {args.max_steps} = the checkpoints' training cap (--max-steps overrides)")
    if args.env == "mujoco" and args.mj_episode_cap is None:
        args.mj_episode_cap = args.max_steps

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    if args.env == "mujoco" and not args.pretrain_cfg:
        ap.error("--env mujoco needs --pretrain-cfg")
    pre_cfg = OmegaConf.load(args.pretrain_cfg) if args.pretrain_cfg else None

    reset_set, reset_set_n, start_bank, domain, env_id, banks = None, None, None, "pusht", None, []
    if args.env == "mujoco":
        reset_set = args.reset_set if args.reset_set is not None \
            else pre_cfg.env.specific.get("reset_set", None)
        if reset_set in ("none", "null", ""):
            reset_set = None
        if reset_set is not None:
            from env.reset_sets import ResetSet
            reset_set_n = len(ResetSet.load(reset_set))
            print(f"[eval] reset set: {reset_set} ({reset_set_n} draws; episode i -> draw i)")
        else:
            print("[eval] reset set: none (fixed start/goal)")

    if args.env == "mujoco":
        from rl.dice.evaluate import build
        pre_cfg.env.max_episode_steps = args.max_steps
        if args.mj_episode_cap is not None:
            pre_cfg.env.specific.episode_cap = int(args.mj_episode_cap)
        if args.no_early_stop:
            # CHANGED (2026-09-14): zero tolerances -> box_dist inf -> never terminates
            pre_cfg.env.specific.box_pos_tol = 0.0
            pre_cfg.env.specific.box_ang_tol = 0.0
        pre_cfg.env.specific.reset_set = reset_set  # None -> wrapper's fixed reset
        pre_cfg.env.specific.delta_action = dspecs[0]   # CHANGED (ADDED 2026-11-19): the RL checkpoints' own numbers
        _model_unused, venv = build(pre_cfg, args.n_envs, args.device)
        env = None
    else:
        # CHANGED (2026-09-27): the env of either domain, from the checkpoints' own saved config (their
        # save_model stores the resolved finetune cfg): env.name picks the class, env.specific its kwargs
        from rl.dice import register
        ck0 = torch.load(args.checkpoints[0], map_location="cpu", weights_only=False)["config"]
        env_id = _wm_env_id(ck0)
        domain = "robotwin" if env_id == register.ENV_ID_ROBOTWIN_WM else "pusht"
        spec = _wm_env_spec(ck0, env_id, args.start_bank)        # --start-bank overrides the training bank
        if args.local_ctrl is not None:                           # CHANGED (ADDED 2026-11-20)
            import json as _json
            spec["local_ctrl"] = _json.loads(args.local_ctrl)
            print(f"[eval] local controller: {spec['local_ctrl']}")
        if domain == "pusht":
            start_bank = spec["start_bank"]
            spec.update(episode_cap=args.max_steps, device=args.device,
                        box_pos_tol=(0.0 if args.no_early_stop else BOX_POS_TOL),
                        box_ang_tol=(0.0 if args.no_early_stop else BOX_ANG_TOL))
            env = register.make_wm_env(env_id, **spec)
            print(f"[eval] start bank: {start_bank} ({len(env._bank)} draws; episode i -> draw i)")
        else:
            # every draw of each bank (comma-separated --start-bank, default: the training bank), in lock step
            banks = [b for b in str(spec["start_bank"]).split(",") if b]
            start_bank = ",".join(banks)
            if args.gate != "cfg":
                spec["plausibility_gate"] = args.gate == "on"
            env = None
            print(f"[eval] RoboTwin banks: {banks}; batch {args.batch}; seeds {args.seeds}; "
                  f"gate {spec.get('plausibility_gate')}; cap {args.max_steps}")
        venv = None

    results = []
    try:
        for ck in args.checkpoints:
            model, step = load_model(Path(ck), args.device)
            if args.env == "wm" and domain == "robotwin":
                from rl.dice.robotwin_reward import aggregate
                recs = eval_wm_robotwin(model, step, args.strategy, args.act_steps, args.max_steps,
                                        args.num_exploration_samples, args.device, spec, banks,
                                        [int(s) for s in args.seeds.split(",") if s], args.batch, ck)
                groups = aggregate(recs)
                r = dict(checkpoint=str(ck), step=step, env="wm", domain="robotwin", strategy=args.strategy,
                         cap=args.max_steps, batch=args.batch, gate=bool(spec.get("plausibility_gate", True)),
                         start_bank=start_bank, n=len(recs), groups=groups, episodes=recs)
                results.append(r)
                del model
                torch.cuda.empty_cache()
                for k, v in groups.items():
                    print(f"step{step:>7} wm     {args.strategy:<9} {k}: raw {v['success_raw']}/{v['n']} "
                          f"gated {v['success_gated']}/{v['n']} held raw/gated {v['held_raw']}/{v['held_gated']} "
                          f"first raw p50 {v['first_raw_p50']} ret {v['ret_mean']} impl {v['implausible_frac']}",
                          flush=True)
                continue
            if args.env == "wm":
                eps = eval_wm(model, step, args.strategy, args.n_episodes,
                              args.act_steps, args.max_steps,
                              args.num_exploration_samples, args.device, env,
                              rtc_exec=(args.rtc_exec or None), rtc_blend=args.rtc_blend, rtc_mode=args.rtc_mode)
            else:
                from env.pusht_assets import load_goal
                goal = load_goal(REPO / pre_cfg.env.specific.goal)
                eps = eval_mujoco(model, step, args.strategy, args.n_episodes,
                                  args.act_steps, args.max_steps,
                                  args.num_exploration_samples, args.device,
                                  venv, args.n_envs, goal, reset_set_n=reset_set_n)
            best = np.array([e["best_box"] for e in eps])
            finite = best[np.isfinite(best)]
            k = int(sum(bool(e.get("box_success", False)) for e in eps))
            lo, hi = wilson(k, len(best))
            r = dict(checkpoint=str(ck), step=step, env=args.env,
                     strategy=args.strategy, n=len(best),
                     success=k, success_rate=k / len(best),
                     wilson95=[round(lo, 3), round(hi, 3)],
                     best_box_median=float(np.median(finite)) if finite.size else float("nan"),
                     best_box_p25=float(np.percentile(finite, 25)) if finite.size else float("nan"),
                     pos_err_median=float(np.nanmedian([e.get("pos_err", np.nan) for e in eps])),
                     ang_err_median=float(np.nanmedian([e.get("ang_err", np.nan) for e in eps])),
                     theta_jumps_total=int(sum(e.get("theta_jumps", 0) for e in eps)),
                     best_box=[round(float(x), 3) for x in best],
                     # box criterion pos<=4px & ang<=6deg at the same step, any step
                     box_pos_tol=BOX_POS_TOL, box_ang_tol=BOX_ANG_TOL,
                     box_success=int(sum(bool(e.get("box_success", False)) for e in eps)),
                     box_success_rate=float(np.mean([bool(e.get("box_success", False)) for e in eps])),
                     box_hits=[bool(e.get("box_success", False)) for e in eps],
                     # per-episode first-success step, and the success count at every cap
                     # <= max_steps derived from it (one eval answers all horizons; see the
                     # note in eval_mujoco). CHANGED (2026-09-14): keyed off box_hit_at.
                     box_hits_at=[int(e.get("box_hit_at", -1)) for e in eps],
                     success_at_cap={
                         str(c): int(sum(0 < int(e.get("box_hit_at", -1)) <= c
                                         for e in eps))
                         for c in (50, 100, 150, 200, 250) if c <= args.max_steps},
                     pos_err_all=[round(float(e.get("pos_err", np.nan)), 2) for e in eps],
                     ang_err_all=[round(float(e.get("ang_err", np.nan)), 2) for e in eps],
                     # CHANGED (2026-08-19): which draw each episode realised (None = fixed)
                     reset_set=(str(reset_set) if reset_set is not None else None),
                     start_bank=(str(start_bank) if start_bank is not None else None),   # CHANGED (2026-09-27)
                     reset_idx=[e.get("reset_idx", None) for e in eps])
            results.append(r)
            del model
            torch.cuda.empty_cache()
            print(f"step{r['step']:>7} {args.env:<6} {args.strategy:<9} "
                  f"box {r['box_success']}/{r['n']} "
                  f"[{r['wilson95'][0]:.2f},{r['wilson95'][1]:.2f}]  "
                  f"boxdist med {r['best_box_median']:6.2f}  "
                  f"pos med {r['pos_err_median']:6.2f}px  "
                  f"ang med {r['ang_err_median']:6.2f}deg  "
                  f"jumps {r['theta_jumps_total']}", flush=True)
    finally:
        if venv is not None:
            venv.close()
        if env is not None:
            env.close()

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        existing = json.loads(out.read_text()) if out.exists() else []
        out.write_text(json.dumps(existing + results, indent=2))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
