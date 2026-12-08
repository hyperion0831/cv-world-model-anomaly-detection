"""Evaluate a BC/finetuned checkpoint inside the WORLD MODEL on the box criterion.

=== REFERENCE === rl/dice/evaluate.py (the MuJoCo evaluator): same `policy(cond=cond)`
call, same rgb layout, same `output[:, :act_steps]`, same success criterion and the same
inference-time knobs (--weights, --act-steps, --flow-steps).

CHANGED (2026-09-14, user "以后全部使用box"): success is pos_err <= 4 px AND ang_err <= 6 deg
at the same step, any step of the episode. MPD <= 5 px is retired and no longer computed.

WHY A SEPARATE FILE RATHER THAN A FLAG THERE
  Their vectorised eval path (make_async) forks workers; the world model needs the
  parent's CUDA context and 4-8 copies of it would not fit anyway. So episodes run
  SEQUENTIALLY in-process against a single `IWSPushTWMWrapper`. The policy's flow
  sampling noise is the seed-controlled randomness across episodes; the WM's unpinned
  attention kernel adds its own -- success rates
  here are distributions by construction, hence the Wilson interval in the output.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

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


# CHANGED (2026-09-14, user "以后全部使用box"): the criterion moved to env/pusht_assets.py
# so the wrappers, the converters and every evaluator share ONE definition. MPD is gone --
# it is no longer computed, reported or stored anywhere. Re-exported here because the
# evaluators import it from this module.
from env.pusht_assets import BOX_POS_TOL, BOX_ANG_TOL, box_dist, pose_errors  # noqa: E402,F401


@torch.no_grad()
def run_episode(model, env, act_steps: int, max_steps: int, device: str,
                reset_options: dict | None = None,
                box_pos_tol: float | None = None,
                box_ang_tol: float | None = None,
                rtc_exec: int | None = None, rtc_blend: float = 0.5, rtc_mode: str = "blend") -> dict:
    """One episode. act_steps = the chunk the policy predicts (its horizon, 4). rtc_exec=None executes every chunk
    to its end (the pre-2026-10-15 behaviour); rtc_exec=n re-queries every n steps and stitches consecutive chunks
    (rl/dice/rtc.py: the old chunk's step at the query, then rtc_mode "blend" = blend * new + (1 - blend) * old,
    "new" = the new chunk alone)."""
    from rl.dice.rtc import ChunkExecutor
    ex = ChunkExecutor(act_steps, rtc_exec, rtc_blend, rtc_mode)
    # CHANGED (2026-08-19): reset FIRST -- under a reset set / draw the episode's goal is
    # assigned by reset(); reading env.goal before it scored against the previous goal.
    obs = env.reset(options=(reset_options or {}))
    goal = env.goal
    # CHANGED (2026-09-14, user): everything below is scored with the box criterion.
    # `best` is now the smallest BOX DISTANCE (max(pos/4px, ang/6deg); <= 1.0 is success),
    # which unlike MPD cannot trade angle error against position error.
    ptol = float(box_pos_tol if box_pos_tol is not None else getattr(env, "box_pos_tol", BOX_POS_TOL))
    atol = float(box_ang_tol if box_ang_tol is not None else getattr(env, "box_ang_tol", BOX_ANG_TOL))
    best = float("inf")
    pos_err = ang_err = float("nan")    # decomposed errors AT the smallest-box-distance step
    jumps, prev_th = 0, None            # squeeze sentinel: |wrapped dtheta| > 45 deg
    # box success = some step with pos_err <= ptol AND ang_err <= atol simultaneously.
    # Success ends the episode, so one run at the longest cap yields success@C for every
    # shorter C: #{0 < box_hit_at <= C}.
    box_hit = False
    box_hit_at = -1
    t = 0
    done = False
    calls = 0

    def query(o: dict) -> np.ndarray:
        """The policy call as before: one chunk of act_steps rows from this observation."""
        nonlocal calls
        calls += 1
        cond = {
            "rgb": torch.from_numpy(
                o["rgb"].transpose(2, 0, 1)[None, None]).float().to(device),
            "state": torch.from_numpy(
                np.asarray(o["state"], np.float32)[None, None]).to(device),
        }
        return model(cond=cond).trajectories.cpu().numpy()[0][:act_steps]

    # CHANGED (2026-10-15): one action per loop step through the ChunkExecutor; without RTC this is the old
    # "query, then for a in traj[:act_steps]: env.step(a)" loop step for step (same calls, same actions).
    while not done and t < max_steps:
        a = ex.act(obs, query)
        obs, _r, done, info = env.step(a)
        t += 1
        if np.isfinite(info["pos_err"]) and np.isfinite(info["ang_err"]):
            pe, ae = float(info["pos_err"]), float(info["ang_err"])
            bd = box_dist(pe, ae, ptol, atol)
            if bd <= best:
                best = bd
                pos_err, ang_err = pe, ae
            if not box_hit and bd <= 1.0:
                box_hit, box_hit_at = True, t
        if np.isfinite(info["theta_deg"]):
            if prev_th is not None:
                d = abs((info["theta_deg"] - prev_th + 180.0) % 360.0 - 180.0)
                jumps += int(d > 45.0)
            prev_th = info["theta_deg"]
    return dict(best_box=best, steps=t, theta_jumps=jumps,
                pos_err=pos_err, ang_err=ang_err,
                box_success=bool(box_hit), box_hit_at=int(box_hit_at),
                policy_calls=calls, rtc=ex.config())


def evaluate(ckpt: Path, weights: str, model, env, n_episodes: int, act_steps: int,
             max_steps: int, device: str, rtc_exec: int | None = None, rtc_blend: float = 0.5,
             rtc_mode: str = "blend") -> dict:
    sd = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(sd[weights])
    model.eval()

    eps = []
    for i in range(n_episodes):
        torch.manual_seed(i)            # flow-noise seed; the WM adds its own randomness
        np.random.seed(i)
        # CHANGED (2026-09-27): the env resets from its start bank only; episode i realises draw i
        e = run_episode(model, env, act_steps, max_steps, device, reset_options={"reset_idx": i},
                        rtc_exec=rtc_exec, rtc_blend=rtc_blend, rtc_mode=rtc_mode)
        e["reset_idx"] = getattr(env, "last_reset_idx", None)
        eps.append(e)

    # CHANGED (2026-09-14, user): success IS the box criterion; `best` is the box distance
    best = np.array([e["best_box"] for e in eps])
    finite = best[np.isfinite(best)]
    k = int(sum(e["box_success"] for e in eps))
    lo, hi = wilson(k, n_episodes)
    return dict(
        checkpoint=str(ckpt), epoch=int(sd.get("epoch", -1)), weights=weights,
        act_steps=act_steps, n=n_episodes, max_steps=max_steps,
        rtc=eps[0]["rtc"] if eps else None,                 # CHANGED (2026-10-15): the execution schedule
        policy_calls_total=int(sum(e["policy_calls"] for e in eps)),
        success=k, success_rate=k / n_episodes, wilson95=[round(lo, 3), round(hi, 3)],
        best_box_median=float(np.median(finite)) if finite.size else float("nan"),
        best_box_p25=float(np.percentile(finite, 25)) if finite.size else float("nan"),
        theta_jumps_total=int(sum(e["theta_jumps"] for e in eps)),
        steps_median=float(np.median([e["steps"] for e in eps])),
        best_box=[round(float(x), 3) for x in best],
        # box criterion pos<=4px & ang<=6deg simultaneously, any step
        box_pos_tol=BOX_POS_TOL, box_ang_tol=BOX_ANG_TOL,
        box_success=int(sum(e["box_success"] for e in eps)),
        box_success_rate=float(np.mean([e["box_success"] for e in eps])),
        box_hits=[bool(e["box_success"]) for e in eps],
        pos_err_all=[round(float(e["pos_err"]), 2) for e in eps],
        ang_err_all=[round(float(e["ang_err"]), 2) for e in eps],
        reset_idx=[e.get("reset_idx", None) for e in eps],   # CHANGED (2026-08-20)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", default=["model"], choices=["model", "ema"])
    ap.add_argument("--act-steps", nargs="+", type=int, default=[4])
    ap.add_argument("--flow-steps", type=int, default=None)
    ap.add_argument("--n-episodes", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=150)
    # CHANGED (2026-09-27): no default -- the task's pretrain cfg (rl/dice/cfg/pretrain/<family>/)
    ap.add_argument("--cfg", required=True,
                    help="the task's pretrain cfg (rl/dice/cfg/pretrain/iws_pusht_{centre1,rot180tele}/...)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    # CHANGED (2026-09-27): the WM env resets from a start bank only (rl/dice/wm_wrapper.py);
    # episode i realises draw i. Default: cfg env.specific.start_bank; a sim pretrain cfg names a
    # reset set instead, so pass the bank baked from it (env.start_bank from-reset-set).
    ap.add_argument("--start-bank", default=None,
                    help="env/start_bank.py manifest.json (default: cfg env.specific.start_bank)")
    # CHANGED (2026-08-20): disable the env's early stop so the full horizon is rolled;
    # box success (any step over the episode) is unaffected.
    ap.add_argument("--no-early-stop", action="store_true")
    # CHANGED (ADDED 2026-10-15): real-time chunking (rl/dice/rtc.py). 0 = off (every chunk executed to its end).
    ap.add_argument("--rtc-exec", type=int, default=0, help="RTC: steps between queries (0 = off)")
    ap.add_argument("--rtc-blend", type=float, default=0.5, help="RTC, mode blend: weight of the NEW chunk in the overlap")
    ap.add_argument("--rtc-mode", choices=("blend", "new"), default="blend",
                    help="RTC: overlap step = blend of both chunks (blend) or the new chunk alone (new)")
    # CHANGED (ADDED 2026-11-19): policies act in increments only (rl/dice/delta_action.py). Default: the record each
    # checkpoint's BC run wrote (<run>/delta_meta.json)
    ap.add_argument("--delta-action", default=None,
                    help="the dataset's delta_meta.json (or its dir); default: <run>/delta_meta.json of each checkpoint")
    args = ap.parse_args()

    from rl.dice.delta_action import spec_of_bc_ckpt
    try:
        dspecs = [spec_of_bc_ckpt(ck, args.delta_action) for ck in args.checkpoints]
    except (ValueError, FileNotFoundError) as e:
        ap.error(str(e))
    if any(d != dspecs[0] for d in dspecs):
        ap.error("the checkpoints were trained with different increments; evaluate them separately")

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(args.cfg)

    start_bank = args.start_bank or cfg.env.specific.get("start_bank", None)
    if not start_bank:
        ap.error("the WM env needs a start bank: --start-bank <manifest.json> (bake one from the "
                 "cfg's reset set with `python -m env.start_bank from-reset-set`)")

    model = hydra.utils.instantiate(cfg.model).to(args.device)
    if args.flow_steps is not None:
        model.flow_steps = args.flow_steps

    from rl.dice.wm_wrapper import IWSPushTWMWrapper
    env = IWSPushTWMWrapper(goal=cfg.env.specific.goal, start_bank=str(start_bank),
                            device=args.device,
                            max_episode_steps=args.max_steps,
                            box_pos_tol=(0.0 if args.no_early_stop else BOX_POS_TOL),
                            box_ang_tol=(0.0 if args.no_early_stop else BOX_ANG_TOL),
                            # CHANGED (2026-08-20): policies trained on overlaid frames
                            # must be evaluated on overlaid frames (was missing here)
                            goal_overlay=bool(cfg.env.specific.get("goal_overlay", False)),
                            delta_action=dspecs[0])                              # CHANGED (ADDED 2026-11-19)
    print(f"[eval-wm] start bank: {start_bank} ({len(env._bank)} draws; episode i -> draw i)")
    print(f"[eval-wm] increment actions: {dspecs[0]}")

    results = []
    try:
        for ck in args.checkpoints:
            for w in args.weights:
                for a in args.act_steps:
                    r = evaluate(Path(ck), w, model, env, args.n_episodes, a,
                                 args.max_steps, args.device,
                                 rtc_exec=(args.rtc_exec or None), rtc_blend=args.rtc_blend, rtc_mode=args.rtc_mode)
                    results.append(r)
                    print(f"ep{r['epoch']:>6}  {w:<5} act{a}  "
                          f"succ {r['success']}/{r['n']} "
                          f"[{r['wilson95'][0]:.2f},{r['wilson95'][1]:.2f}]  "
                          f"boxdist med {r['best_box_median']:6.2f} "
                          f"p25 {r['best_box_p25']:6.2f}  "
                          f"jumps {r['theta_jumps_total']}  "
                          f"steps med {r['steps_median']:.0f}", flush=True)
    finally:
        env.close()

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
