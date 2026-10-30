#!/usr/bin/env python
"""Closed-loop MPPI inside the IWS PushT world model ("dream"), started from a real episode.

    python scripts/run_mppi.py --ckpt interactive_world_sim/outputs/pusht_cam1/checkpoints/best.ckpt \
        --hdf5 interactive_world_sim/data/mini/pusht/val/episode_0.hdf5 --frame 9 --goal 64 59 25 --out outputs/mppi/ep0

Every control step MPPI rolls N candidate action sequences through the world model, decodes the last frame of
each, reads the T pose with mppi/pose.py and scores it against --goal (cx, cy in 128-px image coordinates,
theta in degrees; `python mppi/pose.py EPISODE.hdf5 FRAME` prints the pose of any real frame). The first action
of the plan is then executed in the world model, the 10-frame context rolls forward, and the new frame is read
again. The world model is the only dynamics here: a "success" is what its own dream shows.
Writes trajectory.mp4 (goal outline in green) and summary.json to --out.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from mppi import pose  # noqa: E402  (numpy/cv2/scipy only: spawned CV workers re-import this file)


def parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", required=True, help="<run>/checkpoints/best.ckpt, next to <run>/.hydra/config.yaml")
    p.add_argument("--hdf5", required=True, help="real PushT episode that supplies the 10-frame context")
    p.add_argument("--frame", type=int, default=9, help="last context frame, >= 9")
    p.add_argument("--goal", type=float, nargs=3, required=True, metavar=("CX", "CY", "THETA_DEG"))
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=50, help="control steps (one world-model step each)")
    p.add_argument("--n_sample", type=int, default=30)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--knots", type=int, default=3, help="spline knots, 2 <= knots < horizon")
    p.add_argument("--iters", type=int, default=30, help="MPPI iterations per control step")
    p.add_argument("--sigma", type=float, default=0.05, help="action noise (normalised units)")
    p.add_argument("--beta", type=float, default=0.7, help="AR(1) smoothing of the noise along the knots")
    p.add_argument("--reward_weight", type=float, default=200.0, help="softmax sharpness")
    p.add_argument("--delta_lim", type=float, default=0.05, help="knot increment limit per time step (normalised units); spline actions are only clamped to [-1,1]")
    p.add_argument("--cv_workers", type=int, default=8, help="processes reading the T pose (0 = sequential)")
    p.add_argument("--chunk", type=int, default=0, help="max candidates per world-model / decoder call (0 = all)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--upstream-root", help="existing IWS checkout; defaults to this repo's interactive_world_sim directory or installed package")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if not 2 <= a.knots < a.horizon:
        p.error("need 2 <= --knots < --horizon")
    if min(a.steps, a.n_sample, a.iters) < 1 or min(a.chunk, a.cv_workers) < 0:
        p.error("steps, n_sample and iters must be positive; chunk and cv_workers must be nonnegative")
    if a.frame < 9:
        p.error("--frame must be >= 9 for the ten-frame context")
    return a


def episode(wm, z_hist, a_hist, goal, a, out, pool):
    """Plan and execute a.steps world-model steps from the context (z_hist, a_hist); write the video and summary."""
    import torch
    from mppi.planner import MPPI

    gx, gy, gt = goal

    def evaluate(acts):                                         # (N, H, A) -> (N,) rewards
        z = wm.rollout(z_hist, a_hist, acts, a.chunk)           # latent after the last step, per candidate
        return torch.from_numpy(pose.reward(pose.label_batch(wm.decode_u8(z, a.chunk), pool), goal))

    planner = MPPI(evaluate, wm.device, A=a_hist.shape[1], N=a.n_sample, H=a.horizon, K=a.knots, n_iter=a.iters,
                   sigma=a.sigma, beta=a.beta, reward_weight=a.reward_weight, fail_reward=pose.FAIL_REWARD,
                   delta_lim=a.delta_lim, seed=a.seed)

    def read(t, frame, act=None, plan_s=0.0):                   # CV read + reward of one frame -> log entry
        p = pose.label(frame)
        pos_err = math.hypot(p.cx - gx, p.cy - gy) if p.ok else None
        ang_err = abs((p.theta - gt + 180.0) % 360.0 - 180.0) if p.ok else None
        e = dict(t=t, ok=p.ok, cx=p.cx if p.ok else None, cy=p.cy if p.ok else None, theta=p.theta if p.ok else None,
                 pos_err=pos_err, ang_err=ang_err, reward=float(pose.reward([p], goal)[0]),
                 box_success=bool(p.ok and pos_err <= 4.0 and ang_err <= 6.0), plan_s=round(plan_s, 2),
                 action=None if act is None else [round(float(v), 4) for v in act])
        print(f"t={t:03d}  r={e['reward']:+.4f}  " + (f"pose=({p.cx:.1f}, {p.cy:.1f}, {p.theta:.1f})  err={pos_err:.1f}px "
              f"{ang_err:.1f}deg" if p.ok else "T not found") + f"  plan={plan_s:.1f}s", flush=True)
        return e

    frame = wm.decode_u8(z_hist[-1:])[0]
    frames, log = [frame], [read(0, frame)]
    mean = a_hist[-1].clamp(-1, 1).expand(a.knots, -1).clone()  # warm start: hold the current pusher position
    for t in range(1, a.steps + 1):
        t0 = time.time()
        acts, mean = planner.plan(a_hist[-1].clamp(-1, 1), mean)
        plan_s = time.time() - t0
        act = acts[0].to(wm.device)
        z = wm.rollout(z_hist, a_hist, act[None, None])[0]      # execute one step in the dream
        z_hist = torch.cat([z_hist[1:], z[None]])               # the context window rolls forward
        a_hist = torch.cat([a_hist[1:], act[None]])             # achieved = commanded in the dream
        frame = wm.decode_u8(z[None])[0]
        frames.append(frame)
        log.append(read(t, frame, act.tolist(), plan_s))
        mean = torch.cat([mean[1:], mean[-1:]])                 # shift the warm start by one knot

    vw = cv2.VideoWriter(str(out / "trajectory.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 8, (4 * pose.RES, 4 * pose.RES))
    if not vw.isOpened():
        raise RuntimeError(f"Could not open video writer: {out / 'trajectory.mp4'}")
    for f in frames:
        big = cv2.resize(f, (4 * pose.RES, 4 * pose.RES), interpolation=cv2.INTER_NEAREST)
        pose.draw_T(big, gx, gy, gt, (0, 255, 0), scale=4)
        vw.write(cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
    vw.release()
    hit = next((e["t"] for e in log if e["box_success"]), None)
    summary = dict(args=vars(a), world_model_settings=wm.settings, goal=dict(cx=gx, cy=gy, theta=gt), first_box_success_step=hit,
                   final=log[-1], n_cv_failures=sum(not e["ok"] for e in log), per_step=log)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    fin = log[-1]
    print(f"\nfirst step within 4 px and 6 deg of the goal: {hit}   final error: "
          + (f"{fin['pos_err']:.1f} px, {fin['ang_err']:.1f} deg" if fin["ok"] else "T not found")
          + f"   CV failures: {summary['n_cv_failures']}")


def main():
    a = parse()
    import torch
    from mppi.wm import WM

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    pool = pose.make_pool(a.cv_workers) if a.cv_workers > 0 else None
    try:
        wm = WM(a.ckpt, a.device, a.upstream_root)
        z_hist, a_hist = wm.window(a.hdf5, a.frame)
        if a_hist.abs().max() > 1.1:
            raise SystemExit(f"context actions leave the [-1, 1] cube ({a_hist.abs().max():.2f}): wrong checkpoint for this data?")
        episode(wm, z_hist, a_hist, tuple(a.goal), a, out, pool)
    finally:
        if pool is not None:
            pool.close()
            pool.join()


if __name__ == "__main__":
    main()
