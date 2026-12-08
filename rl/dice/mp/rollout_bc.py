#!/usr/bin/env python
"""rollout_bc.py -- the
move_pillbottle_pad BC rolled out closed-loop IN THE WORLD MODEL from the 25 BC starts (bank.npz of sim/move_pillbottle_pad/bake_bank.py: 9 real RoboTwin
frames each), then judged by the mp Robometer LoRA exactly as an RL episode would be (rl/reward/tracker: a query every 4 steps, 8 frames
over the prefix, success head >= 0.90 = success; prompt = the LoRA's training prompt). = rl/dice/yam_rope/rollout_bc.py with the mp model:
every 4 steps one BC chunk (4 x [dx dy dz g]); each step's increment is added to the pose of that step (delta_meta.json), x y z clipped to the
world model's training range, the gripper to [0, 1]; the dream / decode seeded per step. All 25 starts in one batch.
usage (iws python): rollout_bc.py --ckpt BC_STATE --wm_ckpt C --wm_cfg Y --bank DIR --out OUT.npz [--cap 300 --seed 0]
-> OUT.npz (frames, poses) + OUT.score.json (per start: first_fire, head / progress at the end; fired counts train / held-out)"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[3]
for p in (str(REPO / "external/dice-rl"), str(REPO)):
    sys.path.insert(0, p)
from rl.dice import delta_action as DA                    # noqa: E402
from rl.reward.tracker import build_tracker               # noqa: E402
from env.wm_core import WMSpec, WorldModelCore            # noqa: E402
TASK = "Use one arm to pick the pillbottle and place it onto the pad."     # the mp LoRA's training prompt (data.py TASKS["mp"])


def main():
    ap = argparse.ArgumentParser()
    for k in ("--ckpt", "--wm_ckpt", "--wm_cfg", "--bank", "--out", "--sock"):
        ap.add_argument(k, required=True)
    ap.add_argument("--cap", type=int, default=300); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threshold", type=float, default=0.9)
    a = ap.parse_args(); dev = "cuda:0"; out = Path(a.out)
    run = Path(a.ckpt).resolve().parent.parent
    from omegaconf import OmegaConf
    import hydra
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(run / ".hydra/config.yaml")
    policy = hydra.utils.instantiate(cfg.model).to(dev)
    policy.load_state_dict(torch.load(a.ckpt, map_location=dev, weights_only=False)["model"]); policy.eval()
    spec = DA.load_spec(run / "delta_meta.json")
    core = WorldModelCore.get(WMSpec.robotwin(a.wm_ckpt, a.wm_cfg, True), dev)
    W = core.n_tokens - 1; sc, of = core.a_scale.astype(np.float64), core.a_offset.astype(np.float64)
    lo, hi = core.a_min.copy(), core.a_max.copy(); lo[3], hi[3] = 0.0, 1.0
    bank = np.load(Path(a.bank) / "bank.npz"); info = json.load(open(Path(a.bank) / "bank.json"))["starts"]
    f9, a9 = bank["frames"], bank["act"].astype(np.float64); N = len(f9); assert f9.shape[1] == W
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    z = torch.stack([core.encode(f) for f in f9]); acts = torch.from_numpy(a9).float().to(dev)
    pose = a9[:, -1].copy(); frame = f9[:, -1].copy(); F, P = [frame.copy()], [pose.copy()]; t0 = time.time(); chunk = None
    for t in range(a.cap):
        if t % 4 == 0:
            with torch.no_grad():
                cond = dict(state=torch.from_numpy((pose * sc + of).astype(np.float32))[:, None].to(dev),
                            rgb=torch.from_numpy(np.ascontiguousarray(frame)).float().to(dev)[:, None].permute(0, 1, 4, 2, 3))
                torch.manual_seed(a.seed * 100_003 + t)
                chunk = policy(cond=cond).trajectories[:, :4].cpu().numpy()
        target = (spec.to_abs(chunk[:, t % 4], pose * sc + of) - of) / sc
        pose = np.clip(target, lo, hi)
        with torch.no_grad():
            a_new = torch.from_numpy(pose).float().to(dev)
            A = core.model.normalizer["action"].normalize(torch.cat([acts[:, -W:], a_new[:, None]], 1))
            zn = torch.cat([core.dynamics(z[b:b + 13, -W:], A[b:b + 13], seed=a.seed * 1_000_003 + t * 31 + b)[:, -1] for b in range(0, N, 13)])
            img = torch.cat([core.decode_batch_t(zn[b:b + 13], seed=a.seed * 1_000_003 + t * 31 + b) for b in range(0, N, 13)])
            frame = (img.permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
        z = torch.cat([z[:, 1:], zn[:, None]], 1); acts = torch.cat([acts[:, 1:], a_new[:, None]], 1)
        F.append(frame.copy()); P.append(pose.copy())
    F = np.stack(F, 1); P = np.stack(P, 1); wall = time.time() - t0
    np.savez_compressed(out, frames=F, poses=P, starts=np.array([r["start"] for r in info]), split=np.array([r["split"] for r in info]),
                        meta=json.dumps(dict(ckpt=str(a.ckpt), wm_ckpt=a.wm_ckpt, cap=a.cap, seed=a.seed, wall_s=round(wall, 1))))
    FR = dict(socket=a.sock, task=TASK, query_every=4, window=8, success_bonus=0, success_threshold=a.threshold, reward_form="level", request_timeout=3600)
    rm = build_tracker("foundation", FR, allowed=("foundation",)); eps = []
    for i in range(N):
        rm.reset(F[i, 0]); fire = -1; T = F.shape[1] - 1
        for t in range(1, T + 1):
            _, inf = rm.step(F[i, t], done=(t == T))
            if inf["fr_queried"] and rm.rm_success and fire < 0:
                fire = t
        eps.append(dict(start=int(info[i]["start"]), split=info[i]["split"], first_fire=fire, P_end=round(rm.progress, 3),
                        S_end=round(rm.success_prob, 3), head_end=bool(rm.rm_success), closed_steps=int((P[i, 1:, 3] < 0.5).sum())))
    summ = {}
    for s in ("train", "heldout", "all"):
        e = [x for x in eps if s == "all" or x["split"] == s]; ff = [x["first_fire"] for x in e if x["first_fire"] > 0]
        summ[s] = dict(n=len(e), fired=len(ff), head_end=sum(x["head_end"] for x in e), first_fire_median=float(np.median(ff)) if ff else None)
    json.dump(dict(reward=FR, summary=summ, episodes=eps, wall_s=wall), open(str(out).replace(".npz", ".score.json"), "w"), indent=1)
    print(f"[iws] {Path(a.ckpt).name} ({run.name}): " + " | ".join(f"{s} fired {v['fired']}/{v['n']} head@end {v['head_end']} med {v['first_fire_median']}" for s, v in summ.items())
          + f" | rollout {wall:.0f} s", flush=True)


if __name__ == "__main__":
    main()
