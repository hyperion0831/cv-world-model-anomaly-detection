#!/usr/bin/env python
"""eval_rl.py -- = rl/dice/yam_rope/eval_rl.py for the mp RL (mp-wm-v0, cap 300, start_bank = eval25: the 20 RL starts + the 5 held-out
ones), then scored in the same script with the mp Robometer LoRA exactly as the RL reads it (rl/reward/tracker, the task file's settings,
success head >= 0.90; first_fire = where an RL episode would end; head / progress at the end of the 300 steps).
usage (iws python): eval_rl.py --ckpt C --out X.npz [--bank M --socket S --seed 0 --ctrl cfg|off|JSON] -> X.npz (frames, reached) + X.score.json"""
import argparse, json, time
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
for _p in (str(REPO / "external/dice-rl"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np
import torch
from omegaconf import OmegaConf  # noqa: E402
from rl.dice import register  # noqa: E402
from rl.dice.evaluate_residual import load_model, residual_action  # noqa: E402
from rl.dice.wm_rollout import LockstepRunner  # noqa: E402
from rl.dice.mp import paths as MPP  # noqa: E402
from rl.reward.tracker import build_tracker  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--strategy", default="max_q_min"); ap.add_argument("--num-samples", type=int, default=16)
ap.add_argument("--batch", type=int, default=5); ap.add_argument("--cap", type=int, default=300); ap.add_argument("--n", type=int, default=25)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--bank", default=str(MPP.RL_DIR / "banks/eval25/manifest.json")); ap.add_argument("--socket", default=MPP.RM_SOCK)
ap.add_argument("--wm_ckpt", default=None); ap.add_argument("--run_cfg", default=None)
# CHANGED (12-03): --ctrl cfg (default: what the checkpoint's config says) | off | a JSON mapping for env.specific.local_ctrl
ap.add_argument("--ctrl", default="cfg")
a = ap.parse_args()
BANK = a.bank
t0 = time.time()
OmegaConf.register_new_resolver("eval", eval, replace=True)
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
cfg, step = ck["config"], int(ck.get("step", -1)); del ck
assert str(cfg.env.name) == register.ENV_ID_MP_WM, cfg.env.name
act_steps = int(cfg.act_steps)
model, _ = load_model(Path(a.ckpt), a.device); model.eval()
spec = OmegaConf.to_container(cfg.env.specific, resolve=True)
for k in ("foundation_reward", "foundation_success", "batch_wm_cv_workers", "episode_log"):
    spec.pop(k, None)
spec.update(start_bank=BANK, reward_source="none", episode_cap=10 ** 6, device=a.device, seed=a.seed)
spec.update({k: v for k, v in (("wm_ckpt", a.wm_ckpt), ("run_cfg", a.run_cfg)) if v})
if a.ctrl == "off":                                   # CHANGED (12-03)
    spec["local_ctrl"] = None
elif a.ctrl != "cfg":
    spec["local_ctrl"] = json.loads(a.ctrl)
CTRL = spec.get("local_ctrl")
nb = int(a.batch)
envs = [register.make_wm_env(register.ENV_ID_MP_WM, **spec) for _ in range(nb)]
N, T = min(int(a.n), envs[0].n_starts), int(a.cap)
bank = envs[0]._bank
print(f"[eval_rl] {Path(a.ckpt).name} (step {step}, {a.strategy}, seed {a.seed}): {N} starts, batch {nb}, cap {T}, local_ctrl {CTRL}", flush=True)
frames = np.zeros((N, T + 1, 128, 128, 3), np.uint8); reached = np.zeros((N, T, 4), np.float32)
try:
    for i0 in range(0, N, nb):
        ks = list(range(i0, min(N, i0 + nb))); B = len(ks)
        for e in envs:
            e.seed(a.seed)
        with LockstepRunner(envs[:B]) as run:
            obs = run.reset([{"reset_idx": k} for k in ks])
            torch.manual_seed(a.seed * 1000 + ks[0])
            for j, k in enumerate(ks):
                frames[k, 0] = obs[j]["rgb"]
            t = 0
            while t < T:
                o = {"state": np.stack([x["state"] for x in obs]), "rgb": np.stack([x["rgb"] for x in obs])}
                chunk = residual_action(model, o, a.strategy, act_steps, step, a.num_samples, a.device)
                for jj in range(chunk.shape[1]):
                    if t >= T:
                        break
                    res = run.step(chunk[:, jj]); t += 1
                    for j, (ob, _r, _d, _i) in enumerate(res):      # done is ignored: run to the cap
                        obs[j] = ob; frames[ks[j], t] = ob["rgb"]; reached[ks[j], t - 1] = envs[j].pose_raw()
        print(f"[eval_rl]   starts {ks[0]}..{ks[-1]} ({time.time() - t0:.0f} s)", flush=True)
finally:
    for e in envs:
        e.close()
draws = bank.draws[:N]
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out, frames=frames, reached=reached, start_id=np.asarray([d["start_id"] for d in draws]),
                    start_name=np.asarray([d["name"] for d in draws]), start_set=np.asarray([d["set"] for d in draws]),
                    meta=json.dumps(dict(ckpt=str(a.ckpt), step=step, cap=T, batch=nb, seed=a.seed, strategy=a.strategy,
                                         num_samples=a.num_samples, bank=BANK, local_ctrl=CTRL, wall_s=round(time.time() - t0, 1))))
print(f"[eval_rl] saved {out} ({time.time() - t0:.0f} s)", flush=True)

# ---- the mp Robometer LoRA, as the RL reads it
FR = MPP.reward_cfg(a.socket)
rm = build_tracker("foundation", FR, allowed=("foundation",)); eps = []
for i in range(N):
    rm.reset(frames[i, 0]); fire = -1
    for t in range(1, T + 1):
        _, inf = rm.step(frames[i, t], done=(t == T))
        if inf["fr_queried"] and rm.rm_success and fire < 0:
            fire = t
    eps.append(dict(name=str(draws[i]["name"]), set=str(draws[i]["set"]), first_fire=fire, P_end=round(rm.progress, 3), S_end=round(rm.success_prob, 3),
                    head_end=bool(rm.rm_success)))
summ = {}
for s in ("train", "heldout", "all"):
    e = [x for x in eps if s == "all" or x["set"] == s]; ff = [x["first_fire"] for x in e if x["first_fire"] > 0]
    summ[s] = dict(n=len(e), fired=len(ff), head_end=sum(x["head_end"] for x in e), first_fire_median=float(np.median(ff)) if ff else None,
                   first_fire_mean=float(np.mean(ff)) if ff else None)
out.with_suffix(".score.json").write_text(json.dumps(dict(reward=FR, summary=summ, episodes=eps), indent=1) + "\n")
print(f"[score] step {step} seed {a.seed}: " + " | ".join(f"{s} fired {v['fired']}/{v['n']} head@end {v['head_end']} med {v['first_fire_median']}" for s, v in summ.items()), flush=True)
