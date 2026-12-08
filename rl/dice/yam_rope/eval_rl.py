#!/usr/bin/env python
"""eval_rl.py (2026-11-30; user: "…进行dice-rl。然后本地eval") -- a rope RL checkpoint (or, --strategy base, the frozen BC inside it)
rolled out in the rope world model on the 25 evaluation starts ($ROPE_RL_DIR/banks/eval25, bake_banks.py: the 20 demo starts = the RL's training starts, start_id
0-19, + 5 starts no demo used, u0-u4 = start_id 20-24), 1 episode per start per seed, run to the cap (200, never ended early: the success
head is read afterwards by score.py, so a policy that seats the rope and then pulls it out again is seen).
The env is the run's own (rl/dice/yam_rope_wm_wrapper.py with the checkpoint's env.specific: world model, increments) with start_bank =
eval25, reward_source = none; --wm_ckpt / --run_cfg replace the checkpoint's own paths (a run trained on another machine). Policy = rl/dice/evaluate_residual.residual_action (max_q_min 16 samples, the run's exploration choice; base
= the BC). B envs in lock step (rl/dice/wm_rollout.LockstepRunner). Seeds: env seed (wm noise) = seed, torch per batch (seed*1000 + first).
Saved: frames (N, cap+1, 128, 128, 3) -- frame 0 = the reset frame --, reached (N, cap, 6) raw, start ids / names / sets, meta.
usage (iws python): eval_rl.py --ckpt C --out X.npz [--strategy max_q_min|base] [--seed 0] [--bank M] [--wm_ckpt W --run_cfg R]"""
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
from rl.dice.yam_rope import paths as RP  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--strategy", default="max_q_min"); ap.add_argument("--num-samples", type=int, default=16)
ap.add_argument("--batch", type=int, default=5); ap.add_argument("--cap", type=int, default=200); ap.add_argument("--n", type=int, default=25)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--device", default="cuda:0")
ap.add_argument("--bank", default=str(RP.RL_DIR / "banks/eval25/manifest.json"))
ap.add_argument("--wm_ckpt", default=None); ap.add_argument("--run_cfg", default=None)
a = ap.parse_args()
BANK = a.bank
t0 = time.time()
OmegaConf.register_new_resolver("eval", eval, replace=True)
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
cfg, step = ck["config"], int(ck.get("step", -1)); del ck
assert str(cfg.env.name) == register.ENV_ID_YAM_ROPE_WM, cfg.env.name
act_steps = int(cfg.act_steps)
model, _ = load_model(Path(a.ckpt), a.device); model.eval()
spec = OmegaConf.to_container(cfg.env.specific, resolve=True)
for k in ("foundation_reward", "foundation_success", "batch_wm_cv_workers", "episode_log"):
    spec.pop(k, None)
spec.update(start_bank=BANK, reward_source="none", episode_cap=10 ** 6, device=a.device, seed=a.seed)
spec.update({k: v for k, v in (("wm_ckpt", a.wm_ckpt), ("run_cfg", a.run_cfg)) if v})
nb = int(a.batch)
envs = [register.make_wm_env(register.ENV_ID_YAM_ROPE_WM, **spec) for _ in range(nb)]
N, T = min(int(a.n), envs[0].n_starts), int(a.cap)
bank = envs[0]._bank
print(f"[eval_rl] {Path(a.ckpt).name} (step {step}, {a.strategy}, seed {a.seed}): {N} starts, batch {nb}, cap {T}", flush=True)
frames = np.zeros((N, T + 1, 128, 128, 3), np.uint8); reached = np.zeros((N, T, 6), np.float32)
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
                                         num_samples=a.num_samples, bank=BANK, wall_s=round(time.time() - t0, 1))))
print(f"[eval_rl] saved {out} ({time.time() - t0:.0f} s)", flush=True)
