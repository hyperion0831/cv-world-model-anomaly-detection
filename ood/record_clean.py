"""record_clean.py (2026-12-06): roll a saved real-PushT RL checkpoint in its own world-model env and keep the CLEAN frames (no goal outline).
Same loop as interactive_world_sim/outputs/11-22/real_pusht_noebm_test15_iws/code/record_test15.py (evaluate_residual.eval_wm). Evaluation only.
  cd <code tree>; PYTHONPATH=<code tree>:... python ood/record_clean.py --ckpt X.pth --bank manifest.json --n 30 --out rolls.npz"""
import argparse, json
from pathlib import Path
import numpy as np, torch

ap = argparse.ArgumentParser()
for k in ("ckpt", "bank", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--n", type=int, default=30); ap.add_argument("--cap", type=int, default=400); a = ap.parse_args()
from rl.dice import register
from rl.dice.evaluate_residual import _wm_env_id, _wm_env_spec, eval_wm, load_model
from rl.dice.evaluate_wm import BOX_ANG_TOL, BOX_POS_TOL


class Rec:
    def __init__(self, env):
        self._env, self.eps, self.act = env, [], []; env.unwrapped.keep_clean_rgb = True

    def __getattr__(self, k):
        return getattr(self._env, k)

    def _grab(self):
        return np.array(self._env.unwrapped._rgb_clean, np.uint8)

    def _a(self):                                      # the pose the world model consumed for this frame, raw (m): data/v2's `action` units
        c = self._env.unwrapped.core; return (self._env.unwrapped._ah[-1].detach().cpu().numpy().astype(np.float64) - c.a_offset) / c.a_scale

    def reset(self, **kw):
        o = self._env.reset(**kw); self.eps.append([self._grab()]); self.act.append([self._a()]); return o

    def step(self, x):
        r = self._env.step(x); self.eps[-1].append(self._grab()); self.act[-1].append(self._a()); return r


cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["config"]; eid = _wm_env_id(cfg); spec = _wm_env_spec(cfg, eid, a.bank)
spec.update(episode_cap=a.cap, device="cuda:0", box_pos_tol=BOX_POS_TOL, box_ang_tol=BOX_ANG_TOL)
env = Rec(register.make_wm_env(eid, **spec)); model, step = load_model(a.ckpt, "cuda:0")
res = eval_wm(model, step, "max_q_min", a.n, 4, a.cap, 16, "cuda:0", env)
meta = [dict(i=i, steps=int(r["steps"]), ok=bool(r["box_success"]), hit=int(r["box_hit_at"])) for i, r in enumerate(res)]
np.savez_compressed(a.out, **{f"f{i}": np.stack(e) for i, e in enumerate(env.eps)}, **{f"a{i}": np.stack(x) for i, x in enumerate(env.act)}); Path(a.out).with_suffix(".json").write_text(json.dumps(dict(ckpt=a.ckpt, bank=a.bank, episodes=meta)))
print("success", sum(m["ok"] for m in meta), "/", a.n, "hits", [m["hit"] for m in meta])
