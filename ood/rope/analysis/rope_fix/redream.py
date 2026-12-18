"""redream.py (2026-12-16): RAW-Dream-style check of a success fire: replay the SAME start and the SAME arm commands (the eval's `reached`,
fed with step_abs, so the world model gets bit-identical inputs) with a DIFFERENT world-model noise seed, up to the fire frame + 8,
and keep the frames. A fire that rests on a rendering accident should not come back; a real seated rope should.
Env exactly as eval_rl.py (the run's env.specific, start bank eval25, reward none), one env, no lock-step batcher.
-> res/redream/<source>_seed<k>.npz frames (E, T+1, 128,128,3) uint8 (T = max fire + 8 of the selection), fire (E,), ep (E,)
usage (iws python): redream.py SOURCE_NAME [--seeds 1 2]   SOURCE_NAME as in res/fire_label/key.json (e.g. noebm_s43_step_20000_s0)"""
import argparse, json, sys, time
from pathlib import Path
REPO = Path("/home/yiru/Documents/interactive_world_sim")
for _p in (str(REPO / "external/dice-rl"), str(REPO)):
    if _p not in sys.path: sys.path.insert(0, _p)
import numpy as np, torch
from omegaconf import OmegaConf
from rl.dice import register
from rl.dice.yam_rope import paths as RP
EV = REPO / "outputs/yam_rope_rl_20261130/eval"; RL = REPO / "outputs/yam_rope_rl_20261130/rl/yam_rope_rm_incr-finetune"
RUNS = {"noebm_s43": "yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346", "noebm_s44": "yam_rope_bc2000_bcw2.5_noebm_s44_1202-140027",
        "ebm_matched_lam3_s42": "yam_rope_bc2000_bcw2.5_ebm_matched_lam3_s42_1201-025855"}
O = Path(__file__).resolve().parents[1] / "res/redream"; O.mkdir(parents=True, exist_ok=True)

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("--seeds", type=int, nargs="+", default=[1]); ap.add_argument("--extra", type=int, default=8)
ap.add_argument("--hold", type=int, default=0)   # > 0: replay up to the fire, then keep the arms where they are for this many steps (counterfactual: a policy that stops at the fire)
a = ap.parse_args()
if a.src.startswith("bc_base"):
    npz, ck = EV / f"{a.src}.npz", RL / RUNS["noebm_s43"] / "model_step_2000.pth"
else:
    run = next(k for k in RUNS if a.src.startswith(k)); step = a.src[len(run) + 1:]           # step_20000_s0
    npz, ck = EV / RUNS[run] / f"{step}.npz", RL / RUNS[run] / f"model_step_{step.split('_')[1]}.pth"
sc = json.load(open(str(npz).replace(".npz", ".score.json")))["episodes"]; d = np.load(npz); reached = d["reached"].astype(np.float64)
eps = [i for i, e in enumerate(sc) if e["first_fire"] > 0]; fire = np.array([sc[i]["first_fire"] for i in eps]); T = int(fire.max()) + (a.hold if a.hold else a.extra)
OmegaConf.register_new_resolver("eval", eval, replace=True)
cfg = torch.load(ck, map_location="cpu", weights_only=False)["config"]
spec = OmegaConf.to_container(cfg.env.specific, resolve=True)
for k in ("foundation_reward", "foundation_success", "batch_wm_cv_workers", "episode_log"): spec.pop(k, None)
spec.update(start_bank=str(RP.RL_DIR / "banks/eval25/manifest.json"), reward_source="none", episode_cap=10 ** 6, device="cuda:0", seed=0)
env = register.make_wm_env(register.ENV_ID_YAM_ROPE_WM, **spec); u = getattr(env, "unwrapped", env); core = u.core
t0 = time.time()
for s in a.seeds:
    out = O / (f"{a.src}_seed{s}.npz" if not a.hold else f"{a.src}_seed{s}_hold{a.hold}.npz")
    if out.exists(): continue
    F = np.zeros((len(eps), T + 1, 128, 128, 3), np.uint8)
    for j, i in enumerate(eps):
        env.seed(s); ob = env.reset(options={"reset_idx": i}); F[j, 0] = ob["rgb"]
        for t in range(min(T, reached.shape[1]) if not a.hold else int(fire[j]) + a.hold):
            r = reached[i, t] if not a.hold else reached[i, min(t, int(fire[j]) - 1)]          # hold: the command of the fire step, repeated
            ob, _, _, _ = env.step_abs(r * core.a_scale + core.a_offset); F[j, t + 1] = ob["rgb"]
    np.savez_compressed(out, frames=F, fire=fire, ep=np.array(eps), seed=s)
    print(f"[redream] {a.src} seed {s}: {len(eps)} episodes to t={T} ({time.time() - t0:.0f} s)", flush=True)
env.close()
