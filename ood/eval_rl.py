"""eval_rl.py CKPT --out DIR (2026-12-06): an RL checkpoint of arm B or C (model_step_N.pth) in the world model, the SAME way for both arms: SAM3 reward, the detector only watching (mode log),
cap 400, max_q_min (16 samples), one episode per start of each bank, --group (8) episodes in lock step (the training's GPU memory is next to it). --base = the frozen BC inside the checkpoint instead.
Per episode: success (SAM3 box), steps, the detector's first alarm. 'clean' = success without an alarm before it. Frames and masks are kept for looking at. ~/venvs/sam3_est python."""
import argparse, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[1]
for p in (str(REPO), str(REPO / "external/dice-rl")):
    sys.path.insert(0, p)
from omegaconf import OmegaConf

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt"); ap.add_argument("--out", required=True); ap.add_argument("--banks", default="train,test"); ap.add_argument("--n", type=int, default=20); ap.add_argument("--max-steps", type=int, default=400); ap.add_argument("--base", action="store_true"); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--group", type=int, default=8); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--gpu-gb", type=float, default=0.0, help="cap on this process's torch memory: it fails itself instead of a training next to it"); a = ap.parse_args()
    if a.gpu_gb:
        torch.cuda.set_per_process_memory_fraction(a.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    import rl.dice.agents  # noqa: F401
    from rl.dice.evaluate_residual import load_model, residual_action
    from rl.dice.wm_batch import WMBatcher, step_all
    from rl.dice.wm_wrapper import IWSPushTWMWrapper
    OmegaConf.register_new_resolver("eval", eval, replace=True); BANKS = {"train": "repro_assets/reset_sets/ours_medium_up11_bank/manifest.json", "test": str(REPO / "outputs/real_up11_bc20_20261206/banks/ours_medium_up11_test/manifest.json")}
    model, step = load_model(Path(a.ckpt), "cuda:0"); cfg = torch.load(a.ckpt, map_location="cpu", weights_only=False)["config"]; spec = OmegaConf.to_container(cfg.env.specific, resolve=False)
    for k in ("batch_wm_cv_workers", "ood"):
        spec.pop(k, None)
    spec.update(episode_cap=a.max_steps, start_bank=None); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); tag = f"step_{step}" + ("_base" if a.base else "")
    for b in a.banks.split(","):
        torch.manual_seed(a.seed); np.random.seed(a.seed); ep = [dict(start=i, success=False, steps=0, alarm=None, frames=[], masks=[]) for i in range(a.n)]
        ng = min(a.group, a.n); envs = [IWSPushTWMWrapper(**dict(spec, start_bank=BANKS[b]), ood=dict(mode="log"), device="cuda:0") for _ in range(ng)]; run = WMBatcher(envs[0].batch_runners(cv_workers=a.workers)); pool = ThreadPoolExecutor(ng)
        for i, e in enumerate(envs):
            e._wm_batcher, e._wm_slot = run, i
        for g0 in range(0, a.n, ng):                      # live = starts; start i runs in env i - g0
            live = list(range(g0, min(g0 + ng, a.n))); obs = {i: envs[i - g0].reset(options={"reset_idx": i}) for i in live}
            while live:
                o = {k: np.stack([obs[i][k] for i in live]) for k in ("state", "rgb")}; act = residual_action(model, o, "base" if a.base else "max_q_min", 4, step, 16, "cuda:0"); rows = dict(zip(live, act))
                for j in range(4):
                    if not live:
                        break
                    for i, (ob, r, done, info) in zip(list(live), step_all(pool, run, [envs[i - g0] for i in live], [rows[i][j] for i in live])):
                        e = ep[i]; obs[i] = ob; e["steps"] += 1; m = envs[i - g0]._ood; f, k = m.last[-1]; e["frames"].append(f); e["masks"].append(np.packbits(k, axis=-1)); e["alarm"] = m.alarm
                        if done:
                            e["success"] = bool(info["success"]); e["ens"] = [round(v, 2) for v in m.s["ENS"]]; e["rigid"] = [round(v, 4) for v in m.s["RIGID"]]; live.remove(i)
        ok = [e for e in ep if e["success"]]; clean = [e for e in ok if e["alarm"] is None]; q = dict(step=step, bank=b, ckpt=a.ckpt, n=a.n, success=len(ok), clean=len(clean), fast_wins_lt60=sum(e["steps"] < 60 for e in ok), alarmed=sum(e["alarm"] is not None for e in ep), win_steps_median=float(np.median([e["steps"] for e in ok])) if ok else None)
        np.savez_compressed(out / f"{tag}_{b}.npz", **{f"f{i}": np.stack(e.pop("frames")) for i, e in enumerate(ep)}, **{f"m{i}": np.stack(e.pop("masks")) for i, e in enumerate(ep)}); (out / f"{tag}_{b}.json").write_text(json.dumps(dict(q, episodes=ep))); print("[eval]", json.dumps(q), flush=True); pool.shutdown()
        with open(out / "curve.jsonl", "a") as f:
            f.write(json.dumps(dict(q, base=a.base)) + "\n")
        print(f"[gpu] peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GB", flush=True); [e.close() for e in envs]
