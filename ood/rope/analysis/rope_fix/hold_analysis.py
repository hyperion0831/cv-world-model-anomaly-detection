"""hold_analysis.py (2026-12-16): the counterfactual 'the policy stops at the fire and holds still for 40 steps' (redream.py --hold 40):
per labelled fire (consensus real / false), at fire + 0, 8, ..., 40:
  S    the reward model's success head (prefix clip, as the RL reads it)  -> would 'success must hold K steps' filter the false fires?
  V    the clamp verifier V1 (trained as verifier.py, on everything labelled except the held-out run noebm_s44, seed 0)
  area 1 - rope area / its median over frames 0-4 (SAM3 'blue rope', as ood_rope rope_area)  -> does the dream stay intact while holding?
-> res/hold.json, printed table"""
import glob, json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import verifier as VF; from rm_score import prefix_idx, TASK
sys.path.insert(0, "/home/yiru/Documents/iws_dice/outputs/diagnostics/ood_rope_20261216/code"); from seg import Seg
sys.path.insert(0, "/home/yiru/Documents/interactive_world_sim"); from rl.reward.protocol import FoundationRewardClient
O = VF.O; DT = (0, 8, 16, 24, 32, 40)
K = json.load(open(O / "res/fire_label/key.json")); C = json.load(open(O / "res/fire_label/consensus.json"))
idx = {(k["src"], k["ep"]): i for i, k in K.items() if k["g"] != "CTRL"}
cl = FoundationRewardClient(os.environ.get("ROPE_RM_SOCK", "/tmp/claude-1000/rm_rope_fix.sock"), request_timeout=3600)
Xb, Yb, Cb = VF.bc_data(); R = VF.fire_data(); trn = [r for r in R if r["run"] in ("noebm_s43", "ebm_matched_lam3_s42")]
Xr = np.array([r["crops"][c] for r in trn for c in (0, 1) if not np.isnan(r["lab"][c])]); Yr = np.array([r["lab"][c] for r in trn for c in (0, 1) if not np.isnan(r["lab"][c])], np.float32)
Cr = np.array([c for r in trn for c in (0, 1) if not np.isnan(r["lab"][c])])
vm = VF.train(np.r_[Xb, Xr], np.r_[Yb, Yr], np.r_[Cb, Cr], np.r_[np.ones(len(Xb)), np.full(len(Xr), len(Xb) / len(Xr) / 2)], 0)
rope = Seg("blue rope", 3, .3, 128); rows = []
for f in sorted(glob.glob(str(O / "res/redream/*_hold40.npz"))):
    src = Path(f).name.split("_seed")[0]; z = np.load(f); F, fire, eps = z["frames"], z["fire"], z["ep"]
    for j, e in enumerate(eps):
        i = idx.get((src, int(e))); fi = int(fire[j])
        if i is None: continue
        ts = [fi + d for d in DT]; res = cl.score([(F[j][prefix_idx(t + 1)], TASK) for t in ts])
        fr = np.stack([F[j][t] for t in range(5)] + [F[j][t] for t in ts]); m, _ = rope.run(fr); a = m.reshape(len(fr), -1).sum(1); a0 = np.median(a[:5])
        vrow = [dict(id=i, src=src, ep=int(e), run="x", crops=VF.crops(F[j][t]), lab=[np.nan, np.nan], real=False) for t in ts]
        rows.append(dict(id=i, src=src, ep=int(e), c=C[i]["c"], S=[float(r["success"][-1]) for r in res], V=VF.p_success(vm, vrow).tolist(), area=(1 - a[5:] / max(a0, 1)).tolist()))
    print(src, "done", flush=True)
json.dump(rows, open(O / "res/hold.json", "w"))
print(f"\nheld still after the fire: fraction of fires with S >= 0.9 / verifier >= 0.5 / rope area loss > 0.297, at fire + {DT}")
for c in ("real", "false", "disputed"):
    r = [x for x in rows if x["c"] == c]
    if not r: continue
    S, Vv, A = (np.array([x[k] for x in r]) for k in ("S", "V", "area"))
    print(f"  {c:8s} n {len(r):3d} | S>=0.9 {np.round((S >= .9).mean(0), 2)} | V>=0.5 {np.round((Vv >= .5).mean(0), 2)} | area alarm {np.round((A > .297).mean(0), 2)}")
    print(f"  {'':8s}        S held >= 0.9 at all 6 checks: {(S >= .9).all(1).sum()}/{len(r)}")
