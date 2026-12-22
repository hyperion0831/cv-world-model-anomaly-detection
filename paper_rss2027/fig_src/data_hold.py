"""data_hold.py (2026-12-21): the hold-still example and the verifier's crops.  iws python, CPU.  Which example: a rule, not a pick -- among the success fires of noebm_s43 step 20000 (eval seed 0) that both blind Opus labellers call
real (rope in both clamps), that carry NO alarm up to the fire, and that the policy undoes within 40 steps (verifier < 0.5), the one with the (lower) median time of that drop.  (The old figure used episode 21, whose first alarm, t = 28, comes before its fire, t = 40.)"""
import json
from pathlib import Path
import numpy as np, torch
R = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/rope_fix_20261216"); OUT = Path(__file__).resolve().parent / "data"; EV = Path("/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval/yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346")
V = torch.jit.load(str(R / "res/rl_fix/verifier_v2.ts"), map_location="cpu").eval(); pv = lambda x: V(torch.from_numpy(np.ascontiguousarray(x))).detach().numpy()
K, C = json.load(open(R / "res/fire_label/key.json")), json.load(open(R / "res/fire_label/consensus.json")); lab = {v["ep"]: C[k]["c"] for k, v in K.items() if v["src"] == "noebm_s43_step_20000_s0"}
H = np.load(R / "res/redream/noebm_s43_step_20000_s0_seed0_hold40.npz"); F = np.load(EV / "step_20000_s0.npz")["frames"]; first = np.load(R / "res/det/noebm_s43_step20000_s0.npz")["first"]; q = np.arange(0, 41, 4); rows = []
for j, (e, f) in enumerate(zip(H["ep"], H["fire"])):
    e, f = int(e), int(f)
    if lab.get(e) != "real" or (0 <= first[e] <= f): continue
    p, h = pv(F[e, f + q])[:, 2], pv(H["frames"][j, f + q])[:, 2]; lo = np.nonzero(p < .5)[0]; rows.append((int(q[lo[0]]) if len(lo) else 99, e, j, f, int(first[e]), p, h))
rows.sort(key=lambda r: (r[0], r[1])); [print("drop at +", r[0], "ep", r[1], "fire", r[3], "alarm", r[4], "policy", r[5].round(2), "held", r[6].round(2)) for r in rows]
undone = [r for r in rows if r[0] <= 40]; dr, e, j, f, al, _, _ = undone[(len(undone) - 1) // 2]; DT = np.array([0, 8, 16, 24, 32, 40]); mov, hold = F[e, f + DT], H["frames"][j, f + DT]
print("->", e, "fire", f, "alarm", al, pv(mov)[:, 2].round(2), pv(hold)[:, 2].round(2))
crop = lambda x: [np.pad(x, ((16, 16), (16, 16), (0, 0)), mode="edge")[55:87, 53:85], np.pad(x, ((16, 16), (16, 16), (0, 0)), mode="edge")[65:97, 83:115]]          # the two crops the verifier reads
false = [(v["ep"], v["t"]) for k, v in K.items() if v["src"] == "noebm_s43_step_20000_s0" and C[k]["c"] == "false"]; fe, ft = false[0]; pf = pv(F[fe, [ft]])[0]
np.savez_compressed(OUT / "hold.npz", move=mov, hold=hold, p_move=pv(mov), p_hold=pv(hold), dt=DT, crops_real=np.stack(crop(F[e, f])), p_real=pv(F[e, [f]])[0], crops_false=np.stack(crop(F[fe, ft])), p_false=pf, frame_real=F[e, f], frame_false=F[fe, ft])
json.dump(dict(ep=e, fire=f, alarm=al, n_candidates=len(rows), n_undone=len(undone), drop=dr, false_ep=fe, false_t=ft, false_labels=[C[k]["L1"] + "/" + C[k]["L2"] for k, v in K.items() if v["src"] == "noebm_s43_step_20000_s0" and v["ep"] == fe]), open(OUT / "hold.json", "w")); print("false fire", fe, ft, pf.round(2))
