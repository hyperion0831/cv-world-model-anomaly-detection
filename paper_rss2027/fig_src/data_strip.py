"""data_strip.py (2026-12-22): Fig. strip, start chosen by a rule that covers the whole outcome.  Among the 25 starts at 20k steps, those on which every policy has its majority outcome: unconstrained = an alarm; V = no alarm, last frame NOT
seated for both labellers (M1, M2); VHD = no alarm, last frame seated for both.  Of these, the one with the median unconstrained alarm time.  Verifier v_t (deployed module) per shown frame.  iws python."""
import json
from pathlib import Path
import numpy as np, torch
R = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/rope_fix_20261216"); IW = Path("/home/yiru/Documents/interactive_world_sim/outputs"); O = Path(__file__).resolve().parent / "data"
RUN = {"unconstrained": ("noebm_s43", IW / "yam_rope_rl_20261130/eval/yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346"), "V": ("fixV", IW / "yam_rope_fix_20261216/eval/yam_rope_bc2000_bcw2.5_noebm_fixV_s43_1216-221828"),
       "VHD": ("fixVHD", IW / "yam_rope_fix_20261216/eval/yam_rope_bc2000_bcw2.5_noebm_fixVHD_s43_1216-221658")}
K = json.load(open(R / "res/fix_label/key.json")); L = [json.load(open(R / f"res/fix_label/labels_{m}.json")) for m in ("M1", "M2")]
seat = lambda x: x["L"] == "I" and x["R"] == "I"; out_ = lambda x: x["L"] in "OB" or x["R"] in "OB"; end = {}
for k, v in K.items():
    if v["g"] == "END" and "20000" in v["src"]: a, b = L[0][k], L[1][k]; end[(v["src"].split("_step")[0], v["ep"])] = "seated" if seat(a) and seat(b) else "not" if out_(a) and out_(b) else "other"
A = {n: np.load(R / f"res/det/{r}_step20000_s0.npz")["first"] for n, (r, _) in RUN.items()}; f = {n: [e["first_fire"] for e in json.load(open(p / "step_20000_s0.score.json"))["episodes"]] for n, (_, p) in RUN.items()}
ok = [i for i in range(25) if A["unconstrained"][i] >= 0 and A["V"][i] < 0 and A["VHD"][i] < 0 and end.get(("fixV", i)) == "not" and end.get(("fixVHD", i)) == "seated"]; ok.sort(key=lambda i: A["unconstrained"][i]); i = ok[len(ok) // 2]
T = [50, 100, 175, 200]; Ver = torch.jit.load(str(R / "res/rl_fix/verifier_v2.ts"), map_location="cpu").eval(); fr = np.stack([np.load(p / "step_20000_s0.npz")["frames"][i, T] for _, p in RUN.values()]); v = np.stack([Ver(torch.from_numpy(x.copy()))[:, 2].detach().numpy() for x in fr])
va = np.stack([np.concatenate([Ver(torch.from_numpy(np.load(p / 'step_20000_s0.npz')['frames'][i, a:a + 67].copy()))[:, 2].detach().numpy() for a in (0, 67, 134)]) for _, p in RUN.values()]); cnt = {n: sum(end.get((r, e)) == "seated" for e in range(25)) for n, (r, _) in RUN.items()}
J = dict(start=i, candidates=ok, t=T, fire={n: f[n][i] for n in RUN}, alarm={n: int(A[n][i]) + 1 if A[n][i] >= 0 else -1 for n in RUN}, end={n: end.get((r, i)) for n, (r, _) in RUN.items()}, v=v.round(3).tolist(), seated20k=cnt); print(J)
np.savez_compressed(O / "strip.npz", frames=fr, v=v, v_all=va); json.dump(J, open(O / "strip.json", "w"))
