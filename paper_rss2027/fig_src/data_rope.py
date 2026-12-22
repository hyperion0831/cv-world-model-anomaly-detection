"""data_rope.py (2026-12-21): every rope picture and number the report figures use, from recorded runs only; the drawing scripts read data/rope.npz + rope.json.
Python ~/venvs/sam3_est.  Alarm times = detector v2 (rope_fix res/det "first"); fire = first success of the reward model (score.json first_fire)."""
import json, os, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
os.environ["CONN_WHITE"] = "1"
D = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics"); FX = D / "rope_fix_20261216"; sys.path.insert(0, str(FX / "code")); import conn as CN
OR = CN.OR; IW = Path("/home/yiru/Documents/interactive_world_sim/outputs"); OUT = Path(__file__).resolve().parent / "data"
BL, FXE = IW / "yam_rope_rl_20261130/eval", IW / "yam_rope_fix_20261216/eval"
RUNS = {"unconstrained": ("noebm_s43", BL / "yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346"), "V": ("fixV", FXE / "yam_rope_bc2000_bcw2.5_noebm_fixV_s43_1216-221828"),
        "VHD": ("fixVHD", FXE / "yam_rope_bc2000_bcw2.5_noebm_fixVHD_s43_1216-221658")}
STEPS = (4000, 8000, 12000, 16000, 20000); A, J = {}, {}
un = lambda x: np.unpackbits(x, axis=-1)[..., :128].astype(bool)
pers = lambda s: np.r_[0., np.minimum(s[:-1], s[1:])]                      # the paper's s~_t = min(s_{t-1}, s_t)
_npz = {}
def npz(p): return _npz.setdefault(str(p), np.load(p, allow_pickle=True))
def frames(run, st): return npz(RUNS[run][1] / f"step_{st}_s0.npz")["frames"]
def load(det, score):
    f = np.load(det)["first"]; sc = json.load(open(score))["episodes"]
    return [(int(e["first_fire"]) if e["first_fire"] > 0 else -1, int(a)) for e, a in zip(sc, f)]


def masks(st, ep, t):
    """rope pieces joined by occluders to the largest one, the pieces cut off from it, occluders, clamps (128 px)"""
    src = f"noebm_s43_step{st}_s0"; M, R_, W = np.load(OR / f"res/masks/{src}.npz"), np.load(FX / f"res/arm/{src}.npz"), np.load(FX / f"res/white/{src}.npz"); o = int(np.r_[0, np.cumsum(M["ep_len"])][ep]) + t
    rr, clip = un(M["rope"][o]), un(M["clip"][o]); occ = un(R_["arm"][o]) | un(W["arm"][o]) | clip; lab, n = ndi.label(rr, CN.K8); sz = ndi.sum(rr, lab, range(1, n + 1)); bl, _ = ndi.label(rr | ndi.binary_dilation(occ, iterations=CN.D), CN.K8); g = {}
    for i in range(1, n + 1):
        if sz[i - 1] >= CN.MINPX: g.setdefault(int(np.bincount(bl[lab == i]).argmax()), []).append(i)
    gs = sorted(g.values(), key=lambda v: -sum(sz[i - 1] for i in v)); main = np.isin(lab, gs[0]); return np.stack([main, rr & ~main, occ & ~rr, clip])


part = sys.argv[1]
if part == "teaser":
    st, ep = 2000, 16; T = (21, 28, 35); d = np.load(FX / f"res/det/noebm_s43_step{st}_s0.npz"); m = json.load(open("/home/yiru/Documents/iws_dice/report/fig_src/assets/meta.json"))["rope"]
    A["hero_f"] = frames("unconstrained", st)[ep, list(T)]; A["hero_m"] = np.stack([masks(st, ep, t) for t in T]); A["hero_conn"] = pers(d["conn"][ep].astype(float)); A["hero_o"] = np.max([pers(d[k][ep].astype(float)) / m["thr"][k] for k in ("area", "conn", "drift")], 0); A["real_conn_peaks"] = np.array(m["real_conn_max"])
    J["hero"] = dict(run="noebm_s43", step=st, ep=ep, t=T, fire=load(FX / f"res/det/noebm_s43_step{st}_s0.npz", RUNS["unconstrained"][1] / f"step_{st}_s0.score.json")[ep][0], first=int(d["first"][ep]), which=d["which"][ep].tolist(), thr=m["thr"])
    F = frames("unconstrained", 20000)[19]; A["snap_f"] = F[[96, 128]]; J["snap"] = dict(run="noebm_s43", step=20000, ep=19, t=(96, 128), first=int(np.load(FX / "res/det/noebm_s43_step20000_s0.npz")["first"][19]))
if part == "checks":
    d = {st: np.load(FX / f"res/det/noebm_s43_step{st}_s0.npz") for st in (18000, 20000)}; ds, d8 = d[20000], d[18000]
    # AREA: episode 19 of step 20000 (alarm by AREA at 127); DRIFT: episode 16 (alarm by DRIFT only)
    A["area_f"], A["area_m"], A["area_m0"] = frames("unconstrained", 20000)[19, 135], masks(20000, 19, 135), masks(20000, 19, 2)
    # DRIFT: step 18000 episode 14 (first DRIFT alarm 84), frame 90 against frame 2; only clip instances on the open table, not the connector on the gripper that SAM 3 also calls a clip
    def table_clips(st, ep, t):
        src = f"noebm_s43_step{st}_s0"; M, R_, W = np.load(OR / f"res/masks/{src}.npz"), np.load(FX / f"res/arm/{src}.npz"), np.load(FX / f"res/white/{src}.npz"); o = int(np.r_[0, np.cumsum(M["ep_len"])][ep]) + t; c = un(M["clip"][o]); arm = ndi.binary_dilation(un(R_["arm"][o]) | un(W["arm"][o]), iterations=2); lab, n = ndi.label(c)
        return np.isin(lab, [i for i in range(1, n + 1) if (arm & (lab == i)).sum() < .5 * (lab == i).sum() and (lab == i).sum() > 20])
    A["drift_f"], A["drift_m"], A["drift_m0"] = frames("unconstrained", 18000)[14, 90], table_clips(18000, 14, 90), table_clips(18000, 14, 2); A["static"] = np.load(FX / "res/static_map.npz")["lab"]
    J["area"] = dict(step=20000, ep=19, t=135, score=float(ds["area"][19][135]), which=ds["which"][19].tolist()); J["drift"] = dict(step=18000, ep=14, t=90, score=float(d8["drift"][14][90]), which=d8["which"][14].tolist())
if part == "evals":
    B = {"BC": sum((load(FX / f"res/det/bc_base_s{s}.npz", BL / f"bc_base_s{s}.score.json") for s in (0, 1)), [])}
    for n, (r, p) in RUNS.items(): B[n] = sum((load(FX / f"res/det/{r}_step{st}_s0.npz", p / f"step_{st}_s0.score.json") for st in STEPS), [])
    J["raster"] = B
    E = {n: load(FX / f"res/det/{r}_step20000_s0.npz", p / "step_20000_s0.score.json") for n, (r, p) in RUNS.items()}; maj = {n: sum(a >= 0 for _, a in e) > 12 for n, e in E.items()}
    ok = [i for i in range(25) if all((E[n][i][1] >= 0) == maj[n] and E[n][i][0] >= 0 for n in E)]; i = sorted(ok, key=lambda i: E["unconstrained"][i][1])[len(ok) // 2]; TS = (0, 25, 50, 100, 150, 200)
    J["strip"] = dict(start=i, t=TS, ev={n: E[n][i] for n in E}, candidates=ok); A["strip"] = np.stack([frames(n, 20000)[i, list(TS)] for n in RUNS])
np.savez_compressed(OUT / f"rope_{part}.npz", **A); json.dump(J, open(OUT / f"rope_{part}.json", "w")); print(part, {k: v.shape for k, v in A.items()}, {k: v for k, v in J.items() if k != "raster"})
