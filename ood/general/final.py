"""final.py: the object-independent detector (SHAPE = VAE error of one mask, CHANGE = GRU) with thresholds from the 47 real calibration episodes only, the rule of mask_eval4: 2nd largest episode peak.
Checked on: 51 real val + 20 new demos (false alarms), the 300 clips, the older blind-labelled up11 set (12 squeeze / 14 intact; not used for anything here), all recorded B / C / BC episodes on the TRAIN starts (not in the 300)."""
import glob, json, sys
from pathlib import Path
import numpy as np, torch
R = Path("/home/yiru/Documents/iws_dice"); sys.path.insert(0, str(R)); O = R / "outputs/diagnostics/ood_general_20261208"; V = R / "outputs/vlm_testset_20261207"
import ood.mask_gru as g, ood.mask_gru2 as g2, ood.mask_gru3 as g3, ood.mask_gru4 as g4, ood.mask_eval as ev, ood.rigid_check as rc
from ood.mask_gru import dev
un = lambda M: np.unpackbits(M, axis=-1)[..., :128]; ae = g4.get_ae(); N = {}
for k in (0, 1, 2):
    for nm, p in (("GRU4", g4.weight(f"clf_s{k}.pt")), ("GRUG", O / f"clfG_s{k}.pt")):
        n = g3.Clf().to(dev).eval(); n.load_state_dict(torch.load(p, weights_only=True)); N.setdefault(nm, []).append(n)


@torch.no_grad()
def peaks(packed):
    x, c = g.small(packed); x, c = torch.as_tensor(x).to(dev).float() / 255, torch.as_tensor(c).float().to(dev); T = len(x); ix = (torch.arange(T, device=dev)[:, None] + torch.arange(-23, 1, device=dev)).clamp(min=0); s = {k: 0 for k in N}
    for r in (.6, 2.2, 4.):
        y, k, _ = g2.corrupt(x[None], c[None], (-1,), torch.full((1,), r, device=dev), start=0, steps=1); f = g3.fvec(ae, y[0], k[0])
        for n, nets in N.items():
            s[n] = s[n] + sum(net(f[ix])[:, -1] for net in nets) / 9
    s = {k: v.cpu().numpy() for k, v in s.items()}; out = {k: float(np.minimum(v[4:-1], v[5:]).max()) for k, v in s.items()}; e = (1 - g.iou(torch.sigmoid(ae.dec(ae.enc(x)[0])), x)).cpu().numpy(); out["SHAPE"] = float(e.max()); return out


X, C, _, st, ends, tr, cal, val, _ = g.load(); RM = np.load(g.D / "real_masks.npz")["M"]; del X, C
S_cal = [peaks(RM[st[k]:ends[k]]) for k in cal]; K = ("GRU4", "GRUG", "SHAPE"); thr = {k: sorted(s[k] for s in S_cal)[-2] for k in K}; print("thresholds", {k: round(v, 3) for k, v in thr.items()})
RULES = {"GRU4 (now)": ("GRU4",), "GRU general": ("GRUG",), "SHAPE": ("SHAPE",), "GRU4 + SHAPE": ("GRU4", "SHAPE"), "GRU general + SHAPE": ("GRUG", "SHAPE")}; hit = lambda s, r: any(s[k] > thr[k] for k in RULES[r])
def line(nm, L): print(f"{nm:34s} n {len(L):3d} | " + " | ".join(f"{r} {sum(hit(s, r) for s in L)}" for r in RULES), flush=True)
G = {}
G["real val (any alarm is false)"] = [peaks(RM[st[k]:ends[k]]) for k in val]
for d, lab in (("ours_medium_up11_20261206", "20 new demos (any alarm is false)"),):
    q = np.load(g4.CHK / f"{d}.masks.npz"); o = np.r_[0, np.cumsum(q["lens"])]; G[lab] = [peaks(q["M"][o[i]:o[i + 1]]) for i in range(len(q["lens"]))]
for c in json.load(open(V / "testset.json")):
    c["s"] = peaks(np.load(V / f"testset/{c['id']}.npz")["masks"]); G.setdefault("300 " + c["label"], []).append(c["s"])
    if c["label"] == "squeezed": G.setdefault("300 squeezed / " + {"互换": "swap", "融化": "melt", "缺块": "missing part"}[c["kind"]], []).append(c["s"])
    if c["label"] == "squeezed" and not c["alarm"]: G.setdefault("300 squeezed, missed by old detector", []).append(c["s"])
L = json.load(open(R / "ood/probe_delta_labels.json")); order = json.load(open(ev.OLD / "blind_order.json")); z = np.load(ev.OLD / "delta_feat.npz"); ep = json.load(open(ev.OLD / "delta_noebm14k_train30.json"))["episodes"]
for lab in ("squeeze", "broken_other", "ambiguous", "intact"):
    for q in L[lab]:
        i = order[q]; m = z["masks"][z["eid"] == i]; G.setdefault("older blind set " + lab, []).append(peaks(m[:ep[i]["hit"] + 1]))
E = []
for f in sorted(glob.glob(str(R / "outputs/ood_rl_20261206/eval/*/step_*_train.json"))):
    z = np.load(f.replace(".json", ".npz")); arm = Path(f).parent.name
    for i, e in enumerate(json.load(open(f))["episodes"]):
        if e["steps"] < 8 or len(z[f"m{i}"]) < 8: continue
        s = peaks(z[f"m{i}"]); a = rc.check(z[f"f{i}"], un(z[f"m{i}"]))["ang"]; jump = bool((np.abs((np.diff(a) + 180) % 360 - 180) > 60).any()); E.append(dict(f=f, ep=i, arm=arm[:2] if arm[0] != "r" else arm, win=e["success"], alarm=bool(e["alarm"]), jump=jump, s=s))
for arm in ("B", "C", "BC"):
    for j in (True, False):
        G[f"TRAIN starts {arm}: wins, one-step jump {'yes' if j else 'no'}"] = [e["s"] for e in E if e["arm"] == arm and e["win"] and e["jump"] == j]
print()
for k, v in G.items(): line(k, v)
(O / "final.json").write_text(json.dumps(dict(thr=thr, G=G, E=E)))
