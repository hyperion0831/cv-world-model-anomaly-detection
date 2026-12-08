"""mask_eval4.py (2026-12-06): ood/mask_gru4.py (3 seeds + their mean ENS) against v3 (GRU-MS), the jump rule and the rigid-T check. Threshold per learned score = the 2nd largest episode peak of
the 47 REAL calibration episodes, as in v3; RIGID 0.02 (3 in a row), JUMP 90. Everything below is held out of v4's training except the made-up corruptions' generators (marked)."""
import glob, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py, ood.mask_gru as g, ood.mask_gru2 as g2, ood.mask_gru3 as g3, ood.mask_gru4 as m4, ood.mask_eval as ev, ood.rigid_check as rc
D, OLD, CHK, OUT = g.D, ev.OLD, m4.CHK, m4.OUT; det = m4.Det(); NEED = {"v3": 2, "s0": 2, "s1": 2, "s2": 2, "ENS": 2, "AE": 3, "JUMP": 1, "RIGID": 3}; un = lambda M: np.unpackbits(M, axis=-1)[..., :128]


def run(x, c, fr=None, M=None):
    s = det.score(x, c); s["v3"] = g3.score(x, c)["GRU-MS"]; s["JUMP"] = ev.jump(np.asarray(x))
    if fr is not None:
        s["RIGID"] = rc.check(fr, un(M))["score"]
    return {k: np.array([np.asarray(s[k])[max(0, t - n + 1):t + 1].min() if t >= (5 if k in ("v3", "s0", "s1", "s2", "ENS") else n - 1) else np.min(s[k]) for t in range(len(x))]) for k, n in NEED.items() if k in s}


X, C, _, st, ends, tr, cal, val, _ = g.load(); xn, cn = X.cpu().numpy(), C.cpu().numpy(); pk = lambda s, k: float(s[k].max()) if k in s else float("nan"); S_cal = [run(xn[st[k]:ends[k]], cn[st[k]:ends[k]]) for k in cal]
import zarr
sys.path.insert(0, "/home/yiru/Documents/interactive_world_sim"); from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs; register_codecs()
z = zarr.open(zarr.ZipStore("/home/yiru/Documents/interactive_world_sim/data/v2/val/cache.zarr.zip", mode="r"), "r"); RM = np.load(D / "real_masks.npz")["M"]; o0 = st[val[0]]; G = {"REAL validation episodes": [(k, 0, run(xn[st[k]:ends[k]], cn[st[k]:ends[k]], z["data/camera_1_color"][st[k] - o0:ends[k] - o0], RM[st[k]:ends[k]])) for k in val]}
thr = {k: sorted(pk(s, k) for s in S_cal)[-2] for k in NEED if k != "RIGID"}; thr["JUMP"], thr["RIGID"] = 90., .02; print("thr", {k: round(v, 2) for k, v in thr.items()})
DM = {}
for d, lab in (("ours_medium_up11_20261206", "the 20 NEW demos"), ("ours_medium_up11_20261206_dropped", "dropped ep018 (broken T)")):
    q = np.load(CHK / f"{d}.masks.npz"); o = np.r_[0, np.cumsum(q["lens"])]; x, c = g.small(q["M"])
    for i, n in enumerate(q["names"]):
        with h5py.File(g.REPO / f"data/wm_demos/{d}/{n}.hdf5") as h:
            fr = h["obs/images/top_pov"][:]
        sl = slice(o[i], o[i + 1]); G.setdefault(lab, []).append((str(n), len(fr), run(x[sl], c[sl], fr, q["M"][sl])))
        if "dropped" not in d:
            DM[str(n)] = (x[sl], c[sl])
L = json.load(open(g.REPO / "ood/probe_delta_labels.json")); order = json.load(open(OLD / "blind_order.json")); z = np.load(OLD / "delta_feat.npz"); ep = json.load(open(OLD / "delta_noebm14k_train30.json"))["episodes"]; zf = np.load(OLD / "delta_noebm14k_train30.npz")
for lab in ("squeeze", "broken_other", "ambiguous", "intact"):
    for q in L[lab]:
        i = order[q]; mk = z["masks"][z["eid"] == i]; x, c = g.small(mk); h = ep[i]["hit"]; fr = zf[f"f{i}"] if f"f{i}" in zf.files else None; G.setdefault("up11 14k blind " + lab, []).append((f"E{q}", h, run(x[:h + 1], c[:h + 1], None if fr is None else fr[:h + 1], mk[:h + 1])))
for f in sorted(glob.glob(str(D / "dream/*.masks.npz"))):
    q = np.load(f); fz = np.load(f.replace(".masks.npz", ".npz")); e = json.load(open(f.replace(".masks.npz", ".json")))["episodes"]; o = np.r_[0, np.cumsum(q["lens"])]; x, c = g.small(q["M"]); n = Path(f).name[:-10]
    for i, r in enumerate(e):
        h = r["hit"] if r["ok"] else r["steps"]; sl = slice(o[i], o[i] + h + 1); k = o[i + 1] - o[i]; G.setdefault("up11 " + ("win<60" if r["ok"] and h < 60 else "win>=60" if r["ok"] else "fail"), []).append((f"{n}|{i}", h, run(x[sl], c[sl], fz[f"f{i}"][:h + 1], q["M"][sl])))
for lab, v in G.items():
    print(f"{lab:28s} n {len(v):3d} | " + " | ".join(f"{k} {sum(pk(s, k) > thr[k] for _, _, s in v) if any(k in s for _, _, s in v) else '-':>3}" for k in NEED) + f" | ENS or RIGID {sum(pk(s, 'ENS') > thr['ENS'] or pk(s, 'RIGID') > thr['RIGID'] for _, _, s in v)}", flush=True)
for lab in ("the 20 NEW demos", "dropped ep018 (broken T)", "up11 14k blind broken_other"):
    print(lab, "ENS peaks", {n: round(pk(s, "ENS"), 1) for n, _, s in G[lab]})
print("alarm lead on blind squeezes", {k: sorted(h - int(np.argmax(s[k] > thr[k])) for _, h, s in G["up11 14k blind squeeze"] if pk(s, k) > thr[k]) for k in ("v3", "ENS", "JUMP")})
print("alarmed win>=60", {k: [n for n, _, s in G["up11 win>=60"] if pk(s, k) > thr[k]] for k in ("v3", "ENS", "RIGID")})
np.save(OUT / "eval4.npy", dict(thr=thr, G=G), allow_pickle=True); torch.manual_seed(3); np.random.seed(3); ang = np.load(CHK / "ours_medium_up11_20261206.angle.npy", allow_pickle=True).item(); KS = ("v3", "s0", "s1", "s2", "ENS", "AE", "JUMP")


def arms(psi, l0, l1, l2):                            # T with stem length l0 and bar arms l1 / l2: the stem-off-centre break, NOT in any training set
    u = torch.arange(64, device="cuda") + .5 - 32; yy, xx = torch.meshgrid(u, u, indexing="ij"); m = torch.zeros(len(psi), 64, 64, device="cuda", dtype=torch.bool)
    for a, l in ((0, l0), (np.pi / 2, l1), (-np.pi / 2, l2)):
        ux, uy = torch.cos(psi + a)[:, None, None], torch.sin(psi + a)[:, None, None]; p, q = xx * ux + yy * uy, -xx * uy + yy * ux; m |= (p > -4) & (p < l[:, None, None]) & (q.abs() < 4.05)
    x = F.avg_pool2d(m.float()[:, None], 3, 1, 1)[:, 0]; nz = F.avg_pool2d(torch.randn(len(psi), 1, 64, 64, device="cuda"), 5, 1, 2)[:, 0]; return (x + nz * .35 > .5).float()


def test(name, make):
    hit = dict.fromkeys(KS, 0)
    for j, (n, (xi, ci)) in enumerate(DM.items()):
        t0 = len(xi) // 2; y, k = make(xi, ci, t0, j, n); s = run(y, k)
        for q in KS:
            hit[q] += bool(s[q][max(5, t0 - 2):t0 + 36].max() > thr[q])
    print(f"{name:52s}", hit, flush=True)


T = lambda xi: torch.as_tensor(np.asarray(xi)).cuda().float()
def corr(kind, m): return lambda xi, ci, t0, j, n: (lambda r: ((r[0][0] * 255).byte().cpu().numpy(), r[1][0].cpu().numpy()))(g2.corrupt(T(xi)[None] / 255, T(ci)[None], (kind,), torch.full((1,), .05).cuda(), start=t0, steps=m))
def sk(kind, m, deg=20): return lambda xi, ci, t0, j, n: (lambda r: ((r[0][0] * 255).byte().cpu().numpy(), r[1][0].cpu().numpy()))(m4.skew_slide(T(xi)[None] / 255, T(ci)[None], start=t0, steps=m, deg=deg, kinds=(kind,)))
def psi(n, L): return torch.from_numpy(np.radians(ang[n]["ang"][:L]) + np.pi / 2).float().cuda()
def morph(m): return lambda xi, ci, t0, j, n: ((g.recentre(g3.render(psi(n, len(xi)), ((torch.arange(len(xi)).cuda() - t0 + 1) / m).clamp(0, 1).float(), torch.full((len(xi),), 1. if j % 2 else -1.).cuda(), torch.full((len(xi),), .5).cuda()), torch.zeros(len(xi), 2).cuda())[0] * 255).byte().cpu().numpy(), ci)
def arm(d, m, grow):
    def f(xi, ci, t0, j, n):
        a = ((torch.arange(len(xi)).cuda() - t0 + 1) / m).clamp(0, 1).float(); o = torch.ones_like(a); p = (15.2 + d * a, 15.2 * o - (0 if grow else d) * a); return (g.recentre(arms(psi(n, len(xi)), 26.4 * o, p[j % 2], p[1 - j % 2]), torch.zeros(len(xi), 2).cuda())[0] * 255).byte().cpu().numpy(), ci
    return f


print("--- injected into the 20 new demos, alarmed of 20"); test("control: untouched", corr(-1, 4)); test("control: skew generator, 0 change", sk(2, 4)); test("control: rendered rigid T", arm(0, 4, True))
for m in (2, 4):
    test(f"turn 70-180 deg in {m} (trained kind)", corr(0, m))
for m in (4, 8, 16, 24):
    test(f"squeeze-like morph over {m} (trained kind)", morph(m))
for m in (8, 16):
    test(f"arm cut over {m} (trained kind)", corr(2, m)); test(f"stretch / shrink over {m} (trained kind)", corr(3, m))
for dg in (10, 20, 30):
    test(f"skew {dg} deg over 8 (trained kind)", sk(0, 8, dg))
test("sideways jump 12-30 px in 2 (trained kind)", sk(1, 2)); test("sideways jump 12-30 px in 8 (slower than trained)", sk(1, 8))
for d in (4, 7):
    test(f"stem off-centre by {d} px over 8 (NOT trained)", arm(d, 8, False)); test(f"one arm {d} px longer over 8 (NOT trained)", arm(d, 8, True))
