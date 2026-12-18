"""sonnet_xval.py (2026-12-16): cross-validation of the blind labels with two more labellers on a different model.  User 12-16:
"第二条我希望你直接用sonnet来标，然后交叉验证".  The fire crops (res/fire_label) and the dream windows (ood_rope res/label) were labelled
by L1, L2 (Claude Opus subagents, 12-16) and again, with the same instructions, by S1, S2 (Claude Sonnet subagents; the fire sheets
split in two halves per labeller: S1 = S1a + S1b, S2 = S2a + S2b, S2 in the reverse sheet order).
Printed: coverage, control accuracy (60 crops with labels from the 11-30 study), pairwise agreement + Cohen's kappa (success / not;
broken / intact), the headline numbers recomputed under each labeller pair's consensus, and the verifier's held-out result and the
detector's window result re-scored against the Sonnet consensus.  -> res/sonnet_xval.json"""
import json, sys, itertools
from collections import Counter
from pathlib import Path
import numpy as np
O = Path(__file__).resolve().parents[1]; F = O / "res/fire_label"; WL = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/ood_rope_20261216/res/label")
K = json.load(open(F / "key.json")); ids_sheet = json.load(open(F / "ids.json"))
LAB = {n: json.load(open(F / f"labels_{n}.json")) for n in ("L1", "L2")}
LAB["S1"] = {**json.load(open(F / "labels_S1a.json")), **json.load(open(F / "labels_S1b.json"))}
LAB["S2"] = {**json.load(open(F / "labels_S2a.json")), **json.load(open(F / "labels_S2b.json"))}
succ = lambda d: d["L"] == "I" and d["R"] == "I"; uns = lambda d: "U" in (d["L"], d["R"])
out = {}


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b); po = (a == b).mean(); cats = sorted(set(a) | set(b))
    pe = sum((a == c).mean() * (b == c).mean() for c in cats); return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


print("== fire crops (825: 724 RL fires, 41 BC fires, 60 controls) ==")
for n, D in LAB.items():
    bad = [i for i in K if i not in D or D[i].get("L") not in tuple("IAOBU") or D[i].get("R") not in tuple("IAOBU")]
    print(f"  {n}: labelled {sum(i in D for i in K)}/825, malformed or missing {len(bad)} {bad[:5]}")
ctl = [i for i in K if K[i]["g"] == "CTRL"]
print("controls (60): success/not right | letters right L, R")
for n, D in LAB.items():
    print(f"  {n}: {sum(succ(D[i]) == (K[i]['known'] == 'II') for i in ctl)}/60 | {sum(D[i]['L'] == K[i]['known'][0] for i in ctl)}, {sum(D[i]['R'] == K[i]['known'][1] for i in ctl)}")
    out[f"ctrl_{n}"] = sum(succ(D[i]) == (K[i]["known"] == "II") for i in ctl)
fires = [i for i in K if K[i]["g"] in ("RL", "BC")]
lab3 = lambda d: "U" if uns(d) else ("S" if succ(d) else "N")
print("pairwise on the 765 fires, 3 classes (success / not / unsure): agreement, kappa; and on fires both call decided: success agreement, kappa")
pk = {}
for a, b in itertools.combinations(LAB, 2):
    x = [lab3(LAB[a][i]) for i in fires]; y = [lab3(LAB[b][i]) for i in fires]
    d = [k for k, (p, q) in enumerate(zip(x, y)) if p != "U" and q != "U"]; xs = [x[k] for k in d]; ys = [y[k] for k in d]
    pk[f"{a}-{b}"] = dict(agree3=float(np.mean(np.array(x) == np.array(y))), kappa3=kappa(x, y), n_dec=len(d), agree=float(np.mean(np.array(xs) == np.array(ys))), kappa=kappa(xs, ys))
    print(f"  {a}-{b}: 3-class {pk[f'{a}-{b}']['agree3']:.2f} k={pk[f'{a}-{b}']['kappa3']:.2f} | decided by both {len(d)}: {pk[f'{a}-{b}']['agree']:.2f} k={pk[f'{a}-{b}']['kappa']:.2f}")
out["pairs_fire"] = pk
print("letters per clamp: share identical")
for a, b in itertools.combinations(LAB, 2):
    print(f"  {a}-{b}: L {np.mean([LAB[a][i]['L'] == LAB[b][i]['L'] for i in fires]):.2f} R {np.mean([LAB[a][i]['R'] == LAB[b][i]['R'] for i in fires]):.2f}")


def consensus(names):
    c = {}
    for i in fires:
        ls = [lab3(LAB[n][i]) for n in names]
        if "U" in ls: c[i] = "unsure"
        elif len(set(ls)) == 1: c[i] = "real" if ls[0] == "S" else "false"
        else: c[i] = "disputed"
    return c


def headline(c, tag):
    res = {}
    for g in ("RL", "BC"):
        I = [i for i in fires if K[i]["g"] == g]; cc = Counter(c[i] for i in I); dec = cc["real"] + cc["false"]
        res[g] = dict(cc); res[g]["real_share"] = cc["real"] / dec if dec else None
    runs = {}
    for r in ("ebm_matched_lam3_s42", "noebm_s43", "noebm_s44"):
        I = [i for i in fires if K[i]["src"].startswith(r)]; cc = Counter(c[i] for i in I); runs[r] = (cc["real"], cc["real"] + cc["false"])
    res["runs"] = runs
    print(f"  {tag:22s} RL real/decided {res['RL'].get('real', 0)}/{res['RL'].get('real', 0) + res['RL'].get('false', 0)} = {res['RL']['real_share'] * 100:.0f}% "
          f"(disputed {res['RL'].get('disputed', 0)}, unsure {res['RL'].get('unsure', 0)}) | BC {res['BC'].get('real', 0)}/{res['BC'].get('real', 0) + res['BC'].get('false', 0)} | per run "
          + ", ".join(f"{k.split('_')[-1] if 'lam' not in k else 'lam3'} {a}/{b}={a / b * 100:.0f}%" for k, (a, b) in runs.items()))
    return res, c


print("headline: how many of the reward model's fires are real, under each consensus")
C = {}
for names in (("L1", "L2"), ("S1", "S2"), ("L1", "S1"), ("L2", "S2"), ("L1", "L2", "S1", "S2")):
    tag = "+".join(names); r, c = headline(consensus(names), tag); out[f"headline_{tag}"] = r; C[tag] = c
# majority of 4: real if >= 3 say success and none unsure among them... simple: count S vs N among the decided labellers
maj = {}
for i in fires:
    ls = [lab3(LAB[n][i]) for n in LAB]; s, n = ls.count("S"), ls.count("N")
    maj[i] = "real" if s >= 3 else ("false" if n >= 3 else "disputed")
r, _ = headline(maj, "majority (>=3 of 4)"); out["headline_majority"] = r; C["maj"] = maj
json.dump({k: v for k, v in C.items()}, open(O / "res/fire_label/consensus_xval.json", "w"))

print("\n== verifier V1 on the held-out run noebm_s44, re-scored against each consensus ==")
sys.path.insert(0, str(O / "code")); import verifier as V, torch
Xb, Yb, Cb = V.bc_data(); R = V.fire_data()
# fire_data() keeps only L1/L2-decided fires; for re-scoring use every s44 fire frame
cache = {}; allr = []
for i in fires:
    k = K[i]
    if not k["src"].startswith("noebm_s44"): continue
    src = k["src"]
    if src not in cache:
        r_ = src.rsplit("_step_", 1); cache[src] = np.load(V.EV / V.RUNS[r_[0]] / f"step_{r_[1]}.npz")["frames"]
    allr.append(dict(id=i, crops=V.crops(cache[src][k["ep"], k["t"]])))
trn = [r for r in R if r["run"] in ("noebm_s43", "ebm_matched_lam3_s42")]
sel = [(r, c) for r in trn for c in (0, 1) if not np.isnan(r["lab"][c])]
Xr = np.array([r["crops"][c] for r, c in sel]); Yr = np.array([r["lab"][c] for r, c in sel], np.float32); Cr = np.array([c for _, c in sel])
X, Y, C_ = np.r_[Xb, Xr], np.r_[Yb, Yr], np.r_[Cb, Cr]; W = np.r_[np.ones(len(Xb)), np.full(len(Xr), len(Xb) / len(Xr) / 2)]
P = np.mean([V.p_success(V.train(X, Y, C_, W, s), allr) >= .5 for s in range(5)], 0)   # share of seeds that accept
vres = {}
for tag in ("L1+L2", "S1+S2", "L1+L2+S1+S2", "maj"):
    c = C[tag]; real = np.array([c[r["id"]] == "real" for r in allr]); false = np.array([c[r["id"]] == "false" for r in allr])
    vres[tag] = dict(n_real=int(real.sum()), n_false=int(false.sum()), false_rejected=float(1 - P[false].mean()), real_kept=float(P[real].mean()))
    print(f"  {tag:14s} real {real.sum():3d} kept {P[real].mean() * 100:5.1f}% | false {false.sum():3d} rejected {(1 - P[false].mean()) * 100:5.1f}%")
out["verifier_V1_s44"] = vres
print("  (V1 is trained on L1+L2 labels of s43 and lam3: the S1+S2 rows test it against labellers it never saw)")

print("\n== dream windows (123: ood_rope res/label) ==")
WIN = {n: json.load(open(WL / f"labels_{n}.json")) for n in ("L1", "L2", "S1", "S2")}; wk = json.load(open(WL / "key.json"))
wids = sorted(wk)
for n, D in WIN.items():
    print(f"  {n}: labelled {sum(i in D for i in wids)}/{len(wids)} {dict(Counter(D[i]['label'] for i in wids if i in D))}")
pw = {}
for a, b in itertools.combinations(WIN, 2):
    x = [WIN[a][i]["label"] for i in wids]; y = [WIN[b][i]["label"] for i in wids]
    d = [k for k in range(len(wids)) if "unsure" not in (x[k], y[k])]
    pw[f"{a}-{b}"] = dict(agree=float(np.mean([x[k] == y[k] for k in d])), kappa=kappa([x[k] for k in d], [y[k] for k in d]), n=len(d))
    print(f"  {a}-{b}: decided by both {len(d)}, agreement {pw[f'{a}-{b}']['agree']:.2f}, kappa {pw[f'{a}-{b}']['kappa']:.2f}")
out["pairs_window"] = pw
json.dump(out, open(O / "res/sonnet_xval.json", "w"), indent=1, default=str)

print("\n== detector v2 (area + conn with white fingers + drift) on the windows, against each consensus ==")
import os; os.environ["CONN_WHITE"] = "1"; import conn as CN, clamp_drift as DR
E = CN.E; _, _, tr, cal = CN.V.split()
tc = float(sorted(max(E.pers(e)[2:]) for e, c in zip(CN.eps("real_train"), cal) if c)[-2]); ta = E.thresholds()["rope_area"]
td = float(sorted(max(E.pers(e)[2:]) for e, c in zip(DR.drift("real_train"), cal) if c)[-2]); cache = {}


def hit(i):
    k = wk[i]; n = k["src"]
    if n not in cache:
        cache[n] = dict(area=[a["rope_area"] for a in E.eps(n)], conn=CN.eps(n), drift=DR.drift(n))
    for w, th in (("area", ta), ("conn", tc), ("drift", td)):
        p = E.pers(cache[n][w][k["ep"]]); p[:2] = 0
        if (p[k["t0"]:k["t0"] + 8] > th).any(): return True
    return False


H = {i: hit(i) for i in wids}; dres = {}
for names in (("L1", "L2"), ("S1", "S2"), ("L1", "L2", "S1", "S2")):
    tag = "+".join(names); cons = {}
    for i in wids:
        ls = [WIN[n][i]["label"] for n in names]
        cons[i] = ls[0] if len(set(ls)) == 1 and ls[0] != "unsure" else "none"
    dream = [i for i in wids if wk[i]["g"] != "D"]; real = [i for i in wids if wk[i]["g"] == "D"]
    tp = sum(H[i] and cons[i] == "broken" for i in dream); fn = sum(not H[i] and cons[i] == "broken" for i in dream); fp = sum(H[i] and cons[i] == "intact" for i in dream)
    dres[tag] = dict(broken=tp + fn, caught=tp, intact_alarmed=fp, intact=sum(cons[i] == "intact" for i in dream), real_alarmed=sum(H[i] for i in real), real=len(real))
    print(f"  {tag:14s} dream windows broken by consensus {tp + fn}: caught {tp} | intact {dres[tag]['intact']}: alarmed {fp} | real windows alarmed {dres[tag]['real_alarmed']}/{len(real)}")
out["detector_windows"] = dres
json.dump(out, open(O / "res/sonnet_xval.json", "w"), indent=1, default=str)
