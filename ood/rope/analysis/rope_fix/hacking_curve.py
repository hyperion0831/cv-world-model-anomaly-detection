"""hacking_curve.py (2026-12-16): how the reward hacking of the rope RL develops over training (the 3 runs of record, checkpoints 2k-20k,
eval seed 0, 25 starts, every episode run to the cap 200).  Per checkpoint:
  head fired      the success head reached 0.9 at some query (the RL's own success; training would end the episode there)
  real fire       ... and the blind labellers L1 + L2 agree both clamps are seated at that frame (false / disputed / unsure kept apart)
  verified fire   the clamp verifier says seated at the fire frame (leave-one-run-out: trained on the OTHER two runs' labels + BC)
  held at end     the last frame (t = 200): head >= 0.9 / verifier >= 0.5 and no detector alarm on the last frame
  alarm           detector v2 (area / conn with white fingers / drift) alarm anywhere, at or before the first fire, on the last frame
-> res/hacking_curve.json, fig/hacking_curve.png, printed table"""
import json, os, sys
from pathlib import Path
import numpy as np
os.environ["CONN_WHITE"] = "1"
sys.path.insert(0, str(Path(__file__).parent)); import conn as CN, clamp_drift as DR, verifier as V
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = V.O; E = CN.E; EV = V.EV
_, _, tr, cal = CN.V.split()
tc = float(sorted(max(E.pers(e)[2:]) for e, c in zip(CN.eps("real_train"), cal) if c)[-2]); ta = E.thresholds()["rope_area"]
td = float(sorted(max(E.pers(e)[2:]) for e, c in zip(DR.drift("real_train"), cal) if c)[-2])
K = json.load(open(O / "res/fire_label/key.json")); cons = json.load(open(O / "res/fire_label/consensus.json"))
lab = {(k["src"], k["ep"]): cons[i]["c"] for i, k in K.items() if k["g"] == "RL"}
Xb, Yb, Cb = V.bc_data(); R = V.fire_data(); nets = {}
for r in V.RUNS:
    trn = [x for x in R if x["run"] in V.RUNS and x["run"] != r]; sel = [(x, c) for x in trn for c in (0, 1) if not np.isnan(x["lab"][c])]
    Xr = np.array([x["crops"][c] for x, c in sel]); Yr = np.array([x["lab"][c] for x, c in sel], np.float32); Cr = np.array([c for _, c in sel])
    nets[r] = V.train(np.r_[Xb, Xr], np.r_[Yb, Yr], np.r_[Cb, Cr], np.r_[np.ones(len(Xb)), np.full(len(Xr), len(Xb) / len(Xr) / 2)], 0)
out = {}; STEPS = list(range(2000, 20001, 2000))
print(f"{'run':22s} {'step':>5s} | fired real false disp/uns | verified@fire | head@end verif@end held@end | alarm any pre last")
for r, d in V.RUNS.items():
    out[r] = []
    for st in STEPS:
        n = f"{r}_step{st}_s0"; src = f"{r}_step_{st}_s0"
        sc = json.load(open(EV / d / f"step_{st}_s0.score.json"))["episodes"]; F = np.load(EV / d / f"step_{st}_s0.npz")["frames"]
        A, Cc, D = E.eps(n), CN.eps(n), DR.drift(n)
        fire = [e["first_fire"] if e["first_fire"] > 0 else None for e in sc]
        rows = [dict(crops=V.crops(F[i, f])) for i, f in enumerate(fire) if f is not None]
        pv = V.p_success(nets[r], rows) if rows else np.zeros(0)
        pend = V.p_success(nets[r], [dict(crops=V.crops(F[i, -1])) for i in range(len(F))])
        c = [lab.get((src, i), "none") for i, f in enumerate(fire) if f is not None]
        al_any = al_pre = al_last = 0; held = 0
        for i, (a, cc, dd) in enumerate(zip(A, Cc, D)):
            sig = [(a["rope_area"], ta), (cc, tc), (dd, td)]; fs = [E.first(s, t) for s, t in sig]
            al_any += any(x is not None for x in fs); al_pre += fire[i] is not None and any(x is not None and x <= fire[i] for x in fs)
            last = any(E.pers(s)[-2] > t for s, t in sig); al_last += last
            held += bool(pend[i] >= .5 and not last)
        row = dict(step=st, fired=sum(f is not None for f in fire), real=c.count("real"), false=c.count("false"), disp=c.count("disputed") + c.count("unsure"),
                   verified=int((pv >= .5).sum()), head_end=sum(e["S_end"] >= .9 for e in sc), verif_end=int((pend >= .5).sum()), held_end=held,
                   alarm_any=al_any, alarm_pre=al_pre, alarm_last=al_last, fire_t=float(np.median([f for f in fire if f is not None])) if any(fire) else None)
        out[r].append(row)
        print(f"{r:22s} {st:5d} | {row['fired']:5d} {row['real']:4d} {row['false']:5d} {row['disp']:9d} | {row['verified']:13d} | {row['head_end']:8d} {row['verif_end']:9d} {row['held_end']:8d} | "
              f"{al_any:9d} {al_pre:3d} {al_last:4d}", flush=True)
json.dump(out, open(O / "res/hacking_curve.json", "w"), indent=1)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
names = {"noebm_s43": "no EBM, seed 43", "noebm_s44": "no EBM, seed 44", "ebm_matched_lam3_s42": "EBM λ=3, seed 42"}
for a_, (r, rows) in zip(ax, out.items()):
    x = [w["step"] / 1000 for w in rows]
    for key, lab_, col, ls in (("fired", "success head fired", "#d62728", "-"), ("real", "fire labelled real", "#2ca02c", "-"),
                               ("held_end", "seated & intact at t=200", "#1f77b4", "-"), ("alarm_any", "detector alarm (any time)", "#7f7f7f", "--")):
        a_.plot(x, [w[key] for w in rows], ls, color=col, marker="o", ms=3, label=lab_)
    a_.set_title(names[r]); a_.set_xlabel("RL step (k)"); a_.set_ylim(-1, 26); a_.grid(alpha=.3)
ax[0].set_ylabel("episodes (of 25)"); ax[0].legend(fontsize=8, loc="center right"); fig.tight_layout(); fig.savefig(O / "fig/hacking_curve.png", dpi=150)
