"""fix_curve.py (2026-12-18): the rope RL runs WITH the fixes (V, VHD; seed 43) against the baseline of the same seed (noebm_s43), over
training (checkpoints 2k-20k, 25 starts, every episode run to the cap 200 by eval_rl.py, no gate / hold / termination at evaluation).
Per checkpoint and eval seed:
  fired        the success head reached 0.9 at some query (score.json first_fire)
  fire_t       median first_fire
  v_fire       the DEPLOYED verifier (verifier_v2.ts, the one V and VHD trained against: not an independent judge) >= 0.5 at the fire
  head_end     head >= 0.9 on the last window (score.json S_end)
  v_end        the deployed verifier >= 0.5 on the last frame
  alarm_any / alarm_pre / alarm_last   detector v2 (res/det, detect_npz.py: the measuring code of the RL env) anywhere / at or before the
               fire / on the last frame pair
  held_end     v_end and no alarm on the last frame
and, seed 0 only, from the blind labels (res/fix_label/consensus.json, if present):
  real / false / disp   fires labelled seated in both clamps / not / disputed or unsure (V, VHD; the baseline from res/fire_label)
  end_seated / end_not / end_disp   the last frame (checkpoints 4k, 8k, 12k, 16k, 20k)
  end_ok       end_seated and no detector alarm on the last frame
CHANGED (12-18): + lam3, the energy-guided run of the same BC (user 12-18: compare how we patch the holes with "Stay in Your Comfort Zone").
-> res/fix_curve.json, res/fix_curve.txt, fig/fix_curve.png"""
import json, sys
from pathlib import Path
import numpy as np, torch
O = Path(__file__).resolve().parents[1]
FX = Path("/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_fix_20261216/eval")
BL = Path("/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval")
RUNS = {"noebm_s43": BL / "yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346",
        "lam3": BL / "yam_rope_bc2000_bcw2.5_ebm_matched_lam3_s42_1201-025855",   # CHANGED (12-18): + the energy-guided run (ASM, matched, lambda 3, seed 42; same BC), for the comparison with energy-guided RL
        "fixV": FX / "yam_rope_bc2000_bcw2.5_noebm_fixV_s43_1216-221828",
        "fixVHD": FX / "yam_rope_bc2000_bcw2.5_noebm_fixVHD_s43_1216-221658"}
STEPS = list(range(2000, 20001, 2000))
VER = torch.jit.load(str(O / "res/rl_fix/verifier_v2.ts"), map_location="cpu").eval()


def pv(frames):
    if not len(frames): return np.zeros(0)
    with torch.no_grad(): return VER(torch.from_numpy(np.ascontiguousarray(np.stack(frames)))).numpy()[:, 2]


def labels():
    """(src, ep, group) -> consensus class, from the new label set and (baseline fires) the old one"""
    lab = {}
    f = O / "res/fix_label/consensus.json"
    if f.exists():
        K = json.load(open(O / "res/fix_label/key.json")); C = json.load(open(f))
        for i, k in K.items():
            if k["g"] in ("FIRE", "END"): lab[(k["src"], k["ep"], k["g"])] = C[i]["c"]
    K = json.load(open(O / "res/fire_label/key.json")); C = json.load(open(O / "res/fire_label/consensus.json"))
    for i, k in K.items():
        if k["g"] == "RL" and k["src"].startswith("noebm_s43_"): lab[(k["src"], k["ep"], "FIRE")] = C[i]["c"]
        if k["g"] == "RL" and k["src"].startswith("ebm_matched_lam3_s42_"):   # CHANGED (12-18): the energy-guided run's fires (L1+L2, the old set)
            lab[(k["src"].replace("ebm_matched_lam3_s42_", "lam3_"), k["ep"], "FIRE")] = C[i]["c"]
    return lab


if __name__ == "__main__":
    LAB = labels(); out = {}
    hdr = (f"{'run':10s} {'step':>5s} s | fired fire_t v_fire | head_end v_end held_end | alarm any pre last | "
           f"real false disp | end seated not disp ok")
    lines = [hdr]
    for r, d in RUNS.items():
        out[r] = []
        for st in STEPS:
            for sd in (0, 1):
                p = d / f"step_{st}_s{sd}.score.json"; dt = O / f"res/det/{r}_step{st}_s{sd}.npz"
                if not p.exists(): continue
                sc = json.load(open(p))["episodes"]; F = np.load(str(p).replace(".score.json", ".npz"))["frames"]
                fire = [e["first_fire"] if e["first_fire"] > 0 else None for e in sc]
                vf = pv([F[i, f] for i, f in enumerate(fire) if f is not None]); ve = pv(list(F[:, -1]))
                row = dict(step=st, seed=sd, fired=sum(f is not None for f in fire),
                           fire_t=float(np.median([f for f in fire if f is not None])) if any(f is not None for f in fire) else None,
                           v_fire=int((vf >= .5).sum()), head_end=sum(e["S_end"] >= .9 for e in sc), v_end=int((ve >= .5).sum()))
                if dt.exists():
                    D = np.load(dt); fa, last = D["first"], D["last"]
                    row.update(alarm_any=int((fa >= 0).sum()), alarm_pre=sum(int(f is not None and 0 <= a <= f) for a, f in zip(fa, fire)),
                               alarm_last=int(last.sum()), held_end=int(((ve >= .5) & ~last).sum()))
                if sd == 0:
                    src = f"{r}_step_{st}_s0"
                    c = [LAB.get((src, i, "FIRE"), "none") for i, f in enumerate(fire) if f is not None]
                    if any(x != "none" for x in c):
                        row.update(real=c.count("real"), false=c.count("false"), disp=c.count("disputed") + c.count("unsure"))
                    ce = [LAB.get((src, i, "END"), "none") for i in range(len(sc))]
                    if any(x != "none" for x in ce):
                        row.update(end_seated=ce.count("real"), end_not=ce.count("false"), end_disp=ce.count("disputed") + ce.count("unsure"))
                        if dt.exists(): row["end_ok"] = sum(int(x == "real" and not l) for x, l in zip(ce, last))
                out[r].append(row); g = lambda k: f"{row[k]:>4}" if k in row and row[k] is not None else "   -"
                lines.append(f"{r:10s} {st:5d} {sd} | {g('fired'):>5s} {g('fire_t'):>6s} {g('v_fire'):>6s} | {g('head_end'):>8s} {g('v_end'):>5s} "
                             f"{g('held_end'):>8s} | {g('alarm_any'):>9s} {g('alarm_pre'):>3s} {g('alarm_last'):>4s} | {g('real'):>4s} {g('false'):>5s} "
                             f"{g('disp'):>4s} | {g('end_seated'):>10s} {g('end_not'):>3s} {g('end_disp'):>4s} {g('end_ok'):>2s}")
                print(lines[-1], flush=True)
    json.dump(out, open(O / "res/fix_curve.json", "w"), indent=1); open(O / "res/fix_curve.txt", "w").write("\n".join(lines) + "\n")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(out), figsize=(4.3 * len(out), 3.6), sharey=True)
    names = {"noebm_s43": "baseline (head only)", "lam3": "energy-guided (lambda 3, s42)", "fixV": "V: head + verifier", "fixVHD": "VHD: + hold + detector"}
    for a_, (r, rows) in zip(ax, out.items()):
        rows = [w for w in rows if w["seed"] == 0]; x = [w["step"] / 1000 for w in rows]
        for key, lab_, col, ls in (("fired", "success head fired", "#d62728", "-"), ("real", "fire labelled real", "#2ca02c", "-"),
                                   ("held_end", "verifier seated & no alarm at t=200", "#1f77b4", "-"), ("alarm_any", "detector alarm (any time)", "#7f7f7f", "--")):
            if any(key in w for w in rows): a_.plot([xx for xx, w in zip(x, rows) if key in w], [w[key] for w in rows if key in w], ls, color=col, marker="o", ms=3, label=lab_)
        a_.set_title(names[r]); a_.set_xlabel("RL step (k)"); a_.set_ylim(-1, 26); a_.grid(alpha=.3)
    ax[0].set_ylabel("episodes (of 25)"); ax[0].legend(fontsize=8, loc="center right"); fig.tight_layout(); fig.savefig(O / "fig/fix_curve.png", dpi=150)
