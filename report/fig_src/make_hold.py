"""make_hold.py (2026-12-18): Fig. hold_vs_move for the paper. One baseline rollout (noebm_s43, step 20000, eval seed 0, episode 21; the
fire is labelled real by L1 + L2), from the success fire on: top, the policy keeps acting (the original eval); bottom, the same start and
commands up to the fire, then the arms held still (redream.py --hold 40). Under each frame: the deployed clamp verifier's p(seated).
Frames cropped to the clamp region (x 26..116, y 22..102 of 128). (iws python, CPU) -> ../figs/hold_vs_move.png"""
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/rope_fix_20261216")
EV = Path("/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval/yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346")
EP, DT = 21, (0, 8, 16, 24, 40)
V = torch.jit.load(str(R / "res/rl_fix/verifier_v2.ts"), map_location="cpu").eval()
H = np.load(R / "res/redream/noebm_s43_step_20000_s0_seed0_hold40.npz"); j = int(np.nonzero(H["ep"] == EP)[0][0]); fire = int(H["fire"][j])
mov = np.load(EV / "step_20000_s0.npz")["frames"][EP, [fire + d for d in DT]]; hold = H["frames"][j, [fire + d for d in DT]]
pv = lambda x: V(torch.from_numpy(np.ascontiguousarray(x)))[:, 2].detach().numpy()
rows = (("Policy\nacts on", mov, pv(mov)), ("Arms\nheld still", hold, pv(hold)))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
fig, ax = plt.subplots(2, len(DT), figsize=(3.5, 1.62), gridspec_kw=dict(wspace=0.04, hspace=0.32, left=0.165, right=0.995, top=0.9, bottom=0.08))
for r, (name, fr, p) in enumerate(rows):
    for c, d in enumerate(DT):
        a = ax[r, c]; a.imshow(fr[c][22:102, 26:116]); a.set_xticks([]); a.set_yticks([])
        col = "#2a9d4b" if p[c] >= .5 else "#d1342f"
        for s in a.spines.values(): s.set_edgecolor(col); s.set_linewidth(1.2)
        a.text(0.5, -0.03, f"p = {p[c]:.2f}", transform=a.transAxes, ha="center", va="top", color=col, fontsize=6.5)
        if r == 0: a.set_title("fire" if d == 0 else f"+{d}", fontsize=7, pad=2)
    ax[r, 0].text(-0.08, 0.5, name, transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=7)
fig.savefig(Path(__file__).resolve().parents[1] / "figs/hold_vs_move.png", dpi=400)
print("fire", fire, "moving", np.round(rows[0][2], 2), "held", np.round(rows[1][2], 2))
