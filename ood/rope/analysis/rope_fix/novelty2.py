"""novelty2.py: fairer test of 'novelty comes BEFORE the break' on res/novelty.npz: among RL steps after the fire and before any alarm
(the episode still intact), does high novelty at t raise the chance that the first area alarm starts within the next 10 steps?"""
from pathlib import Path
import numpy as np
O = Path(__file__).resolve().parents[1]; z = np.load(O / "res/novelty.npz"); K = ("pos6", "pos3L", "pos3R", "pv12")
src = z["src"].astype(str); rl = ~np.char.startswith(src, "bc"); t, fire, fa = z["t"], z["fire"], z["first_alarm"]
risk = rl & (fire > 0) & (t > fire) & ((fa < 0) | (t < fa))                 # intact, after the fire
soon = (fa > 0) & (fa - t >= 1) & (fa - t <= 10)
print(f"at-risk steps {risk.sum()}, base rate of an alarm onset within 10 steps {soon[risk].mean() * 100:.1f}%")
for k in K:
    x = z[k]; q = float(z[f"q99_{k}"])
    for lo, hi in ((0, .5), (.5, 1), (1, 1.5), (1.5, 99)):
        m = risk & (x >= lo * q) & (x < hi * q)
        print(f"  {k:5s} {lo:3.1f}-{hi:4.1f} x q99: steps {m.sum():6d}  onset within 10 steps {soon[m].mean() * 100 if m.sum() else float('nan'):5.1f}%")
# same with novelty measured in the 10 steps BEFORE the fire (does the RL's pre-fire path predict a break later?)
