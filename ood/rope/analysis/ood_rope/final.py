"""final.py (2026-12-16): the detector kept = rope_area alone (the only signal with blind-label hits; see agree.py), per source:
episodes that fired, median first fire, episodes with an area alarm at any step, with an alarm before or at the first fire (what RL training sees), and with the
alarm on at the last frame (the frame the end-of-episode metrics of experiment.md 4.1 read). -> res/final.md"""
import json, sys, re
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import evaluate as EV
O = Path(__file__).resolve().parents[1]; thr = EV.thresholds()["rope_area"]; ev = json.load(open(O / "res/eval.json"))
key = lambda n: (0 if n.startswith("real") else 1 if n.startswith("bc") else 2, re.sub(r"_step\d+.*", "", n), int(re.search(r"step(\d+)", n)[1]) if "step" in n else 0, n)
L = [f"area threshold: alarm when the rope's visible area < {1 - thr:.2f} x its start for 2 frames in a row (from the 36 real calibration episodes)", "",
     "| source | episodes | fired (median step) | area alarm, any step | alarm before / at the fire | alarm on at the last frame |", "|---|---|---|---|---|---|"]
for n in sorted(ev["src"], key=key):
    E = EV.eps(n); rows = ev["src"][n]; al = [EV.first(e["rope_area"], thr) for e in E]; last = [bool((EV.pers(e["rope_area"])[-6:-1] > thr).any()) for e in E]
    fired = [r["fire"] for r in rows if r["fire"] is not None]
    pre = sum(a is not None and r["fire"] is not None and a <= r["fire"] for a, r in zip(al, rows))
    L.append(f"| {n} | {len(E)} | " + (f"{len(fired)} ({np.median(fired):.0f})" if fired else "-") + f" | {sum(a is not None for a in al)} | " + (f"{pre}" if fired else "-") + f" | {sum(last)} |")
(O / "res/final.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
