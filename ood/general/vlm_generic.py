"""The untrained VLM again, its two 8-frame windows picked WITHOUT anything T-specific (GRU score and VAE error only; the first run's windows also used the T's turn and the T template)."""
import json, sys
from pathlib import Path
import numpy as np
R = Path("/home/yiru/Documents/iws_dice"); sys.path.insert(0, str(R)); O = R / "outputs/diagnostics/ood_general_20261208"
from ood.vlm import zeroshot as z
from ood.vlm.candidates import peaks
P = json.load(open(O/"signals.json"))["per_step"]; T = json.load(open(z.V/"testset.json")); moved = 0
for c in T:
    s = P[c["id"]]; q = peaks(np.maximum(np.array(s["GRU"])/2.767, np.array(s["AE"])/.163)); moved += abs(q[0]-c["peaks"][0]) > 4; c["peaks"] = q
print("first window moved by > 4 steps in", moved, "of", len(T)); (O/"vt").mkdir(exist_ok=True); (O/"vt/testset.json").write_text(json.dumps(T))
for n in ("testset",):
    l = O/"vt"/n
    if not l.exists(): l.symlink_to(z.V/n)
z.V = O/"vt"; z.main()
