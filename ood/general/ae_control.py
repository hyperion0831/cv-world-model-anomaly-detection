"""Is the VAE error's AUC of 0.999 real? (a) within one policy; (b) the steps BEFORE the break vs intact clips (pinching without a break); (c) when it fires; (d) clean data that the threshold never saw."""
import json, sys, glob
from pathlib import Path
import numpy as np
R = Path("/home/yiru/Documents/iws_dice"); sys.path.insert(0, str(R)); sys.path.insert(0, str(R/"outputs/diagnostics/ood_general_20261208")); V = R / "outputs/vlm_testset_20261207"
from ood.vlm.report import auc
D = json.load(open(R/"outputs/diagnostics/ood_general_20261208/signals.json")); T = json.load(open(V/"testset.json")); P = D["per_step"]; M = {c["id"]: max(P[c["id"]]["AE"]) for c in T}
S = [c for c in T if c["label"]=="squeezed"]; I = [c for c in T if c["label"]=="intact"]; U=[c for c in T if c["label"]=="unsure"]
v = lambda Y: np.array([M[c["id"]] for c in Y])
for p in ("B","C","BC"):
    a, b = [c for c in S if c["policy"]==p], [c for c in I if c["policy"]==p]; print("within", p, len(a), len(b), "AUC", round(auc(v(a), v(b)),3) if a and b else None, "bad min/med", np.round([v(a).min(), np.median(v(a))],3), "intact med/max", np.round([np.median(v(b)), v(b).max()],3))
print("intact peaks, top 12:", np.sort(v(I))[-12:].round(3)); print("squeezed peaks, lowest 12:", np.sort(v(S))[:12].round(3)); print("unsure:", np.sort(v(U)).round(3))
# swap: step of the one-step jump, from the turn angle is T-specific but fine for a CHECK
import ood.rigid_check as rc; un = lambda m: np.unpackbits(m, axis=-1)[..., :128]
pre, at = [], []
for c in S:
    if c["kind"]!="互换": continue
    z = np.load(V/f"testset/{c['id']}.npz"); a = rc.check(z["frames"], un(z["masks"]))["ang"]; t = np.r_[0, np.abs((np.diff(a)+180)%360-180)]; j = int(np.argmax(t>60)) if (t>60).any() else None
    if j is None or j < 8: continue
    e = np.array(P[c["id"]]["AE"]); pre.append(e[:j-4].max()); at.append((e[max(0,j-4):j+8].max(), int(np.argmax(e>.163))-j if (e>.163).any() else None))
pre = np.array(pre); w = np.array([x for x,_ in at]); lag=[l for _,l in at if l is not None]
print(f"swap clips {len(pre)}: VAE error up to 5 steps before the jump vs intact: AUC {auc(pre, v(I)):.3f} (0.5 = no pinch artefact), over 0.163 before: {(pre>.163).sum()} | around the jump vs before: AUC {auc(w, pre):.3f}, over 0.163: {(w>.163).sum()} | first crossing minus jump step: median {np.median(lag)}, {np.percentile(lag,[10,90])}")
