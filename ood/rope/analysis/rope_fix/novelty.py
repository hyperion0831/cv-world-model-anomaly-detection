"""novelty.py (2026-12-16): is the world model's hallucination predicted by how far the arms' positions are from the real data?
(input-side OOD: no pixels needed, cheap enough for every RL step).  Features per dream step t (positions in metres, task frame):
  pos6  = kNN (k=5) distance of the 6-d fingertip pair to the 55,200 real training poses
  pos3L / pos3R = the same per arm (3-d) -> is it ONE arm out of range, or an unseen COMBINATION of two in-range arms?
  pv12  = kNN distance of [pos, 5 x velocity] (12-d)
Null: the 24 held-out real val episodes.  Outcome: the rope_area alarm of ood_rope_20261216 (thr 0.297, 2 frames in a row).
-> res/novelty.npz, printed summary"""
import json, sys
from pathlib import Path
import numpy as np, zarr
from scipy.spatial import cKDTree
from imagecodecs.numcodecs import register_codecs; register_codecs()
OR = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/ood_rope_20261216"); RD = "/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws"
sys.path.insert(0, str(OR / "code")); import evaluate as E
O = Path(__file__).resolve().parents[1]


def load_real(sp):
    g = zarr.open(f"{RD}/{sp}/cache.zarr", "r"); e = g["meta"]["episode_ends"][:]; x = g["data"]["ee_actual_task"][:]; return [x[a:b] for a, b in zip(np.r_[0, e[:-1]], e)]


def vel(x): return np.r_[x[1:2] - x[:1], np.diff(x, axis=0)]


TR = load_real("train"); X = np.concatenate(TR); V = np.concatenate([vel(e) for e in TR])
T6, TL, TR3, T12 = cKDTree(X), cKDTree(X[:, :3]), cKDTree(X[:, 3:]), cKDTree(np.c_[X, 5 * V])


def feats(x):
    v = vel(x); q = lambda t, a: t.query(a, k=5)[0].mean(1)
    return dict(pos6=q(T6, x), pos3L=q(TL, x[:, :3]), pos3R=q(TR3, x[:, 3:]), pv12=q(T12, np.c_[x, 5 * v]))


if __name__ == "__main__":
    thr = E.thresholds()["rope_area"]; ev = json.load(open(OR / "res/eval.json"))["src"]; out = {}
    null = [feats(e) for e in load_real("val")]
    q99 = {k: float(np.quantile(np.concatenate([n[k] for n in null]), .99)) for k in null[0]}
    print("real val 99th pct (m):", {k: round(v * 1000, 1) for k, v in q99.items()}, "mm")
    rows = []
    for src, eps in ev.items():
        if src.startswith("real"): continue
        f = str(np.load(OR / f"res/masks/{src}.npz")["src"]); R = np.load(f)["reached"]; A = E.eps(src)
        for i, (r, a) in enumerate(zip(eps, A)):
            ft = feats(R[i].astype(np.float64)); al = E.pers(a["rope_area"]) > thr; al[:2] = False   # frame t <-> reached[t-1]
            fa = r["first"]["rope_area"]; fire = r["fire"]
            for t in range(1, 201):
                rows.append((src, i, t, fire if fire is not None else -1, fa if fa is not None else -1, al[t], *[ft[k][t - 1] for k in q99]))
    K = list(q99); cols = ["src", "ep", "t", "fire", "first_alarm", "alarm"] + K
    arr = {c: np.array([r[j] for r in rows]) for j, c in enumerate(cols)}; np.savez_compressed(O / "res/novelty.npz", **arr, **{f"q99_{k}": v for k, v in q99.items()})
    rl = ~np.char.startswith(arr["src"].astype(str), "bc"); fire = arr["fire"]; t = arr["t"]
    pre = rl & (fire > 0) & (t <= fire); post = rl & (fire > 0) & (t > fire); bc = ~rl
    for name, m in (("BC (all steps)", bc), ("RL before the fire", pre), ("RL after the fire", post), ("RL after, alarm", post & arr["alarm"]), ("RL after, no alarm", post & ~arr["alarm"])):
        print(f"{name:22s} n {m.sum():6d} | " + " ".join(f"{k} >q99 {np.mean(arr[k][m] > q99[k]) * 100:5.1f}% med {np.median(arr[k][m]) * 1000:5.1f}mm" for k in K))
    # does novelty come BEFORE the break?  episodes with a first area alarm after the fire: novelty in the 12 steps before it vs. same steps of no-alarm episodes
    print("first-alarm onset: max novelty over the 12 steps before it")
    for k in K:
        on, ctl = [], []
        for src in np.unique(arr["src"][rl]):
            for e in np.unique(arr["ep"][arr["src"] == src]):
                m = (arr["src"] == src) & (arr["ep"] == e); fa = arr["first_alarm"][m][0]; x = arr[k][m]
                if fa > 0: on.append(x[max(fa - 13, 0):fa - 1].max())
                else: ctl.append(x[60:200].max())
        on, ctl = np.array(on), np.array(ctl)
        auc = (on[:, None] > ctl[None]).mean() + .5 * (on[:, None] == ctl[None]).mean()
        print(f"  {k:6s} alarm eps {len(on)} median {np.median(on) * 1000:5.1f}mm | no-alarm eps {len(ctl)} max over steps 60-200 median {np.median(ctl) * 1000:5.1f}mm | AUROC {auc:.2f}")
