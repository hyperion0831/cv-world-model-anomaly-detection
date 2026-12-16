"""report.py [zeroshot/X.json ...] (2026-12-07): how well a VLM's scores separate the labelled test set (unsure clips left out; labels_user.json, if there, overrides). AUC (with a 90 % bootstrap over START states: clips of one start
look alike) and, at the threshold that lets 5 % of the intact clips through as false alarms (set on the test set itself = flattering), how many squeezed clips are caught: all | missed by GRU + shape rule | missed even with the turn rule."""
import glob, json, sys
from pathlib import Path
import numpy as np
V = Path(__file__).resolve().parents[2] / "outputs/vlm_testset_20261207"


def auc(p, n):
    r = np.argsort(np.argsort(np.r_[p, n], kind="stable")) + 1.; x = np.r_[p, n]
    for u in np.unique(x):
        r[x == u] = r[x == u].mean()
    return (r[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))


if __name__ == "__main__":
    C = json.load(open(V / "testset.json")); u = V / "labels_user.json"; U = json.load(open(u)) if u.exists() else {}
    for c in C:
        c["label"] = U.get(c["id"], c["label"])
    S, I = [c for c in C if c["label"] == "squeezed"], [c for c in C if c["label"] == "intact"]; miss = [c for c in S if not c["alarm"]]; hard = [c for c in miss if c["max"]["turn1"] <= 60]; print(f"squeezed {len(S)} (missed by GRU+shape {len(miss)}, also by the turn rule {len(hard)}: {[c['id'] for c in hard]}) | intact {len(I)}")
    for f in sys.argv[1:] or sorted(glob.glob(str(V / "zeroshot/*.json"))):
        D = json.load(open(f)); D["mean"] = {i: np.mean([D[p][i] for p in D], 0).tolist() for i in D[next(iter(D))]}
        for p, R in D.items():
            s = {i: max(v) for i, v in R.items()}; a = np.array([s[c["id"]] for c in S]); b = np.array([s[c["id"]] for c in I]); t = np.sort(b)[-int(.05 * len(b)) - 1]; rng = np.random.default_rng(0); B = []
            for _ in range(500):
                k = rng.choice(20, 20); A2, B2 = (np.concatenate([x[np.array([c["start"] for c in Y]) == j] for j in k]) for x, Y in ((a, S), (b, I)))
                if len(A2) and len(B2):
                    B.append(auc(A2, B2))
            kinds = {k: (sum(s[c["id"]] > t for c in S if c["kind"] == k), sum(c["kind"] == k for c in S)) for k in ("互换", "融化", "缺块")}
            print(f"{Path(f).stem:24s} {p:8s} AUC {auc(a, b):.3f} [{np.percentile(B, 5):.2f}, {np.percentile(B, 95):.2f}] | says bad at 0: squeezed {(a > 0).sum()}/{len(a)} intact {(b > 0).sum()}/{len(b)} | at 5 % false alarms (thr {t:.2f}): all {(a > t).sum()}/{len(a)} missed {sum(s[c['id']] > t for c in miss)}/{len(miss)} hard {sum(s[c['id']] > t for c in hard)}/{len(hard)} | {kinds}")
