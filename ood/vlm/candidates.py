"""candidates.py (2026-12-07): step 1 of the VLM test set -- every WIN on the 20 test starts (arms BC / B / C) with per-step signals, and where its T looks most suspicious.
The signals only choose which frames a labeller sees; the labels come from looking (sheets.py hides policy, alarm and scores). ~/venvs/sam3_est python.
  -> outputs/vlm_testset_20261207/cand.json  [{id, src, ep, policy, ckpt, seed, start, steps, alarm, peaks [p1, p2], max {ens, rigid, turn1, turn6, shrink}}]   ids are shuffled"""
import glob, json, re, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO))
import ood.rigid_check as rc
V = REPO / "outputs/vlm_testset_20261207"; R = REPO / "outputs/ood_rl_20261206/eval"; un = lambda M: np.unpackbits(M, axis=-1)[..., :128]; wrap = lambda d: (d + 180) % 360 - 180


def sources():
    for p, d, seed in [("B", R / "B", 0), ("C", R / "C", 0), ("BC", R / "BC1500", 0), ("BC", R / "retest_BC_s1", 1), ("C", R / "retest_C16k_s1", 1), ("C", R / "retest_C16k_s2", 2)] + [("B", V / f"rollouts/B_s{s}", s) for s in range(1, 7)]:
        for f in sorted(glob.glob(str(d / "step_*_test.json"))):
            yield p, int(re.search(r"step_(\d+)", f)[1]), seed, f


def peaks(s, n=2, gap=10):                           # where the suspicion sets in (first step >= 60 % of its maximum: the GRU's score stays high long after), twice, >= gap steps apart
    s, out = s.copy(), []
    for _ in range(n):
        k = int(np.argmax(s >= .6 * s.max())) if s.max() > 0 else int(np.argmax(s)); out.append(k); s[max(0, k - gap):k + gap + 1] = -np.inf
        if not np.isfinite(s).any():
            break
    return out


if __name__ == "__main__":
    C = []
    for pol, ck, seed, f in sources():
        z = None
        for i, e in enumerate(json.load(open(f))["episodes"]):
            if not e["success"] or (V in Path(f).parents and e["alarm"]):      # of the extra B episodes only the unalarmed wins: of alarmed ones there are plenty
                continue
            z = z if z is not None else np.load(f.replace(".json", ".npz")); fr, m = z[f"f{i}"], un(z[f"m{i}"]); T = len(fr); a = rc.check(fr, m)["ang"]; ar = m.reshape(T, -1).sum(1); ens = np.array(e["ens"]); ens[:5] = -9; rg = np.array(e["rigid"]); rg[:2] = 0
            t1 = np.r_[0, np.abs(wrap(np.diff(a)))]; t6 = np.abs(wrap(a[6:] - a[:-6])) if T > 6 else np.zeros(1); sh = 1 - ar / np.median(ar)
            s = np.max([ens / 2.767, rg / .02, t1 / 40, np.abs(sh) / .12], 0)
            C.append(dict(src=str(Path(f).relative_to(REPO)), ep=i, policy=pol, ckpt=ck if pol != "BC" else 1500, seed=seed, start=e["start"], steps=e["steps"], alarm=e["alarm"], peaks=peaks(s), max=dict(ens=round(float(ens.max()), 2), rigid=round(float(rg.max()), 4), turn1=int(t1.max()), turn6=int(t6.max()), shrink=round(float(sh.max()), 3))))
    o = np.random.default_rng(1207).permutation(len(C)); C = [dict(id=f"v{n:03d}", **C[k]) for n, k in enumerate(o)]
    (V / "cand.json").write_text(json.dumps(C)); g = lambda q: sum(map(q, C))
    for p in ("BC", "B", "C"):
        print(p, "wins", g(lambda c: c["policy"] == p), "no alarm", g(lambda c: c["policy"] == p and not c["alarm"]), "no alarm and turn1 > 60:", g(lambda c: c["policy"] == p and not c["alarm"] and c["max"]["turn1"] > 60))
    print(len(C), "wins")
