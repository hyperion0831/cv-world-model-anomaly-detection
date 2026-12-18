"""conn.py (2026-12-16): CONNECTIVITY, a second object-agnostic signal next to AREA (ood_rope_20261216). An object that is one piece in the
real data may look split only where something visibly covers it. Per frame:
  R = SAM3 rope mask, A = SAM3 'black robot arm' mask (res/arm), C = SAM3 'black clip' mask (ood_rope res/masks), 128 px.
  pieces = 8-connected components of R with >= MINPX pixels; bridge = R | dilate(A | C, D) (no image border: two arms both reach it);
  pieces are joined if they fall in one component of bridge.  conn = 1 - (rope pixels of the largest joined group) / (all rope pixels).
So conn = 0 when the visible rope is one piece or its pieces meet at an arm / clip, and grows with the rope that is cut off over open table.
Threshold, alarm and evaluation exactly as evaluate.py (2nd largest peak over the 36 real calibration episodes, 2 frames in a row).
-> res/conn/<source>.npz (conn per frame), printed: false alarms, the 123 blind-labelled windows, per checkpoint."""
import glob, json, sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
OR = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/ood_rope_20261216"); sys.path.insert(0, str(OR / "code"))
import evaluate as E, vae as V
O = Path(__file__).resolve().parents[1]; (O / "res/conn").mkdir(parents=True, exist_ok=True)
MINPX, D = 6, int(__import__("os").environ.get("CONN_D", 2))  # 3-5 tried: no fewer false alarms before the fire, more on real val (D=5: 7/24)
WHITE = __import__("os").environ.get("CONN_WHITE", "0") == "1"   # also count the white gripper fingers (res/white, SAM3 'white plastic') as occluders
SUF = f"_D{D}" + ("W" if WHITE else "")
K8 = np.ones((3, 3), bool)


def conn_frame(r, a, c):
    lab, n = ndi.label(r, K8)
    if n <= 1: return 0.
    sz = ndi.sum(r, lab, range(1, n + 1)); keep = [i + 1 for i in range(n) if sz[i] >= MINPX]
    if len(keep) <= 1: return 0.
    br = r | ndi.binary_dilation(a | c, iterations=D); bl, _ = ndi.label(br, K8)
    grp = {}
    for i in keep:
        g = int(np.bincount(bl[lab == i]).argmax()); grp[g] = grp.get(g, 0) + sz[i - 1]
    tot = sum(sz[i - 1] for i in keep); return float(1 - max(grp.values()) / tot)


def compute(name):
    f = O / f"res/conn/{name}{SUF}.npz"
    if f.exists(): return np.load(f)["conn"]
    m = np.load(OR / f"res/masks/{name}.npz"); a = np.load(O / f"res/arm/{name}.npz")
    R = np.unpackbits(m["rope"], -1).astype(bool); C = np.unpackbits(m["clip"], -1).astype(bool); A = np.unpackbits(a["arm"], -1).astype(bool)
    if WHITE: A |= np.unpackbits(np.load(O / f"res/white/{name}.npz")["arm"], -1).astype(bool)
    s = np.array([conn_frame(R[i], A[i], C[i]) for i in range(len(R))], np.float32); np.savez_compressed(f, conn=s, ep_len=m["ep_len"]); return s


def eps(name):
    s = compute(name); L = np.load(OR / f"res/masks/{name}.npz")["ep_len"]; st = np.r_[0, np.cumsum(L)[:-1]]
    return [s[a:a + l].astype(np.float64) for a, l in zip(st, L)]


if __name__ == "__main__":
    _, _, tr, cal = V.split(); C = [e for e, c in zip(eps("real_train"), cal) if c]
    thr = float(sorted(max(E.pers(e)[2:]) for e in C)[-2]); ta = E.thresholds()["rope_area"]
    print(f"conn threshold {thr:.3f} (calibration peaks, top 5: {np.round(sorted(max(E.pers(e)[2:]) for e in C)[-5:], 3)}); area {ta:.3f}")
    first = {}
    for f in sorted(glob.glob(str(O / ("res/white/*.npz" if WHITE else "res/arm/*.npz")))):
        n = Path(f).stem
        if n == "real_train": continue
        A = E.eps(n); first[n] = [(E.first(c, thr), E.first(a["rope_area"], ta)) for c, a in zip(eps(n), A)]
    ev = json.load(open(OR / "res/eval.json"))["src"]
    print("\nfalse alarms on real / BC (episodes with an alarm):")
    for n in [k for k in first if k.startswith(("real", "bc"))]:
        fa = first[n]; print(f"  {n:12s} eps {len(fa)} | conn {sum(c is not None for c, _ in fa)} | area {sum(a is not None for _, a in fa)} | either {sum(c is not None or a is not None for c, a in fa)}")
    # the blind-labelled windows
    K = json.load(open(OR / "res/label/key.json")); cons = json.load(open(OR / "res/label/consensus.json"))
    def over(i, which):
        k = K[i]; n = k["src"]
        if n not in first: return None
        s = {"conn": eps(n)[k["ep"]], "area": E.eps(n)[k["ep"]]["rope_area"]}; th = {"conn": thr, "area": ta}; t0 = k["t0"]
        hit = {}
        for w in ("conn", "area"):
            p = E.pers(s[w]); p[:2] = 0; hit[w] = bool((p[t0:t0 + 8] > th[w]).any())
        return hit["conn"] if which == "conn" else hit["area"] if which == "area" else hit["conn"] or hit["area"]
    print("\nblind-labelled windows with consensus (broken / intact), group by group:")
    for g in "ABCDE":
        I = [i for i in K if K[i]["g"] == g and cons[i] in ("broken", "intact") and K[i]["src"] in first]
        line = f"  {g}: n {len(I):3d} broken {sum(cons[i] == 'broken' for i in I):2d} |"
        for w in ("area", "conn", "either"):
            line += f" {w}: alarm&broken {sum(over(i, w) and cons[i] == 'broken' for i in I):2d} alarm&intact {sum(over(i, w) and cons[i] == 'intact' for i in I):2d} |"
        print(line)
    dream = [i for i in K if K[i]["g"] in "ABCE" and cons[i] in ("broken", "intact") and K[i]["src"] in first]
    for w in ("area", "conn", "either"):
        tp = sum(over(i, w) and cons[i] == "broken" for i in dream); fp = sum(over(i, w) and cons[i] == "intact" for i in dream); fn = sum((not over(i, w)) and cons[i] == "broken" for i in dream)
        print(f"  all dream windows, {w:6s}: alarm&broken {tp} | alarm&intact {fp} | no alarm&broken {fn}")
    print("  the broken windows conn adds / the intact windows it alarms on:")
    for i in dream:
        if over(i, "conn") and not over(i, "area"): print("   ", i, K[i]["g"], K[i]["src"], "ep", K[i]["ep"], "t0", K[i]["t0"], cons[i])
    # per source: episodes alarmed before / at the first fire, after it, at the last frame
    print("\nper source (25 episodes): alarm <= first fire | alarm anywhere | either signal on at the last frame  [area -> area+conn]")
    for n in [k for k in first if not k.startswith(("real", "bc"))]:
        rows = ev[n]; ce = eps(n); A = E.eps(n); last_a = last_e = 0; pre_a = pre_e = any_a = any_e = 0
        for (c, a), r, cs, ar in zip(first[n], rows, ce, A):
            fi = r["fire"]; e1 = min([x for x in (c, a) if x is not None], default=None)
            pre_a += a is not None and fi is not None and a <= fi; pre_e += e1 is not None and fi is not None and e1 <= fi
            any_a += a is not None; any_e += e1 is not None
            pa, pc = E.pers(ar["rope_area"]), E.pers(cs); la = pa[-2] > ta; lc = pc[-2] > thr; last_a += la; last_e += la or lc
        print(f"  {n:34s} pre-fire {pre_a:2d} -> {pre_e:2d} | any {any_a:2d} -> {any_e:2d} | last frame {last_a:2d} -> {last_e:2d}")
    json.dump(dict(thr=thr, first={k: v for k, v in first.items()}), open(O / f"res/conn_eval{SUF}.json", "w"))
