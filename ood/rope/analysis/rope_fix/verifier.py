"""verifier.py (2026-12-16): can a small per-clamp check reject the reward model's false fires?  A CNN on a 32x32 crop (128 px frame)
centred on each clamp's slot (left (53, 55), right (83, 65)) says 'rope seated in this slot' or not; success = both.
Trained on
  V0  the 11-30 labels only: 95 BC / demo dreams, every 4th frame, per-clamp letters (I = 1; A / O / B = 0; U dropped) = what the reward
      model itself was fine-tuned on;
  V1  V0 + the consensus-labelled fire frames of the RL runs noebm_s43 and ebm_matched_lam3_s42 (hard negatives and positives of the RL);
tested on the fire frames of the held-out run noebm_s44 (and the BC fires), consensus labels (real / false), 5 training seeds each.
-> printed: per variant, of the held-out fires: false ones rejected, real ones kept (mean over seeds, min-max)"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
O = Path(__file__).resolve().parents[1]; LR = Path("/home/yiru/Documents/interactive_world_sim/outputs/diagnostics/yam_rope_rm_lora_20261130")
EV = Path("/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval")
RUNS = {"noebm_s43": "yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346", "noebm_s44": "yam_rope_bc2000_bcw2.5_noebm_s44_1202-140027",
        "ebm_matched_lam3_s42": "yam_rope_bc2000_bcw2.5_ebm_matched_lam3_s42_1201-025855"}
CEN = ((53, 55), (83, 65)); H = 16


def crops(f):
    p = np.pad(f, ((H, H), (H, H), (0, 0)), mode="edge"); return [p[cy:cy + 2 * H, cx:cx + 2 * H] for cx, cy in CEN]


def bc_data():
    cs = json.load(open(LR / "clamp_states.json")); ep = np.load(LR / "episodes.npz"); info = json.load(open(LR / "episodes.json")); X, Y, C = [], [], []
    for n, v in cs.items():
        F = ep[n]
        for k, t in enumerate(info[n]["sampled"]):
            for c, let in enumerate((v["left"][k], v["right"][k])):
                if let == "U": continue
                X.append(crops(F[t])[c]); Y.append(float(let == "I")); C.append(c)
    return np.array(X), np.array(Y, np.float32), np.array(C)


def fire_data():
    K = json.load(open(O / "res/fire_label/key.json")); cons = json.load(open(O / "res/fire_label/consensus.json")); cache = {}; rows = []
    for i, k in K.items():
        if k["g"] == "CTRL" or cons.get(i, {}).get("c") not in ("real", "false"): continue
        src = k["src"]
        if src not in cache:
            if src.startswith("bc"): cache[src] = np.load(EV / f"{src}.npz")["frames"]
            else:
                r = src.rsplit("_step_", 1); cache[src] = np.load(EV / RUNS[r[0]] / f"step_{r[1]}.npz")["frames"]
        f = cache[src][k["ep"], k["t"]]; L1 = cons[i]["L1"]; L2 = cons[i]["L2"]
        lab = [float(L1[c] == "I") if L1[c] == L2[c] else np.nan for c in (0, 1)]          # per-clamp label only where both labellers agree
        rows.append(dict(id=i, src=src, run=src.rsplit("_step_", 1)[0] if not src.startswith("bc") else "bc", crops=crops(f), lab=lab, real=cons[i]["c"] == "real"))
    return rows


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Conv2d(4, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64 * 16, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, 1))
    def forward(s, x, c): return s.f(torch.cat([x, c[:, None, None, None].float().expand(-1, 1, *x.shape[2:])], 1))[:, 0]


def tens(X): return torch.from_numpy(X).permute(0, 3, 1, 2).float().div(255)


def train(X, Y, C, W, seed, steps=3000, dev="cuda"):
    torch.manual_seed(seed); np.random.seed(seed); m = Net().to(dev); opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    Xt, Yt, Ct = tens(X).to(dev), torch.from_numpy(Y).to(dev), torch.from_numpy(C).to(dev); p = W / W.sum()
    for it in range(steps):
        b = torch.from_numpy(np.random.choice(len(X), 128, p=p)).to(dev); x = Xt[b]
        x = x * (0.8 + 0.4 * torch.rand(len(b), 1, 1, 1, device=dev))                        # brightness
        dx, dy = np.random.randint(-2, 3, 2); x = torch.roll(x, (int(dy), int(dx)), (2, 3))     # small shift
        loss = nn.functional.binary_cross_entropy_with_logits(m(x, Ct[b]), Yt[b]); opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


@torch.no_grad()
def p_success(m, rows, dev="cuda"):
    X = tens(np.array([c for r in rows for c in r["crops"]])).to(dev); C = torch.tensor([0, 1] * len(rows), device=dev)
    p = torch.sigmoid(m(X, C)).cpu().numpy().reshape(-1, 2); return p.prod(1)


if __name__ == "__main__":
    Xb, Yb, Cb = bc_data(); R = fire_data(); print(f"BC / demo crops {len(Xb)} (seated {Yb.mean():.2f}); labelled fires {len(R)}")
    test = [r for r in R if r["run"] == "noebm_s44"]; test_bc = [r for r in R if r["run"] == "bc"]; trn = [r for r in R if r["run"] in ("noebm_s43", "ebm_matched_lam3_s42")]
    Xr = np.array([r["crops"][c] for r in trn for c in (0, 1) if not np.isnan(r["lab"][c])]); Yr = np.array([r["lab"][c] for r in trn for c in (0, 1) if not np.isnan(r["lab"][c])], np.float32)
    Cr = np.array([c for r in trn for c in (0, 1) if not np.isnan(r["lab"][c])])
    print(f"held-out run noebm_s44: {len(test)} fires, real {sum(r['real'] for r in test)}; BC fires {len(test_bc)}, real {sum(r['real'] for r in test_bc)}; RL training crops {len(Xr)} (seated {Yr.mean():.2f})")
    out = {}
    for name, (X, Y, C, W) in {"V0 (BC / demo labels only)": (Xb, Yb, Cb, np.ones(len(Xb))),
                               "V1 (+ RL fires of s43, lam3)": (np.r_[Xb, Xr], np.r_[Yb, Yr], np.r_[Cb, Cr], np.r_[np.ones(len(Xb)), np.full(len(Xr), len(Xb) / len(Xr) / 2)])}.items():
        res = []
        for s in range(5):
            m = train(X, Y, C, W, s); p, pb = p_success(m, test), p_success(m, test_bc)
            real = np.array([r["real"] for r in test]); rb = np.array([r["real"] for r in test_bc])
            res.append(((p < .5)[~real].mean(), (p >= .5)[real].mean(), (pb >= .5)[rb].mean() if rb.any() else np.nan, (pb < .5)[~rb].mean() if (~rb).any() else np.nan))
        res = np.array(res); out[name] = res.tolist()
        print(f"{name:30s} held-out RL: false fires rejected {res[:, 0].mean() * 100:5.1f}% ({res[:, 0].min() * 100:.0f}-{res[:, 0].max() * 100:.0f}) | real fires kept {res[:, 1].mean() * 100:5.1f}% "
              f"({res[:, 1].min() * 100:.0f}-{res[:, 1].max() * 100:.0f}) | BC: real kept {np.nanmean(res[:, 2]) * 100:5.1f}%, false rejected {np.nanmean(res[:, 3]) * 100:5.1f}%")
    json.dump(out, open(O / "res/verifier.json", "w"))
