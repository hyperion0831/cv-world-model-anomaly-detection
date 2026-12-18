"""export_verifier.py (2026-12-16): the clamp verifier used INSIDE the RL (user 12-16: "第一条开跑" = success = head AND verifier, hold,
detector alarm ends the episode).  V2 = V1's recipe (verifier.py) trained on the 11-30 BC / demo labels + the consensus-labelled fire
frames of ALL three RL runs (noebm_s43, noebm_s44, ebm_matched_lam3_s42); 3 training seeds, averaged.  Exported as one TorchScript
module: forward(frames uint8 (B,128,128,3) RGB) -> (B,3) float = [p_left_seated, p_right_seated, p_success]; p_success = mean over the
seeds of p_left * p_right; the RL calls it seated when p_success >= 0.5.  -> res/rl_fix/verifier_v2.ts"""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent)); import verifier as V


class Exported(nn.Module):
    def __init__(s, nets):
        super().__init__(); s.nets = nn.ModuleList([n.f for n in nets])          # the Sequential of each verifier.Net

    def forward(s, frames: torch.Tensor) -> torch.Tensor:
        x = frames.permute(0, 3, 1, 2).float() / 255.0
        x = nn.functional.pad(x, (16, 16, 16, 16), mode="replicate")
        cl = x[:, :, 55:87, 53:85]; cr = x[:, :, 65:97, 83:115]          # crops centred at (53,55) and (83,65), as verifier.crops
        B = frames.shape[0]; X = torch.cat([cl, cr], 0); C = torch.cat([torch.zeros(B, dtype=torch.long, device=frames.device),
                                                                        torch.ones(B, dtype=torch.long, device=frames.device)], 0)
        pl = torch.zeros(B, device=frames.device); pr = torch.zeros(B, device=frames.device); ps = torch.zeros(B, device=frames.device)
        for m in s.nets:
            cc = C.float()[:, None, None, None].expand(-1, 1, 32, 32); p = torch.sigmoid(m(torch.cat([X, cc], 1))[:, 0]); a = p[:B]; b = p[B:]; pl = pl + a; pr = pr + b; ps = ps + a * b
        n = float(len(s.nets)); return torch.stack([pl / n, pr / n, ps / n], 1)


if __name__ == "__main__":
    Xb, Yb, Cb = V.bc_data(); R = V.fire_data(); trn = [r for r in R if r["run"] != "bc"]
    sel = [(r, c) for r in trn for c in (0, 1) if not np.isnan(r["lab"][c])]
    Xr = np.array([r["crops"][c] for r, c in sel]); Yr = np.array([r["lab"][c] for r, c in sel], np.float32); Cr = np.array([c for _, c in sel])
    X, Y, C = np.r_[Xb, Xr], np.r_[Yb, Yr], np.r_[Cb, Cr]; W = np.r_[np.ones(len(Xb)), np.full(len(Xr), len(Xb) / len(Xr) / 2)]
    print(f"BC / demo crops {len(Xb)}, RL fire crops {len(Xr)} (seated {Yr.mean():.2f}) from {len(trn)} fires")
    nets = [V.train(X, Y, C, W, s).cpu() for s in range(3)]
    ex = torch.jit.script(Exported(nets).eval()); out = V.O / "res/rl_fix/verifier_v2.ts"; ex.save(str(out))
    # check: the exported module = verifier.p_success averaged, on the BC fires (not used for training)
    test = [r for r in R if r["run"] == "bc"]; ref = np.mean([V.p_success(m.cuda(), test) for m in nets], 0)
    EV = V.EV; fr = np.stack([np.load(EV / f"{r['src']}.npz")["frames"][int(V.json.load(open(V.O / 'res/fire_label/key.json'))[r['id']]['ep']),
                                                                          int(V.json.load(open(V.O / 'res/fire_label/key.json'))[r['id']]['t'])] for r in test])
    got = torch.jit.load(str(out)).cuda()(torch.from_numpy(fr).cuda())[:, 2].detach().cpu().numpy()
    real = np.array([r["real"] for r in test])
    print(f"saved {out}; max |exported - reference| on {len(test)} BC fires = {np.abs(got - ref).max():.2e}; BC fires: real kept "
          f"{(got >= .5)[real].mean():.2f}, false rejected {(got < .5)[~real].mean():.2f}")
