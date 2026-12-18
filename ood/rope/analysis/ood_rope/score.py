"""score.py (2026-12-16): per-frame scores of every source in res/masks -> res/scores/<source>.npz. Nothing here is fitted to dreams.
  rope_shape  VAE (real rope masks) error, 1 - IoU of dilated reconstruction and mask               "could a real rope mask look like this?"
  rope_jump   1 - IoU of the 5x5-dilated masks of this and the previous frame (0 at t = 0)          "did the rope change more in one step than real ropes do?"
  clip_shape  largest VAE (real clip-instance crops) error over this frame's clip instances (score >= 0.5; 0 if none)
  rope_rel    rope area / median of the episode's first 5 frames (diagnostic only)
~/venvs/sam3_est python code/score.py [names...]"""
import sys, glob
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent)); import vae as V
O = V.O; S = O / "res/scores"; S.mkdir(exist_ok=True)


@torch.no_grad()
def jump(R):
    out = np.zeros(len(R), np.float32)
    for b in range(1, len(R), 4096):
        e = min(len(R), b + 4096); x = torch.as_tensor(R[b - 1:e], device=V.dev).float(); d = F.max_pool2d(x[:, None], 5, 1, 2)[:, 0]; out[b:e] = (1 - V.iou(d[1:], d[:-1])).cpu().numpy()
    return out


def run(name, nets):
    z = np.load(V.M / f"{name}.npz"); R = V.unpack(z["rope"]); L = z["ep_len"]; st = np.r_[0, np.cumsum(L)[:-1]]
    rs, rz = V.score(nets["rope"], R); j = jump(R); j[st] = 0
    k = z["ci_score"] >= .5; cs = np.zeros(len(R), np.float32)
    if k.any():
        s, _ = V.score(nets["clip"], V.unpack(z["ci_crop"][k], 48)); np.maximum.at(cs, z["ci_frame"][k], s)
    a = R.reshape(len(R), -1).sum(1).astype(np.float32); rel = np.zeros_like(a)
    for s0, l in zip(st, L):
        rel[s0:s0 + l] = a[s0:s0 + l] / max(np.median(a[s0:s0 + 5]), 1)
    np.savez(S / f"{name}.npz", rope_shape=rs, rope_jump=j, clip_shape=cs, rope_rel=rel, rope_z=rz.astype(np.float16), ep_len=L)


if __name__ == "__main__":
    nets = {k: V.load(k) for k in ("rope", "clip")}
    for f in sorted(glob.glob(str(V.M / "*.npz"))):
        n = Path(f).stem
        if (sys.argv[1:] and n not in sys.argv[1:]) or ((S / f"{n}.npz").exists() and (S / f"{n}.npz").stat().st_mtime > Path(f).stat().st_mtime and (S / f"{n}.npz").stat().st_mtime > (O / "res/vae_rope.pt").stat().st_mtime):
            continue
        run(n, nets); print("scored", n, flush=True)
