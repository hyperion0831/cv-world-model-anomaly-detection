"""extract_arm.py (2026-12-16): SAM3 'black robot arm' masks (tile 3, score >= 0.12 = lower than the rope's 0.3: at 0.3 the arm at the
right edge is missed in about half the frames, probe_arm.py) of every frame of the same sources as ood_rope_20261216/res/masks
-> res/arm/<source>.npz  arm (N,128,16) packbits, arm_n (N,) instances, ep_len.   ~/venvs/sam3_est python code/extract_arm.py [substrings]"""
import sys, time
from pathlib import Path
import numpy as np
D = "/home/yiru/Documents/iws_dice/outputs/diagnostics/ood_rope_20261216/code"; sys.path.insert(0, D)
from seg import Seg
import extract as X
import os; PROMPT = os.environ.get("PROMPT", "black robot arm"); THR = float(os.environ.get("THR", .12)); OUT = os.environ.get("OUT", "arm")
O = Path(__file__).resolve().parents[1] / f"res/{OUT}"; O.mkdir(parents=True, exist_ok=True)
if __name__ == "__main__":
    arm = Seg(PROMPT, 3, THR, 128, keep=False); only = sys.argv[1:]
    for name, get in X.sources():
        if (only and not any(o in name for o in only)) or (O / f"{name}.npz").exists():
            continue
        t = time.time(); F, L, meta = get(); u, I = arm.run(F)
        np.savez_compressed(O / f"{name}.npz", arm=np.packbits(u, -1), arm_n=np.array([len(i) for i in I], np.int16), ep_len=L)
        print(name, len(F), "frames", f"{time.time() - t:.0f} s", "cover", round(float(u.mean()), 3), flush=True)
