"""calib_rope_why.py (2026-12-21): why do larger random calibration sets catch fewer broken windows (calib_rope.py, pool "all")?  Where do the paper's
thresholds sit among the episode peaks of all real training episodes, which signal carries the catches, which episodes are the outliers.  Prints only."""
import io, contextlib, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
src = (Path(__file__).parent / "calib_rope.py").read_text().split("rng = np.random")[0]
exec(compile(src, str(Path(__file__).parent / "calib_rope.py"), "exec"))
T = thr(P["cal"]); ids = np.load(V.M / "real_train.npz")["episode_ids"]
for j, k in enumerate(K):
    x = RT[:, j]; print(f"\n{k}: paper line {T[j]:.3f} | all {len(x)} episodes: over it {(x > T[j]).sum()} ({(x > T[j]).mean():.1%}), calibration only {(x[cal] > T[j]).sum()}/36, non-calibration {(x[~cal] > T[j]).sum()}/{(~cal).sum()}")
    print("  quantiles of the episode peak 50 / 80 / 90 / 95 / 97 / 99 %:", np.quantile(x, [.5, .8, .9, .95, .97, .99]).round(3), "max", x.max().round(3))
    o = np.argsort(-x)[:12]; print("  top episodes (id, condition = id // 25, peak):", [(int(ids[i]), int(ids[i] // 25), float(x[i].round(3)), "cal" if cal[i] else "") for i in o])
    print(f"  labelled windows over the paper line: broken {(W[br, j] > T[j]).sum()}/{br.sum()}, intact {(W[~br, j] > T[j]).sum()}/{(~br).sum()}; broken scores sorted {np.sort(W[br, j]).round(2)}")
print("\nbroken windows caught by exactly one signal:", {k: int(((W[br] > T).sum(1) == 1)[(W[br, j] > T[j])].sum()) for j, k in enumerate(K)})
anyover = (RT > T).any(1); print(f"real training episodes with an alarm at the paper's lines: non-calibration {anyover[~cal].sum()}/{(~cal).sum()} ({anyover[~cal].mean():.1%}), calibration {anyover[cal].sum()}/36, real val {(val > T).any(1).sum()}/{len(val)}, BC {(bc > T).any(1).sum()}/{len(bc)}")
for q in (.90, .925, .944, .95, .97): t = np.quantile(RT, q, 0); print(f"  line = the {q:.3f} quantile of all 276 episodes {t.round(3)}: broken caught {(W[br] > t).any(1).sum()}/{br.sum()}, intact {(W[~br] > t).any(1).sum()}/{(~br).sum()}, real val {(val > t).any(1).sum()}/24, BC {(bc > t).any(1).sum()}/50")
