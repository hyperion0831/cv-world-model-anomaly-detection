"""calib_rope_outliers.py (2026-12-21): the real training episodes over the paper's lines: alarms per condition, and a sheet of the peak frame (left: frame 0,
right: peak frame) of the top 5 per signal -> fig/check_calib_outliers.png (for me, not a paper figure).  Also: stratified redraws of the calibration set
(3 of every condition, like the paper's 5th / 12th / 19th)."""
import sys
from pathlib import Path
import numpy as np, cv2, zarr
from imagecodecs.numcodecs import register_codecs; register_codecs()
src = (Path(__file__).parent / "calib_rope.py").read_text().split("rng = np.random")[0]; exec(compile(src, str(Path(__file__).parent / "calib_rope.py"), "exec"))
T = thr(P["cal"]); z = np.load(V.M / "real_train.npz"); ids, L = z["episode_ids"], z["ep_len"]; st = np.r_[0, np.cumsum(L)[:-1]]; cond = ids // 25; over = RT > T
print("condition: episodes, non-calibration with an alarm (area / conn / drift / any)")
for c in np.unique(cond): m = (cond == c) & ~cal; print(f"  {c:2d}: {m.sum():3d} | {over[m, 0].sum():2d} {over[m, 1].sum():2d} {over[m, 2].sum():2d} | {over[m].any(1).sum():2d}")
rng = np.random.default_rng(1); res = []
for _ in range(1000):
    ix = np.concatenate([rng.choice(np.where(cond == c)[0], 3, replace=False) for c in np.unique(cond)]); t = thr(RT[ix]); rest = np.setdiff1d(np.arange(len(RT)), ix); res.append(ev(t) + [float((RT[rest] > t).any(1).mean())])
R = np.array(res); print("stratified redraws of 36 (1000): broken caught", np.percentile(R[:, 0], [5, 25, 50, 75, 95]).round(2), "| P(all 21 caught)", (R[:, 0] == 1).mean().round(3), "| intact", np.percentile(R[:, 1], [5, 50, 95]).round(2), "| other real episodes alarmed", np.percentile(R[:, 4], [5, 50, 95]).round(3))
F = zarr.open("/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws/train/cache.zarr", "r"); e = F["meta"]["episode_ends"][:]; print("frames in zarr", e[-1], "in masks", L.sum(), "same lengths", np.array_equal(np.diff(np.r_[0, e]), L)); X = F["data"]["camera_0_color"]; rows = []
for j, k in enumerate(K):
    row = []
    for i in np.argsort(-RT[:, j])[:6]:
        s = pers(sig("real_train")[k][i]); t = int(s.argmax()); a, b = X[st[i]], X[st[i] + t]; im = np.concatenate([cv2.resize(np.ascontiguousarray(x), (256, 256), interpolation=cv2.INTER_CUBIC) for x in (a, b)], 1).copy()
        cv2.putText(im, f"{k} ep{ids[i]} c{cond[i]} t{t}/{L[i]} {RT[i, j]:.2f}", (4, 14), 0, .45, (255, 255, 0), 1, cv2.LINE_AA); row.append(im)
    rows.append(np.concatenate([np.concatenate(row[:3], 1), np.concatenate(row[3:], 1)], 0))
cv2.imwrite(str(O / "fig/check_calib_outliers.png"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
