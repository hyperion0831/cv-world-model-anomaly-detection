#!/usr/bin/env python
"""rollout_bc.py (2026-11-30; user: "训练完给我看看rollout的效果") -- closed-loop rollout of a YAM rope BC checkpoint inside the world
model the demos were recorded in (stage 3, 20k).

    python rl/dice/yam_rope/rollout_bc.py --ckpt <run>/checkpoint/state_3000.pt --tag s3000 [--out DIR]
    (default --out: $ROPE_BC_DIR/rollout_<tag>; world model, data, demos: rl/dice/yam_rope/paths.py)

Starts: starts_eval25.json = the 20 demo starts + 5 starts the BC has NOT seen (rope almost fully above the clamps: episodes 75 84 94 83 192).
Loop: warm-up = 9 real frames; every 4 steps the policy reads (last dreamed frame, last pose) and returns 4 increments
(rl/dice/delta_action: target = pose + scale * clip(a, -1, 1), the run's delta_meta.json; the target is clipped to the world model's
training range, as the recorder did); each step = one world-model step. --cap steps (default 180; demos 69-172), no success judge.
Output: rollout.npz, grid.mp4 (all 25, 10 fps = real time), sheet.png (start | BC step 60 | BC last | demo last),
summary.json (fingertip distance of the BC's last pose to the demo's last pose)."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
for _p in (str(REPO / "external/dice-rl"), str(REPO)):      # dice-rl: the policy classes of the BC run's config
    if _p not in sys.path:
        sys.path.insert(0, _p)
from rl.dice import delta_action as DA          # noqa: E402
from collect import teleop_yam_wm as T          # noqa: E402  (Cache)
from rl.dice.yam_rope import paths as RP        # noqa: E402

WM, CFG = RP.WM_CKPT, RP.WM_CFG


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cap", type=int, default=180)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else RP.BC_DIR / f"rollout_{a.tag}"; out.mkdir(parents=True, exist_ok=True)
    run = Path(a.ckpt).resolve().parent.parent
    from omegaconf import OmegaConf
    import hydra
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    cfg = OmegaConf.load(run / ".hydra/config.yaml")
    policy = hydra.utils.instantiate(cfg.model).to("cuda:0")
    policy.load_state_dict(torch.load(a.ckpt, map_location="cuda:0", weights_only=False)["model"]); policy.eval()
    spec = DA.load_spec(run / "delta_meta.json")
    from env.wm_core import WMSpec, WorldModelCore
    core = WorldModelCore.get(WMSpec.robotwin(str(WM), str(CFG), True), "cuda:0")
    W = core.n_tokens - 1
    scale = core.a_scale.astype(np.float64)
    offset = core.a_offset.astype(np.float64)
    lo, hi = core.a_min.copy(), core.a_max.copy()

    S = json.load(open(RP.STARTS_EVAL))
    caches = {k: T.Cache(RP.DATA, k) for k in ("train", "val")}
    names, f9, a9 = [], [], []
    for s in S["starts"]:                                       # 00-19 = the demo starts, u0-u4 = not seen by the BC
        assert caches[s["split"]].meta[s["index"]]["id"] == s["episode"], s
        fr, act, _ = caches[s["split"]].read(s["index"], W)
        names.append((s["name"], s["episode"], s["set"] == "train")); f9.append(fr); a9.append(act)
    N = len(names)
    f9, a9 = np.stack(f9), np.stack(a9)

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    z = torch.stack([core.encode(f) for f in f9])
    acts = torch.from_numpy(a9).float().to("cuda:0")
    pose = a9[:, -1].astype(np.float64)
    frame = f9[:, -1].copy()
    F, P = [frame.copy()], [pose.copy()]
    chunk = None
    t0 = time.time()
    clipped = 0
    for t in range(a.cap):
        if t % 4 == 0:
            with torch.no_grad():
                cond = dict(state=torch.from_numpy((pose * scale + offset).astype(np.float32))[:, None].cuda(),
                            rgb=torch.from_numpy(np.ascontiguousarray(frame)).float().cuda()[:, None].permute(0, 1, 4, 2, 3))
                torch.manual_seed(a.seed * 100_003 + t)
                chunk = policy(cond=cond).trajectories[:, :4].cpu().numpy()
        norm = pose * scale + offset
        target = (spec.to_abs(chunk[:, t % 4], norm) - offset) / scale
        new = np.clip(target, lo, hi)
        clipped += int((np.abs(new - target) > 1e-9).any(1).sum())
        pose = new
        with torch.no_grad():
            a_new = torch.from_numpy(pose).float().cuda()
            A = core.model.normalizer["action"].normalize(torch.cat([acts[:, -W:], a_new[:, None]], 1))
            zs = []
            for b in range(0, N, 13):
                zs.append(core.dynamics(z[b:b + 13, -W:], A[b:b + 13], seed=a.seed * 1_000_003 + t * 31 + b)[:, -1])
            zn = torch.cat(zs)
            imgs = []
            for b in range(0, N, 13):
                imgs.append(core.decode_batch_t(zn[b:b + 13], seed=a.seed * 1_000_003 + t * 31 + b))
            frame = (torch.cat(imgs).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
        z = torch.cat([z[:, 1:], zn[:, None]], 1)
        acts = torch.cat([acts[:, 1:], a_new[:, None]], 1)
        F.append(frame.copy()); P.append(pose.copy())
    F = np.stack(F, 1); P = np.stack(P, 1)
    print(f"[rollout] {N} starts x {a.cap} steps in {time.time() - t0:.0f} s; steps clipped to the training range: {clipped / (N * a.cap):.1%}")
    np.savez_compressed(out / "rollout.npz", frames=F, poses=P, episodes=[n[1] for n in names], seen=[n[2] for n in names])

    demos = {}
    for p in sorted(RP.DEMOS.glob("start*_v*.hdf5")):
        with h5py.File(p) as f:
            demos[f"{int(f.attrs['start']):02d}"] = (f["obs/images/camera_0_color"][-1], f["action"][-1], len(f["action"]) - 9)
    summ, rows = [], []
    for i, (nm, ep, seen) in enumerate(names):
        r = dict(start=nm, episode=ep, seen=seen)
        if nm in demos:
            d = demos[nm]
            L = np.linalg.norm(P[i, -1, :3] - d[1][:3]) * 100; Rr = np.linalg.norm(P[i, -1, 3:] - d[1][3:]) * 100
            r.update(demo_steps=d[2], last_pose_to_demo_last_cm=dict(left=round(float(L), 1), right=round(float(Rr), 1)))
        r["moved_cm_last40"] = round(float(np.abs(np.diff(P[i, -41:], axis=0)).sum() * 100), 1)
        summ.append(r)
        tiles = [f9[i, -1], F[i, min(60, a.cap)], F[i, -1], demos[nm][0] if nm in demos else np.zeros((128, 128, 3), np.uint8)]
        tl = [cv2.resize(x[:, :, ::-1], (192, 192), interpolation=cv2.INTER_CUBIC).copy() for x in tiles]
        for k, lab in enumerate((f"{nm} ep{ep} start" + ("" if seen else " (unseen)"), "BC step 60", f"BC step {a.cap}", "demo end" if nm in demos else "no demo")):
            cv2.putText(tl[k], lab, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        row = np.hstack(tl); row[:, -2:] = 255
        rows.append(row)
    while len(rows) % 3:
        rows.append(np.zeros_like(rows[0]))
    col = [np.vstack(rows[i * len(rows) // 3:(i + 1) * len(rows) // 3]) for i in range(3)]
    gap = np.full((col[0].shape[0], 10, 3), 255, np.uint8)
    cv2.imwrite(str(out / "sheet.png"), np.hstack([col[0], gap, col[1], gap, col[2]]))
    import imageio.v2 as imageio
    with imageio.get_writer(out / "grid.mp4", fps=10, codec="libx264", quality=7, macro_block_size=8) as w:
        for t in range(F.shape[1]):
            cells = []
            for i, (nm, ep, seen) in enumerate(names):
                c = cv2.resize(F[i, t], (256, 256), interpolation=cv2.INTER_CUBIC).copy()
                cv2.putText(c, f"{nm}" + ("" if seen else " unseen"), (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
                c[:2] = 255; c[:, :2] = 255
                cells.append(c)
            img = np.vstack([np.hstack(cells[j:j + 5]) for j in range(0, N, 5)])
            bar = np.zeros((32, img.shape[1], 3), np.uint8)
            cv2.putText(bar, f"BC {a.tag}   step {t:3d}/{a.cap}   ({t / 10:.1f} s)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
            w.append_data(np.vstack([bar, img]))
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    d = np.array([[r["last_pose_to_demo_last_cm"]["left"], r["last_pose_to_demo_last_cm"]["right"]] for r in summ if "last_pose_to_demo_last_cm" in r])
    print(f"[rollout] last pose vs demo last pose (20 demo starts), cm: left median {np.median(d[:, 0]):.1f} max {d[:, 0].max():.1f} | "
          f"right median {np.median(d[:, 1]):.1f} max {d[:, 1].max():.1f}  -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
