#!/usr/bin/env python
"""convert_bc.py (2026-11-30; user: "录制完了，开始本地训练BC。用增量ersion") -- the YAM rope teleop demos (collect/record_yam_bc.py) ->
DICE-RL BC dataset with INCREMENT actions (the repo's convention, rl/dice/delta_action.py: target = state + scale * clip(a, -1, 1)).

    python rl/dice/yam_rope/convert_bc.py --out <dataset dir> --pos_mm 10 [--runs <demo dir>] [--ckpt <world model>]
    (defaults: rl/dice/yam_rope/paths.py ROPE_DEMOS, ROPE_WM_CKPT; the run of record: --out $ROPE_BC_DIR/data/yam_rope_bc20_top_d10)

SOURCE  <runs>/start<NN>_v<k>.hdf5 (the newest version of each start; autosave/ is never read): /action (T,6) = the fingertip positions
        the world model consumed [arm0 xyz, arm1 xyz] (m), /obs/images/camera_0_color (T,128,128,3); rows 0-8 are the real warm-up.
ALIGN   obs[k] = (frame[8+k], state = action[8+k]); target = action[9+k]; k = 0..T-10 (the warm-up's own transitions are left out).
        In the world model the achieved pose IS the previous command, so state = the pose when the action is applied.
UNITS   states / targets in the world model's own action affine (its normaliser: x * scale + offset, [-1, 1] over the training data);
        actions = increments of the row's state, 1.0 = --pos_mm per axis (clipped to [-1, 1]). The affine is stored in convert_meta.json.
OUTPUT  train.npz / normalization.npz (identity) / convert_meta.json / delta_meta.json -- the contract of rl/dice/convert_robotwin.py."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from rl.dice import delta_action as DA  # noqa: E402
from rl.dice.yam_rope import paths as RP  # noqa: E402

W = 9
KEY = "camera_0_color"
CKPT = RP.WM_CKPT


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", default=str(RP.DEMOS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--pos_mm", type=float, required=True)
    ap.add_argument("--ckpt", default=str(CKPT))
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    best = {}
    for p in sorted(runs.glob("start*_v*.hdf5")):
        m = re.fullmatch(r"start(\d+)_v(\d+)", p.stem)
        if m:
            s, v = int(m.group(1)), int(m.group(2))
            if s not in best or v > best[s][0]:
                best[s] = (v, p)
    assert best, f"no demos under {runs}"
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    scale = sd["normalizer.params_dict.action.scale"].numpy().astype(np.float64)
    offset = sd["normalizer.params_dict.action.offset"].numpy().astype(np.float64)
    S, T_, IM, L, TERM, FIM, FS, eps = [], [], [], [], [], [], [], []
    for s in sorted(best):
        p = best[s][1]
        with h5py.File(p, "r") as f:
            act = f["action"][:].astype(np.float64)
            img = f["obs/images"][KEY][:]
            assert int(f.attrs["warm_frames"]) == W
            ep = int(f.attrs["episode"])
        T = len(act)
        n = T - W
        assert n >= 4 and img.shape == (T, 128, 128, 3), (p.name, T, img.shape)
        x = act * scale + offset
        S.append(x[W - 1:T - 1]); T_.append(x[W:T])
        IM.append(np.ascontiguousarray(img[W - 1:T - 1].transpose(0, 3, 1, 2)))
        FIM.append(img[T - 1].transpose(2, 0, 1)); FS.append(x[T - 1])
        L.append(n)
        term = np.zeros(n, np.float32); term[-1] = 1.0; TERM.append(term)
        step = np.abs(np.diff(act[W - 1:], axis=0)) * 1000
        eps.append(dict(hdf5=p.name, start=s, episode=ep, T=n, max_step_mm=round(float(step.max()), 2),
                        still_steps=int((step.max(1) < 1e-3).sum())))
    states = np.concatenate(S).astype(np.float32)
    spec = DA.DeltaSpec(dims=tuple(range(6)), scale=tuple(float(a.pos_mm) / 1000.0 * scale))
    actions, dstats = DA.convert_arrays(states, np.concatenate(T_), spec, lambda v: np.asarray(v, np.float64))
    actions = actions.astype(np.float32)
    dstats["demos"] = len(L)
    images = np.concatenate(IM).astype(np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "train.npz").exists(), f"{out}/train.npz exists"
    np.savez_compressed(out / "train.npz", traj_lengths=np.asarray(L, np.int64), states=states, actions=actions,
                        rewards=np.zeros(len(actions), np.float32), terminals=np.concatenate(TERM), images=images,
                        final_images=np.stack(FIM).astype(np.uint8), final_states=np.stack(FS).astype(np.float32))
    np.savez(out / "normalization.npz", obs_min=-np.ones(6, np.float32), obs_max=np.ones(6, np.float32),
             action_min=-np.ones(6, np.float32), action_max=np.ones(6, np.float32))
    units = dict(pos_mm=a.pos_mm)
    meta = dict(task="yam_rope", source=str(runs), n_episodes=len(L), total_steps=int(len(actions)), obs_dim=6, action_dim=6,
                image_shape_chw=list(images.shape[1:]), T_p10_p50_p90=[float(v) for v in np.percentile(L, [10, 50, 90])],
                action_range=[float(actions.min()), float(actions.max())], state_range=[float(states.min()), float(states.max())],
                wm_ckpt=str(a.ckpt), wm_ckpt_md5=hashlib.md5(Path(a.ckpt).read_bytes()).hexdigest(),
                affine=dict(scale=scale.tolist(), offset=offset.tolist(), rule="normalised = raw_m * scale + offset"),
                alignment="obs[k] = (frame[8+k], pose[8+k]); target = pose[9+k]", normalization="identity", episodes=eps)
    (out / "convert_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    DA.write_meta(out, spec, "yam_rope", units, str(runs), dstats)
    DA.print_stats("convert_bc", spec, units, dstats)
    print(f"[convert_bc] {len(L)} demos, {len(actions)} steps, T p10/p50/p90 {meta['T_p10_p50_p90']}; actions "
          f"[{actions.min():+.3f}, {actions.max():+.3f}] states [{states.min():+.3f}, {states.max():+.3f}] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
