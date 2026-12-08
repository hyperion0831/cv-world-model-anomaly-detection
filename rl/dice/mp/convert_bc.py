#!/usr/bin/env python
"""convert_bc.py -- the move_pillbottle_pad teleop demos
(collect/record_mp_bc.py) -> a DICE-RL BC dataset with INCREMENT actions. = rl/dice/yam_rope/convert_bc.py with the
4-d mp action: x y z are increments (1.0 = --pos_mm per axis, clipped to [-1, 1]), the gripper g stays absolute (normalised), the
convention of the two-arm RoboTwin tasks (rl/dice/delta_action.py: "every other dim (the grippers) keeps its absolute meaning").

    python rl/dice/mp/convert_bc.py --runs <demo dir> --out <dataset dir> --pos_mm 10 --ckpt <world model ckpt (its action normaliser)>

SOURCE  <runs>/start<NN>_v<k>.hdf5 (the newest version of each start; autosave/ is never read): /action (T,4) = the [x y z g] the
        world model consumed (m / 0-1), /obs/images/head_camera (T,128,128,3); rows 0-8 are the real RoboTwin warm-up.
ALIGN   obs[k] = (frame[8+k], state = action[8+k]); target = action[9+k]; k = 0..T-10 (as the rope).
UNITS   states / targets in the world model's action affine (x * scale + offset); written: train.npz, normalization.npz (identity),
        convert_meta.json, delta_meta.json (task "mp")."""
import argparse, hashlib, json, re, sys
from pathlib import Path
import h5py, numpy as np, torch
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from rl.dice import delta_action as DA  # noqa: E402
W, KEY, A = 9, "head_camera", 4


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pos_mm", type=float, required=True); ap.add_argument("--ckpt", required=True); a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out); best = {}
    for p in sorted(runs.glob("start*_v*.hdf5")):
        m = re.fullmatch(r"start(\d+)_v(\d+)", p.stem)
        if m and (int(m.group(1)) not in best or int(m.group(2)) > best[int(m.group(1))][0]):
            best[int(m.group(1))] = (int(m.group(2)), p)
    assert best, f"no demos under {runs}"
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    scale = sd["normalizer.params_dict.action.scale"].numpy().astype(np.float64); offset = sd["normalizer.params_dict.action.offset"].numpy().astype(np.float64)
    assert scale.shape == (A,), scale.shape
    S, T_, IM, L, TERM, FIM, FS, eps = [], [], [], [], [], [], [], []
    for s in sorted(best):
        p = best[s][1]
        with h5py.File(p, "r") as f:
            act = f["action"][:].astype(np.float64); img = f["obs/images"][KEY][:]
            assert int(f.attrs["warm_frames"]) == W and f.attrs["split"] == "train", (p.name, dict(f.attrs))
        T = len(act); n = T - W
        assert n >= 4 and img.shape == (T, 128, 128, 3), (p.name, T, img.shape)
        x = act * scale + offset
        S.append(x[W - 1:T - 1]); T_.append(x[W:T]); IM.append(np.ascontiguousarray(img[W - 1:T - 1].transpose(0, 3, 1, 2)))
        FIM.append(img[T - 1].transpose(2, 0, 1)); FS.append(x[T - 1]); L.append(n)
        term = np.zeros(n, np.float32); term[-1] = 1.0; TERM.append(term)
        step = np.abs(np.diff(act[W - 1:, :3], axis=0)) * 1000
        eps.append(dict(hdf5=p.name, start=s, T=n, max_step_mm=round(float(step.max()), 2), still_steps=int((step.max(1) < 1e-3).sum()),
                        closed_steps=int((act[W:, 3] < 0.5).sum())))
    states = np.concatenate(S).astype(np.float32)
    spec = DA.DeltaSpec(dims=(0, 1, 2), scale=tuple(float(a.pos_mm) / 1000.0 * scale[:3]))
    actions, dstats = DA.convert_arrays(states, np.concatenate(T_), spec, lambda v: np.asarray(v, np.float64))
    actions = actions.astype(np.float32); dstats["demos"] = len(L)
    images = np.concatenate(IM).astype(np.uint8)
    out.mkdir(parents=True, exist_ok=True); assert not (out / "train.npz").exists(), f"{out}/train.npz exists"
    np.savez_compressed(out / "train.npz", traj_lengths=np.asarray(L, np.int64), states=states, actions=actions,
                        rewards=np.zeros(len(actions), np.float32), terminals=np.concatenate(TERM), images=images,
                        final_images=np.stack(FIM).astype(np.uint8), final_states=np.stack(FS).astype(np.float32))
    np.savez(out / "normalization.npz", obs_min=-np.ones(A, np.float32), obs_max=np.ones(A, np.float32),
             action_min=-np.ones(A, np.float32), action_max=np.ones(A, np.float32))
    units = dict(pos_mm=a.pos_mm)
    meta = dict(task="mp", source=str(runs), n_episodes=len(L), total_steps=int(len(actions)), obs_dim=A, action_dim=A,
                image_shape_chw=list(images.shape[1:]), T_p10_p50_p90=[float(v) for v in np.percentile(L, [10, 50, 90])],
                action_range=[float(actions.min()), float(actions.max())], state_range=[float(states.min()), float(states.max())],
                wm_ckpt=str(a.ckpt), wm_ckpt_md5=hashlib.md5(Path(a.ckpt).read_bytes()).hexdigest(),
                affine=dict(scale=scale.tolist(), offset=offset.tolist(), rule="normalised = raw * scale + offset"),
                alignment="obs[k] = (frame[8+k], pose[8+k]); target = pose[9+k]", gripper="dim 3 absolute (normalised)",
                normalization="identity", episodes=eps)
    (out / "convert_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    DA.write_meta(out, spec, "mp", units, str(runs), dstats); DA.print_stats("convert_bc_mp", spec, units, dstats)
    print(f"[convert_bc_mp] {len(L)} demos, {len(actions)} steps, T p10/p50/p90 {meta['T_p10_p50_p90']}; actions "
          f"[{actions.min():+.3f}, {actions.max():+.3f}] states [{states.min():+.3f}, {states.max():+.3f}] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
