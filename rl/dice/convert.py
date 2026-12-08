"""Collected episodes -> the DICE-RL dataset format.

    python -m rl.dice.convert --runs data/wm_demos/centre_task1 \
        --out data/dice/centre_task1_goalvis --draw_goal

=== REFERENCE === external/dice-rl/agent/dataset/sequence.py:39-118 (what is read back) and
external/dice-rl/script/dataset/process_pusht_dataset.py (their own converter, whose
docstring notes "We render our own images instead of using the dataset's images" -- so does
ours).

WHAT THEIR LOADER EXPECTS (sequence.py)

    traj_lengths  (n_episodes,)              episode boundaries, cumulative
    states        (total_steps, obs_dim)     float32
    actions       (total_steps, action_dim)  float32
    rewards       (total_steps,)             float32
    terminals     (total_steps,)             last step of each trajectory set to 1
    images        (total_steps, C, H, W)     uint8, loaded only when use_img=True

  and, separately, a normalization.npz with obs_min/obs_max/action_min/action_max.
  The loader applies NO normalization -- their header says so explicitly -- the data must
  arrive already in [-1, 1].

TWO CHOICES THAT ARE NOT COSMETIC

  0. CHANGED (2026-11-19; user: "彻底删除之前的绝对值方法，只保留跟dice rl一样的增量"): ACTIONS ARE WRITTEN AS INCREMENTS.
     The collector records the ABSOLUTE target of every step (what the world model consumes). The dataset's
     action is that target minus the state the policy sees when the action is applied, divided by the
     boundary of one step (--norm_step, normalised units, no default) and clipped to [-1, 1]
     (rl/dice/delta_action.py); delta_meta.json records the numbers and how many rows were clipped. Choice 1
     below is about the units the targets and states are in, which is unchanged.

  1. ACTIONS ARE PASSED THROUGH, NOT RE-NORMALIZED, and normalization.npz records the
     IDENTITY for them.

     Their process_pusht_dataset.py recomputes min/max over the dataset it is given and
     rescales into [-1, 1]. Doing that here would be wrong. Our actions are already in
     [-1, 1] under the world model checkpoint's own affine, which was fitted over all 10k
     demonstration episodes. Re-fitting over our 66 would produce a NARROWER box, so the
     same physical pusher target would carry a different number in the two coordinate
     systems -- and phase 5 finetunes this policy against that world model. The identity
     entry keeps one action space across the whole project.

  2. STATES ARE THE ACHIEVED END-EFFECTOR, and they are NOT re-normalized either.

     Their image-based PushT config uses obs_dim=2, "Only agent position for image-based".
     The direct analogue here is the two arms' achieved xy, which is 4-d and already
     normalized by the same affine as the actions. Keeping states and actions in ONE
     coordinate system is what makes the delta box, the anchor and the policy's output
     commensurable.

     The goal pose is deliberately NOT in the observation: task1 has a single fixed goal, so
     it is a constant and a constant is not information. That changes the moment we want one
     policy across task1-6 -- then the goal has to enter the state and obs_dim grows.

REWARDS come from the collected .meta.npz, which stores the same reward the planner
optimized. They are NOT recomputed here, so the offline data and the planner agree by
construction.

SUCCESS FILTERING uses the BOX criterion: pos_err <= 4 px AND ang_err <= 6 deg at the same
step (env/pusht_assets.BOX_POS_TOL / BOX_ANG_TOL). CHANGED (2026-09-14, user): this replaces
MPD <= 5 px, which collapsed the two into one scalar and let position accuracy pay for angle
error. --box_tol is in units of the box, so 1.0 is exactly the success criterion. The CV
labeler's own p95 disagreement with ground truth (3.04 px / ~5 deg) sits just inside it.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.cv_labeler import T_BLOCK_SHAPE, _get_template_contour   # noqa: E402
from env.pusht_assets import box_dist, pose_errors                # noqa: E402  CHANGED (2026-09-14)


def t_template(resolution: int = 128) -> np.ndarray:
    """T contour in the block's own frame, centred on its centroid."""
    c = _get_template_contour(
        T_BLOCK_SHAPE, resolution / 512.0).reshape(-1, 2).astype(np.float64)
    return c - c.mean(0)


# CHANGED (DELETED 2026-09-14, user "彻底抛弃所有MPD"): max_point_disp lived here. The
# criterion is now the box (env/pusht_assets.pose_errors + box_dist), which the callers
# below use instead.


def episode_box_dist(pose: np.ndarray, goal: dict) -> np.ndarray:
    """Per-step box distance for a batch of ``(cx, cy, theta_deg)``: max(pos/4px, ang/6deg),
    ``<= 1.0`` being a success. CHANGED (ADDED 2026-09-14) -- replaces max_point_disp."""
    p = np.atleast_2d(np.asarray(pose, dtype=np.float64))
    return np.array([box_dist(*pose_errors(row, goal)) for row in p])


def load_episode(h5_path: Path, tpl: np.ndarray) -> dict | None:
    """One collected episode -> the per-episode arrays, or None if it is unreadable."""
    meta = np.load(h5_path.with_suffix(".meta.npz"))
    summ = json.loads(h5_path.with_suffix(".summary.json").read_text())
    if not summ.get("done"):
        return None
    with h5py.File(h5_path, "r") as f:
        actions = f["action"][:].astype(np.float32)          # (T,4) already in [-1,1]
        images = f["obs/images/top_pov"][:]                  # (T,128,128,3) uint8
    pose = meta["pose_cxcytheta"].astype(np.float64)         # (T,3)
    # states: the ACHIEVED end-effector, i.e. where the arms really got to, normalized by
    # the same affine as the actions. Not the commanded target -- a policy conditioned on
    # its own command would be conditioned on something it has not observed.
    states = meta["action_achieved"].astype(np.float64)
    return {
        "actions": actions,
        "images": images,
        "rewards": meta["reward"].astype(np.float32),
        "states_raw_m": states,
        "pose": pose,
        "box_dist": episode_box_dist(pose, summ["goal_state"]),   # CHANGED (2026-09-14)
        "summary": summ,
        # WM teleop episodes carry their own reset frame: the dream's rendering of the
        # start state, captured at collection time. MuJoCo-era episodes do not have it.
        "start_frame": meta["start_frame"] if "start_frame" in meta.files else None,
        # CHANGED (2026-08-19): noisy-start WM episodes also carry their reset STATE
        # (the last warmup action of THIS episode's MuJoCo-rendered warmup); older
        # fixed-start WM episodes do not and fall back to reset_state_wm.
        "start_state": (meta["start_state"].astype(np.float32)
                        if "start_state" in meta.files else None),
    }


def reset_observation(image_size: int) -> tuple[np.ndarray, np.ndarray]:
    """The observation BEFORE any action, which the collected episodes do not contain.

    The collector records frame[t] and action_achieved[t] AFTER executing action[t] -- proven
    by replay: the env, after k actions, reproduces states[k-1] to 0.00 px and images[k-1] to
    0.20 mean levels, while the aligned-index comparison is 4-13 px / 10-21 levels off. So a
    naive (obs[t], action[t]) pairing asks the policy to predict the action it has ALREADY
    executed: the achieved pose equals the command to within 0.15-0.84 px, making the label
    readable off the input and the task degenerate.

    The correct pairing is (obs before action t, action t). obs[t-1] serves for t >= 1; t = 0
    needs the reset observation, which is identical across all 66 episodes because they all
    start from the same pose -- and is exactly what the policy meets at evaluation time.

    Returns (state (4,) normalised, image (3,H,W) uint8).
    """
    from rl.dice.wrapper import IWSPushTImageWrapper   # lazy: wrapper imports this module

    w = IWSPushTImageWrapper(image_size=image_size)
    obs = w.reset()
    state = np.asarray(obs["state"], dtype=np.float32)
    img = np.asarray(obs["rgb"], dtype=np.uint8).transpose(2, 0, 1)   # HWC -> CHW
    w.close()
    return state, img


def reset_state_wm(summ: dict, norm) -> np.ndarray:
    """The reset STATE for a WM teleop episode, without loading the world model.

    `IWSPushTWMWrapper.reset` returns as `state` the last warmup action -- the ACHIEVED
    end-effector pose of the start frame (obs/ee_pos, the world model's training action;
    CHANGED 2026-09-07, it used to be the recorded PID target f["action"]). It is recovered
    from the file the episode's summary names. The reset IMAGE is per-episode
    (meta['start_frame'], the decoder's rendering of that same state) and is handled where
    episodes are assembled.
    """
    from env.sim_expert import sim_achieved_action_raw   # CHANGED (ADDED 2026-09-07)

    with h5py.File(REPO_ROOT / summ["initial_hdf5"], "r") as f:
        a_m = sim_achieved_action_raw(f, int(summ["initial_frame"])).astype(np.float64)
    return norm.normalize(a_m).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True, help="directory of ep*.hdf5")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--normalizer", default="repro_assets/action_normalizer.json")
    # CHANGED (2026-09-14, user): --mpd_tol -> --box_tol, in units of the success box
    # (max(pos/4px, ang/6deg)); 1.0 = "ended inside the box", the success criterion itself.
    ap.add_argument("--box_tol", type=float, default=1.0,
                    help="keep episodes whose FINAL box distance is <= this (1.0 = success)")
    ap.add_argument("--image_size", type=int, default=128,
                    help="128 keeps the collected resolution; 96 is the shape their own "
                         "PushT config was tested at. Must match shape_meta in the cfg.")
    ap.add_argument("--no_shift", action="store_true",
                    help="do NOT correct the observation/action off-by-one. The collector "
                         "records the observation AFTER the action, so without the shift the "
                         "policy is asked to predict the action it just executed -- a "
                         "degenerate identity map. See reset_observation.__doc__.")
    ap.add_argument("--val_split", type=float, default=0.0,
                    help="fraction held out; their agent also has its own train/val split")
    ap.add_argument("--keep_failures", action="store_true",
                    help="write every episode, not only the successful ones. Their "
                         "ph_pretrain is proficient-human data, i.e. successes.")
    ap.add_argument("--draw_goal", action="store_true",
                    help="draw each episode's OWN goal T outline into every frame "
                         "(including the reset frame). Collected frames are raw renders; "
                         "for variable-goal data the policy is goal-blind without this. "
                         "The eval env must then run with goal_overlay: true, same "
                         "draw call (env/pusht_assets.draw_goal_outline).")
    # CHANGED (ADDED 2026-11-19; user: "彻底删除之前的绝对值方法，只保留跟dice rl一样的增量"): the dataset's actions are INCREMENTS
    # of each row's own state (rl/dice/delta_action.py) -- the recorded absolute target minus the state the policy sees
    # when it is applied, divided by the boundary of one step and clipped to [-1, 1]. The boundary has no default.
    ap.add_argument("--norm_step", type=float, required=True,
                    help="the boundary of one step = 1.0 of the increment action, in normalised units (the teleop's key "
                         "step is 0.05)")
    args = ap.parse_args()
    if args.no_shift:
        raise SystemExit("--no_shift pairs every observation with the action that PRODUCED it; an increment relative to "
                         "that observation is zero by construction. Removed with the absolute-target datasets (2026-11-19).")

    from env.pusht_assets import ActionNormalizer
    # CHANGED (2026-09-14): "ckpt:<path>" = the world model's own action affine (the real
    # checkpoint has no repro_assets json; same numbers as the json for the sim model).
    norm = (ActionNormalizer.from_ckpt(args.normalizer[5:]) if args.normalizer.startswith("ckpt:")
            else ActionNormalizer.load(args.normalizer))
    tpl = t_template(128)          # the labeler's 128-px frame (goal overlay drawing)

    files = sorted(glob.glob(f"{args.runs}/ep*.hdf5"),
                   key=lambda s: int(Path(s).stem[2:]))
    if not files:
        raise SystemExit(f"no ep*.hdf5 under {args.runs}")

    eps, bds, dropped = [], [], 0
    for f in files:
        e = load_episode(Path(f), tpl)
        if e is None:
            dropped += 1
            continue
        bds.append(float(e["box_dist"][-1]))
        eps.append(e)
    bds = np.asarray(bds)

    keep = np.ones(len(eps), bool) if args.keep_failures else (bds <= args.box_tol)
    print(f"[convert] {len(files)} files, {dropped} incomplete, {len(eps)} readable")
    print(f"[convert] final box dist  p25 {np.percentile(bds,25):.2f}  med {np.median(bds):.2f}  "
          f"p75 {np.percentile(bds,75):.2f}  best {bds.min():.2f}")
    for t in (0.5, 0.75, 1.0, 1.5, 2.0):
        print(f"[convert]   box dist <= {t}: {int((bds<=t).sum())}/{len(bds)}")
    print(f"[convert] keeping {int(keep.sum())} episodes at box dist <= {args.box_tol}")

    sel = [e for e, k in zip(eps, keep) if k]
    if not sel:
        raise SystemExit("nothing kept — loosen --box_tol or pass --keep_failures")

    # The recorded observation at index t is the state AFTER action t; shift it forward by one
    # and supply the reset observation for t = 0. See reset_observation.__doc__.
    has_sf = [e["start_frame"] is not None for e in sel]
    if any(has_sf) and not all(has_sf):
        raise SystemExit("mixed WM-teleop and MuJoCo episodes in one run directory — "
                         "their reset observations come from different domains; convert "
                         "them separately")
    wm_mode = all(has_sf)
    if args.no_shift:
        reset_state = reset_img = None
        print("[convert] WARNING --no_shift: obs[t] stays paired with action[t], i.e. with "
              "the action that PRODUCED it. Diagnostic use only.")
    elif wm_mode:
        # WM teleop episodes: the reset observation must stay in the DREAM domain. Each
        # episode carries its own decoded start frame (meta['start_frame']); the state is
        # recovered from the warmup's last action. Using reset_observation() here would
        # prepend a crisp MuJoCo frame to every all-dream episode.
        # CHANGED (2026-09-14): episodes that all carry their own reset state (noisy-start
        # and start-bank collections) never need the MuJoCo-frame lookup, whose summary
        # keys (initial_hdf5/initial_frame) a start-bank episode does not even have.
        reset_state = (None if all(e["start_state"] is not None for e in sel)
                       else reset_state_wm(sel[0]["summary"], norm))
        reset_img = None
        print("[convert] WM episodes: reset observation from meta start_frame (dream domain)")
    else:
        reset_state, reset_img = reset_observation(args.image_size)

    traj_lengths, S, A, R, IM = [], [], [], [], []
    for e in sel:
        T = len(e["actions"])
        traj_lengths.append(T)
        # normalize the achieved EE with the SAME affine as the actions (see module doc)
        s = norm.normalize(e["states_raw_m"]).astype(np.float32)
        im = e["images"]
        if args.draw_goal:
            from env.pusht_assets import draw_goal_outline
            g = e["summary"]["goal_state"]
            im = np.ascontiguousarray(im.copy())
            for k in range(len(im)):
                draw_goal_outline(im[k], g, tpl)
            if e["start_frame"] is not None:
                e["start_frame"] = draw_goal_outline(
                    np.ascontiguousarray(e["start_frame"].copy()), g, tpl)
        if args.image_size != im.shape[1]:
            im = np.stack([cv2.resize(x, (args.image_size, args.image_size),
                                      interpolation=cv2.INTER_AREA) for x in im])
        im = im.transpose(0, 3, 1, 2)              # (T,H,W,C) -> (T,C,H,W), their layout
        if not args.no_shift:
            ri = reset_img
            if ri is None:                         # WM mode: this episode's own start frame
                sf = e["start_frame"]
                if args.image_size != sf.shape[0]:
                    sf = cv2.resize(sf, (args.image_size, args.image_size),
                                    interpolation=cv2.INTER_AREA)
                ri = sf.transpose(2, 0, 1)
            # per-episode reset state when the episode recorded one (noisy-start WM
            # demos), else the shared one (fixed start: all episodes share it)
            rs = e["start_state"] if e.get("start_state") is not None else reset_state
            s = np.concatenate([rs[None], s[:-1]], axis=0)
            im = np.concatenate([ri[None], im[:-1]], axis=0)
        S.append(s)
        A.append(e["actions"])
        R.append(e["rewards"])
        IM.append(im)

    traj_lengths = np.asarray(traj_lengths, dtype=np.int64)
    states = np.concatenate(S).astype(np.float32)
    # CHANGED (2026-11-19): the recorded absolute targets -> increments of each row's own state, clipped to the boundary
    from rl.dice import delta_action as DA
    dspec, dref, dunits = DA.task_layout("pusht", norm_step=args.norm_step)
    actions, dstats = DA.convert_arrays(states, np.concatenate(A), dspec, dref)
    actions = actions.astype(np.float32)
    dstats["demos"] = int(len(traj_lengths))
    rewards = np.concatenate(R).astype(np.float32)
    images = np.concatenate(IM).astype(np.uint8)
    # sequence.py:235 also forces this, but writing it here means the file is correct on its
    # own rather than only once their loader has fixed it up
    terminals = np.zeros(len(actions), dtype=np.float32)
    terminals[np.cumsum(traj_lengths) - 1] = 1.0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "train.npz", traj_lengths=traj_lengths, states=states, actions=actions,
        rewards=rewards, terminals=terminals, images=images)

    # IDENTITY for actions and states: both already live in [-1,1] under the checkpoint's
    # affine. See the module docstring for why re-fitting over these 66 episodes would
    # silently fork the action space away from the world model's.
    d = states.shape[1]
    a = actions.shape[1]
    np.savez(
        out / "normalization.npz",
        obs_min=-np.ones(d, np.float32), obs_max=np.ones(d, np.float32),
        action_min=-np.ones(a, np.float32), action_max=np.ones(a, np.float32))

    lo, hi = float(actions.min()), float(actions.max())
    so, si = float(states.min()), float(states.max())
    meta = {
        "n_episodes": int(len(sel)), "total_steps": int(len(actions)),
        "obs_dim": int(d), "action_dim": int(a),
        "image_shape_chw": list(images.shape[1:]),
        "box_tol": args.box_tol, "kept_all": bool(args.keep_failures),
        "action_range": [lo, hi], "state_range": [so, si],
        "normalization": "identity — data already in [-1,1] under the WM checkpoint affine",
        "actions": "INCREMENTS of each row's state (rl/dice/delta_action.py, delta_meta.json)",   # CHANGED (2026-11-19)
        "source_runs": args.runs, "normalizer": args.normalizer,
    }
    (out / "convert_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    DA.write_meta(out, dspec, "pusht", dunits, str(args.runs), dstats)   # CHANGED (2026-11-19): delta_meta.json
    DA.print_stats("convert", dspec, dunits, dstats)

    print(f"\n[convert] {len(sel)} episodes, {len(actions)} steps")
    print(f"[convert]   states  {states.shape} range [{so:+.3f}, {si:+.3f}]")
    print(f"[convert]   actions {actions.shape} range [{lo:+.3f}, {hi:+.3f}]")
    print(f"[convert]   images  {images.shape} {images.dtype}")
    print(f"[convert] -> {out}/train.npz  normalization.npz  convert_meta.json")
    if so < -1.001 or si > 1.001 or lo < -1.001 or hi > 1.001:
        print("[convert] WARNING: data leaves [-1,1]; the identity normalization assumes "
              "it does not. Check the normalizer before training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
