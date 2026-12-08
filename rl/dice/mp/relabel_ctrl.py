#!/usr/bin/env python
"""relabel_ctrl.py -- the RL's expert dataset rebuilt for the env WITH
the local controller. The demos were recorded in the dream without a controller (command = reached, 5 mm per step); with the controller
the same command only moves the arm ~70 %, so the stored transitions (s, a, s' = s + a) and their timing do not match what the RL env does.

Each demo's COMMANDED poses (the hdf5 /action rows after the 9 warm-up rows: the absolute [x y z g] targets the user jogged to) are replayed
through the RL env itself (rl/dice/mp_wm_wrapper.MpWMWrapper with env.specific.local_ctrl = the mp arm model, the reward = the mp Robometer LoRA
through rl/reward/tracker, exactly as in training):
  step k   state_k = the pose the arm has REACHED (the env's `state`), frame_k = the env's frame
           action_k = the policy action that commands the demo's target k from there = spec.to_delta(target_k, state_k), clipped to the
                      10 mm increment limit like any policy action; the gripper dim stays the demo's absolute value
           env.step(action_k) -> the controller drives the arm, the world model draws the next frame from the reached pose, the tracker
                      gives the reward; the episode is cut after the step at which the success head fires (as relabel.py)
  after the last demo target the last target is held for up to --extra steps (the arm is still a few mm behind) if the head has not fired.
So the new rows are transitions the env itself produces: states = reached poses, actions = increments on the reached pose, frames drawn
from reached poses, rewards on the env's schedule. Output = the layout of relabel.py (train.npz + the BC dataset's meta files + relabel.json).
usage (iws python):
  relabel_ctrl.py --demo_actions NPZ --starts 0,1,... --src BC_DATASET_DIR --old OLD_RELABEL_DIR --out DIR --bank TRAIN20_MANIFEST
                     --wm_ckpt C --run_cfg Y --ctrl JSON --socket S [--seed 0 --extra 30]"""
import argparse, json, shutil, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
for _p in (str(REPO / "external/dice-rl"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np
import yaml
from rl.dice import mp_wm_wrapper                    # noqa: E402
from rl.dice import delta_action as DA               # noqa: E402

TASK_CFG = REPO / "rl/dice/cfg/finetune/task/mp.yaml"
ap = argparse.ArgumentParser()
for k in ("--demo_actions", "--starts", "--src", "--out", "--bank", "--wm_ckpt", "--run_cfg", "--ctrl", "--socket"):
    ap.add_argument(k, required=True)
ap.add_argument("--old", default=None); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--extra", type=int, default=30)
a = ap.parse_args()
src, out = Path(a.src), Path(a.out); out.mkdir(parents=True, exist_ok=False)
FR = dict(yaml.safe_load(open(TASK_CFG))["env"]["specific"]["foundation_reward"], socket=a.socket)
ctrl = json.loads(a.ctrl)
spec = DA.load_spec(src / "delta_meta.json")
env = mp_wm_wrapper.MpWMWrapper(wm_ckpt=a.wm_ckpt, run_cfg=a.run_cfg, start_bank=a.bank, episode_cap=10 ** 6, device="cuda:0", seed=a.seed,
                            reward_source="foundation", foundation_reward=FR, foundation_success="head",
                            delta_action=str(src / "delta_meta.json"), local_ctrl=ctrl)
env.seed(a.seed)
sc, of = env.core.a_scale.astype(np.float64), env.core.a_offset.astype(np.float64)
D = np.load(a.demo_actions); meta = {int(k): v for k, v in json.loads(str(D["meta"])).items()}
draws = env._bank.draws
old = {e["ep"]: e for e in json.load(open(Path(a.old) / "relabel.json"))["episodes"]} if a.old else {}
chw = lambda x: np.ascontiguousarray(np.asarray(x, np.uint8).transpose(2, 0, 1))  # noqa: E731
S, A, R, IM, L, TERM, FIM, FS, eps = [], [], [], [], [], [], [], [], []
try:
    for e, s in enumerate(int(x) for x in a.starts.split(",")):
        act = D[f"start{s:02d}"].astype(np.float64); W = int(meta[s]["warm"])
        tgt = act[W:] * sc + of; n = len(tgt)
        idx = [i for i, d in enumerate(draws) if int(d["start_id"]) == s][0]
        obs = env.reset(options={"reset_idx": idx})
        gap0 = float(np.abs((obs["state"].astype(np.float64) - (act[W - 1] * sc + of))[:3] / sc[:3]).max() * 1000)
        rows, post, head, lag, inc, nclip = [], [], -1, [], [], 0
        for k in range(n + a.extra):
            t = tgt[min(k, n - 1)]
            st, im = obs["state"].astype(np.float64).copy(), obs["rgb"].copy()
            raw = spec.to_delta(t, st, clip=False); act_k = spec.to_delta(t, st, clip=True)
            nclip += int((np.abs(raw[:3]) > 1.0).any())
            obs, r, done, info = env.step(act_k.astype(np.float32))
            rows.append((st.astype(np.float32), act_k.astype(np.float32), float(r), chw(im)))
            post.append((obs["state"].astype(np.float32).copy(), chw(obs["rgb"])))          # the obs after this step
            lag.append(float(np.linalg.norm((obs["state"].astype(np.float64)[:3] - t[:3]) / sc[:3]) * 1000))
            inc.append(float(np.abs(act_k[:3]).max() * 10.0))                       # mm (1.0 = 10 mm per axis)
            if info.get("success"):
                head = k
                break
        keep = (head + 1) if head >= 0 else n
        rows = rows[:keep]
        S += [x[0] for x in rows]; A += [x[1] for x in rows]; R += [x[2] for x in rows]; IM += [x[3] for x in rows]
        L.append(keep); t_ = np.zeros(keep, np.float32); t_[-1] = 1.0; TERM.append(t_)
        FS.append(post[keep - 1][0]); FIM.append(post[keep - 1][1])                 # the obs after the last kept step
        o = old.get(e, {})
        eps.append(dict(ep=e, start=s, demo_rows=n, kept=keep, head_row=head, reward_sum=round(float(sum(x[2] for x in rows)), 2),
                        old_kept=o.get("kept"), old_head_row=o.get("head_row"), old_reward_sum=o.get("reward_sum"),
                        start_gap_mm=round(gap0, 3), inc_mm_median=round(float(np.median([v for v in inc[:keep] if v > 0.05] or [0])), 2),
                        inc_mm_max=round(float(max(inc[:keep])), 2), steps_clipped=nclip, lag_mm_median=round(float(np.median(lag[:keep])), 2),
                        lag_mm_max=round(float(max(lag[:keep])), 2), ctrl_reset_err_mm=round(float(env._ctrl.reset_err_mm), 4)))
        print(f"[relabel_ctrl] ep {e} start {s:02d}: {n} demo rows -> {keep} (head row {head}; without controller {o.get('kept')}, head {o.get('head_row')}); "
              f"reward {eps[-1]['reward_sum']} (was {o.get('reward_sum')}); increment median {eps[-1]['inc_mm_median']} mm max {eps[-1]['inc_mm_max']}, "
              f"clipped steps {nclip}; lag median {eps[-1]['lag_mm_median']} mm", flush=True)
finally:
    env.close()
np.savez_compressed(out / "train.npz", traj_lengths=np.asarray(L, np.int64), states=np.stack(S).astype(np.float32), actions=np.stack(A).astype(np.float32),
                    rewards=np.asarray(R, np.float32), terminals=np.concatenate(TERM), images=np.stack(IM).astype(np.uint8),
                    final_images=np.stack(FIM).astype(np.uint8), final_states=np.stack(FS).astype(np.float32))
for f in src.iterdir():
    if f.name != "train.npz":
        shutil.copy2(f, out / f.name)
(out / "relabel.json").write_text(json.dumps(dict(source=str(a.demo_actions), starts=a.starts, bc_dataset=str(src), foundation_reward=FR, local_ctrl=ctrl,
                                                  wm_ckpt=a.wm_ckpt, seed=a.seed, head="truncate", rule="demo targets replayed through the env with the local controller; "
                                                  "action = to_delta(target, reached state), clipped", rows_out=int(sum(L)), episodes=eps), indent=1) + "\n")
print(f"[relabel_ctrl] {len(L)} episodes -> {int(sum(L))} rows; fired {sum(x['head_row'] >= 0 for x in eps)}/{len(L)}; "
      f"rows per episode median {np.median(L):.0f} (without controller {np.median([x['old_kept'] for x in eps if x['old_kept']] or [0]):.0f})")
