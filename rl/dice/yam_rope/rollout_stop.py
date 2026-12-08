#!/usr/bin/env python
"""rollout_stop.py (2026-12-01; user: "重新rollout，成功就终止。旧的rl视频删除，更新新的") -- rope RL rollouts that END ON SUCCESS, exactly as
the training episodes do: the run's own env (rl/dice/yam_rope_wm_wrapper.py, the checkpoint's env.specific including its foundation reward
= the rope LoRA server, a query every 4 steps, success head >= 0.90 ends the episode, cap 200), start_bank = eval25,
episode i = start i, one env stepped on its own (no lock step), policy = residual_action max_q_min 16 samples, seeds as eval_rl.py
(env seed = seed, torch seed = seed * 1000 + start index). Then the videos: rollout_<start>.mp4 (10 fps = real time; the last frame is
held for 1.5 s with the outcome), grid.mp4, strips.png (9 frames from start to end), end_frames.png (the clamp region of each last frame),
readings.json (per start: outcome, end step, P / S at every query).
--wm_ckpt / --run_cfg / --socket replace the checkpoint's own paths (a run trained on another machine).
usage (iws python): rollout_stop.py --ckpt C --out DIR [--starts 00,03,...] [--seed 0] [--bank M] [--wm_ckpt W --run_cfg R] [--socket S]"""
import argparse, json, time
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
for _p in (str(REPO / "external/dice-rl"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from omegaconf import OmegaConf  # noqa: E402
from rl.dice import register  # noqa: E402
from rl.dice.evaluate_residual import load_model, residual_action  # noqa: E402
from rl.dice.yam_rope import paths as RP  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--starts", default="00,03,06,09,12,15,18,u0,u2,u4"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="cuda:0"); ap.add_argument("--tag", default="")
ap.add_argument("--bank", default=str(RP.RL_DIR / "banks/eval25/manifest.json"))
ap.add_argument("--wm_ckpt", default=None); ap.add_argument("--run_cfg", default=None); ap.add_argument("--socket", default=None)
a = ap.parse_args()
BANK = a.bank
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
OmegaConf.register_new_resolver("eval", eval, replace=True)
ck = torch.load(a.ckpt, map_location="cpu", weights_only=False); cfg, step = ck["config"], int(ck.get("step", -1)); del ck
model, _ = load_model(Path(a.ckpt), a.device); model.eval()
spec = OmegaConf.to_container(cfg.env.specific, resolve=True)
spec.update(start_bank=BANK, device=a.device, seed=a.seed)
spec.update({k: v for k, v in (("wm_ckpt", a.wm_ckpt), ("run_cfg", a.run_cfg)) if v})
if a.socket:
    spec["foundation_reward"]["socket"] = a.socket
assert spec["reward_source"] == "foundation" and spec["foundation_reward"]["success_threshold"] == 0.9, spec["foundation_reward"]
env = register.make_wm_env(register.ENV_ID_YAM_ROPE_WM, **spec)
names = [d["name"] for d in env._bank.draws]; sets = [d["set"] for d in env._bank.draws]
cap = int(env._max_episode_steps); act_steps = int(cfg.act_steps)
res, vids = {}, {}
t0 = time.time()
for nm in a.starts.split(","):
    k = names.index(nm)
    env.seed(a.seed)
    obs = env.reset(options={"reset_idx": k}); torch.manual_seed(a.seed * 1000 + k)
    frames, P, S = [obs["rgb"].copy()], [env._fr.progress], [env._fr.success_prob]
    t, done, success = 0, False, False
    while not done:
        o = {"state": obs["state"][None], "rgb": obs["rgb"][None]}
        chunk = residual_action(model, o, "max_q_min", act_steps, step, 16, a.device)[0]
        for act in chunk:
            obs, r, done, info = env.step(act); t += 1
            frames.append(obs["rgb"].copy()); P.append(env._fr.progress); S.append(env._fr.success_prob)
            if done:
                success = bool(info["success"]); break
    res[nm] = dict(set=sets[k], success=success, end_step=t, P_end=round(P[-1], 3), S_end=round(S[-1], 3))
    print(f"[rollout_stop] {nm} ({sets[k]}): {'SUCCESS' if success else 'cap'} at step {t}, P {P[-1]:.2f} S {S[-1]:.2f} ({time.time() - t0:.0f} s)", flush=True)
    vids[nm] = []
    for j, f in enumerate(frames):
        c = cv2.resize(f, (384, 384), interpolation=cv2.INTER_CUBIC).copy()
        bar = np.zeros((58, 384, 3), np.uint8)
        cv2.putText(bar, f"start {nm} ({'train' if sets[k] == 'train' else 'unseen'})   step {j:3d}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(bar, f"Robometer  P {P[j]:.2f}  S {S[j]:.2f}", (6, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 80) if S[j] >= 0.9 else (255, 255, 255), 1, cv2.LINE_AA)
        vids[nm].append(np.vstack([bar, c]))
    last = vids[nm][-1].copy()
    cv2.putText(last, f"END: {'SUCCESS (S >= 0.90)' if success else 'cap ' + str(cap)} at step {t}", (6, 434), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (80, 255, 80) if success else (80, 80, 255), 2, cv2.LINE_AA)
    vids[nm] += [last] * 15
    with imageio.get_writer(out / f"rollout_{nm}.mp4", fps=10, codec="libx264", quality=7, macro_block_size=2) as w:
        for f in vids[nm]:
            w.append_data(f)
    res[nm]["clamps_last"] = frames[-1]
env.close()
L = max(len(v) for v in vids.values()); starts = a.starts.split(",")
NC = min(5, len(starts))                       # cells per row


def tile(cells):
    """rows of NC cells, the last row padded with black cells"""
    cells = list(cells) + [np.zeros_like(cells[0])] * (-len(cells) % NC)
    return np.vstack([np.hstack(cells[i:i + NC]) for i in range(0, len(cells), NC)])


with imageio.get_writer(out / "grid.mp4", fps=10, codec="libx264", quality=7, macro_block_size=2) as w:
    for j in range(L):
        cs = [cv2.resize(vids[nm][min(j, len(vids[nm]) - 1)], (256, 295)) for nm in starts]
        head = np.zeros((30, 256 * NC, 3), np.uint8)
        cv2.putText(head, f"rope DICE-RL {a.tag}  max_q_min, seed {a.seed}, ends on success (S >= 0.90)   t {j}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        w.append_data(np.vstack([head, tile(cs)]))
rows = []
for nm in starts:
    n = len(vids[nm]) - 15; ts = np.linspace(0, n - 1, 9).astype(int)
    rows.append(np.hstack([cv2.resize(vids[nm][t], (192, 221))[:, :, ::-1] for t in ts]))
cv2.imwrite(str(out / "strips.png"), np.vstack(rows))
cells = []
for nm in starts:
    f = res[nm].pop("clamps_last")
    c = cv2.resize(f[30:96, 36:104][:, :, ::-1], None, fx=3.4, fy=3.4, interpolation=cv2.INTER_CUBIC).copy()
    c = np.clip(c.astype(np.float32) * 1.3, 0, 255).astype(np.uint8)
    cv2.putText(c, f"{nm} end t{res[nm]['end_step']} {'S' if res[nm]['success'] else 'cap'}", (4, 16), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    c[:, :2] = 255; c[:2] = 255; cells.append(c)
cv2.imwrite(str(out / "end_frames.png"), tile(cells))
(out / "readings.json").write_text(json.dumps(dict(ckpt=a.ckpt, step=step, seed=a.seed, reward=spec["foundation_reward"], cap=cap, starts=res), indent=1) + "\n")
print(f"[rollout_stop] done -> {out}", flush=True)
