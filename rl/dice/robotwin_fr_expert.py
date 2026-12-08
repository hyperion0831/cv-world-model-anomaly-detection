"""Expert (BC demo) rewards for reward_source="foundation" + foundation_success="estimator" (ADDED 2026-10-18).

=== REFERENCE === rl/dice/robotwin_reward.py build_expert_rewards: the same contract (teleop BC dataset with rewards 0 -> a
NEW data dir for the DICE-RL expert buffer; states / actions / images / traj_lengths / terminals copied and asserted
bit-identical, so BC and RL data cannot diverge). Only the reward differs: it is the one the RL env pays in this mode.

Env side (rl/dice/robotwin_wm_wrapper.py + wm_env.py + rl/reward/tracker.py):
  reset            tracker.reset(reset frame) -> P_0
  env step s >= 1  tracker.step(frame_s, done): a query on s % query_every == 0 and on the terminal step;
                   reward = P(this query) - P(previous query), 0 on the other steps
  success          the estimator's test on frame_s (score_frame: RoboTwin's, or z > lift_z when set; gate as the env's cfg); it ends the episode,
                   so its step is a (terminal) query, and success_bonus is added on it
Demo side: recording frames 0..8 are the real warm window, frame 8 = the env's reset frame (the env re-decodes the warm
latent; the demo keeps the real frame -- the one difference), frame 8+s = env step s. Dataset row (t-1) holds the transition
to recording frame t (rl/dice/convert_robotwin.py alignment), so
  rows t-1 for t <= 8 (the warm transitions the env never takes)     reward 0
  row t-1 for t = 8+s, s = 1..s_end                                    the tracker's reward at env step s (+ bonus at s_succ)
  rows after s_succ (the take goes on ~2 frames after the first success; the env episode has ended)   reward 0
where s_succ = first env step whose recorded estimator reading passes the test, s_end = s_succ (or the last row when the
take never passes). The SAME FoundationRewardTracker class drives the queries, so the clip sampling and query schedule
cannot drift from the env's.

    python -m rl.dice.robotwin_fr_expert --src data/dice/<bc set> --out data/dice/<bc set>_rmrl \\
        --socket /tmp/foundation_reward.sock --task "<instruction>" --success_bonus 0.5
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.dice.robotwin_reward import (CARRY_MAX_DEFAULT, GOAL_SCALE_DEFAULT, MOVE_TOL_DEFAULT, _md5,   # noqa: E402
                                     score_frame)
from rl.reward.protocol import FoundationRewardClient                                   # noqa: E402
from rl.reward.tracker import FoundationRewardTracker                                    # noqa: E402

WARM = 9                    # real warm frames per recording; frame WARM-1 = the env's reset frame


def build_expert_fr_rewards(src: Path, out: Path, *, socket: str, task: str, query_every: int = 4, window: int = 16,
                            success_bonus: float = 0.0, gate: bool = False, carry_max: float = CARRY_MAX_DEFAULT,
                            move_tol: float = MOVE_TOL_DEFAULT, goal_scale: float = GOAL_SCALE_DEFAULT,
                            lift_z: float | None = None, connect_timeout: float = 10.0) -> dict:
    import h5py
    src, out = Path(src), Path(out)
    assert src.resolve() != out.resolve()
    d = np.load(src / "train.npz")
    arr = {k: d[k] for k in d.files}
    meta = json.load(open(src / "convert_meta.json"))
    sel = json.load(open(src / "selection.json"))
    scale, offset = np.asarray(meta["affine_scale"]), np.asarray(meta["affine_offset"])
    lens = arr["traj_lengths"]
    assert len(lens) == len(sel["episodes"]) == meta["n_episodes"], (len(lens), len(sel["episodes"]))
    runs = Path(meta["runs"])
    client = FoundationRewardClient(socket, connect_timeout=connect_timeout)
    tracker = FoundationRewardTracker(client, task, query_every=query_every, window=window,
                                      success_bonus=success_bonus, success_threshold=None)

    R = np.zeros(int(lens.sum()), np.float32)
    per_ep, cursor = [], 0
    for i, row in enumerate(sel["episodes"]):
        f = runs / row["teleop_file"]
        assert _md5(f) == row["teleop_md5"], f
        with h5py.File(f, "r") as h:
            act = h["action"][:].astype(np.float64)
            bp = h["bottle_pos"][:].astype(np.float64)
            img = h["obs/images/head_camera"][:]
        T = len(act)
        assert T - 1 == int(lens[i]), (f, T, lens[i])
        sl = slice(cursor, cursor + T - 1)
        a_n = act * scale + offset
        assert np.array_equal(a_n[:-1].astype(np.float32), arr["states"][sl]), f
        assert np.array_equal(a_n[1:].astype(np.float32), arr["actions"][sl]), f
        assert np.array_equal(np.ascontiguousarray(img[:-1].transpose(0, 3, 1, 2)), arr["images"][sl]), f
        rest = np.nanmedian(bp[:WARM], axis=0)
        # the env's success test on each recorded reading (a NaN reading never passes, as in build_expert_rewards)
        succ = np.array([False] * WARM + [bool(not np.isnan(bp[t]).any() and
                                               score_frame(bp[t], act[t, :3], rest, carry_max=carry_max, move_tol=move_tol,
                                                           goal_scale=goal_scale, gate=bool(gate), lift_z=lift_z)["success"])
                                          for t in range(WARM, T)])
        s_last = T - WARM                               # env steps available: frames WARM .. T-1
        s_succ = int(np.argmax(succ[WARM:])) + 1 if succ[WARM:].any() else -1
        s_end = s_succ if s_succ > 0 else s_last
        r_ep = np.zeros(T - 1, np.float32)
        q0 = tracker.n_queries                          # the tracker's counter runs over the whole dataset
        tracker.reset(img[WARM - 1])
        P = [tracker.progress]
        for s in range(1, s_end + 1):
            r, info = tracker.step(img[WARM - 1 + s], done=(s == s_end))
            if info["fr_queried"]:
                P.append(tracker.progress)
            r_ep[WARM - 2 + s] = r + (success_bonus if s == s_succ else 0.0)     # row t-1, t = WARM-1+s
        R[sl] = r_ep
        per_ep.append(dict(file=row["teleop_file"], cache_ep=int(row["cache_ep"]), T=T, env_steps=s_last,
                           first_success_step=s_succ, n_queries=tracker.n_queries - q0, P0=round(P[0], 4),
                           P_end=round(P[-1], 4), P_max=round(max(P), 4), ret=float(r_ep.sum()),
                           recorded_first_hit=int(row.get("teleop_first_hit_frame", -1))))
        cursor += T - 1
    client.close()
    assert cursor == len(R)
    term = arr["terminals"].copy()
    assert np.array_equal(np.flatnonzero(term), np.cumsum(lens) - 1)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "train.npz", traj_lengths=arr["traj_lengths"], states=arr["states"],
                        actions=arr["actions"], rewards=R, terminals=term, images=arr["images"])
    shutil.copy2(src / "normalization.npz", out / "normalization.npz")
    shutil.copy2(src / "selection.json", out / "selection.json")
    d2 = np.load(out / "train.npz")
    same = {k: bool(np.array_equal(d2[k], arr[k])) for k in ("traj_lengths", "states", "actions", "images", "terminals")}
    assert all(same.values()), same
    assert np.array_equal(d2["rewards"], R)
    m2 = dict(meta)
    m2.update(
        derived_from=str(src), derived_from_train_npz_md5=_md5(src / "train.npz"), identical_to_source=same,
        rewards="rl.dice.robotwin_fr_expert: Robometer progress increments at the env's query steps (FoundationRewardTracker) "
                "+ success_bonus at the estimator's first success; 0 on the warm rows and after the first success",
        reward_params=dict(task=task, query_every=query_every, window=window, success_bonus=success_bonus, gate=bool(gate), lift_z=lift_z,
                           carry_max=carry_max, move_tol=move_tol, goal_scale=goal_scale, socket=socket),
        terminals="unchanged: last step of each trajectory",
        reward_stats=dict(min=float(R.min()), max=float(R.max()), mean=float(R.mean()), sum=float(R.sum())),
        per_episode=per_ep, n_success=sum(e["first_success_step"] > 0 for e in per_ep))
    (out / "convert_meta.json").write_text(json.dumps(m2, indent=1) + "\n")
    return m2


def main() -> int:
    ap = argparse.ArgumentParser(description="teleop BC dataset + the foundation-reward RL env's rewards -> a new data dir")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--socket", default="/tmp/foundation_reward.sock")
    ap.add_argument("--task", required=True, help="the instruction the RL env sends (env.specific.foundation_reward.task)")
    ap.add_argument("--query_every", type=int, default=4)
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--success_bonus", type=float, default=0.0)
    ap.add_argument("--gate", type=int, default=0)
    ap.add_argument("--lift_z", type=float, default=None, help="lift-only success z > LIFT_Z (= env.specific.lift_z); default RoboTwin's test")
    a = ap.parse_args()
    src = Path(a.src) if Path(a.src).is_absolute() else REPO_ROOT / a.src
    out = Path(a.out) if Path(a.out).is_absolute() else REPO_ROOT / a.out
    m2 = build_expert_fr_rewards(src, out, socket=a.socket, task=a.task, query_every=a.query_every, window=a.window,
                                 success_bonus=a.success_bonus, gate=bool(a.gate), lift_z=a.lift_z)
    print(json.dumps({k: m2[k] for k in ("identical_to_source", "reward_params", "reward_stats", "n_success")}, indent=1))
    for e in m2["per_episode"]:
        print(e)
    print("md5 train.npz", _md5(out / "train.npz"))
    return 0


__all__ = ["build_expert_fr_rewards"]

if __name__ == "__main__":
    sys.exit(main())
