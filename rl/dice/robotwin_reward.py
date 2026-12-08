"""RoboTwin adjust_bottle reward, success, per-episode log, the expert-dataset reward builder and the
evaluation records (2026-09-27).

=== REFERENCE ===
  rl/dice/robotwin_wm_wrapper.py of 2026-09-27 (reward_source="estimator": score_frame / goal_distance /
      _estimator_reward / _log_episode, themselves moved verbatim from outputs/diagnostics/overnight_20260918/
      code/rl/robotwin_rl_env.py on 2026-09-27, code review H3) -- transcribed here unchanged.
  outputs/diagnostics/overnight_20260918/code/rl/build_expert_dataset.py   -> build_expert_rewards / main()
  outputs/diagnostics/overnight_20260918/code/rl/eval_rl_wm.py             -> EpisodeRecord / aggregate
  collect/teleop_ee8_wm.py  bottle_ok = RoboTwin's own check_success for qpose_tag 0: fp0.x < -0.15 and fp0.z > 0.90

REWARD (per wrapper step, i.e. per 8-d EE command):
    pos      = estimator(decoded frame)                               estimated functional point 0, world m
    ee       = xyz of the APPLIED (sanitised) command                 fl_link6, world m; the WM consumes it as achieved
    d_ee     = |ee - pos|;  moved = |pos - pos_rest|                  pos_rest = median reading over the 9 REAL warm frames
    plausible = moved <= move_tol  or  d_ee <= carry_max              a bottle that left its resting place must be at the gripper
    pos_eff  = pos if plausible else pos_rest                         (gate ON; gate OFF: pos_eff = pos)
    d_goal   = sqrt(max(0, pos_eff.x - (-0.15))^2 + max(0, 0.90 - pos_eff.z)^2)     distance to RoboTwin's success region
    reward   = -d_goal / goal_scale                                   0 exactly on the success region (PushT: 0 at the goal)
    success_raw   = bottle_ok(pos)                                    the raw WM criterion (the one the 09-17 evals report)
                    CHANGED (2026-10-18): with lift_z set, success_raw = pos.z > lift_z alone (lift-only task, user: "现在开始只要
                    抬起到一定高度就算成功"); the dense reward (d_goal) is unchanged
    success_gated = bottle_ok(pos) and d_ee <= carry_max              RoboTwin's criterion + the carry plausibility gate
    done     = (success_gated if plausibility_gate else success_raw) or t >= episode_cap
The implausible branch is deliberately NEUTRAL (the reward of a bottle that never moved), not a PushT-style -10
penalty: the world model draws the teleop BC's carries 17-25 cm from fl_link6 although the same policy carries at
13.3 cm in physics, so a penalty on the far side of the gate would teach "never lift". carry_max 0.16 m = the
physics p95 of the teleop20 BC's own successful carries (overnight_20260918/code/rl/README.md). The 2026-09-18
campaign ran the gate ON, the 2026-09-21 teleop25 campaign OFF (user: success = the estimator's bottle position
alone); the expert dataset's rewards must be built with the same parameters (build_expert_rewards below).
Per-episode log (JSONL, one line per finished episode, when episode_log is set): raw and gated success, first-hit
steps, return, implausible-frame count, d_ee at the first raw hit, final reading -- raw and gated are ALWAYS both
logged, whichever one drives termination.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# the estimator reward's parameters (m). Chosen 2026-09-18 from outputs/diagnostics/overnight_20260918/rl/checks/
# {carry_gate_analysis.txt,teacher_forced_train20.json}; overridable from the cfg (env.specific.carry_max / ...).
CARRY_MAX_DEFAULT = 0.16
MOVE_TOL_DEFAULT = 0.03
GOAL_SCALE_DEFAULT = 0.30
WARM = 9                                  # the real warm frames whose median reading is the rest reading


def _bottle():
    from collect import teleop_ee8_wm
    return teleop_ee8_wm


def goal_distance(pos: np.ndarray, region: str = "robotwin", lift_z: float | None = None) -> float:
    """Euclidean distance (m) from fp0 to RoboTwin's success region {x < -0.15, z > 0.90}.
    CHANGED (ADDED 2026-11-19; user: "我希望我们在reward上面参考pushT的稠密奖励...都是基于state estimator来对比位置差距"):
    region "lift" = the distance to the LIFT-ONLY success region {z > lift_z} (the success of a lift_z run and of the simulator
    line's adjust_bottle, sim/robotwin/ab_sim.py LIFT_Z): max(0, lift_z - z). Under a lift-only success the default region's x
    term (the bottle's x stays at -0.03..0.14 m on the round-3 starts and demos, 0.17-0.29 m from x = -0.15) outweighs the
    height term (0.126 m at rest) and barely moves when the bottle is lifted. Default "robotwin" = unchanged."""
    if region == "lift":
        if lift_z is None:
            raise ValueError("goal_distance(region='lift') needs lift_z")
        return float(max(0.0, float(lift_z) - float(pos[2])))
    if region != "robotwin":
        raise ValueError(f"goal_distance: region {region!r}; expected 'robotwin' or 'lift'")
    b = _bottle()
    dx = max(0.0, float(pos[0]) - b.SUCCESS_X)
    dz = max(0.0, b.SUCCESS_Z - float(pos[2]))
    return float(np.hypot(dx, dz))


def score_frame(pos, ee, pos_rest, *, carry_max, move_tol, goal_scale, gate, lift_z=None, goal_region="robotwin"):
    """The reward/success of ONE frame. Shared by the env and the offline dataset builder (same function, both sides).
    CHANGED (2026-10-18): lift_z (m) = lift-only success, pos.z > lift_z; None = RoboTwin's test (bottle_ok) as before.
    CHANGED (ADDED 2026-11-19): goal_region = the region the dense reward measures the distance to (goal_distance)."""
    pos = np.asarray(pos, np.float64); ee = np.asarray(ee, np.float64); pos_rest = np.asarray(pos_rest, np.float64)
    d_ee = float(np.linalg.norm(ee - pos))
    moved = float(np.linalg.norm(pos - pos_rest))
    plausible = bool(moved <= move_tol or d_ee <= carry_max)
    raw = bool_ok = bool(pos[2] > lift_z) if lift_z is not None else bool(_bottle().bottle_ok(pos))   # CHANGED (2026-10-18)
    gated = bool(bool_ok and d_ee <= carry_max)
    pos_eff = pos if (plausible or not gate) else pos_rest
    dg = goal_distance(pos_eff, goal_region, lift_z)                       # CHANGED (2026-11-19): goal_region
    return dict(reward=-dg / goal_scale, success_raw=raw, success_gated=gated, plausible=plausible,
                d_ee=d_ee, moved=moved, d_goal=dg, d_goal_raw=goal_distance(pos, goal_region, lift_z),
                success=(gated if gate else raw))


class BottleReward:
    """The env-side reward: score_frame per step + the episode statistics and JSONL log."""

    def __init__(self, gate: bool = True, carry_max: float = CARRY_MAX_DEFAULT, move_tol: float = MOVE_TOL_DEFAULT,
                 goal_scale: float = GOAL_SCALE_DEFAULT, episode_log: str | None = None,
                 env_tag: str | None = None, lift_z: float | None = None,
                 goal_region: str = "robotwin") -> None:                 # CHANGED (ADDED 2026-11-19): goal_distance's region
        self.gate = bool(gate)
        self.lift_z = None if lift_z is None else float(lift_z)          # CHANGED (2026-10-18): lift-only success
        self.goal_region = str(goal_region)                              # CHANGED (ADDED 2026-11-19)
        self.carry_max, self.move_tol, self.goal_scale = float(carry_max), float(move_tol), float(goal_scale)
        self.episode_log = None if not episode_log else str(episode_log)
        self.env_tag = env_tag
        if self.episode_log:
            Path(self.episode_log).parent.mkdir(parents=True, exist_ok=True)
        self.stats: dict | None = None
        self.n_episodes_done = 0

    # -- episode -------------------------------------------------------------------------
    def open_episode(self) -> bool:
        st = self.stats
        return st is not None and st["t"] > 0 and not st.get("logged")

    def start_episode(self, k: int, cache_ep: int, pos_rest: np.ndarray, wm_seed: int) -> None:
        self._wm_seed = int(wm_seed)
        self.pos_rest = np.asarray(pos_rest, np.float64)
        self.stats = dict(k=int(k), cache_ep=int(cache_ep), t=0, ret=0.0, first_raw=-1, first_gated=-1,
                          n_raw=0, n_gated=0, n_implausible=0, d_ee_first_raw=None,
                          min_d_goal=goal_distance(self.pos_rest, self.goal_region, self.lift_z),   # CHANGED (2026-11-19)
                          d_goal_rest=goal_distance(self.pos_rest, self.goal_region, self.lift_z), t0=time.time(), logged=False)

    def score(self, pos: np.ndarray, up: np.ndarray, ee: np.ndarray, t: int,
              cap_hit: bool) -> tuple[float, bool, dict]:
        """One step's reading -> (reward, success, info update); logs the episode when it ends here."""
        s = score_frame(pos, ee, self.pos_rest, carry_max=self.carry_max, move_tol=self.move_tol,
                        goal_scale=self.goal_scale, gate=self.gate, lift_z=self.lift_z,   # CHANGED (2026-10-18): lift_z
                        goal_region=self.goal_region)                                      # CHANGED (ADDED 2026-11-19)
        st = self.stats
        st["t"] = int(t)
        st["ret"] += s["reward"]
        st["min_d_goal"] = min(st["min_d_goal"], s["d_goal"])
        if s["success_raw"]:
            st["n_raw"] += 1
            if st["first_raw"] < 0:
                st["first_raw"], st["d_ee_first_raw"] = int(t), s["d_ee"]
        if s["success_gated"]:
            st["n_gated"] += 1
            if st["first_gated"] < 0:
                st["first_gated"] = int(t)
        if not s["plausible"]:
            st["n_implausible"] += 1
        done = bool(cap_hit or s["success"])
        info = dict(s)
        info.update(pos=pos.tolist(), up=up.tolist(), ee=ee.tolist(), success=bool(s["success"]))
        if done:
            self.log_episode(ended="success" if s["success"] else "cap", last=s, pos=pos, ee=ee)
        return float(s["reward"]), bool(s["success"]), info

    def log_episode(self, ended: str, last=None, pos=None, ee=None) -> None:
        st = self.stats
        st["logged"] = True
        self.n_episodes_done += 1
        if not self.episode_log:
            return
        rec = dict(when=time.strftime("%H:%M:%S"), tag=self.env_tag, wm_seed=self._wm_seed, k=st["k"],
                   cache_ep=st["cache_ep"], steps=st["t"], ended=ended, gate=self.gate,
                   success_raw=st["first_raw"] > 0, success_gated=st["first_gated"] > 0,
                   first_raw=st["first_raw"], first_gated=st["first_gated"], n_raw=st["n_raw"], n_gated=st["n_gated"],
                   n_implausible=st["n_implausible"], ret=round(st["ret"], 4),
                   d_ee_first_raw=None if st["d_ee_first_raw"] is None else round(st["d_ee_first_raw"], 4),
                   min_d_goal=round(st["min_d_goal"], 4), d_goal_rest=round(st["d_goal_rest"], 4),
                   final_pos=None if pos is None else [round(float(v), 4) for v in pos],
                   final_ee=None if ee is None else [round(float(v), 4) for v in ee],
                   sec=round(time.time() - st["t0"], 2))
        with open(self.episode_log, "a") as f:
            f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------------------------------------------
# evaluation records (the 2026-09-18 eval_rl_wm.py protocol: run to the cap, success = ANY frame, held@cap)
# ---------------------------------------------------------------------------------------------------------------
class EpisodeRecord:
    """Per-episode bookkeeping of a run-to-cap evaluation rollout (rl/dice/evaluate_residual.py --env wm)."""

    def __init__(self, cap: int) -> None:
        self.cap = int(cap)
        self.raw = np.zeros(cap + 1, bool)
        self.gated = np.zeros(cap + 1, bool)
        self.impl, self.ret = 0, 0.0
        self.d_ee = np.full(cap + 1, np.nan)
        self.z = np.full(cap + 1, np.nan)
        self.x = np.full(cap + 1, np.nan)

    def add(self, t: int, r: float, info: dict) -> None:
        self.raw[t], self.gated[t] = info["success_raw"], info["success_gated"]
        self.impl += int(not info["plausible"]); self.ret += float(r)
        self.d_ee[t], self.x[t], self.z[t] = info["d_ee"], info["pos"][0], info["pos"][2]

    def summary(self, k: int, cache_ep: int, seed: int) -> dict:
        cap, p = self.cap, self
        fr = int(np.argmax(p.raw)) if p.raw.any() else -1
        fg = int(np.argmax(p.gated)) if p.gated.any() else -1
        return dict(k=int(k), cache_ep=int(cache_ep), seed=int(seed), cap=cap,
                    success_raw=bool(p.raw.any()), success_gated=bool(p.gated.any()),
                    first_raw=fr, first_gated=fg, held_raw=bool(p.raw[cap]), held_gated=bool(p.gated[cap]),
                    n_raw=int(p.raw.sum()), n_gated=int(p.gated.sum()), n_implausible=p.impl,
                    ret=round(p.ret, 3), d_ee_first_raw=None if fr < 0 else round(float(p.d_ee[fr]) * 100, 2),
                    d_ee_raw_p50=None if fr < 0 else round(float(np.nanmedian(p.d_ee[p.raw])) * 100, 2),
                    max_z=round(float(np.nanmax(p.z[1:])), 4), final_x=round(float(p.x[cap]), 4),
                    final_z=round(float(p.z[cap]), 4))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def aggregate(recs: list) -> dict:
    """eval_rl_wm.aggregate, verbatim: per (starts, seed) group."""
    g = {}
    for r in recs:
        g.setdefault((r["starts"], r["seed"]), []).append(r)
    out = {}
    for (st, sd), rs in sorted(g.items()):
        n = len(rs)
        agg = dict(n=n)
        for key in ("success_raw", "success_gated", "held_raw", "held_gated"):
            k = sum(r[key] for r in rs)
            lo, hi = wilson(k, n)
            agg[key] = k
            agg[key + "_ci95"] = [round(lo, 3), round(hi, 3)]
        fr = [r["first_raw"] for r in rs if r["first_raw"] > 0]
        fg = [r["first_gated"] for r in rs if r["first_gated"] > 0]
        agg["first_raw_p50"] = float(np.median(fr)) if fr else None
        agg["first_gated_p50"] = float(np.median(fg)) if fg else None
        agg["success_raw_by100"] = sum(0 < r["first_raw"] <= 100 for r in rs)
        agg["d_ee_first_raw_p50_cm"] = float(np.median([r["d_ee_first_raw"] for r in rs if r["d_ee_first_raw"] is not None])) \
            if fr else None
        agg["ret_mean"] = round(float(np.mean([r["ret"] for r in rs])), 3)
        agg["implausible_frac"] = round(sum(r["n_implausible"] for r in rs) / (n * rs[0]["cap"]), 4)
        agg["failed_raw_k"] = [r["k"] for r in rs if not r["success_raw"]]
        out[f"{st}|seed{sd}"] = agg
    return out


# ---------------------------------------------------------------------------------------------------------------
# the expert dataset's rewards (build_expert_dataset.py of 2026-09-18, verbatim apart from the import)
# ---------------------------------------------------------------------------------------------------------------
def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_expert_rewards(src: Path, out: Path, *, carry_max: float, move_tol: float, goal_scale: float, gate: bool,
                         recheck_estimator: bool = True, device: str = "cuda:0") -> dict:
    """teleop BC dataset (rewards 0) + rewards from score_frame -> a NEW data dir for the RL expert buffer.

    Reward of dataset row (t-1) [obs frame t-1 -> action pose t] = score_frame(bottle_pos[t], action[t, :3], rest)
    == what the env returns for the step whose command is pose t; rest = median reading over the 9 REAL warm
    frames. Terminals unchanged (last step of each trajectory). states / actions / images / traj_lengths are
    COPIED from src and re-derived from the recordings and asserted bit-identical, so BC and RL data cannot diverge."""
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
    est = None
    if recheck_estimator:
        from rl.dice.robotwin_estimator import BottleEstimator
        est = BottleEstimator(meta["estimator"], device)

    R = np.zeros(int(lens.sum()), np.float32)
    per_ep, cursor, est_diff = [], 0, []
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
        n_nan = int(np.isnan(bp).any(1).sum())
        if est is not None:
            re = np.stack([est(fr)[0] for fr in img])
            ok = ~np.isnan(bp).any(1)
            est_diff.append(float(np.abs(re[ok] - bp[ok]).max()))
        rest = np.nanmedian(bp[:WARM], axis=0)
        rows = []
        for t in range(1, T):
            if np.isnan(bp[t]).any():          # estimator failed at record time: not credited (== an implausible frame)
                s = score_frame(rest, act[t, :3], rest, carry_max=carry_max, move_tol=move_tol,
                                goal_scale=goal_scale, gate=bool(gate))
                s.update(success_raw=False, success_gated=False, success=False)
            else:
                s = score_frame(bp[t], act[t, :3], rest, carry_max=carry_max, move_tol=move_tol,
                                goal_scale=goal_scale, gate=bool(gate))
            rows.append(s)
        R[sl] = np.array([s["reward"] for s in rows], np.float32)
        first = lambda key: next((t for t, s in zip(range(1, T), rows) if s[key]), -1)   # noqa: E731
        per_ep.append(dict(file=row["teleop_file"], cache_ep=int(row["cache_ep"]), T=T, n_nan=n_nan,
                           first_raw_frame=first("success_raw"), first_gated_frame=first("success_gated"),
                           recorded_first_hit=int(row["teleop_first_hit_frame"]),
                           n_implausible=int(sum(not s["plausible"] for s in rows)),
                           ret=float(R[sl].sum()), reward_min=float(R[sl].min()), reward_max=float(R[sl].max()),
                           rest=[round(float(v), 4) for v in rest]))
        cursor += T - 1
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
        derived_from=str(src), derived_from_train_npz_md5=_md5(src / "train.npz"),
        identical_to_source=same, rewards="rl.dice.robotwin_reward.score_frame (the RL env's reward), per row t-1: "
        "frame t reading /bottle_pos[t], EE /action[t,:3], rest = nanmedian(/bottle_pos[0:9])",
        reward_params=dict(carry_max=carry_max, move_tol=move_tol, goal_scale=goal_scale, gate=bool(gate)),
        terminals="unchanged: last step of each trajectory",
        estimator_recheck_max_abs_diff_m=(max(est_diff) if est_diff else None),
        reward_stats=dict(min=float(R.min()), max=float(R.max()), mean=float(R.mean())),
        per_episode=per_ep,
        n_success_raw=sum(e["first_raw_frame"] > 0 for e in per_ep),
        n_success_gated=sum(e["first_gated_frame"] > 0 for e in per_ep))
    (out / "convert_meta.json").write_text(json.dumps(m2, indent=1) + "\n")
    return m2


def main() -> int:
    ap = argparse.ArgumentParser(description="teleop BC dataset + rewards from the RL env's own score_frame -> a new data dir")
    ap.add_argument("--src", default="data/dice/robotwin_teleop25_nm164k")
    ap.add_argument("--out", default="data/dice/robotwin_teleop25_rl")
    ap.add_argument("--carry_max", type=float, default=CARRY_MAX_DEFAULT)
    ap.add_argument("--move_tol", type=float, default=MOVE_TOL_DEFAULT)
    ap.add_argument("--goal_scale", type=float, default=GOAL_SCALE_DEFAULT)
    ap.add_argument("--gate", type=int, default=0, help="1 = the 2026-09-18 carry gate; 0 = the 2026-09-21 decision")
    ap.add_argument("--recheck_estimator", type=int, default=1, help="re-run the estimator on every recorded frame")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    src = Path(a.src) if Path(a.src).is_absolute() else REPO_ROOT / a.src
    out = Path(a.out) if Path(a.out).is_absolute() else REPO_ROOT / a.out
    m2 = build_expert_rewards(src, out, carry_max=a.carry_max, move_tol=a.move_tol, goal_scale=a.goal_scale,
                              gate=bool(a.gate), recheck_estimator=bool(a.recheck_estimator), device=a.device)
    print(json.dumps({k: m2[k] for k in ("identical_to_source", "reward_params", "estimator_recheck_max_abs_diff_m",
                                         "reward_stats", "n_success_raw", "n_success_gated")}, indent=1))
    for e in m2["per_episode"]:
        print(e)
    print("md5 train.npz", _md5(out / "train.npz"))
    return 0


__all__ = ["CARRY_MAX_DEFAULT", "MOVE_TOL_DEFAULT", "GOAL_SCALE_DEFAULT", "goal_distance", "score_frame",
           "BottleReward", "EpisodeRecord", "aggregate", "wilson", "build_expert_rewards"]

if __name__ == "__main__":
    sys.exit(main())
