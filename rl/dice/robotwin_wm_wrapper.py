"""RoboTwin adjust_bottle (ee8) world-model env for DICE-RL: the RoboTwin twin of wm_wrapper.py.

=== REFERENCE ===
  rl/dice/wm_env.py               WMEnvBase: the gym surface, step/reset skeleton, batching hooks, foundation
                                  reward, start-bank reset (CHANGED 2026-09-27: moved there)
  rl/dice/robotwin_estimator.py   BottleEstimator: the bottle-pose regressor over the decoded frame
  rl/dice/robotwin_reward.py      BottleReward: score_frame / gate / per-episode log (REWARD in its docstring)
  env/wm_core.py                  WMSpec.robotwin: the STAGE-2 run config, MATH attention, no overrides
  env/start_bank.py               from-robotwin-selection: the bank baked from a selection.json of cache episodes
  collect/teleop_ee8_wm.py        DreamModel: the collector's surface over the same core

What differs from the PushT env, each forced by the domain:
  * action and state are the 8-d left-arm EE pose [x y z qw qx qy qz grip] in the WM's normalised affine;
    rl/dice/convert_robotwin.py writes the BC dataset in the same affine.
  * reset = a REAL 9-frame warm-up taken from the START of a cache episode (frames 0..8 and their achieved
    poses), never synthesised (feedback: WM warmup must be real). The bank holds those windows already
    encoded with this checkpoint plus the raw action history (quaternion sign continuity) and the
    estimator's resting reading (pos_rest) per draw; reset(options={"reset_idx": k}) -> draw k, otherwise a
    seeded random draw. Bake one with
        python -m env.start_bank from-robotwin-selection --selection data/dice/<set>/selection.json --out <dir>
  * reward_source (three values; "none" is the default and the BC-time behaviour):
      none        NO reward and NO success signal. reward = 0 every step, done only at the cap.
      foundation  reward AND success from a zero-shot reward model (rl/reward/): reward = its progress
                  increment per chunk, success = its success head >= `foundation_reward.success_threshold`
                  at a query step (None = never), which also ends the episode.
                  CHANGED (2026-10-18): foundation_success="estimator" keeps the model's progress increment as the
                  reward but takes success (and the episode end) from the bottle-pose estimator, exactly as
                  reward_source="estimator" decides it (RoboTwin's test on the estimated point); the bonus
                  `foundation_reward.success_bonus` is paid on that step; the estimator's own dense reward is
                  kept in info["cv_reward"] only. Default "head" = the behaviour above, unchanged.
      estimator   the RL campaigns' reward: PushT's structure on the bottle-pose estimator (robotwin_reward.py).
  * load_wm=False builds the env WITHOUT the world model or bank (spaces only; reset/step raise): the DICE
    pretrain agent constructs its venv unconditionally and never rolls it out, so a BC job need not ship
    the 383 MB checkpoint.
  * renorm_quat: a flow-matching policy regresses the four quaternion dims independently, so its output is
    not exactly unit-norm and may land on the wrong sign of the double cover. Before the pose reaches the WM
    the quaternion is re-normalised and sign-aligned with the previous pose (the continuity the dataset
    enforces); `state` is the corrected pose, so obs and dynamics agree.
  * every dream / decode call is seeded from (wm_seed, cache episode, t), so with deterministic=True a rollout
    is bit-reproducible; the batched path combines the members' seeds (env/wm_core.combine_seeds).
  * NO workspace box (the PushT env's reach clip is registered per action affine and this affine is not
    registered); the command is clipped to [-1, 1] only.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.wm_core import WMSpec                                                     # noqa: E402
from rl.dice.robotwin_estimator import BottleEstimator                             # noqa: E402
from rl.dice.robotwin_reward import (BottleReward, CARRY_MAX_DEFAULT, MOVE_TOL_DEFAULT,   # noqa: E402
                                     GOAL_SCALE_DEFAULT)
from rl.dice.wm_env import WMEnvBase, abs_path                                     # noqa: E402

OBS_KEY = "head_camera"
ACTION_DIM = 8
GRIP = 7
WARMUP_LEN = 9                     # = n_tokens - 1 of the ee8 model; asserted against the ckpt
DEFAULTS = dict(
    # CHANGED (2026-10-17): the deployed WM is the single adjust_bottle WM (roll-ft, slow-data normalizer;
    # outputs/robotwin_wm/ee8_slow_s20260924/adjust_bottle_default/PROVENANCE.md); was the near-miss finetune
    # ee8/adjust_bottle_default/wm_nm164k.ckpt on ee8/stage2_ee8_150k_wrap (deleted, same architecture)
    wm_ckpt="outputs/robotwin_wm/ee8_slow_s20260924/adjust_bottle_default/adjust_bottle_wm.ckpt",
    run_cfg="outputs/robotwin_wm/ee8_slow_s20260924/stage2_130k_wrap",   # STAGE-2 cfg (horizon 10), never a stage-3 run
    start_bank="repro_assets/reset_sets/robotwin_teleop25_bank/manifest.json",   # the 25 teleop25 demo starts
)

# constructor arguments that no longer exist, with the reason (a cfg carrying one fails here with a pointer)
REMOVED_KWARGS = {
    "data_dir": "2026-09-27: resets come from start_bank; bake the selection once with "
                "`python -m env.start_bank from-robotwin-selection --selection <json> --out <dir>`",
    "selection": "2026-09-27: bake the selection into a bank once (`python -m env.start_bank from-robotwin-selection "
                 "--selection <json> --out <dir>`) and pass start_bank",
    "split": "2026-09-27: recorded in the bank manifest (env.start_bank from-robotwin-selection)",
    "kind": "2026-09-27: bake a bank from a kind with `python -m env.start_bank from-robotwin-selection --kind <kind>`",
    "batch_wm": "2026-09-27: batched stepping is the only venv path (rl.dice.agents)",
}


class RoboTwinWMWrapper(WMEnvBase):
    ACTION_DIM = ACTION_DIM
    # CHANGED (ADDED 2026-11-19): increment actions are wired for this env in the axis-angle layout (action_rep) only, with the
    # bottle numbers of the simulator line ("ab": 10 mm per axis, 5 deg per rotation-vector component; rl/dice/delta_action.py)
    DELTA_TASK = "ab"
    REWARD_SOURCES = ("none", "foundation", "estimator")
    FOUNDATION_DECIDES_SUCCESS = True

    def __init__(
        self,
        wm_ckpt: str = DEFAULTS["wm_ckpt"],
        run_cfg: str = DEFAULTS["run_cfg"],
        start_bank: str = DEFAULTS["start_bank"],
        image_size: int = 128,
        episode_cap: int = 100,
        device: str = "cuda",
        load_wm: bool = True,
        deterministic: bool = True,        # MATH attention: bit-exact given the seed
        renorm_quat: bool = True,
        seed: int = 1000,
        # their generic make_async branch calls `make_(id, render=render, **kwargs)`; the flag means nothing
        # here (render() always returns the last decoded frame), accepted so the cfg's `specific` block
        # reaches this ctor
        render: bool = False,
        abs_action: bool = False,          # their pretrain agent's pass-through (a robomimic flag), meaningless here
        reward_source: str = "none",
        foundation_reward: dict | None = None,
        foundation_success: str = "head",      # CHANGED (2026-10-18): "head" | "estimator"; reward_source="foundation" only
        # reward_source="estimator" (or foundation_success="estimator") only; inert otherwise
        estimator: str | None = None,          # BottlePose ckpt; None = collect.teleop_ee8_wm.DEFAULT_ESTIMATOR
        plausibility_gate: bool = True,        # the cfg switch (2026-09-18 ON, 2026-09-21 OFF)
        carry_max: float = CARRY_MAX_DEFAULT,  # m
        move_tol: float = MOVE_TOL_DEFAULT,    # m
        goal_scale: float = GOAL_SCALE_DEFAULT,  # m
        lift_z: float | None = None,           # CHANGED (2026-10-18): lift-only success (estimated z > lift_z); None = RoboTwin's test
        episode_log: str | None = None,        # JSONL of finished episodes (append)
        env_tag: str | None = None,            # free text written into every log row
        action_rep: str | None = None,         # CHANGED (2026-11-07): an aa_meta.json = 7-d axis-angle actions; None = 8-d ee8
        # CHANGED (ADDED 2026-11-19): the dataset's delta_meta.json (or its inline form) = the action is an INCREMENT of the
        # reported pose in the axis-angle layout (needs action_rep); None = the absolute command, as before
        delta_action=None,
        # CHANGED (ADDED 2026-11-19): the region the dense estimator reward measures the distance to (robotwin_reward.py):
        # "robotwin" (default, unchanged) = RoboTwin's {x < -0.15, z > 0.90}; "lift" = {z > lift_z}, the lift-only success
        goal_region: str = "robotwin",
        # CHANGED (ADDED 2026-11-20): the arm model between the command and the world model (rl/dice/local_ctrl.py), here
        # {kind: robotwin_sim, python: ..., sim_repo: ..., robotwin_root: ..., gpu: ...}; None = no controller, as before
        local_ctrl=None,
        **kwargs,
    ):
        if kwargs:
            hints = {k: REMOVED_KWARGS.get(k, "not a constructor argument") for k in sorted(kwargs)}
            raise TypeError(f"RoboTwinWMWrapper: unknown kwargs {hints}; delete them from env.specific")
        self.wm_ckpt, self.run_cfg = abs_path(wm_ckpt), abs_path(run_cfg)
        self.deterministic, self.renorm_quat = bool(deterministic), bool(renorm_quat)
        self.gate = bool(plausibility_gate)
        self.carry_max, self.move_tol, self.goal_scale = float(carry_max), float(move_tol), float(goal_scale)
        self.lift_z = None if lift_z is None else float(lift_z)          # CHANGED (2026-10-18)
        self.episode_log = None if not episode_log else str(episode_log)
        self.env_tag = env_tag
        self._estimator_path = estimator
        # CHANGED (2026-10-18): who decides success under reward_source="foundation" (validated before the WM loads)
        if foundation_success not in ("head", "estimator"):
            raise ValueError(f"foundation_success={foundation_success!r}; expected 'head' or 'estimator'")
        if foundation_success != "head" and reward_source != "foundation":
            raise ValueError(f"foundation_success={foundation_success!r} needs reward_source='foundation' "
                             f"(got {reward_source!r})")
        self.foundation_success = foundation_success
        if foundation_success == "estimator":
            self.FOUNDATION_DECIDES_SUCCESS = False   # instance override: WMEnvBase.step keeps _score's success/done
        # CHANGED (ADDED 2026-11-19): validated before the WM loads
        if goal_region not in ("robotwin", "lift"):
            raise ValueError(f"goal_region={goal_region!r}; expected 'robotwin' or 'lift'")
        if goal_region == "lift" and self.lift_z is None:
            raise ValueError("goal_region='lift' measures the distance to {z > lift_z}: set lift_z")
        self.goal_region = goal_region
        if delta_action is not None and not action_rep:
            raise ValueError("delta_action: the bottle increments are defined in the axis-angle layout -- set action_rep "
                             "(the dataset's aa_meta.json)")
        self._pos_rest = None
        self._prev_raw = None
        self._k = self._ep = 0
        self._seed_base = 0
        super().__init__(image_size=image_size, episode_cap=episode_cap, device=device, seed=seed,
                         reward_source=reward_source,
                         foundation_reward=foundation_reward, load_wm=load_wm,
                         delta_action=delta_action,                               # CHANGED (ADDED 2026-11-19)
                         local_ctrl=local_ctrl)                                   # CHANGED (ADDED 2026-11-20)
        # CHANGED (2026-11-07, bottle RL on an axis-angle BC; user: "后续全部使用axis angle"):
        # action_rep = the aa_meta.json of an axis-angle dataset (bottle_axis_angle_20261106/code/make_aa_dataset.py). The policy then
        # acts in 7-d [x y z rx ry rz g] and _sanitise turns each action into the 8-d ee8 command first; the state stays 8-d ee8.
        # None (default) = the 8-d ee8 actions, bit-identical to before.
        self._rep = None
        if action_rep:
            from gym import spaces
            from rl.dice.aa_rep import AxisAngleRep
            self._rep = AxisAngleRep.load(abs_path(action_rep))
            self.action_space = spaces.Box(-1.0, 1.0, shape=(ACTION_DIM - 1,), dtype=np.float32)
        # CHANGED (ADDED 2026-11-19): a delta_meta.json given as a file records the axis-angle frame it was made in; it must be
        # this env's (the inline form a finetune cfg carries holds only the numbers, checked against the dataset at start)
        if self._delta is not None:
            from rl.dice.delta_action import load_meta
            units = (load_meta(delta_action) or {}).get("units") or {}
            if "q_ref_wxyz" in units and not (np.allclose(units["q_ref_wxyz"], self._rep.q_ref)
                                               and np.isclose(float(units["half_range_rad"]), float(self._rep.half))):
                raise ValueError(f"delta_action was made in the axis-angle frame q_ref {units['q_ref_wxyz']} / half "
                                 f"{units['half_range_rad']}, action_rep {action_rep} holds {self._rep.q_ref.tolist()} / "
                                 f"{self._rep.half}")
        self.estimator: BottleEstimator | None = None
        self.reward: BottleReward | None = None
        if self.core is not None:
            cfg = self.core.cfg
            assert int(cfg.dataset.horizon) == WARMUP_LEN + 1, (
                f"{self.core.spec.cfg_path}: dataset.horizon={cfg.dataset.horizon}; pass the STAGE-2 run dir (horizon 10)")
            assert self.core.action_dim == ACTION_DIM, self.core.action_dim
            assert self.core.resolution == self.image_size, (self.core.resolution, self.image_size)
            assert self.core.n_tokens - 1 == WARMUP_LEN, self.core.n_tokens
            bank = self._load_bank(start_bank, self.wm_ckpt)
            if int(bank.z.shape[1]) != WARMUP_LEN or bank.a_raw is None:
                raise ValueError(f"start_bank {start_bank} is not a RoboTwin bank (window {tuple(bank.z.shape[1:2])}, "
                                 f"a_raw {'present' if bank.a_raw is not None else 'missing'}); "
                                 "bake one with `python -m env.start_bank from-robotwin-selection`")
            # CHANGED (2026-10-18): also built when the estimator only decides success (foundation_success="estimator")
            if self.reward_source == "estimator" or self.foundation_success == "estimator":
                self.estimator = BottleEstimator(self._estimator_path, self.device)
                self.reward = BottleReward(gate=self.gate, carry_max=self.carry_max, move_tol=self.move_tol,
                                           goal_scale=self.goal_scale, episode_log=self.episode_log, env_tag=env_tag,
                                           lift_z=self.lift_z,                 # CHANGED (2026-10-18): lift_z
                                           goal_region=self.goal_region)       # CHANGED (ADDED 2026-11-19)
                missing = [i for i, d in enumerate(bank.draws) if "pos_rest" not in d]
                if missing:
                    raise ValueError(f"start_bank {start_bank}: draws {missing[:5]} carry no pos_rest (the estimator's "
                                     "resting reading); re-bake with --estimator")

    # -- compat / convenience --------------------------------------------------------------
    @property
    def model(self):
        return None if self.core is None else self.core.model

    @property
    def est(self):
        return None if self.estimator is None else self.estimator.est

    @property
    def n_episodes_done(self) -> int:
        return 0 if self.reward is None else self.reward.n_episodes_done

    def ee_raw(self) -> np.ndarray:
        """xyz (m) of the pose the WM last consumed (self._state is normalised)."""
        return (np.asarray(self._state, np.float64)[:3] - self.core.a_offset[:3]) / self.core.a_scale[:3]

    # -- hooks ---------------------------------------------------------------------------
    def wm_spec(self) -> WMSpec:
        return WMSpec.robotwin(self.wm_ckpt, self.run_cfg, self.deterministic)

    def _call_seed(self, kind: str) -> int:
        # dream: seed_base + 2t + 1 (t before the increment, odd); decode: seed_base + 2t (t after, even);
        # the reset frame is decoded with seed_base itself (t = 0)
        return self._seed_base + 2 * self._t + (1 if kind == "dream" else 0)

    def _sanitise(self, action) -> np.ndarray:
        """Clip; optionally re-normalise the quaternion and keep its sign continuous."""
        if self._rep is not None:                    # CHANGED (2026-11-07): 7-d axis-angle action -> 8-d ee8 (action_rep)
            action = self._rep.to_ee8(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM - 1))
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)
        if not self.renorm_quat:
            return a
        raw = (a - self.core.a_offset) / self.core.a_scale
        q = raw[3:7]
        n = float(np.linalg.norm(q))
        if n > 1e-6:
            q = q / n
            if float(np.dot(q, self._prev_raw[3:7])) < 0:
                q = -q
            raw[3:7] = q
        self._prev_raw = raw.copy()
        return np.clip(raw * self.core.a_scale + self.core.a_offset, -1.0, 1.0)

    # CHANGED (ADDED 2026-11-20): local controller hooks (rl/dice/wm_env.py, rl/dice/local_ctrl.py)
    def _ctrl_reach(self, a: np.ndarray) -> np.ndarray:
        """The arm model takes and returns the 8-d normalised ee8 (the reached wrist pose + the COMMANDED gripper). Its
        quaternion is put on the side of the previous pose (the sign continuity the world model's history keeps) and becomes
        the memory the next _sanitise aligns to."""
        r = np.asarray(self._ctrl.step(a), np.float64).reshape(ACTION_DIM)
        raw = (r - self.core.a_offset) / self.core.a_scale
        if float(np.dot(raw[3:7], self._prev_raw[3:7])) < 0:
            raw[3:7] = -raw[3:7]
        self._prev_raw = raw.copy()
        return np.clip(raw * self.core.a_scale + self.core.a_offset, -1.0, 1.0)

    def _delta_ref(self) -> np.ndarray:
        """CHANGED (ADDED 2026-11-19): the reported pose (8-d ee8, the previous sanitised command) in the action's 7-d axis-angle
        layout -- the reference of an increment, as the dataset conversion (delta_action.task_layout "ab": aa.from_ee8)."""
        return np.asarray(self._rep.from_ee8(np.asarray(self._state, np.float64).reshape(ACTION_DIM)), np.float64)

    def _before_reset(self) -> None:
        if self.reward is not None and self.reward.open_episode():
            self.reward.log_episode(ended="reset")      # truncated by the outer wrapper

    def _after_reset(self, idx: int, meta: dict) -> None:
        self._k, self._ep = int(idx), int(meta["cache_ep"])
        self._seed_base = (self._wm_seed * 1_000_003 + self._ep * 1009) * 4096
        self._prev_raw = self._bank.a_raw[idx][-1].numpy().astype(np.float64).copy()
        if self.reward is not None:
            self._pos_rest = np.asarray(meta["pos_rest"], np.float64)
            self.reward.start_episode(self._k, self._ep, self._pos_rest, self._wm_seed)

    def _estimate_direct(self, frame_u8: np.ndarray):
        return self.estimator(frame_u8)

    def est_runner(self, cv_workers: int = 0):
        return None if self.estimator is None else self.estimator.batch

    def _score(self, frame, frame_u8, z, a, cap_hit) -> tuple[float, bool, dict]:
        info = {"t": self._t, "episode": self._ep, "reset_idx": self._k, "success": False}
        if self.reward is None:                          # "none" / "foundation"
            return 0.0, False, info
        pos, up = self._estimate(frame_u8)               # the SAME decoded sample the policy sees
        ee = self.ee_raw()
        reward, success, upd = self.reward.score(pos, up, ee, self._t, cap_hit)
        info.update(upd)
        return reward, success, info

    def _close_domain(self) -> None:
        self.estimator = None


__all__ = ["RoboTwinWMWrapper", "DEFAULTS", "WARMUP_LEN", "ACTION_DIM", "GRIP", "OBS_KEY", "REMOVED_KWARGS"]
