"""The IWS PushT task in DICE-RL's observation format.

=== REFERENCE === external/dice-rl/env/gym_utils/wrapper/pusht_image.py:16-222
``PushTImageWrapper``. Same shape and the same contract: a ``gym.Env`` that CONSTRUCTS ITS
OWN environment (their ``make_async`` passes ``env=None`` for ``env_type: pusht`` and lets
the wrapper build it), exposes ``observation_space = Dict{state, rgb}`` and a ``[-1,1]``
action box, and returns ``obs, reward, done, info`` from ``step``.

WHY A WRAPPER IS NEEDED FOR BC AND NOT ONLY FOR RL
  ``PreTrainAgent.__init__`` (their train_agent.py:154) builds ``self.venv = make_async(...)``
  unconditionally, and rolls it out every ``val_freq`` epochs. So offline BC pretraining
  cannot skip having an environment. The same wrapper serves phase 5's online finetuning,
  so it is written once.

WHAT IS DELIBERATELY DIFFERENT FROM THEIRS

  D1  No ``normalize_obs`` / ``unnormalize_action``. Theirs rescales with the min/max stored
      in normalization.npz, because their converter fitted that box to the dataset. Ours
      writes the IDENTITY there on purpose: states and actions already live in [-1,1] under
      the world model checkpoint's affine, fitted over all 10k demonstrations. Rescaling to
      the 66 episodes' own range would fork this policy's action space away from the world
      model it gets finetuned against in phase 5. So the methods exist and are the identity,
      rather than being deleted, to keep the two files diffable.

  D2  ``state`` is the ACHIEVED end-effector, 4-d (two arms' xy), against their 2-d agent
      position. Achieved rather than commanded: a policy conditioned on its own command
      would be conditioned on something it never observed. Same quantity, same affine, as
      ``convert.py`` writes into the dataset.

  D3  The goal is not in the observation. task1 has one fixed goal, so it is a constant, and
      a constant carries no information. This is the one line that has to change if a single
      policy is ever asked to cover task1-6.

  D4  ``reward`` is the planner's own reward (position + angle against the goal, from
      ground-truth qpos), not a coverage score. ``done`` is the box criterion rather than their
      ``success_threshold`` on coverage. See docs/success_criterion_zh.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import gym
import numpy as np
from gym import spaces

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.fast_executor import FastExecutor             # noqa: E402
from env.pusht_assets import (                         # noqa: E402
    ActionNormalizer, PoseCalibration, compute_reward, load_goal,
    BOX_POS_TOL, BOX_ANG_TOL, box_dist, pose_errors,   # CHANGED (ADDED 2026-09-14)
)
from rl.dice.convert import t_template  # noqa: E402   # CHANGED (2026-09-14): max_point_disp deleted with MPD

DEFAULTS = dict(
    goal="repro_assets/goals/sim_ep2f45_left25_up5_cw100_goal.pt",
    pose_calib="repro_assets/mujoco_pose_calib.json",
    normalizer="repro_assets/action_normalizer.json",
    initial_hdf5="data/mujoco/pusht/val/episode_2.hdf5",
    initial_frame=45,
)


class IWSPushTImageWrapper(gym.Env):
    """MuJoCo bimanual PushT, rendered, in their {state, rgb} format."""

    metadata = {"render.modes": ["rgb_array"], "video.frames_per_second": 10}

    def __init__(
        self,
        env=None,                       # their make_async passes None; kept for parity
        goal: str = DEFAULTS["goal"],
        pose_calib: str = DEFAULTS["pose_calib"],
        normalizer: str = DEFAULTS["normalizer"],
        initial_hdf5: str = DEFAULTS["initial_hdf5"],
        initial_frame: int = DEFAULTS["initial_frame"],
        normalization_path: str | None = None,   # accepted, unused — see D1
        render_hw: tuple[int, int] = (128, 128),
        image_size: int = 128,
        frame_stride: int = 5,
        max_episode_steps: int = 50,
        # make_async consumes the `max_episode_steps` kwarg itself and never forwards it,
        # so through that path the wrapper always keeps the 50 default. `episode_cap`
        # is a forwardable alias: when given it overrides max_episode_steps.
        episode_cap: int | None = None,
        # CHANGED (2026-09-14, user): mpd_tol (MPD <= 5 px) -> the box criterion.
        # Zero/negative tolerances disable termination (the --no-early-stop path).
        box_pos_tol: float = BOX_POS_TOL,
        box_ang_tol: float = BOX_ANG_TOL,
        cv_fail_penalty: float = -10.0,
        reward_ang_weight: float = 1.0,
        goal_overlay: bool = False,   # draw the goal T outline INTO obs rgb (see _rgb)
        seed: int = 0,
        render: bool = False,      # their generic branch passes this to gym.make
        # CHANGED (ADDED 2026-08-19): discrete reset SET (env/reset_sets.py). When given,
        # reset() perturbs the T start pose and the goal by one recorded draw:
        #   reset(options={"reset_idx": i}) -> draw i   (evaluation: a FIXED set of N)
        #   reset()                         -> uniform random draw from the set
        # Start perturbation = env/reset_sets.apply_start_noise on the same FastExecutor
        # (the same call env/start_bank.py bakes the WM env's bank with, so draw i is the
        # same T pose in both domains); goal = perturbed_goal. None -> the fixed reset.
        reset_set: str | None = None,
        # CHANGED (ADDED 2026-11-19; user: "彻底删除之前的绝对值方法，只保留跟dice rl一样的增量"): the dataset's delta_meta.json or
        # its inline form (rl/dice/delta_action.py). step()'s action is ALWAYS an INCREMENT of the pose this env reports as
        # `state` (target = state + scale * clip(action, -1, 1)); there is no absolute policy interface. None: the env can
        # be built and reset (a converter's reset frame), step() refuses. Named explicitly because **kwargs below swallows
        # unknown keys.
        delta_action=None,
        **kwargs,                  # ... and abs_action etc.; tolerated, unused
    ) -> None:
        root = REPO_ROOT
        from rl.dice.delta_action import load_spec          # CHANGED (ADDED 2026-11-19)
        self._delta = load_spec(delta_action, task="pusht")
        if self._delta is not None and max(self._delta.dims) >= 4:
            raise ValueError(f"delta_action: dims {self._delta.dims} are not PushT's 4 pusher coordinates")
        self._state_norm = None                # the normalised state of the latest observation = the increments' reference
        self.goal = load_goal(root / goal)
        self._base_goal = dict(self.goal)
        from env.reset_sets import load_reset_set
        self._reset_set = load_reset_set(reset_set)
        if self._reset_set is not None and str(self._reset_set.base_goal) != str(goal):
            raise ValueError(f"reset_set {reset_set} was built around goal "
                             f"{self._reset_set.base_goal!r}, env goal is {goal!r}")
        self._reset_rng = np.random.default_rng(1000 + int(seed))
        self.last_draw: dict | None = None
        self.last_reset_idx: int | None = None
        self.last_start_pose_px: tuple | None = None
        self.calib = PoseCalibration.load(root / pose_calib)
        self.norm = ActionNormalizer.load(root / normalizer)
        self.initial_hdf5 = str(root / initial_hdf5)
        self.initial_frame = int(initial_frame)
        self.frame_stride = int(frame_stride)
        self._max_episode_steps = int(episode_cap if episode_cap is not None
                                      else max_episode_steps)
        self.box_pos_tol = float(box_pos_tol)     # CHANGED (2026-09-14)
        self.box_ang_tol = float(box_ang_tol)
        self.cv_fail_penalty = float(cv_fail_penalty)
        self.reward_ang_weight = float(reward_ang_weight)
        self.image_size = int(image_size)
        self.goal_overlay = bool(goal_overlay)
        self._tpl = t_template(128)

        self.executor = FastExecutor(seed=int(seed))
        self._t = 0

        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        obs = spaces.Dict()
        obs["state"] = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        # float32 / (0,1) EVEN THOUGH `_rgb()` returns uint8 in 0..255 -- verbatim from
        # their robomimic_image.py:120-131 vs :166, where the declared space and the returned
        # value likewise disagree. The declaration is load-bearing and the bounds are not:
        #   * AsyncVectorEnv allocates the shared buffer from dummy_env_fn's space, which is
        #     built from shape_meta and is ALWAYS float32 (their __init__.py:268-281);
        #     _worker_shared_memory writes using `env.observation_space` (:777), i.e. THIS
        #     one. Declaring uint8 here makes the worker write 49152 bytes per env into slots
        #     the parent reads as 196608 -- reset() then returns all-NaN, silently.
        #   * nothing ever checks the (0,1) bounds, and the vision net does its own `/255`
        #     (model/flow_matching/vision_resnet_mlp_flow_matching.py:278), so 0..255 is the
        #     value range both this env and the dataset must produce.
        obs["rgb"] = spaces.Box(
            0, 1, shape=(self.image_size, self.image_size, 3), dtype=np.float32)
        self.observation_space = obs

    # -- their identity hooks (D1) ---------------------------------------

    def normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        """Identity. The observation is already in [-1,1]; see D1 in the module docstring."""
        return obs

    def unnormalize_action(self, action: np.ndarray) -> np.ndarray:
        """Identity in THEIR sense (dataset box -> env box). The [-1,1] -> metres map is a
        different thing and lives in ``self.norm``, applied inside ``step``."""
        return action

    # -- observation ------------------------------------------------------

    def _rgb(self) -> np.ndarray:
        img = self.executor.render_frame()                     # (128,128,3) uint8
        if self.image_size != img.shape[0]:
            import cv2
            img = cv2.resize(img, (self.image_size, self.image_size),
                             interpolation=cv2.INTER_AREA)
        if self.goal_overlay:
            # goal-in-pixels: the observation carries CURRENT self.goal, so a collector
            # that swaps the goal per episode gets the right outline automatically
            # CHANGED (2026-08-26): .copy() -- ascontiguousarray on an already-contiguous
            # array returns the SAME buffer, so draw_goal_outline would draw the outline
            # INTO the renderer's frame. wm_wrapper._to_obs copies for the same reason.
            from env.pusht_assets import draw_goal_outline
            img = draw_goal_outline(np.ascontiguousarray(img.copy()), self.goal,
                                    self._tpl)
        # HWC, NOT CHW. Their two sides use different layouts and both are load-bearing:
        # the ENV side is sized from shape_meta (`[128, 128, 3]`, and their own pusht dummy
        # uses (96,96,3)), while the DATASET side is (N, C, H, W) per sequence.py. Emitting
        # CHW here still fills the shared-memory buffer -- the byte count matches -- so numpy
        # reshapes it silently and the image arrives scrambled with no error anywhere.
        return img                                             # (H, W, C) uint8

    def _pose(self) -> np.ndarray:
        x, y, yaw = self.executor.get_t_pose()
        cx, cy, th = self.calib.to_pixels(np.array([x]), np.array([y]), np.array([yaw]))
        return np.array([cx[0], cy[0], th[0]])

    def get_observation(self) -> dict:
        ee = self.executor.get_achieved_ee().astype(np.float64)
        self._state_norm = np.asarray(self.norm.normalize(ee), np.float64)   # CHANGED (ADDED 2026-11-19): the increments' reference
        return {"state": self._state_norm.astype(np.float32), "rgb": self._rgb()}

    # -- gym API ----------------------------------------------------------

    def seed(self, seed=None):
        # CHANGED (2026-08-21): also rebuild the reset RNG. Storing _seed alone left
        # `_reset_rng` on the constructor's default_rng(1000), so `venv.seed([...])`
        # never changed which draw a random reset picked. See wm_wrapper.seed().
        self._seed = seed
        if seed is not None:
            self._reset_rng = np.random.default_rng(1000 + int(seed))
        return [seed]

    def reset(self, options={}, **kwargs):
        self.executor.reset_to_frame(self.initial_hdf5, self.initial_frame)
        self._t = 0
        # CHANGED (ADDED 2026-08-19): draw-based start/goal. Explicit draw > set index >
        # random set member; no set and no draw -> the historical fixed reset.
        opts = options if isinstance(options, dict) else {}
        draw, idx = None, None
        if "draw" in opts:
            draw = opts["draw"]
        elif self._reset_set is not None:
            idx = opts.get("reset_idx", None)
            if idx is None:
                idx = int(self._reset_rng.integers(len(self._reset_set)))
            idx = int(idx) % len(self._reset_set)
            draw = self._reset_set[idx]
        if draw is not None:
            from env.reset_sets import apply_start_noise, perturbed_goal, validate_draw
            draw = validate_draw(draw)
            apply_start_noise(self.executor, self.calib, draw)
            self.goal = perturbed_goal(self._base_goal, draw)
        else:
            self.goal = dict(self._base_goal)
        self.last_draw, self.last_reset_idx = draw, idx
        self.last_start_pose_px = tuple(float(v) for v in self._pose())
        return self.get_observation()

    def step(self, action):
        """CHANGED (2026-11-19): the POLICY's step. `action` = INCREMENTS of the pose this env reports as `state`
        (rl/dice/delta_action.py) -- the only policy interface; the absolute-target one was removed."""
        from rl.dice.delta_action import require_spec
        spec = require_spec(self._delta, "IWSPushTImageWrapper.step")
        if self._state_norm is None:           # reset() ends with get_observation(), so this only guards a misuse
            self.get_observation()
        return self.step_abs(spec.to_abs(np.asarray(action, dtype=np.float64).reshape(4), self._state_norm))

    def step_abs(self, target):
        """One env step to an ABSOLUTE normalised target: what step() executes after its conversion (the simulator's
        executor takes targets). Not a policy interface -- for code that holds a target of its own (scripted checks)."""
        a = np.clip(np.asarray(target, dtype=np.float64).reshape(4), -1.0, 1.0)
        self.executor.track_exec(self.norm.unnormalize(a), self.frame_stride)
        self._t += 1

        pose = self._pose()
        state = {"success": np.array([True]),
                 "cx": pose[0:1], "cy": pose[1:2],
                 "sin_theta": np.sin(np.radians(pose[2:3])),
                 "cos_theta": np.cos(np.radians(pose[2:3]))}
        reward = float(compute_reward(
            state, self.goal, cv_fail_penalty=self.cv_fail_penalty,
            reward_ang_weight=self.reward_ang_weight)[0])
        # CHANGED (2026-09-14, user): box criterion replaces MPD, here and in `done`
        pos_err, ang_err = pose_errors(pose, self.goal)
        bdist = box_dist(pos_err, ang_err, self.box_pos_tol, self.box_ang_tol)
        success = bool(bdist <= 1.0)
        done = bool(success or self._t >= self._max_episode_steps)
        info = {"pos_err": pos_err, "ang_err": ang_err, "box_dist": bdist, "success": success,
                "cx": pose[0], "cy": pose[1], "theta_deg": pose[2],
                # CHANGED (ADDED 2026-08-19): the EPISODE's goal (varies under reset_set),
                # so evaluators score pos/ang error against the right goal per env
                "goal_cx": float(self.goal["cx"]), "goal_cy": float(self.goal["cy"]),
                "goal_theta_deg": float(np.degrees(np.arctan2(
                    self.goal["sin_theta"], self.goal["cos_theta"])))}
        return self.get_observation(), reward, done, info

    def render(self, mode="rgb_array", **kwargs):
        return self.executor.render_frame()

    def close(self):
        self.executor = None

    @property
    def max_episode_steps(self) -> int:
        return self._max_episode_steps


__all__ = ["IWSPushTImageWrapper"]
