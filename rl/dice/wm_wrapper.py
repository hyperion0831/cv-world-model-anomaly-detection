"""The PushT task, stepped by the world model instead of MuJoCo.

=== REFERENCE ===
  rl/dice/wm_env.py        WMEnvBase: the gym surface, step/reset skeleton, batching hooks, foundation reward,
                           start-bank reset -- everything that is not the task (CHANGED 2026-09-27: moved there)
  rl/dice/pusht_estimator.py   CVEstimator: the CV labeler over the decoded frame (the state estimator)
  rl/dice/pusht_reward.py      PushTReward: reward + the box criterion + the info keys
  rl/dice/wrapper.py       our MuJoCo env -- identical gym surface, so DICE-RL's make_async / MultiStep /
                           agents need no change: only the gym id differs
  env/wm_core.py           WMSpec.pusht: the checkpoint's loading (n_frames 10, sampling_timesteps 10, strict=False)

WHY
  Phase 5 finetunes the BC policy with RL. Doing that against MuJoCo would be honest but slow; the world
  model is the fast stand-in the whole project is built around. Training happens here, evaluation happens
  in MuJoCo -- a policy that only improves inside its own dream has not improved.

THE CHECKPOINT MATTERS
  `outputs/iws_sim_s5_stage2_long/.../epoch=8-step=1000000.ckpt` is the SIM-domain model, stride-5, 1M steps.
  `outputs/pusht_real/checkpoints/pusht_real.ckpt` is the REAL-domain one (our lab camera: red T on a white
  table, trained from scratch on data v2). CHANGED (2026-11-12): it replaced Yixuan's camera-1 model as the only
  real model. Its own action affine (fit on data v2) is not registered in env/reach_clip.ACTION_BOXES: it is
  driven in the policy units, policy_normalizer=repro_assets/pusht_real_action_normalizer.json (the OURS affine,
  registered there as "ours_merged"; _to_model converts at the dream). Measured on
  our own demonstration frames, the sim model autoencodes them to 2.01 grey levels, i.e. the visual domains
  match. Dream fidelity is the real limit: with a 9-frame real warmup and the recorded actions, decoded error
  grows 7.33 -> 23.57 grey levels over 10 steps against that 2.01 floor -- which is why success must be
  re-measured in MuJoCo.

THREE SUBSTITUTIONS, ALL MEASURED
  S1  `state` is the COMMANDED action, not an achieved end-effector: the collector's own data gives
      |achieved - commanded| = 0.15-0.84 px, below the CV labeler's noise floor. S1 covers only the dream's OWN
      steps; everything the model is fed from a recording (the bank's windows) is the ACHIEVED pose it was
      trained on. S1 holds only on the demo distribution: a command outside the controller's workspace box
      moves the arm there in the dream but not in MuJoCo (an RL arm once solved centre1 that way), so every command goes through that box (env/reach_clip.py,
      registered per action affine; no flag to skip it) and `state` reports the clipped command. The agent
      still stores the policy's raw command.
  S2  reward and the box criterion come from CV-labelling the DECODED frame (same compute_reward as the
      collector). The labeler's own noise (position ~1 px, angle p95 5.26 deg) is inside this env's reward.
  S3  `reward_source="foundation"` swaps the reward for a zero-shot reward model's progress increment
      (rl/reward/) on the CLEAN decoded frames; success/done stay on the CV box criterion and the CV reward is
      kept in info["cv_reward"]. "cv" (default) is the env's own reward.

STRIDE  One action == 5 PID substeps == one world-model step (the stride-5 model); the bank's windows were
rendered at that stride.

START BANK -- THE ONLY RESET
  `start_bank=<manifest.json>` (env/start_bank.py) is required. Every reset installs one RECORDED window
  (ten frames + achieved-EE history, encoded with this checkpoint; sha256 checked). The goal is the bank's
  fixed base goal (checked against `goal`). MuJoCo is never touched here: a sim task's bank is baked once from
  its reset set (`python -m env.start_bank from-reset-set`), a real task's bank is recorded (from-demos /
  build). The former resets were deleted on 2026-09-27; their kwargs are refused so an old cfg fails loudly.

TWO uint8 CONVERSIONS (kept exactly; the shared env passes the float frame for this reason)
  the observation ROUNDS ((x*255).round()), the CV labeler TRUNCATES (pusht_estimator.py) -- up to one grey
  level apart, as they always were.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.pusht_assets import ActionNormalizer, load_goal, BOX_POS_TOL, BOX_ANG_TOL   # noqa: E402
from env.reach_clip import reach_box_norm                                             # noqa: E402
from env.wm_core import WMSpec                                                        # noqa: E402
from rl.dice.convert import t_template                                                # noqa: E402
from rl.dice.pusht_estimator import CVEstimator                                       # noqa: E402
from rl.dice.estimators import make_estimator                                         # noqa: E402  CHANGED (2026-12-06)
from rl.dice.pusht_reward import PushTReward                                          # noqa: E402
from rl.dice.wm_env import WMEnvBase, abs_path                                        # noqa: E402

WM_CKPT = ("outputs/iws_sim_s5_stage2_long/20260715T2231_resume200k_to1m/"
           "checkpoints/epoch=8-step=1000000.ckpt")

DEFAULTS = dict(
    wm_ckpt=WM_CKPT,
    normalizer="repro_assets/action_normalizer.json",
)

WARMUP_LEN = 10          # frames of real context; the model attends over 10

# constructor arguments that no longer exist, with the reason, so a cfg that still carries one fails
# here with a pointer instead of being silently ignored
REMOVED_KWARGS = {
    "reach_clip": "2026-09-26: the workspace box (env/reach_clip.py) is always applied",
    "reset_set": "2026-09-27: resets come from start_bank; bake the set once with "
                 "`python -m env.start_bank from-reset-set --reset_set <json> --out <dir>`",
    "start_noise_px": "2026-09-27: no live MuJoCo sampling; bake a bank",
    "start_noise_deg": "2026-09-27: no live MuJoCo sampling; bake a bank",
    "goal_noise_px": "2026-09-27: the goal is the bank's fixed base goal",
    "goal_noise_deg": "2026-09-27: the goal is the bank's fixed base goal",
    "start_pool_size": "2026-09-27: no sampler thread; a bank reset is an index lookup",
    "initial_hdf5": "2026-09-27: the bank carries the warmup window",
    "initial_frame": "2026-09-27: the bank carries the warmup window",
    "frame_stride": "2026-09-27: the bank was rendered at the model's stride",
    "pose_calib": "2026-09-27: the bank carries each draw's start pose (T_start)",
    "normalization_path": "never read by the env",
    "batch_wm": "2026-09-27: batched stepping is the only venv path (rl.dice.agents)",
}


class IWSPushTWMWrapper(WMEnvBase):
    """MuJoCo-free: the world model supplies the images, the CV labeler the reward, the start
    bank the resets."""

    ACTION_DIM = 4
    DELTA_TASK = "pusht"       # CHANGED (ADDED 2026-11-19): increment actions are wired for PushT (rl/dice/wm_env.py)
    REWARD_SOURCES = ("cv", "foundation")
    FOUNDATION_DECIDES_SUCCESS = False

    def __init__(
        self,
        env=None,
        *,
        start_bank: str | None = None,
        goal: str,
        wm_ckpt: str = DEFAULTS["wm_ckpt"],
        normalizer: str = DEFAULTS["normalizer"],
        # CHANGED (2026-10-08, v2s): the affine the POLICY acts in (an ActionNormalizer json or a checkpoint) when it is
        # not the world model's own; see _to_model. None = the model's units (unchanged behaviour).
        policy_normalizer: str | None = None,
        image_size: int = 128,
        max_episode_steps: int = 50,
        # `make_async` declares `max_episode_steps` as its OWN named parameter and its generic branch calls
        # `make_(id, render=render, **kwargs)` -- so the cfg's env.max_episode_steps never reaches this
        # constructor. `episode_cap` rides in through env.specific and overrides it.
        episode_cap: int | None = None,
        # zero/negative tolerances disable termination (the --no-early-stop path)
        box_pos_tol: float = BOX_POS_TOL,
        box_ang_tol: float = BOX_ANG_TOL,
        cv_fail_penalty: float = -10.0,
        reward_ang_weight: float = 1.0,
        cv_preset: str = "SIM_RED",
        goal_overlay: bool = False,   # draw the goal T outline INTO obs rgb
        device: str = "cuda:0",
        seed: int = 0,
        render: bool = False,
        # their PRETRAIN agent passes abs_action=cfg.abs_action to make_async (agent/pretrain/train_agent.py:169)
        # and the generic branch forwards it to the ctor; a robomimic flag, meaningless here, accepted so a BC
        # job naming this env id constructs (CHANGED 2026-09-27: was refused with the other unknown kwargs)
        abs_action: bool = False,
        # "cv" (default) or "foundation" = a zero-shot reward model behind `foundation_reward`
        reward_source: str = "cv",
        foundation_reward: dict | None = None,
        # spaces only, no world model, no bank (a BC pretrain venv that is never rolled out)
        load_wm: bool = True,
        # CHANGED (ADDED 2026-11-19): the dataset's delta_meta.json (or its inline form): step() takes INCREMENTS of `state`,
        # the only policy interface (rl/dice/wm_env.py, rl/dice/delta_action.py). None: reset and step_abs work (the
        # teleop), step() refuses.
        delta_action=None,
        # CHANGED (ADDED 2026-11-20): the arm model between the command and the world model (rl/dice/local_ctrl.py), e.g.
        # {kind: mujoco_pusht, initial_hdf5: ..., initial_frame: 45} or {kind: real_aloha}; None = no controller, as before
        local_ctrl=None,
        # CHANGED (ADDED 2026-10-27 in wt_sam3_rl, brought here 2026-12-06): WHICH estimator reads the decoded frame for the reward --
        # "hsv" (the CV labeler with cv_preset; default) or "sam3" (rl/dice/sam3_estimator.py); estimator_kwargs = its own arguments
        estimator: str = "hsv",
        estimator_kwargs: dict | None = None,
        # CHANGED (ADDED 2026-12-06): the T-shape detector on SAM3's masks (ood/online.py Monitor: mode log | end, penalty, log_dir);
        # needs estimator=sam3 with estimator_kwargs.mask_out=128. None = no detector, as before
        ood=None,
        **kwargs,
    ) -> None:
        if kwargs:
            hints = {k: REMOVED_KWARGS.get(k, "not a constructor argument") for k in sorted(kwargs)}
            raise TypeError(f"IWSPushTWMWrapper: unknown kwargs {hints}; delete them from env.specific")
        if load_wm and not start_bank:
            raise TypeError("IWSPushTWMWrapper: start_bank is required (env/start_bank.py manifest.json): "
                            "the bank is the only reset")
        root = REPO_ROOT
        self.goal = load_goal(root / goal)
        self._goal_path = str(goal)
        # "ckpt" = the checkpoint's own action affine (same numbers the json holds for the sim model; the real
        # model has no json). Any other value is the historical json path.
        self.norm = (ActionNormalizer.from_ckpt(root / wm_ckpt) if normalizer == "ckpt"
                     else ActionNormalizer.load(root / normalizer))
        # CHANGED (2026-10-08, v2s): with policy_normalizer the action space, `state`, the workspace box and self.norm
        # are in the POLICY's units (the BC and its demos keep theirs); a command goes to metres and into the
        # model's own units only where the dream consumes it (_to_model), a bank window's pose comes back (_from_model)
        self._model_norm = None
        if policy_normalizer is not None:
            pp = root / policy_normalizer
            self._model_norm = ActionNormalizer.from_ckpt(root / wm_ckpt)
            self.norm = ActionNormalizer.from_ckpt(pp) if pp.suffix == ".ckpt" else ActionNormalizer.load(pp)
        # the controller's workspace box, applied to every command in _sanitise and never switched off (S1):
        # the box registered for this model's action affine; an unregistered affine raises here, before the
        # model loads
        self._reach_lo, self._reach_hi = reach_box_norm(self.norm)
        self.wm_ckpt = abs_path(wm_ckpt)
        self.box_pos_tol = float(box_pos_tol)
        self.box_ang_tol = float(box_ang_tol)
        self.cv_fail_penalty = float(cv_fail_penalty)
        self.reward_ang_weight = float(reward_ang_weight)
        self.goal_overlay = bool(goal_overlay)
        self.cv_preset = str(cv_preset)
        self._base_goal = dict(self.goal)
        self.last_draw: dict | None = None
        self.last_start_pose_px: tuple | None = None
        self._tpl = t_template(128)
        super().__init__(image_size=image_size,
                         episode_cap=int(episode_cap if episode_cap is not None else max_episode_steps),
                         device=device, seed=seed,
                         reward_source=reward_source, foundation_reward=foundation_reward, load_wm=load_wm,
                         delta_action=delta_action,                                # CHANGED (ADDED 2026-11-19)
                         local_ctrl=local_ctrl)                                    # CHANGED (ADDED 2026-11-20)
        self.estimator: CVEstimator | None = None     # CHANGED (2026-12-06): or a Sam3Estimator, the same interface
        self._ood = None                              # CHANGED (ADDED 2026-12-06)
        self.reward = PushTReward(cv_fail_penalty=self.cv_fail_penalty, reward_ang_weight=self.reward_ang_weight,
                                  box_pos_tol=self.box_pos_tol, box_ang_tol=self.box_ang_tol)
        if self.core is not None:
            # the bank's goal and checkpoint must be this env's (a bank baked for another goal or encoded by
            # another model is a silent domain error otherwise)
            bank = self._load_bank(start_bank, self.wm_ckpt)
            if bank.goal and str(bank.goal) != str(goal):
                raise ValueError(f"start_bank {start_bank} was recorded around goal "
                                 f"{bank.goal!r}, env goal is {goal!r}")
            self._z0_hist, self._a0_hist = bank.z[0], bank.a[0]     # draw 0 stands in until the first reset
            # CHANGED (2026-12-06): make_estimator("hsv") is the CVEstimator built here before
            self.estimator = make_estimator(str(estimator), preset=cv_preset, resolution=self.image_size, device=device,
                                            **{str(k): v for k, v in dict(estimator_kwargs or {}).items()})
            if ood:
                from ood.online import Monitor
                if getattr(self.estimator, "mask_out", None) != 128:
                    raise ValueError("env.specific.ood needs estimator=sam3 with estimator_kwargs.mask_out=128")
                self._ood = Monitor(**{str(k): v for k, v in dict(ood).items()})

    # -- hooks ---------------------------------------------------------------------------
    def _ctrl_context(self) -> dict:
        """CHANGED (ADDED 2026-11-20): the controller works in this env's command units (the policy's): its normaliser."""
        return dict(norm=self.norm)

    def wm_spec(self) -> WMSpec:
        return WMSpec.pusht(self.wm_ckpt)

    def _sanitise(self, action) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(4), -1.0, 1.0)
        # the model's box, always (per-dimension bounds; for the sim box this is the controller's
        # projection to 1e-12). The model and `state` see the clipped command; the caller keeps its raw one.
        return np.clip(a, self._reach_lo, self._reach_hi)

    # CHANGED (2026-10-08, v2s): policy units <-> the model's units (identity without policy_normalizer). The model side
    # is clipped to its training range [-1, 1]; a no-op when the policy's box lies inside the model's range.
    def _to_model(self, a: np.ndarray) -> np.ndarray:
        if self._model_norm is None:
            return a
        return np.clip(self._model_norm.normalize(self.norm.unnormalize(a)), -1.0, 1.0)

    def _from_model(self, a: np.ndarray) -> np.ndarray:
        if self._model_norm is None:
            return a
        return self.norm.normalize(self._model_norm.unnormalize(a))

    def _to_u8(self, frame: torch.Tensor) -> np.ndarray:
        """The OBSERVATION's conversion: rounding (the CV labeler's is truncation, pusht_estimator.py)."""
        return (frame.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()

    def _after_reset(self, idx: int, meta: dict) -> None:
        self._z0_hist, self._a0_hist, _ = self._bank[idx]
        self.goal = dict(self._base_goal)
        self.last_draw = dict(meta)
        self.last_start_pose_px = tuple(float(v) for v in meta["T_start"])
        if self._ood is not None:                        # CHANGED (ADDED 2026-12-06)
            self._ood.reset(idx)

    def _estimate_direct(self, frame: torch.Tensor) -> dict:
        return self.estimator(frame)                     # same decoder sample as the obs

    def est_runner(self, cv_workers: int = 0):
        if int(cv_workers) <= 0:
            return None                                  # CV stays in the env threads
        est = self.estimator

        def runner(frames):                              # env 0's labeler: persistent spawn pool
            return est.batch(frames, n_workers=int(cv_workers))
        return runner

    def _score(self, frame, frame_u8, z, a, cap_hit) -> tuple[float, bool, dict]:
        st = self._estimate(frame)                       # the CV pose reads the FLOAT frame (S2)
        reward, success, info = self.reward.score(st, self.goal)
        if self._ood is None:
            return reward, success, info
        # CHANGED (ADDED 2026-12-06): the shape detector, batched over the envs like the estimator
        req = (self._ood, frame_u8, st["mask"])
        b = self._wm_batcher
        scores = b.submit("ood", self._wm_slot, req) if b is not None and b.in_worker() else self._ood.run([req])[0]
        return self._ood.judge(scores, reward, success, info, cap_hit)

    def batch_runners(self, cv_workers: int = 0) -> dict:
        runners = super().batch_runners(cv_workers=cv_workers)
        if self._ood is not None:
            runners["ood"] = self._ood.run
        return runners

    def _obs_rgb(self, frame_u8: np.ndarray) -> np.ndarray:
        if not self.goal_overlay:
            return frame_u8
        # observation-side only: the reward's CV pose reads the float tensor, so the labeler never sees
        # these pixels. Same draw call as the MuJoCo wrapper and the training frames.
        from env.pusht_assets import draw_goal_outline
        return draw_goal_outline(np.ascontiguousarray(frame_u8.copy()), self.goal, self._tpl)

    def _close_domain(self) -> None:
        if self.estimator is not None:
            self.estimator.close()
            self.estimator = None


__all__ = ["IWSPushTWMWrapper", "WM_CKPT", "DEFAULTS", "WARMUP_LEN", "REMOVED_KWARGS"]
