"""The shared world-model gym env for DICE-RL: everything that is not the task (2026-09-27).

=== REFERENCE ===
  rl/dice/wm_wrapper.py            IWSPushTWMWrapper (PushT)      -- the two subclasses; each fills the
  rl/dice/robotwin_wm_wrapper.py   RoboTwinWMWrapper (RoboTwin)      hooks listed under HOOKS below
  env/wm_core.py                   WorldModelCore: the ONE IWS inference implementation (encode / dream / decode)
  env/start_bank.py                StartBank: the ONLY reset source of both domains
  rl/dice/wm_batch.py              WMBatcher / install_batched_step: the venv steps the n envs in n threads
  rl/reward/tracker.py             the optional zero-shot foundation reward (reward_source="foundation")

WHY
  Until 2026-09-27 the PushT and RoboTwin envs were two 500-line files with the same gym surface, the same
  step skeleton, the same batching hooks, the same foundation-reward branch and the same seeding, differing
  only in the task: how a command is sanitised, which estimator reads the decoded frame, and what reward /
  success that reading yields. This class is the common part; a domain contributes an estimator file, a
  reward file and a thin subclass.

THE GYM SURFACE (unchanged from both former envs; rl/dice/README.md explains the float32 lie)
  obs = {"state": (A,) float32 = the sanitised command the model consumed (S1: achieved == commanded in a
  dream), "rgb": (H,W,3) uint8 although the space is declared float32 (0,1)}; action Box(-1,1,(A,));
  old-gym 4-tuple step; reset(options={"reset_idx": i}) = draw i of the start bank, reset() = a seeded random
  draw; seed(); render() = the current frame; close().

STEP (the skeleton; the hooks are the domain)
    a = _sanitise(action)                     PushT: clip + the model's workspace box; RoboTwin: clip + quaternion renorm
    z_next = core.dream(z_hist, a_hist, a)    seed = _call_seed("dream")  (RoboTwin seeds every call; PushT never)
    slide the (frame, action) windows; t += 1
    frame = core.decode(z_next)               float (3,H,W); seed = _call_seed("decode")
    frame_u8 = _to_u8(frame)                  PushT rounds, RoboTwin truncates -- kept per domain, up to 1 grey level
    _fr_frame / _rgb = _obs_rgb(frame_u8)                   (PushT draws the goal outline INTO the observation)
    reward, success, info = _score(frame, frame_u8, z_next, a, cap_hit)   estimator + reward, the domain
    done = success or t >= cap; foundation reward merged if configured (FOUNDATION_DECIDES_SUCCESS)

BATCHED STEPPING (rl/dice/wm_batch.py, installed by rl.dice.agents for every venv of a WM env id)
  Inside a batcher worker thread _dream / _decode / _estimate hand their call to the WMBatcher; once every
  active env has handed in, each kind runs as ONE call: dream / decode through the core (batch_runners
  below), "est" through the domain's est_runner. Outside a venv (evaluators, collectors) the same methods run
  the call directly. Seeds: a batched call uses wm_core.combine_seeds over the members' per-call seeds.

RESET = START BANK ONLY
  A bank (env/start_bank.py) holds one recorded window per draw: the latents of REAL frames (never
  synthesised) and their achieved-EE history, encoded with this env's checkpoint (sha256 checked). PushT
  banks are baked from MuJoCo reset sets or recorded real starts; RoboTwin banks from a selection.json of
  cache episodes (`python -m env.start_bank from-robotwin-selection`), carrying the raw action history and
  the estimator's resting reading in the draw meta. A reset is an index lookup, hence thread-safe.

HOOKS (a subclass implements or overrides)
  wm_spec()                     -> env.wm_core.WMSpec              what to load (per-model overrides live there)
  _sanitise(a)                  -> np.ndarray (A,) float64         the command the model consumes
  _to_u8(frame)                 -> (H,W,3) uint8                   the domain's float -> uint8 conversion
  _score(frame, u8, z, a, cap)  -> (reward, success, info)         estimator + reward
  _obs_rgb(u8)                  -> (H,W,3) uint8                   observation-side drawing (default: identity)
  _call_seed(kind)              -> int | None                      "dream" (before t += 1) / "decode" (after)
  _before_reset() / _after_reset(idx, meta)                        per-episode bookkeeping
  _estimate_direct(payload)     -> the estimator call outside a batcher
  est_runner(cv_workers)        -> fn(list) -> list | None         the batched estimator, or None
  _close_domain()
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import gym
import numpy as np
import torch
from gym import spaces

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.start_bank import StartBank                    # noqa: E402
from env.wm_core import WMSpec, WorldModelCore          # noqa: E402
from rl.reward.tracker import build_tracker             # noqa: E402

log = logging.getLogger(__name__)

_SHA_CACHE: dict[str, str] = {}


def abs_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def ckpt_sha256(path: str | Path) -> str:
    """sha256 of a world-model checkpoint (a bank records the one it was encoded with); cached per path,
    so the n envs of a venv hash it once."""
    key = str(abs_path(path))
    if key not in _SHA_CACHE:
        from env.start_bank import _sha256
        _SHA_CACHE[key] = _sha256(Path(key))
    return _SHA_CACHE[key]


class WMEnvBase(gym.Env):
    metadata = {"render.modes": ["rgb_array"], "video.frames_per_second": 10}

    ACTION_DIM: int = 0
    REWARD_SOURCES: tuple = ()
    # CHANGED (ADDED 2026-11-19): the task name a delta_meta.json must carry to be used with this env (rl/dice/delta_action.py).
    # None = increment actions are not wired for this domain: such an env can be built, reset and driven with step_abs (the
    # teleop, scripted checks); its policy step() refuses.
    DELTA_TASK: str | None = None
    FOUNDATION_DECIDES_SUCCESS: bool = False    # True: the reward model's success head ends the episode

    def __init__(self, *, image_size: int = 128, episode_cap: int, device: str = "cuda:0", seed: int = 0,
                 reward_source: str, foundation_reward=None,
                 load_wm: bool = True, delta_action=None, local_ctrl=None) -> None:
        super().__init__()
        # CHANGED (ADDED 2026-11-19; user: "改成增量吧", then "彻底删除之前的绝对值方法，只保留跟dice rl一样的增量"): delta_action =
        # the dataset's delta_meta.json or its inline form (rl/dice/delta_action.py). step()'s action is ALWAYS an INCREMENT of
        # the pose this env reports as `state` -- in a dream the previous command (S1) --: target = state + scale *
        # clip(action, -1, 1); there is no absolute policy interface. None: the env can be built and reset, step() refuses.
        from rl.dice.delta_action import load_spec
        if delta_action is not None and self.DELTA_TASK is None:
            raise NotImplementedError(f"{type(self).__name__}: increment actions (delta_action) are not wired for this env")
        self._delta = load_spec(delta_action, task=self.DELTA_TASK)
        if self._delta is not None and max(self._delta.dims) >= self.ACTION_DIM:
            raise ValueError(f"delta_action: dims {self._delta.dims} exceed this env's {self.ACTION_DIM}-d action")
        # CHANGED (ADDED 2026-11-20; user: "我们应该在本地也有一个local controller模拟出real env arm和mujoco可能存在的滞后", then
        # "我希望部署这个改进"): local_ctrl = env.specific.local_ctrl, a mapping for rl/dice/local_ctrl.build (which arm model).
        # With it every command goes through that model after _sanitise, the world model is fed the pose the arm REACHES and
        # `state` reports it, so an increment is added to the reached pose (the physics envs' convention). None / absent
        # (default) = no controller: the command is taken as reached (S1), bit-identical to before. Built at the first reset.
        self._ctrl_cfg = dict(local_ctrl) if local_ctrl else None
        self._ctrl = None
        self.image_size = int(image_size)
        self._max_episode_steps = int(episode_cap)
        self.device = str(device)
        self._wm_seed = int(seed)
        self._rng = np.random.default_rng(1000 + int(seed))
        self._fr_frame = None                   # the CLEAN decoded uint8 frame, kept only when a foundation reward is configured
        # the foundation-reward tracker connects NOW (fails loudly before the world model loads); None otherwise
        self.reward_source = str(reward_source)
        self._fr = build_tracker(reward_source, foundation_reward, allowed=self.REWARD_SOURCES)
        # set by rl.dice.wm_batch.install_batched_step for the envs of a venv; None = stepped directly
        self._wm_batcher = None
        self._wm_slot = 0
        self._bank: StartBank | None = None
        self.last_reset_idx: int | None = None
        self._t = 0
        self._state = None
        self._rgb = None

        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.ACTION_DIM,), dtype=np.float32)
        obs = spaces.Dict()
        obs["state"] = spaces.Box(-1.0, 1.0, shape=(self.ACTION_DIM,), dtype=np.float32)
        # float32 declaration is load-bearing even though rgb is uint8 -- README, shared memory
        obs["rgb"] = spaces.Box(0, 1, shape=(self.image_size, self.image_size, 3), dtype=np.float32)
        self.observation_space = obs
        # load_wm=False: spaces only (the DICE pretrain agent builds a venv it never rolls out)
        self.core: WorldModelCore | None = WorldModelCore.get(self.wm_spec(), self.device) if load_wm else None

    # -- hooks ---------------------------------------------------------------------------
    def wm_spec(self) -> WMSpec:
        raise NotImplementedError

    def _sanitise(self, action) -> np.ndarray:
        raise NotImplementedError

    # CHANGED (2026-10-08, v2s): the policy's action units vs the world model's. Identity unless a domain's policy acts
    # in another affine than its model's own normalizer (PushT on a WM whose action normalizer was refit, wm_wrapper.py).
    def _to_model(self, a: np.ndarray) -> np.ndarray:
        """The sanitised command (policy units) -> the model's normalised units, what the dream consumes."""
        return a

    def _from_model(self, a: np.ndarray) -> np.ndarray:
        """A pose in the model's units (a bank window's achieved pose) -> the policy's units."""
        return a

    def _to_u8(self, frame: torch.Tensor) -> np.ndarray:
        """(3,H,W) float in [0,1] -> (H,W,3) uint8 by truncation (the RoboTwin conversion; PushT overrides)."""
        return (frame.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    def _score(self, frame: torch.Tensor, frame_u8: np.ndarray, z: torch.Tensor, a: np.ndarray,
               cap_hit: bool) -> tuple[float, bool, dict]:
        raise NotImplementedError

    def _obs_rgb(self, frame_u8: np.ndarray) -> np.ndarray:
        return frame_u8

    def _call_seed(self, kind: str) -> int | None:
        return None

    def _before_reset(self) -> None:
        pass

    def _after_reset(self, idx: int, meta: dict) -> None:
        pass

    def _estimate_direct(self, payload):
        raise NotImplementedError

    def est_runner(self, cv_workers: int = 0):
        return None

    def _close_domain(self) -> None:
        pass

    # -- start bank ----------------------------------------------------------------------
    def _load_bank(self, start_bank: str | Path, wm_ckpt: str | Path) -> StartBank:
        bank = StartBank.load(abs_path(start_bank), device=self.device)
        if int(bank.a.shape[-1]) != self.ACTION_DIM:
            raise ValueError(f"start_bank {start_bank}: action width {bank.a.shape[-1]} != this env's {self.ACTION_DIM}")
        if bank.wm_ckpt_sha256:
            sha = ckpt_sha256(wm_ckpt)
            if sha != bank.wm_ckpt_sha256:
                raise ValueError(f"start_bank {start_bank} was encoded with checkpoint sha256 "
                                 f"{bank.wm_ckpt_sha256[:12]}..., this env loads {wm_ckpt} "
                                 f"({sha[:12]}...); re-bake the bank for this checkpoint")
        self._bank = bank
        return bank

    @property
    def n_starts(self) -> int:
        return len(self._bank)

    # -- the world-model calls, batched when inside a batcher worker thread ----------------
    def _dream(self, at: torch.Tensor) -> torch.Tensor:
        seed = self._call_seed("dream")
        b = self._wm_batcher
        if b is not None and b.in_worker():
            return b.submit("dream", self._wm_slot, (self._zh, self._ah, at, seed))
        return self.core.dream(self._zh, self._ah, at, seed=seed)

    def _decode(self, z: torch.Tensor) -> torch.Tensor:
        seed = self._call_seed("decode")
        b = self._wm_batcher
        if b is not None and b.in_worker():
            return b.submit("decode", self._wm_slot, (z, seed))
        return self.core.decode(z, seed=seed)

    def _estimate(self, payload):
        b = self._wm_batcher
        if b is not None and b.in_worker() and "est" in b.runners:
            return b.submit("est", self._wm_slot, payload)
        return self._estimate_direct(payload)

    def batch_runners(self, cv_workers: int = 0) -> dict:
        """rl/dice/wm_batch.py runners over THIS env's core (every env of a venv shares it)."""
        core = self.core

        def _seeds(seeds):
            seeds = list(seeds)
            if all(s is None for s in seeds):
                return None
            assert all(s is not None for s in seeds), seeds
            return seeds

        def dream(payloads):                       # [(z_hist, a_hist, a_new, seed)]
            zs, ahs, ans, seeds = zip(*payloads)
            return core.dream_batch(zs, ahs, ans, seeds=_seeds(seeds))

        def decode(payloads):                      # [(z, seed)]
            zs, seeds = zip(*payloads)
            return core.decode_batch(zs, seeds=_seeds(seeds))

        runners = {"dream": dream, "decode": decode}
        est = self.est_runner(cv_workers=cv_workers)
        if est is not None:
            runners["est"] = est
        return runners

    # -- gym API -------------------------------------------------------------------------
    def _require_wm(self) -> None:
        if self.core is None:
            raise RuntimeError(f"{type(self).__name__} built with load_wm=False cannot reset/step")

    def seed(self, seed=None):
        # the reset RNG is rebuilt here so venv.seed([...]) from the trainer controls the draw sequence
        if seed is not None:
            self._wm_seed = int(seed)
            self._rng = np.random.default_rng(1000 + int(seed))
        return [seed]

    def _obs(self) -> dict:
        return {"state": self._state.astype(np.float32), "rgb": self._rgb}

    def _set_frames(self, frame: torch.Tensor) -> np.ndarray:
        u8 = self._to_u8(frame)
        self._fr_frame = u8 if self._fr is not None else None
        self._rgb = self._obs_rgb(u8)             # PushT draws on a COPY, so u8 itself stays clean
        return u8

    def reset(self, options=None, **kwargs):
        self._require_wm()
        self._before_reset()
        opts = options if isinstance(options, dict) else {}
        idx = opts.get("reset_idx", None)
        if idx is None:
            idx = int(self._rng.integers(self.n_starts))
        idx = int(idx) % self.n_starts
        z_hist, a_hist, meta = self._bank[idx]
        self._zh = z_hist.clone()
        self._ah = a_hist.clone()
        self._t = 0
        self.last_reset_idx = idx
        # state at reset: the action that produced the current (last warmup) frame = the achieved pose there
        self._state = self._from_model(self._ah[-1].cpu().numpy().astype(np.float64))   # CHANGED (v2s): policy units
        self._after_reset(idx, dict(meta))
        if self._ctrl_cfg is not None:            # CHANGED (ADDED 2026-11-20): the arm model at rest at the reported start pose
            self._ctrl_reset(idx, dict(meta))
        frame = self._decode(self._zh[-1])
        self._set_frames(frame)
        if self._fr is not None:                  # P_0
            self._fr.reset(self._fr_frame)
        return self._obs()

    def step(self, action):
        """CHANGED (2026-11-19): the POLICY's step. `action` = INCREMENTS of the pose this env reports as `state`
        (rl/dice/delta_action.py) -- the only policy interface; the absolute-target one was removed."""
        self._require_wm()
        if self.DELTA_TASK is None:
            raise NotImplementedError(
                f"{type(self).__name__}.step: increment actions are not wired for this env, and the absolute-target policy "
                "interface was removed on 2026-11-19 (rl/dice/delta_action.py). step_abs() still takes an absolute command "
                "(the teleop, scripted checks).")
        from rl.dice.delta_action import require_spec
        spec = require_spec(self._delta, f"{type(self).__name__}.step")
        # CHANGED (2026-11-21; the bottle line's step, brought in from its tree on robo02): the increment is added to _delta_ref(),
        # the reported pose in the ACTION's layout -- the state itself here (bit-identical to before for PushT), the state's
        # quaternion as axis-angle for the bottle (robotwin_wm_wrapper.py, action_rep)
        ref = self._delta_ref()
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != ref.shape:
            raise ValueError(f"{type(self).__name__}.step: an increment action of shape {a.shape}, the pose in the action's "
                             f"layout has {ref.shape}")
        return self.step_abs(spec.to_abs(a, ref))

    def _delta_ref(self) -> np.ndarray:
        """CHANGED (ADDED 2026-11-21, from the bottle line): the pose this env reports as `state`, in the ACTION's layout and
        normalised units -- the reference an increment is added to (the dataset conversion used the same: delta_action.task_layout).
        Here the state itself; an env whose action layout differs from its state's overrides it."""
        return np.asarray(self._state, np.float64).reshape(-1).copy()

    def step_abs(self, target):
        """One env step to an ABSOLUTE normalised command: what step() executes after its conversion (the world model consumes
        absolute commands). Not a policy interface -- for code that holds a command of its own (the teleop's jog target,
        scripted checks)."""
        self._require_wm()
        a = self._sanitise(target)
        if self._ctrl is not None:                # CHANGED (ADDED 2026-11-20): the pose the arm reaches replaces the command
            a = self._ctrl_reach(a)
        at = torch.from_numpy(self._to_model(a)).float().to(self.device)   # CHANGED (v2s): the model's units
        z_next = self._dream(at)
        self._zh = torch.cat([self._zh[1:], z_next.unsqueeze(0)], 0)
        self._ah = torch.cat([self._ah[1:], at.unsqueeze(0)], 0)
        self._t += 1
        frame = self._decode(z_next)
        self._state = a                           # S1 (with a local controller: the pose the arm reached)
        frame_u8 = self._set_frames(frame)
        cap_hit = bool(self._t >= self._max_episode_steps)
        reward, success, info = self._score(frame, frame_u8, z_next, a, cap_hit)
        # CHANGED (2026-12-06): info["ood_end"] = the domain ends the episode as a FAILURE at this step (PushT: the shape detector,
        # ood/online.py); absent = as before
        done = bool(success or cap_hit or info.get("ood_end", False))
        if self._fr is not None:
            fr_reward, fr_info = self._fr.step(self._fr_frame, done=done)
            if self.FOUNDATION_DECIDES_SUCCESS:
                # success = the model's success head at THIS step's query, which also ends the episode
                success = bool(fr_info["fr_queried"] and self._fr.rm_success)
                reward = fr_reward + (self._fr.success_bonus if success else 0.0)
                done = bool(done or success)
            else:
                # the model's progress increment replaces the domain reward (kept in info); success/done stay
                info["cv_reward"] = reward
                reward = fr_reward + (self._fr.success_bonus if success else 0.0)
            info.update(fr_info)
        info["success"] = bool(success)
        return self._obs(), float(reward), done, info

    def render(self, mode="rgb_array", **kwargs):
        return self._rgb

    # -- local controller (rl/dice/local_ctrl.py; CHANGED (ADDED 2026-11-20)) ------------------------------------------------
    def _ctrl_context(self) -> dict:
        """What the domain hands its controller at construction (its normaliser ...)."""
        return {}

    def _ctrl_reset(self, idx: int, meta: dict) -> None:
        if self._ctrl is None:
            from rl.dice.local_ctrl import build
            self._ctrl = build(self._ctrl_cfg, **self._ctrl_context())
        self._ctrl.reset(np.asarray(self._state, np.float64), dict(meta, reset_idx=int(idx)))

    def _ctrl_reach(self, a: np.ndarray) -> np.ndarray:
        """One env step of the arm model towards the sanitised command `a` -> the pose reached (same layout and units)."""
        return np.asarray(self._ctrl.step(a), np.float64).reshape(np.shape(a))

    def close(self):
        if getattr(self, "_ctrl", None) is not None:   # CHANGED (ADDED 2026-11-20)
            self._ctrl.close()
            self._ctrl = None
        if getattr(self, "_fr", None) is not None:
            self._fr.close()
            self._fr = None
        self._close_domain()

    @property
    def max_episode_steps(self) -> int:
        return self._max_episode_steps


__all__ = ["WMEnvBase", "abs_path", "ckpt_sha256"]
