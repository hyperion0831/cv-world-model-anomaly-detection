"""RoboTwin two-arm (bim8) world-model env for DICE-RL: lift_pot ("lp"), the bim8 twin of robotwin_wm_wrapper.py (ADDED 2026-11-26).

User 11-26: "那我们用2500 ckpt结合robometer reward训吧，我希望跟我们三个种子的robotwin adjust bottle保持一致" -> "我希望在本地跑。先跑一个种子".
The bottle runs' world-model RL (robotwin_wm_wrapper.py: reward_source="foundation", the success head ends the episode, a local controller
between the command and the world model, increment actions) on the lift pot world model. Everything that is not the task is WMEnvBase's.

=== REFERENCE ===
  rl/dice/wm_env.py               WMEnvBase: the gym surface, step/reset skeleton, batching hooks, the foundation reward, start-bank reset
  rl/dice/robotwin_wm_wrapper.py  RoboTwinWMWrapper: the bottle env this one mirrors (seeding, foundation success, controller hooks)
  rl/dice/local_ctrl.py           RobotwinBimArm: the simulator's two arms (lp_sim.BiDriver) in a child process, norm = units in and out
  env/start_bank.py               from-bim8-starts: the bank baked from the task's physics starts (9 REAL frames per start)
  outputs/diagnostics/lp_iws_bc_20261126/code/eval_iws_lp.py   the lp BC's IWS evaluation: the same step, written as one loop

What differs from the bottle env, each forced by the task:
  * units: state and action are the 8-d bim8 [xL yL zL gL xR yR zR gR] in the SIMULATOR LINE's affine (policy_spec = its
    sim/robotwin/specs/<task>.json: normalize(x) = x * affine_scale + affine_offset), the units the lp BC was trained in
    (outputs/diagnostics/lp_iws_bc_20261126/code/convert_lp_iws.py: TaskSpec.state_to_policy / cmd_to_policy). That affine is not the world
    model's own normaliser, so _to_model / _from_model convert (policy <-> raw <-> model); the controller gets the same affine as `norm`.
  * the box (user 11-26: "不允许让运动范围超过物理盒子"): every command is clipped to [-1, 1] in the policy units (= the spec's box_lo /
    box_hi, the physics box: lp z >= 0.90157) and to the world model's training range (raw) -- the teleop's jog range, the range the demos
    were recorded in (collect/teleop_hb_wm.py PHYSICS_BOX = the same numbers, asserted below).
  * no estimator: reward_source "none" (reward 0, done at the cap) or "foundation" (the Robometer tracker; its success head ends the
    episode, FOUNDATION_DECIDES_SUCCESS). foundation_success must be "head".
  * reset: a bank draw of 9 REAL frames (frames 0..8 of the start's cache window) and their achieved poses; the arm model rests at the
    draw's last pose in the scene of physics start meta["start_id"] (local_ctrl.start_key).
  * seeds: dream / decode seeded from (wm_seed, the draw's start id, t), as the bottle env does from its cache episode.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from env.wm_core import WMSpec                                                     # noqa: E402
from rl.dice.wm_env import WMEnvBase, abs_path                                     # noqa: E402

OBS_KEY = "head_camera"
ACTION_DIM = 8
WARMUP_LEN = 9                     # = n_tokens - 1 of the bim8 models; asserted against the ckpt
TASKS = {"lp": "lift_pot"}         # the simulator's task name -> the dataset's (manifest task)
# the physics box of collect/teleop_hb_wm.PHYSICS_BOX (what the demos were recorded in), checked against the spec's box_lo / box_hi
PHYSICS_BOX = {"lp": ((-0.55, -0.45, 0.90157, 0.0, -0.1, -0.45, 0.90157, 0.0), (0.1, 0.02, 1.21, 1.0, 0.49, 0.01, 1.2, 1.0))}


class PolicyUnits:
    """The simulator line's per-task affine (sim/robotwin/spec.py TaskSpec.normalize / unnormalize): raw <-> the policy's units."""

    def __init__(self, path: str | Path):
        d = json.loads(Path(path).read_text())
        self.path, self.task = str(path), str(d["task"])
        self.scale = np.asarray(d["affine_scale"], np.float64)
        self.offset = np.asarray(d["affine_offset"], np.float64)
        self.box_lo, self.box_hi = np.asarray(d["box_lo"], np.float64), np.asarray(d["box_hi"], np.float64)
        assert self.scale.shape == self.offset.shape == (ACTION_DIM,), (path, self.scale.shape)

    def normalize(self, raw) -> np.ndarray:
        return np.asarray(raw, np.float64) * self.scale + self.offset

    def unnormalize(self, a) -> np.ndarray:
        return (np.asarray(a, np.float64) - self.offset) / self.scale


class RoboTwinBim8WMWrapper(WMEnvBase):
    ACTION_DIM = ACTION_DIM
    REWARD_SOURCES = ("none", "foundation")
    FOUNDATION_DECIDES_SUCCESS = True

    def __init__(
        self,
        task: str = "lp",
        wm_ckpt: str | None = None,
        run_cfg: str | None = None,           # the STAGE-2 run dir (horizon 10), never a stage-3 one
        start_bank: str | None = None,
        policy_spec: str | None = None,       # the simulator line's sim/robotwin/specs/<task>.json
        image_size: int = 128,
        episode_cap: int = 400,
        device: str = "cuda",
        load_wm: bool = True,
        deterministic: bool = True,           # MATH attention: bit-exact given the seed
        seed: int = 1000,
        render: bool = False,                 # their make_async pass-through (see robotwin_wm_wrapper.py)
        abs_action: bool = False,             # their pretrain agent's pass-through
        reward_source: str = "none",
        foundation_reward: dict | None = None,
        foundation_success: str = "head",     # only the head decides success here (no estimator)
        delta_action=None,                    # the dataset's delta_meta.json (or its inline form): the action is an INCREMENT
        local_ctrl=None,                      # {kind: robotwin_bim8, task, python, sim_repo, robotwin_root, start_key, ...}
        **kwargs,
    ):
        if kwargs:
            raise TypeError(f"RoboTwinBim8WMWrapper: unknown kwargs {sorted(kwargs)}; delete them from env.specific")
        if task not in TASKS:
            raise ValueError(f"task={task!r}; this env knows {sorted(TASKS)}")
        if foundation_success != "head":
            raise ValueError(f"foundation_success={foundation_success!r}: this env has no estimator, only 'head'")
        if not (wm_ckpt and run_cfg and policy_spec):
            raise ValueError("RoboTwinBim8WMWrapper needs wm_ckpt, run_cfg and policy_spec")
        if local_ctrl and dict(local_ctrl).get("kind") not in (None, "none", "robotwin_bim8"):
            raise ValueError(f"local_ctrl kind {dict(local_ctrl).get('kind')!r}: the two-arm env takes robotwin_bim8 or none")
        if local_ctrl and dict(local_ctrl).get("task", task) != task:
            raise ValueError(f"local_ctrl task {dict(local_ctrl).get('task')!r} != env task {task!r}")
        self.task = str(task)
        self.DELTA_TASK = self.task                       # read by WMEnvBase.__init__ (rl/dice/delta_action.py task_layout)
        self.wm_ckpt, self.run_cfg = abs_path(wm_ckpt), abs_path(run_cfg)
        self.deterministic = bool(deterministic)
        self.units = PolicyUnits(abs_path(policy_spec))
        if self.units.task != self.task:
            raise ValueError(f"policy_spec {policy_spec} is for task {self.units.task!r}, not {self.task!r}")
        blo, bhi = (np.asarray(v, np.float64) for v in PHYSICS_BOX[self.task])
        if not (np.allclose(self.units.box_lo, blo) and np.allclose(self.units.box_hi, bhi)):
            raise ValueError(f"policy_spec {policy_spec}: box {self.units.box_lo.tolist()} / {self.units.box_hi.tolist()} is not the "
                             f"teleop's physics box {blo.tolist()} / {bhi.tolist()}")
        self._k = self._sid = 0
        self._seed_base = 0
        self._lo = self._hi = None
        super().__init__(image_size=image_size, episode_cap=episode_cap, device=device, seed=seed,
                         reward_source=reward_source,
                         foundation_reward=foundation_reward, load_wm=load_wm,
                         delta_action=delta_action, local_ctrl=local_ctrl)
        if self.core is not None:
            cfg = self.core.cfg
            assert int(cfg.dataset.horizon) == WARMUP_LEN + 1, (
                f"{self.core.spec.cfg_path}: dataset.horizon={cfg.dataset.horizon}; pass the STAGE-2 run dir (horizon 10)")
            assert self.core.action_dim == ACTION_DIM, self.core.action_dim
            assert self.core.resolution == self.image_size, (self.core.resolution, self.image_size)
            assert self.core.n_tokens - 1 == WARMUP_LEN, self.core.n_tokens
            # the jog range: the world model's training range AND the physics box (raw units)
            self._lo = np.maximum(self.core.a_min, self.units.box_lo)
            self._hi = np.minimum(self.core.a_max, self.units.box_hi)
            assert np.all(self._lo < self._hi), (self._lo, self._hi)
            if not start_bank:
                raise ValueError("RoboTwinBim8WMWrapper needs a start_bank (python -m env.start_bank from-bim8-starts)")
            bank = self._load_bank(start_bank, self.wm_ckpt)
            if int(bank.z.shape[1]) != WARMUP_LEN or bank.a_raw is None or bank.domain != "robotwin_bim8":
                raise ValueError(f"start_bank {start_bank} is not a bim8 bank (window {tuple(bank.z.shape[1:2])}, domain "
                                 f"{bank.domain!r}); bake one with `python -m env.start_bank from-bim8-starts`")
            missing = [i for i, d in enumerate(bank.draws) if "start_id" not in d]
            if missing:
                raise ValueError(f"start_bank {start_bank}: draws {missing[:5]} carry no start_id")

    # -- compat / convenience --------------------------------------------------------------
    @property
    def model(self):
        return None if self.core is None else self.core.model

    def pose_raw(self) -> np.ndarray:
        """The pose the world model last consumed, raw (m; grippers 0..1)."""
        return self.units.unnormalize(self._state)

    # -- hooks ---------------------------------------------------------------------------
    def wm_spec(self) -> WMSpec:
        return WMSpec.robotwin(self.wm_ckpt, self.run_cfg, self.deterministic)

    def _call_seed(self, kind: str) -> int:
        # as robotwin_wm_wrapper.py: dream seed_base + 2t + 1 (t before the increment), decode seed_base + 2t (t after)
        return self._seed_base + 2 * self._t + (1 if kind == "dream" else 0)

    def _sanitise(self, action) -> np.ndarray:
        """A target in the policy units -> the command: clip to [-1, 1] (the physics box), then to the world model's training range."""
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)
        raw = np.clip(self.units.unnormalize(a), self._lo, self._hi)
        return np.clip(self.units.normalize(raw), -1.0, 1.0)

    def _to_model(self, a: np.ndarray) -> np.ndarray:
        raw = self.units.unnormalize(a)
        return raw * self.core.a_scale + self.core.a_offset

    def _from_model(self, a: np.ndarray) -> np.ndarray:
        raw = (np.asarray(a, np.float64) - self.core.a_offset) / self.core.a_scale
        return self.units.normalize(raw)

    def _ctrl_context(self) -> dict:
        return {"norm": self.units}               # RobotwinBimArm: policy units in and out, raw inside

    def _after_reset(self, idx: int, meta: dict) -> None:
        self._k, self._sid = int(idx), int(meta["start_id"])
        self._seed_base = (self._wm_seed * 1_000_003 + self._sid * 1009) * 4096

    def _score(self, frame, frame_u8, z, a, cap_hit) -> tuple[float, bool, dict]:
        return 0.0, False, {"t": self._t, "start_id": self._sid, "reset_idx": self._k, "success": False}


__all__ = ["RoboTwinBim8WMWrapper", "PolicyUnits", "WARMUP_LEN", "ACTION_DIM", "OBS_KEY", "TASKS", "PHYSICS_BOX"]
