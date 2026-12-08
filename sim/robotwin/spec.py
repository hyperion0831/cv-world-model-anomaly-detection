"""Task specs of the RoboTwin tasks of branch simulator_rl (2026-11-13): the starts, the action / state units, the box.

Pure numpy (no simulator import), so the teleop's UI process, the converter and the tests use it without booting RoboTwin.

    from sim.robotwin.spec import TaskSpec
    sp = TaskSpec("lp")                     # specs/lp.json + starts/lp.json
    sp.ids("train")                         # [0, ..., 19]; sp.start(3).seed / .pose / .preroll / .check
    a = sp.cmd_to_policy(cmd_raw)           # what the BC outputs  (ab 7-d axis-angle, hb / lp 8-d), normalised
    cmd = sp.policy_to_cmd(a)               # what the env executes (raw world targets), clipped to the box
    s = sp.state_to_policy(state_raw)       # the BC / RL observation state, normalised

Units (one affine per task, x * scale + offset -> [-1, 1]; specs/<task>.json, made by build_assets.py):
  ab  state (8) = left link6 ACHIEVED pose [x y z qw qx qy qz] (quaternion sign-walked) + COMMANDED gripper; cmd (8) = the ee8 target
      [x y z qw qx qy qz g]; the BC action (7) = [x y z rx ry rz g] of the yaw10 bottle BC (aa_rep.AxisAngleRep: x y z g normalised with
      the ee8 affine, r = rotvec(q_ref^-1 q) / 2 rad). policy -> cmd = the eval harness's chain: to_ee8 -> clip [-1, 1] -> unnormalise
      (ee8_driver.step_norm); the driver makes the quaternion unit.
  hb / lp  state (8) = [xL yL zL gL xR yR zR gR]: ACHIEVED link6 positions + COMMANDED grippers; cmd (8) = the same layout as targets
      (orientations locked by the env); the BC action (8) = cmd normalised. policy -> cmd = clip [-1, 1] -> unnormalise.
The box = the affine's [-1, 1] pre-image (ab: xyz + gripper; hb / lp: all 8 dims): the teleop clips its command to it, so every recorded
action is a policy output in [-1, 1].
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASKS = ("ab", "hb", "lp")
SETS = ("train", "eval")


@dataclass(frozen=True)
class Start:
    id: int
    set: str
    seed: int                    # RoboTwin scene seed (setup_demo)
    pose: tuple                  # the scene module's forced pose (ab_sim / hb_sim / lp_sim.setup)
    preroll: dict | None = None  # lp: {"offset": {side: xyz}, "n": 40, "grip": 1.0, "finger_yaw": 0.0}
    check: dict = field(default_factory=dict)    # the recorded start state (frame-0 JPEG md5, arm / object poses)
    source: dict = field(default_factory=dict)


class TaskSpec:
    def __init__(self, task: str):
        if task not in TASKS:
            raise KeyError(f"unknown RoboTwin task {task!r}; known: {TASKS}")
        self.task = task
        self.doc = json.load(open(HERE / "specs" / f"{task}.json"))
        # CHANGED (ADDED 2026-11-28): a second start set of a task next to the committed one. IWS_ROBOTWIN_STARTS_<TASK> (e.g.
        # IWS_ROBOTWIN_STARTS_LP) names another starts file of the same layout; unset = starts/<task>.json, as before. The
        # RoboTwin child inherits the environment, so the env, its child and the tools all see the same set.
        _sp = os.environ.get(f"IWS_ROBOTWIN_STARTS_{task.upper()}")
        self.starts_path = Path(_sp) if _sp else HERE / "starts" / f"{task}.json"
        self.starts_doc = json.load(open(self.starts_path))
        d = self.doc
        assert d["task"] == task and self.starts_doc["task"] == task
        self.robotwin_task = d["robotwin_task"]
        self.arms = tuple(d["arms"])
        self.state_dim, self.action_dim, self.cmd_dim = int(d["state_dim"]), int(d["action_dim"]), int(d["cmd_dim"])
        self.max_steps = int(d["max_steps"])
        self.scale = np.asarray(d["affine_scale"], np.float64)
        self.offset = np.asarray(d["affine_offset"], np.float64)
        self.box_lo = (-1.0 - self.offset) / self.scale
        self.box_hi = (1.0 - self.offset) / self.scale
        # ab: only xyz and the gripper are boxed (the quaternion is renormalised, never clipped by the teleop)
        self.boxed = np.array([1, 1, 1, 0, 0, 0, 0, 1], bool) if task == "ab" else np.ones(8, bool)
        self.aa = None
        if task == "ab":
            from sim.robotwin.aa_rep import AxisAngleRep
            self.aa = AxisAngleRep(d["action_rep"])
            assert np.allclose(self.aa.scale, self.scale) and np.allclose(self.aa.offset, self.offset)
        self.lift_z = d.get("lift_z")
        self.starts = [Start(id=int(s["id"]), set=s["set"], seed=int(s["seed"]), pose=tuple(s["pose"]), preroll=s.get("preroll"),
                             check=s.get("check", {}), source=s.get("source", {})) for s in self.starts_doc["starts"]]
        assert [s.id for s in self.starts] == list(range(len(self.starts))), "start ids must be 0..N-1 in file order"

    # -- starts --------------------------------------------------------------------------------------------------------------------
    def start(self, sid: int) -> Start:
        return self.starts[int(sid)]

    def ids(self, set_: str | None = None) -> list[int]:
        assert set_ in (None,) + SETS, set_
        return [s.id for s in self.starts if set_ is None or s.set == set_]

    # -- units ---------------------------------------------------------------------------------------------------------------------
    def normalize(self, x8):
        return np.asarray(x8, np.float64) * self.scale + self.offset

    def unnormalize(self, n8):
        return (np.asarray(n8, np.float64) - self.offset) / self.scale

    def clip_cmd(self, cmd):
        """Raw command clipped to the box (ab: position + gripper; hb / lp: every dim)."""
        c = np.asarray(cmd, np.float64).copy()
        c[..., self.boxed] = np.clip(c[..., self.boxed], self.box_lo[self.boxed], self.box_hi[self.boxed])
        return c

    def state_to_policy(self, state):
        return self.normalize(state).astype(np.float32)

    def cmd_to_policy(self, cmd):
        """Raw command (..., 8) -> the BC's action (..., action_dim), float32."""
        n8 = self.normalize(cmd)
        return (self.aa.from_ee8(n8) if self.aa is not None else n8).astype(np.float32)

    def policy_to_cmd(self, a):
        """BC / RL action (..., action_dim) -> raw command (..., 8): clip to [-1, 1] in the normalised ee8 / bim8 space, unnormalise."""
        a = np.asarray(a, np.float64)
        assert a.shape[-1] == self.action_dim, (a.shape, self.action_dim)
        n8 = self.aa.to_ee8(a) if self.aa is not None else a
        return self.unnormalize(np.clip(n8, -1.0, 1.0))

    def summary(self) -> dict:
        """What a recording stores about its units (episode attrs / convert_meta)."""
        keep = ("task", "robotwin_task", "arms", "state_dim", "action_dim", "cmd_dim", "max_steps", "state_layout", "cmd_layout",
                "action_layout", "lock", "success", "lift_z", "affine_scale", "affine_offset", "box_lo", "box_hi", "action_rep")
        return {k: self.doc[k] for k in keep if k in self.doc}
