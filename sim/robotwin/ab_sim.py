"""RoboTwin adjust_bottle scene layer for branch simulator_rl (2026-11-13): forced bottle placement + the project's lift-only success.

=== REFERENCE === (robo01 /local/robopil/yiru/bottle_yaw10_rl_20261108/simeval/, the physics evaluation of the yaw10 bottle BC / RL)
  forced_scene.py   _forced_class, the adjust_bottle branch of load_actors: VERBATIM below (model 13, qpose_tag 0 = left arm, lying,
                    qpos [0.707, 0, 0, -0.707] rotated by yaw about world z, z 0.752, delay 4). The registry lookup (seed -> pose,
                    rt_sim.setup patched) is replaced by an explicit pose argument, as lp_sim.setup / hb_sim.setup take one.
  mid_env.py        install(): RoboTwin's check_success is popped while setup_demo runs, then the instance's check_success is bound to
                    the lift-only test `functional point 0 z > LIFT_Z` (0.90 m; the bottle rests at 0.774). ee8_driver checks it after
                    EVERY physics substep, so "success" = some substep with z > 0.90 (the eval's first_hit). RoboTwin's own test (also
                    x < -0.15, carried left) is not used (user 10-18: "现在开始只要抬起到一定高度就算成功").
The 20 yaw +-10 deg starts (seed + pose) are sim/robotwin/starts/ab.json; their recorded fp / actor / arm checks reproduced bit-exactly
on robo02 (sim_starts.json valA_*), here tests/robotwin/test_smoke.py re-checks them on this machine.

    from sim.robotwin import ab_sim, rt_sim
    rt_sim.boot(); env = ab_sim.make_env(); args = ab_sim.load_args()
    ab_sim.setup(env, args, seed, (x, y, yaw_deg))      # bottle forced; env.check_success = lift test
"""
from __future__ import annotations

import copy
import math
import types

import numpy as np

from sim.robotwin import rt_sim

LIFT_Z = 0.90                       # mid_env.LIFT_Z: functional point 0 above 0.90 m = lifted (~12.6 cm above the lying 0.774)
FORCE = {"pose": None}
_CLS: dict = {}


def _q_yaw(q_base, yaw):            # forced_scene._q_yaw, verbatim
    import transforms3d as t3d
    return t3d.quaternions.qmult(q_base, t3d.euler.euler2quat(0, 0, yaw))


def _forced_class(base):
    """forced_scene._forced_class, the adjust_bottle branch (load_actors body verbatim)."""
    if base in _CLS or getattr(base, "_forced", False):
        return _CLS.get(base, base)
    import sapien
    from envs.utils import create_actor
    name = base.__name__
    if not name.startswith("adjust_bottle"):
        raise TypeError(f"ab_sim: no forced load_actors for {name}")

    def load_actors(self):
        x, y, yaw = FORCE["pose"]
        self.qpose_tag = 0
        self.model_id = 13
        self.bottle = create_actor(self, pose=sapien.Pose([x, y, 0.752], _q_yaw([0.707, 0.0, 0.0, -0.707], yaw)),
                                   modelname="001_bottle", convex=True, model_id=self.model_id)
        self.delay(4)
        self.add_prohibit_area(self.bottle, padding=0.15)
        self.left_target_pose = [-0.25, -0.12, 0.95, 0, 1, 0, 0]
        self.right_target_pose = [0.25, -0.12, 0.95, 0, 1, 0, 0]

    cls = type(f"{name}_forced", (base,), {"load_actors": load_actors, "_forced": True})
    _CLS[base] = cls
    return cls


def lift_check(env) -> bool:
    """mid_env._lift_check without its max-z bookkeeping: functional point 0 z > LIFT_Z."""
    return bool(float(env.bottle.get_functional_point(0)[2]) > LIFT_Z)


def load_args():
    """wm50_w0 for adjust_bottle with the wrist cameras off (as every yaw10 eval / FT collection: collect_wrist_camera false)."""
    a = copy.deepcopy(rt_sim.load_args("wm50_w0", "adjust_bottle"))
    a["camera"]["collect_wrist_camera"] = False
    return a


def make_env():
    return rt_sim.make_env("adjust_bottle")


def setup(env, args, seed, pose):
    """pose = (x, y, yaw_deg) of the bottle actor (forced_scene registry format). Rebuilds the scene of `seed` (arm at home), then binds
    env.check_success to the lift test (mid_env.install's order: RoboTwin's own method while setup_demo runs)."""
    base = type(env)
    if getattr(base, "_forced", False):
        base = base.__mro__[1]
    env.__class__ = _forced_class(base)
    FORCE["pose"] = (float(pose[0]), float(pose[1]), math.radians(float(pose[2])))
    env.__dict__.pop("check_success", None)
    rt_sim.setup(env, args, int(seed))
    env.check_success = types.MethodType(lift_check, env)
    return env


def bottle_state(env) -> dict:
    """Functional point 0 (world, m; the success point) and the actor pose (p, wxyz q)."""
    p = env.bottle.get_pose()
    fp = np.asarray(env.bottle.get_functional_point(0)[:3], float)
    return dict(fp=fp, p=np.asarray(p.p, float), q=np.asarray(p.q, float))
