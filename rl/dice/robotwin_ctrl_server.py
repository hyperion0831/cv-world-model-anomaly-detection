"""robotwin_ctrl_server.py <socket> (ADDED 2026-11-20) -- the child process of rl/dice/local_ctrl.RobotwinSimArm: the RoboTwin
simulator's left arm and its ee8 driver, bottle moved out of reach, answering one request at a time over a unix socket.

Runs with the SIMULATOR's python and code tree (IWS_REPO = that tree, which holds sim/robotwin; ROBOTWIN_ROOT), not the world
model's: this file only uses numpy and sim.robotwin.*. Requests (tuples) -> ("ok", value) | ("err", text):
  ("reset", start_id, state8_norm, settle_mm, settle_max)   scene of that physics start, bottle 5 m away, then the arm is commanded
                                                    to the given normalised ee8 pose until it rests within settle_mm of it (or
                                                    settle_max steps) -> {err_mm, steps}
  ("step", target8_norm)                            one driver step (0.1 s, 25 substeps) -> the reached normalised ee8 state
                                                    (achieved wrist pose, quaternion sign-walked, + the commanded gripper)
  ("close",)"""
import os
import sys
from multiprocessing.connection import Client

import numpy as np

sys.path.insert(0, os.environ["IWS_REPO"])
from sim.robotwin import ab_sim, ee8_driver, rt_sim  # noqa: E402
from sim.robotwin.spec import TaskSpec  # noqa: E402

spec = TaskSpec("ab")
rt_sim.boot()
env, args = ab_sim.make_env(), ab_sim.load_args()
ee8_driver.set_normalizer(spec.scale, spec.offset)
ST = dict(drv=None, prev_quat=None)


def _state():
    raw = ee8_driver.state_ee8(env, ST["prev_quat"])
    ST["prev_quat"] = raw[3:7].copy()
    return np.asarray(spec.normalize(raw), np.float64)


def _step(a8):
    ST["drv"].step(spec.clip_cmd(spec.unnormalize(np.clip(np.asarray(a8, np.float64).reshape(8), -1.0, 1.0))))
    return _state()


def _reset(sid, state, settle_mm, settle_max):
    import sapien.core as sapien
    s = spec.start(int(sid))
    ab_sim.setup(env, args, s.seed, s.pose)
    ent = getattr(env.bottle, "actor", env.bottle)
    pose = ent.get_pose()
    ent.set_pose(sapien.Pose([float(pose.p[0]), float(pose.p[1]) + 5.0, float(pose.p[2]) + 3.0], pose.q))
    ST["drv"] = ee8_driver.EE8Driver(env)
    ST["drv"].reset()
    ST["prev_quat"] = None
    want = np.asarray(state, np.float64).reshape(8)
    cur, n = _state(), 0
    err = lambda c: float(1000 * np.linalg.norm((c[:3] - want[:3]) / spec.scale[:3]))   # noqa: E731
    while n < int(settle_max):
        prev = cur
        cur = _step(want)
        n += 1
        if float(1000 * np.linalg.norm((cur[:3] - prev[:3]) / spec.scale[:3])) < 0.02 and (err(cur) < float(settle_mm) or n >= 5):
            break                                    # at rest (a held arm stops a few tenths of a mm short of its target)
    return dict(err_mm=err(cur), steps=n)


conn = Client(sys.argv[1], family="AF_UNIX")
while True:
    msg = conn.recv()
    try:
        if msg[0] == "close":
            break
        out = {"reset": _reset, "step": lambda a: _step(a).tolist()}[msg[0]](*msg[1:])
        conn.send(("ok", out))
    except Exception as e:                           # the parent raises with this text
        import traceback
        conn.send(("err", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
