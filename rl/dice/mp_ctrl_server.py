"""mp_ctrl_server.py <socket> [bank.json] (2026-12-03) -- the child process of mp_local_ctrl.MpSimArm: the RoboTwin simulator's working
(left) arm of move_pillbottle_pad and its driver, the pill bottle moved out of reach, answering one request at a time over a unix socket.

= rl/dice/robotwin_bim8_ctrl_server.py (the lift pot / handover block controller, whose lp_sim.BiDriver mp_sim reuses) for the mp
physics step path (mp_sim.Recorder.step, as rl/dice/mp/eval_physics_rl.py drives it): the commanded link6 position is clipped into the mp
Workspace (the physics box + the measured reach ceiling + the camera-view planes), held at the fixed wrist quaternion WRIST_DEFAULT, and
lp_sim.BiDriver drives the arm (IK seeded with the commanded joints, the joint step guarded, the drive target ramped over 25 substeps of
1/250 s = one 10 Hz step); the other arm is held. Nothing is rendered.

Runs with the SIMULATOR's python and environment (sim/move_pillbottle_pad/env.sh sourced by the parent; cwd = $RT; the mp
sim code dir on PYTHONPATH). Units are RAW: [x y z g] = link6 world position (m) + gripper (1 open, 0 closed) -- the mp world model's act4.
Requests (tuples) -> ("ok", value) | ("err", text):
  ("reset", start_id, state4, settle_mm, settle_max)   the arm at rest at the physics start: at boot the scene of one BC start is set up
                         exactly as rl/dice/mp/eval_physics_rl.py does (forced scene, pre-roll through VIA to READY with the gripper open, the 12
                         held steps), the bottle 5 m away, and that state is snapshotted; a reset restores the snapshot (every BC start
                         has the same arm pose). If `state4` is farther than settle_mm from it, the arm is then commanded to `state4`
                         until it rests (settle_max steps at most) -> {err_mm, steps, state}
  ("step", cmd4)         one driver step -> the reached state4: the ACHIEVED link6 position + the COMMANDED gripper (what the world model
                         was trained on)
  ("diag",)              the last step's driver report of the working arm (ik_ok, guard, track_mm, rot_deg) + the clipped target
  ("close",)
"""
import json
import os
import sys
from multiprocessing.connection import Client

import numpy as np

os.environ.setdefault("MP_OUT", "/tmp/mp_ctrl_server_out")
import mpcollect as C                                 # noqa: E402  (mp_sim + the lift-pot layers)

M = C.M
L = M.L
WORK = M.WORK
C.L.rt_sim.boot()
args, env, ws = M.load_args(), M.make_env(), C.workspace()
QUAT = M.WRIST_DEFAULT
ST = dict(drv=None, g=1.0, info=None, home=None, home_state=None)


def _move_away(obj):
    import sapien.core as sapien
    ent = getattr(obj, "actor", obj)
    pose = ent.get_pose()
    far = sapien.Pose([float(pose.p[0]), float(pose.p[1]) + 5.0, float(pose.p[2]) + 3.0], pose.q)
    (ent.set_root_pose if hasattr(ent, "set_root_pose") else ent.set_pose)(far)


def _state():
    return np.r_[M.arm_pose(env, WORK)[:3], ST["g"]]


def _step(cmd4):
    cmd = np.asarray(cmd4, np.float64).reshape(4)
    ST["g"] = float(np.clip(cmd[3], 0.0, 1.0))
    p = ws.clip(cmd[:3])                                                   # = mp_sim.Recorder.step
    ST["info"] = ST["drv"].step({WORK: dict(p=p, q=QUAT, g=ST["g"])})
    return _state()


def _snapshot():
    d, r = ST["drv"], env.robot
    out = dict(g=float(ST["g"]), n_steps=int(d.n_steps))
    for a in L.ARMS:
        art = r.left_entity if a == "left" else r.right_entity
        out[a] = dict(qpos=np.asarray(art.get_qpos(), np.float64).tolist(), qvel=np.asarray(art.get_qvel(), np.float64).tolist(),
                      q=np.asarray(d.q[a], np.float64).tolist(), g=float(d.g[a]))
    return out


def _restore(snap):
    d, r = ST["drv"], env.robot
    for a in L.ARMS:
        art = r.left_entity if a == "left" else r.right_entity
        art.set_qpos(np.asarray(snap[a]["qpos"], np.float32))
        art.set_qvel(np.asarray(snap[a]["qvel"], np.float32))
        d.q[a], d.g[a] = np.asarray(snap[a]["q"], np.float64), float(snap[a]["g"])
        r.set_arm_joints(d.q[a], np.zeros(6), a)
        r.set_gripper(d.g[a], a)
    ST["g"], d.n_steps = float(snap["g"]), int(snap["n_steps"])
    return True


def _boot_home():
    """The physics start of rl/dice/mp/eval_physics_rl.py (one BC start's scene; the arm's start pose is the same for all of them)."""
    seed, pose = 96_500_000, [1, -0.15, -0.12, -0.25, -0.20]
    if len(sys.argv) > 2 and sys.argv[2]:
        s = json.load(open(sys.argv[2]))["starts"][0]
        seed, pose = int(s["seed"]), [1, float(s["bottle"][0]), float(s["bottle"][1]), float(s["pad"][0]), float(s["pad"][1])]
    M.setup(env, args, seed, pose)
    _move_away(env.pillbottle)
    drv = M.BiDriver(env)
    drv.reset()
    ST["drv"] = drv
    start = ws.clip(np.array([C.SX * C.READY[0], C.READY[1], C.READY[2]]))
    M.preroll(env, drv, QUAT, start, via=np.array([C.SX * C.VIA[0], C.VIA[1], C.VIA[2]]), g=1.0)
    for _ in range(12):                                                    # = M.hold(rec, 12, "start"): the joints held
        drv.step({WORK: dict(qj=drv.q[WORK], g=drv.g[WORK])})
    ST["g"] = float(drv.g[WORK])
    ST["home"], ST["home_state"] = _snapshot(), _state()


def _reset(sid, state, settle_mm, settle_max):
    _restore(ST["home"])
    want = np.asarray(state, np.float64).reshape(4)
    cur, n = _state(), 0
    if 1000 * np.linalg.norm(cur[:3] - want[:3]) > float(settle_mm):       # another start pose: drive there and wait for rest
        while n < int(settle_max):
            prev = cur
            cur = _step(want)
            n += 1
            if 1000 * np.linalg.norm(cur[:3] - prev[:3]) < 0.02 and (1000 * np.linalg.norm(cur[:3] - want[:3]) < float(settle_mm) or n >= 5):
                break
    ST["g"] = float(np.clip(want[3], 0.0, 1.0))
    cur = _state()
    return dict(err_mm=float(1000 * np.linalg.norm(cur[:3] - want[:3])), steps=n, state=cur.tolist())


def _diag():
    w = (ST["info"] or {}).get(WORK, {})
    out = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in w.items() if k != "target"}
    if "target" in w:
        out["target"] = np.asarray(w["target"], np.float64)[[0, 1, 2, 7]].tolist()
    return out


_boot_home()
conn = Client(sys.argv[1], family="AF_UNIX")
while True:
    msg = conn.recv()
    try:
        if msg[0] == "close":
            break
        out = {"reset": _reset, "step": lambda a: _step(a).tolist(), "diag": _diag}[msg[0]](*msg[1:])
        conn.send(("ok", out))
    except Exception as e:                           # the parent raises with this text
        import traceback
        conn.send(("err", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))
C.L.rt_sim.hard_exit(0)
