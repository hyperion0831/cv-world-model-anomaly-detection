"""robotwin_bim8_ctrl_server.py <socket> <task: hb | lp> (ADDED 2026-11-26) -- the child process of rl/dice/local_ctrl.RobotwinBimArm:
the RoboTwin simulator's TWO arms and their bim8 driver for handover_block (hb) or lift_pot (lp), every task object moved out of
reach, answering one request at a time over a unix socket.

User 11-26: "给所有robotwin的iws都部署类似于adjust bottle那种low controller". The bottle's controller is rl/dice/robotwin_ctrl_server.py
(left arm, ee8 driver); this is the same idea for the two-arm tasks, with the physics env's own step path (the simulator tree's
sim/robotwin/env.py RoboTwinTaskEnv.step for hb / lp): the command is clipped to the task's physics box (spec.clip_cmd), each arm's
link6 position target is held at the task's locked orientation, and lp_sim.BiDriver drives both arms (IK seeded with the commanded
joints, the joint drive ramped over 25 substeps of 1/250 s = one 10 Hz step).

Runs with the SIMULATOR's python and code tree (IWS_REPO = that tree, which holds sim/robotwin; ROBOTWIN_ROOT), not the world
model's. Units are RAW world units, [xL yL zL gL xR yR zR gR] = link6 world position (m) + gripper (1 open, 0 closed) of each arm --
the hb / lp world models' act8 (their affines differ from the simulator's, so nothing normalised crosses the socket).
Requests (tuples) -> ("ok", value) | ("err", text):
  ("reset", start_id, state8, settle_mm, settle_max)   the scene of that physics start (sim/robotwin/starts/<task>.json), the task's
                         objects 5 m away; the arms take the task's locked orientation (hb: the achieved home orientation right after
                         setup, as hbcollect*.run_episode; lp: grip_quat(finger_yaw), reached by the physics pre-roll -- here run to the
                         given state's positions), then are commanded to `state8` until they rest within settle_mm of it (or settle_max
                         steps) -> {err_mm, steps, state}
  ("step", cmd8)         one driver step -> the reached state8: the ACHIEVED link6 positions + the COMMANDED grippers (what the world
                         models were trained on)
  ("diag",)              the last step's driver report per arm (ik_ok, guard, track_mm, rot_deg) + the arms' contact pairs now
  ("close",)
"""
import os
import sys
from multiprocessing.connection import Client

import numpy as np

sys.path.insert(0, os.environ["IWS_REPO"])
from sim.robotwin import rt_sim                     # noqa: E402
from sim.robotwin.spec import TaskSpec              # noqa: E402

TASK = sys.argv[2]
assert TASK in ("hb", "lp"), TASK
spec = TaskSpec(TASK)
rt_sim.boot()
from sim.robotwin import hb_sim, lp_sim as L        # noqa: E402  (after boot: cwd -> ROBOTWIN_ROOT)

MOD = {"hb": hb_sim, "lp": L}[TASK]
env, args = MOD.make_env(), MOD.load_args()
POS = {"left": slice(0, 3), "right": slice(4, 7)}       # bim8 layout (sim/robotwin/env.py)
GRIP = {"left": 3, "right": 7}
ST = dict(drv=None, lock=None, g=None, info=None)


def _objects():
    return [env.box, env.target_box] if TASK == "hb" else [env.pot]


def _move_away(obj):
    import sapien.core as sapien
    ent = getattr(obj, "actor", obj)
    pose = ent.get_pose()
    far = sapien.Pose([float(pose.p[0]), float(pose.p[1]) + 5.0, float(pose.p[2]) + 3.0], pose.q)
    (ent.set_root_pose if hasattr(ent, "set_root_pose") else ent.set_pose)(far)


def _state():
    s = np.zeros(8)
    for a in L.ARMS:
        s[POS[a]], s[GRIP[a]] = L.arm_pose(env, a)[:3], ST["g"][a]
    return s


def _step(cmd8):
    cmd = spec.clip_cmd(np.asarray(cmd8, np.float64).reshape(8))          # the physics box, as RoboTwinTaskEnv.step
    ST["g"] = {a: float(np.clip(cmd[GRIP[a]], 0.0, 1.0)) for a in L.ARMS}
    ST["info"] = ST["drv"].step({a: dict(p=cmd[POS[a]], q=ST["lock"][a], g=ST["g"][a]) for a in L.ARMS})
    return _state()


def _err_mm(c, want):
    return float(1000 * max(np.linalg.norm(c[POS[a]] - want[POS[a]]) for a in L.ARMS))


def _reset(sid, state, settle_mm, settle_max):
    st = spec.start(int(sid))
    MOD.setup(env, args, st.seed, st.pose)
    for o in _objects():
        _move_away(o)
    want = spec.clip_cmd(np.asarray(state, np.float64).reshape(8))
    ST["drv"] = L.BiDriver(env)
    ST["drv"].reset()
    ST["g"] = {a: float(want[GRIP[a]]) for a in L.ARMS}
    if TASK == "hb":                                   # hbcollect*.run_episode: the achieved home orientation, held all episode
        ST["lock"] = {a: np.asarray(L.arm_pose(env, a)[3:7], float) for a in L.ARMS}
    else:                                              # lpcollect_gap: TOP_DOWN, reached by the pre-roll (here: to the state)
        ST["lock"] = {a: L.grip_quat(float(st.preroll.get("finger_yaw", 0.0))) for a in L.ARMS}
        L.preroll(env, ST["drv"], ST["lock"], {a: want[POS[a]] for a in L.ARMS}, n=int(st.preroll.get("n", 40)), g=ST["g"])
    cur, n = _state(), 0
    while n < int(settle_max):
        prev = cur
        cur = _step(want)
        n += 1
        if _err_mm(cur, prev) < 0.02 and (_err_mm(cur, want) < float(settle_mm) or n >= 5):
            break                                      # at rest (a held arm stops a few tenths of a mm short of its target)
    return dict(err_mm=_err_mm(cur, want), steps=n, state=cur.tolist())


def _diag():
    """The last step's driver report per arm: ik_ok, guard (a joint step clipped), track_mm / rot_deg (achieved vs its target)."""
    i = ST["info"] or {}
    out = {a: {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in i.get(a, {}).items() if k != "target"}
           for a in L.ARMS}
    pairs = set()                                      # the arms' contacts now (link names; fl_ / fr_ = left / right arm)
    for c in env.scene.get_contacts():
        n = []
        for b in c.bodies:
            try:
                n.append(b.entity.get_name())
            except Exception:  # noqa: BLE001
                n.append(str(getattr(b, "name", "")))
        if any(x.startswith(("fl_", "fr_")) for x in n):
            pairs.add("|".join(sorted(n)))
    out["contacts"] = sorted(pairs)
    return out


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
rt_sim.hard_exit(0)
