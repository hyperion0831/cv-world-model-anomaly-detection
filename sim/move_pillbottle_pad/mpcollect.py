#!/usr/bin/env python
"""move_pillbottle_pad, one arm, fixed wrist, 4-d: world-model play-data collector (2026-11-29).  Runs wherever mp_sim boots.

User (11-29): half the adjust-bottle data amount, a collection modelled on the adjust-bottle one (its kinds: expert / perturbed /
explore / near-miss + the four gripper-contrast kinds) "that contains as many errors and situations as possible"; a policy picks
when to close and open, an empty grasp may be re-tried in the same episode, a misplaced bottle that still stands may be re-grasped
and placed again -- the data must hold those recoveries.

Every episode: forced scene (bottle x, y; pad x, y; drawn at plan time from MP_RANGE), the working arm is pre-rolled (unrecorded) to
the fixed wrist at a start position (READY or random), then the recorded programme of the kind (10 Hz, PushT-matched speed law,
gripper ramps of 8 frames).  Output: <MP_OUT>/episodes/<key>.h5 (mp_sim.Recorder layout) + episodes_<stage>.jsonl.

Kinds (label in the jsonl / manifest)                                                                       adjust-bottle counterpart
  expert          grasp from above, lift, carry over the pad, lower, open, retreat  -> plain_success | plain_fail          expert
  perturbed       expert with EE-space perturbation: offset (grasp / place points shifted, grasp depth), approach (aims 2-5 cm
                  off, corrects before descending), drift (way-points off the line during the carry), pause (stops, lowering in
                  two stages)                                                       -> perturbed_success | perturbed_fail   perturbed
  miss_retry      an EMPTY grasp (in front of / behind the bottle, above the cap, or one finger landing beside the cap), lifted
                  anyway; then re-open, re-align on the bottle where it now stands, grasp, place  -> nearmiss_retry_*      near-miss
  miss            the empty grasp, then the "carry" to the pad with nothing in the fingers        -> nearmiss              near-miss
  misplace_retry  the bottle is put down 4-10 cm off the pad (or dropped from 2-6 cm); if it still stands: grasp it where it is,
                  place it on the pad                                               -> misplace_retry_*                    (new)
  misplace        put down off the pad / dropped / right on the 3 cm limit, retreat -> place_fail                          (new)
  openlift        down around the bottle with the fingers OPEN, dwell, "lift" open (the bottle stays); 50 %: back down, close,
                  lift for real and place                                           -> grip_openlift                       grip openlift
  midclose        the fingers close high above the bottle, the closed fingers come down onto / next to the cap, lift; 40 %: then
                  open and do it properly                                           -> grip_midclose                       grip midclose
  release         grasp and lift, then the fingers open during the lift / the carry (arm moving or still): the bottle falls from
                  1-8 cm; 40 %: if it still stands, grasp and place                 -> grip_release                        grip release
  partial         the fingers close only to g 0.55-0.92 (7.4 cm bottle = g 0.78: looser = no grip, tighter = weak grip), lift;
                  50 %: then close fully and place                                  -> grip_partial                        grip misalign
  regrip          grasp, lift a little, put it back, open, grasp again at another depth, then place on the pad or leave it
                                                                                    -> regrasp                             (new)
  relocate        pick the bottle and put it down somewhere else on the table; 60 %: then pick it again and place it on the pad
                                                                                    -> relocate                            explore
  push            closed / open fingers push the standing bottle from a random side, low (it slides) or high (it topples), 1-3
                  strokes                                                           -> explore_push                        explore
  toppled         the bottle is knocked over, then pushed / rolled and grasped lying (lifted, carried, dropped)  -> explore_toppled
  wander          random way-points over the table, fingers opening / closing, no contact  -> explore_wander               explore
  align           small moves around the bottle: beside it, above it, down around it and up again with open fingers, short
                  squeezes without lifting                                          -> explore_align                       explore
  eval            expert on reserved seeds (never merged into training)            -> eval

    export MP_OUT=<out dir> [MP_RANGE_FILE=range.json] [MP_SEED_OFFSET=..] [MP_KEY_PREFIX=l]
    python mpcollect.py plan --stage main --n expert=3,perturbed=3,...      # jobs_<stage>.json
    python mpcollect.py worker --stage main --wid 0                         # claims jobs until none is left or <MP_OUT>/STOP exists
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("MP_OUT", str(HERE.parent / "local_out")))
os.environ["SLOW_OUT"] = str(OUT)                      # slowcollect.append_jsonl / _lock live under SLOW_OUT
sys.path.insert(0, str(HERE))
import mp_sim as M  # noqa: E402

L, SC = M.L, M.SC
KINDS = ("expert", "perturbed", "miss_retry", "miss", "misplace_retry", "misplace", "openlift", "midclose", "release", "partial",
         "regrip", "relocate", "push", "toppled", "wander", "align", "eval")
ABBR = {"expert": "ex", "perturbed": "pe", "miss_retry": "mr", "miss": "mi", "misplace_retry": "pr", "misplace": "pl", "openlift": "ol",
        "midclose": "mc", "release": "rl", "partial": "pa", "regrip": "rg", "relocate": "re", "push": "pu", "toppled": "to", "wander": "wa",
        "align": "al", "eval": "ev"}
# the bottle and the pad are drawn inside the part of the table the arm reaches with the fixed wrist at carrying height
_RANGE_DEFAULT = '{"bottle_x": [-0.28, -0.06], "bottle_y": [-0.22, -0.05], "pad_x": [-0.28, -0.06], "pad_y": [-0.22, -0.05], "min_dist": 0.10, "model": 1}'
RANGE = json.load(open(os.environ["MP_RANGE_FILE"])) if os.environ.get("MP_RANGE_FILE") else json.loads(os.environ.get("MP_RANGE", _RANGE_DEFAULT))
SEED_BASE = int(os.environ.get("MP_SEED_BASE", "93000000"))
EVAL_SEED = SEED_BASE + 900_000
READY = np.array([-0.25, -0.28, 1.08])                 # link6 of the canonical start: near the home pose, fingertips above a standing bottle, gripper in view
VIA = np.array([-0.30, -0.31, 1.10])                   # the wrist is turned here (above the home pose) before the start is approached
P_MODES, P_MODE_P = ("offset", "approach", "drift", "pause"), (0.3, 0.3, 0.2, 0.2)
MISS_MODES, MISS_P = ("front", "behind", "high", "beside"), (0.3, 0.3, 0.25, 0.15)
PLACE_MODES, PLACE_P = ("off", "drop", "edge"), (0.55, 0.25, 0.20)
G_BOTTLE = M.BOTTLE_D[int(RANGE.get("model", 1))] / (2 * 0.0477)   # gripper value at which the open fingers just touch the bottle
SX = 1.0 if M.WORK == "left" else -1.0


def U(rng, a, b):
    return float(rng.uniform(a, b))


# ------------------------------------------------------------------------------------------------------ plan
def cmd_plan(a):
    OUT.mkdir(parents=True, exist_ok=True)
    counts = {k: int(v) for k, v in (kv.split("=") for kv in a.n.split(","))}
    bad = set(counts) - set(KINDS)
    assert not bad, f"unknown kinds {bad}"
    off = int(os.environ.get("MP_SEED_OFFSET", "0"))
    rng = np.random.default_rng(20261129 + off + {"smoke": 0, "main": 1, "eval": 2}.get(a.stage, 3))
    pre = os.environ.get("MP_KEY_PREFIX", a.stage[0])
    jobs, k = [], 0
    for kind in KINDS:
        for _ in range(counts.get(kind, 0)):
            seed = (EVAL_SEED if kind == "eval" else SEED_BASE) + off + k
            k += 1
            j = dict(kind=kind, seed=seed, pose=M.draw_pose(rng, RANGE, RANGE.get("model", 1)), rs=int(rng.integers(2 ** 31)))
            if kind == "perturbed":
                j["mode"] = P_MODES[int(rng.choice(len(P_MODES), p=P_MODE_P))]
            if kind in ("miss_retry", "miss"):
                j["mode"] = MISS_MODES[int(rng.choice(len(MISS_MODES), p=MISS_P))]
            if kind in ("misplace_retry", "misplace"):
                j["mode"] = PLACE_MODES[int(rng.choice(len(PLACE_MODES), p=PLACE_P))]
            if kind == "release":
                j["mode"] = ("lift", "carry", "above_pad")[int(rng.choice(3, p=[0.3, 0.45, 0.25]))]
            if kind == "push":
                j["mode"] = "high" if rng.uniform() < 0.4 else "low"
            jobs.append(j)
    order = rng.permutation(len(jobs))
    jobs = [dict(jobs[j], key=f"{pre}{n:05d}_{ABBR[jobs[j]['kind']]}") for n, j in enumerate(order)]
    json.dump(jobs, open(OUT / f"jobs_{a.stage}.json", "w"))
    from collections import Counter
    print(len(jobs), "jobs", dict(Counter(j["kind"] for j in jobs)), "->", OUT / f"jobs_{a.stage}.json", "range", RANGE)
    return 0


# ------------------------------------------------------------------------------------------------------ helpers
def P_of(rng):
    return dict(pre=U(rng, 0.075, 0.11), depth=U(rng, 0.012, 0.030), lift=U(rng, 0.05, 0.10), clear=U(rng, 0.05, 0.10),
                hold=int(rng.integers(2, 7)), rel_h=U(rng, 0.0, 0.006), park=("ready", "random", "stay")[int(rng.choice(3, p=[0.4, 0.3, 0.3]))])


def standing(env):
    st = M.bottle_state(env)
    return bool(st["up"] > 0.97 and st["p"][2] < M.TABLE_Z + 0.012)


def held(env):
    st = M.bottle_state(env)
    d = M.tcp_pos(env, M.WORK) - st["top"]
    return bool(st["p"][2] > M.TABLE_Z + 0.012 and st["up"] > 0.7 and abs(d[0]) < 0.04 and abs(d[1]) < 0.05)


def on_table(env):
    p = M.bottle_state(env)["p"]
    return bool(p[2] > 0.70 and abs(p[0]) < 0.55 and abs(p[1]) < 0.33)


def grasp6(env, fr, depth, off=(0.0, 0.0, 0.0)):
    """link6 goal: the TCP `depth` below the top of the bottle (as it stands now), shifted by `off` (world)."""
    st = M.bottle_state(env)
    return M.link6_for_tcp(st["top"] - np.array([0.0, 0.0, depth]) + np.asarray(off, float), fr["d"])


def near_bottle(env, p, mx=0.10, my=0.07):
    """Would the open gripper at link6 p touch a standing bottle? (finger span along x, palm depth along y)"""
    b = M.bottle_state(env)["top"]
    return abs(p[0] - b[0]) < mx and abs(p[1] + M.TCP * 0.087 - b[1]) < my


def safe_line(env, p0, p1):
    for f in np.linspace(0.0, 1.0, 12):
        p = p0 + f * (p1 - p0)
        if p[2] < M.Z_OVER - 0.004 and near_bottle(env, p):
            return False
    return True


def goto(rec, env, rng, goal, phase, g=None, g_to=None, avoid=True, v=None, vmax=SC.V_MAX):
    """Move to `goal`; when the straight line would run into the standing bottle, go up to the over-the-bottle height first,
    travel, then come down (three straight moves)."""
    goal = rec.ws.clip(goal)
    p0 = rec.cur_p()
    if avoid and M.bottle_state(env)["up"] > 0.5 and not safe_line(env, p0, goal):
        z = max(M.Z_OVER, p0[2], goal[2])
        if p0[2] < z - 0.003:
            M.move(rec, np.array([p0[0], p0[1], z]), phase, rng, g=g, g_to=g_to, v=v, vmax=vmax)
        M.move(rec, np.array([goal[0], goal[1], z]), phase, rng, g=g, g_to=g_to, v=v, vmax=vmax)
        if goal[2] < z - 0.003 and not near_bottle(env, goal):
            M.move(rec, goal, phase, rng, g=g, g_to=g_to, v=v, vmax=vmax)
        return
    M.move(rec, goal, phase, rng, g=g, g_to=g_to, v=v, vmax=vmax)


def random_point(rec, env, rng, zlo=None, zhi=None, far=0.0):
    """A commanded link6 point of the workspace (xy inside the box), at least `far` (xy) from the bottle."""
    ws, b = rec.ws, M.bottle_state(env)["p"]
    lo, hi = (ws.lo, ws.hi) if SX > 0 else (np.array([-ws.hi[0], ws.lo[1], ws.lo[2]]), np.array([-ws.lo[0], ws.hi[1], ws.hi[2]]))
    for _ in range(200):
        x, y = U(rng, lo[0], hi[0]), U(rng, lo[1], hi[1])
        if math.hypot(x - b[0], y - b[1]) < far:
            continue
        zt = ws.zmax(x, y)
        z = U(rng, lo[2] if zlo is None else zlo, zt if zhi is None else min(zt, zhi)) if zt > (lo[2] if zlo is None else zlo) else zt
        return ws.clip([x, y, z])
    return ws.clip([SX * READY[0], READY[1], READY[2]])


def table_point(rng, avoid_xy=None, min_d=0.0):
    """A point of the bottle region (where a bottle may be put down), at least min_d from avoid_xy."""
    for _ in range(200):
        x, y = SX * U(rng, *RANGE["bottle_x"]), U(rng, *RANGE["bottle_y"])
        if avoid_xy is None or math.hypot(x - avoid_xy[0], y - avoid_xy[1]) >= min_d:
            break
    return np.array([x, y])


def pick(rec, env, rng, fr, P, off=(0.0, 0.0, 0.0), depth=None, g_close=0.0, close=True, g_app=1.0, dwell=None, mark="grasp"):
    """Above the bottle -> straight down to the grasp pose -> [close].  Returns the link6 grasp goal."""
    depth = P["depth"] if depth is None else depth
    g6 = grasp6(env, fr, depth, off)
    above = g6 + np.array([0.0, 0.0, max(P["pre"], M.Z_OVER - g6[2] + 0.004)])
    if abs(rec.drv.g[M.WORK] - g_app) > 1e-6:
        goto(rec, env, rng, above, "approach", g_to=g_app)
        M.grip_to(rec, g_app, "approach")
    else:
        goto(rec, env, rng, above, "approach", g=g_app)
    M.move(rec, g6, "descend", rng, vmax=1.2, g=g_app)
    M.hold(rec, int(rng.integers(1, 4)) if dwell is None else dwell, "descend")
    rec.mark(mark)
    if close:
        M.grip_to(rec, g_close, "close")
        M.hold(rec, int(rng.integers(2, 5)), "close")
    return g6


def lift(rec, rng, h, phase="lift", vmax=1.5):
    return M.move(rec, rec.cur_p() + np.array([0.0, 0.0, h]), phase, rng, vmax=vmax)


def put_down(rec, env, rng, fr, P, xy, off_xy=(0.0, 0.0), rel_h=None, way=None, pauses=False, correct=True, mark="place"):
    """With the bottle in the fingers: carry it over `xy` (+ off_xy), lower it to rel_h above the pad / table, open, go up."""
    tgt = np.asarray(xy, float) + np.asarray(off_xy, float)
    rel_h = P["rel_h"] if rel_h is None else rel_h
    b = M.bottle_state(env)["p"]
    goal = rec.cur_p() + np.array([tgt[0] - b[0], tgt[1] - b[1], 0.0])
    for wp in (way or []):                               # way-points off the straight line (fractions of the way + offsets)
        M.move(rec, rec.cur_p() + wp["f"] * (goal - rec.cur_p()) + np.asarray(wp["d"], float), "carry", rng)
        if pauses:
            M.hold(rec, int(rng.integers(2, 9)), "hold")
    M.move(rec, goal, "carry", rng)
    M.hold(rec, int(rng.integers(1, 4)), "hold")
    if correct:                                          # the bottle swings / slips a little: one small correction over the target
        b = M.bottle_state(env)["p"]
        e = tgt - b[:2]
        if 0.002 < float(np.linalg.norm(e)) < 0.05:
            M.move(rec, rec.cur_p() + np.array([e[0], e[1], 0.0]), "align", rng, vmax=1.0)
    b = M.bottle_state(env)["p"]
    dz = float(b[2] - (M.TABLE_Z + 0.001 + rel_h))
    if pauses and dz > 0.02:
        M.move(rec, rec.cur_p() - np.array([0.0, 0.0, dz * U(rng, 0.3, 0.7)]), "lower", rng, vmax=1.2)
        M.hold(rec, int(rng.integers(2, 9)), "hold")
        b = M.bottle_state(env)["p"]
        dz = float(b[2] - (M.TABLE_Z + 0.001 + rel_h))
    M.move(rec, rec.cur_p() - np.array([0.0, 0.0, max(dz, 0.0)]), "lower", rng, vmax=1.2)
    M.hold(rec, int(rng.integers(1, 4)), "lower")
    rec.mark(mark)
    M.grip_to(rec, 1.0, "open")
    M.hold(rec, int(rng.integers(2, 5)), "open")
    up = max(P["clear"], M.Z_OVER - rec.cur_p()[2] + 0.004)
    M.move(rec, rec.cur_p() + np.array([0.0, 0.0, up]), "retreat", rng)


def park(rec, env, rng, P):
    if P["park"] == "ready":
        goto(rec, env, rng, np.array([SX * READY[0], READY[1], READY[2]]), "retreat")
    elif P["park"] == "random":
        goto(rec, env, rng, random_point(rec, env, rng, zlo=M.Z_OVER - 0.05, far=0.10), "retreat")


def pick_and_place(rec, env, rng, fr, P, d, tag="", **kw):
    """The clean sequence from wherever the arm is: grasp, lift, check, place on the pad.  Returns True when the bottle was held."""
    pick(rec, env, rng, fr, P, mark="grasp" + tag)
    lift(rec, rng, P["lift"])
    M.hold(rec, int(rng.integers(1, 4)), "hold")
    d["held" + tag] = held(env)
    if not d["held" + tag]:
        return False
    put_down(rec, env, rng, fr, P, M.pad_pos(env)[:2], mark="place" + tag, **kw)
    return True


# ------------------------------------------------------------------------------------------------------ programmes
def run_expert(rec, env, rng, P, fr):
    d = {}
    if pick_and_place(rec, env, rng, fr, P, d):
        park(rec, env, rng, P)
    return d


def run_perturbed(rec, env, rng, mode, P, fr):
    d = dict(mode=mode)
    pad = M.pad_pos(env)[:2]
    if mode == "offset":
        off = (U(rng, -0.008, 0.008), U(rng, -0.018, 0.018), 0.0)
        ang, r = U(rng, 0, 2 * math.pi), U(rng, 0.005, 0.022)
        d.update(grasp_off=off, place_off=[r * math.cos(ang), r * math.sin(ang)])
        pick(rec, env, rng, fr, P, off=off, depth=U(rng, 0.006, 0.032))
        lift(rec, rng, P["lift"]); M.hold(rec, 2, "hold")
        d["held"] = held(env)
        if d["held"]:
            put_down(rec, env, rng, fr, P, pad, off_xy=d["place_off"], rel_h=U(rng, 0.0, 0.015), correct=False)
    elif mode == "approach":
        ang, r = U(rng, 0, 2 * math.pi), U(rng, 0.02, 0.05)
        g6 = grasp6(env, fr, P["depth"])
        wrong = g6 + np.array([r * math.cos(ang), r * math.sin(ang), max(P["pre"], M.Z_OVER - g6[2] + 0.004)])
        goto(rec, env, rng, wrong, "approach", g=1.0)
        M.hold(rec, int(rng.integers(1, 6)), "hold")
        if rng.uniform() < 0.5:                          # starts to come down at the wrong place, stops above the cap, goes back up
            M.move(rec, rec.cur_p() - np.array([0.0, 0.0, U(rng, 0.004, 0.012)]), "descend", rng, vmax=1.0)
            M.hold(rec, int(rng.integers(1, 5)), "hold")
        d["approach_off"] = [r * math.cos(ang), r * math.sin(ang)]
        if pick_and_place(rec, env, rng, fr, P, d):
            pass
    elif mode == "drift":
        pick(rec, env, rng, fr, P)
        lift(rec, rng, P["lift"]); M.hold(rec, 2, "hold")
        d["held"] = held(env)
        if d["held"]:
            way = [dict(f=U(rng, 0.25, 0.6), d=[U(rng, -0.04, 0.04), U(rng, -0.04, 0.04), U(rng, -0.012, 0.012)]) for _ in range(int(rng.integers(1, 4)))]
            put_down(rec, env, rng, fr, P, pad, way=way)
    else:                                                # pause
        g6 = grasp6(env, fr, P["depth"])
        goto(rec, env, rng, g6 + np.array([0.0, 0.0, max(P["pre"], M.Z_OVER - g6[2] + 0.004)]), "approach", g=1.0)
        M.hold(rec, int(rng.integers(3, 12)), "hold")
        M.move(rec, g6 + np.array([0.0, 0.0, U(rng, 0.02, 0.05)]), "descend", rng, vmax=1.2)
        M.hold(rec, int(rng.integers(3, 12)), "hold")
        M.move(rec, g6, "descend", rng, vmax=1.0)
        M.hold(rec, int(rng.integers(2, 10)), "descend"); rec.mark("grasp")
        M.grip_to(rec, 0.0, "close", step=L.GRIP_STEP * float(rng.choice([0.5, 1.0, 1.0, 2.0])))
        M.hold(rec, int(rng.integers(3, 10)), "close")
        lift(rec, rng, P["lift"]); M.hold(rec, int(rng.integers(3, 10)), "hold")
        d["held"] = held(env)
        if d["held"]:
            put_down(rec, env, rng, fr, P, pad, pauses=True, way=[dict(f=U(rng, 0.3, 0.7), d=[0.0, 0.0, 0.0])])
    if d.get("held"):
        park(rec, env, rng, P)
    return d


def empty_grasp(rec, env, rng, mode, P, fr, d):
    """A grasp that closes on nothing (the bottle is not in the fingers), followed by the lift."""
    if mode in ("front", "behind"):                      # the fingers come down between the camera and the bottle / behind it
        off = (U(rng, -0.01, 0.01), (-1.0 if mode == "front" else 1.0) * U(rng, 0.062, 0.10), 0.0)
        d["off"] = off
        g6 = grasp6(env, fr, U(rng, 0.0, 0.03), off)     # the palm stays above the cap (it reaches 3 - 6 cm sideways)
        above = g6 + np.array([0.0, 0.0, U(rng, 0.03, 0.08)])
        goto(rec, env, rng, above, "approach", g=1.0, avoid=True)
        M.move(rec, g6, "descend", rng, vmax=1.2, g=1.0)
    elif mode == "high":                                 # the fingers close above the cap
        off = (U(rng, -0.012, 0.012), U(rng, -0.02, 0.02), 0.0)
        g6 = grasp6(env, fr, -U(rng, 0.045, 0.08), off)
        d["off"] = off; d["tips_above_top_cm"] = round(float((g6[2] - 0.1554 - M.TABLE_Z - M.BOTTLE_H) * 100), 1)
        goto(rec, env, rng, g6 + np.array([0.0, 0.0, U(rng, 0.0, 0.03)]), "approach", g=1.0)
        M.move(rec, g6, "descend", rng, vmax=1.2, g=1.0)
    else:                                                # beside: 2-4.5 cm off along the finger axis, one finger arrives over the cap
        off = (float(rng.choice([-1.0, 1.0])) * U(rng, 0.02, 0.045), U(rng, -0.01, 0.01), 0.0)
        d["off"] = off
        g6 = grasp6(env, fr, U(rng, -0.041, -0.022), off)     # fingertips 0.5 cm above ... 1.4 cm below the top: they touch / press the cap
        goto(rec, env, rng, g6 + np.array([0.0, 0.0, U(rng, 0.03, 0.06)]), "approach", g=1.0)
        M.move(rec, g6, "descend", rng, vmax=0.8, g=1.0)
    M.hold(rec, int(rng.integers(1, 4)), "descend"); rec.mark("grasp_miss")
    if rng.uniform() < 0.3:                              # closes while still moving up
        M.move(rec, rec.cur_p() + np.array([0.0, 0.0, U(rng, 0.02, 0.05)]), "close", rng, g_to=0.0)
        M.grip_to(rec, 0.0, "close")
    else:
        M.grip_to(rec, 0.0, "close")
        M.hold(rec, int(rng.integers(2, 5)), "close")
    lift(rec, rng, U(rng, 0.03, 0.09))
    M.hold(rec, int(rng.integers(2, 8)), "hold")
    d["held_after_miss"] = held(env); d["standing_after_miss"] = standing(env)


def run_miss(rec, env, rng, mode, P, fr, retry):
    d = dict(mode=mode, retry=retry)
    empty_grasp(rec, env, rng, mode, P, fr, d)
    if d["held_after_miss"]:                             # it was not a miss after all: carry on like the expert
        put_down(rec, env, rng, fr, P, M.pad_pos(env)[:2])
        park(rec, env, rng, P)
        return d
    if retry:
        if rng.uniform() < 0.5:
            M.grip_to(rec, 1.0, "open")
        if standing(env) and on_table(env):
            d["retried"] = True
            if pick_and_place(rec, env, rng, fr, P, d, tag="2"):
                park(rec, env, rng, P)
        else:
            d["retried"] = False
            M.grip_to(rec, 1.0, "open"); park(rec, env, rng, P)
    else:                                                # the empty hand goes through the rest of the task
        pad = M.pad_pos(env)[:2]
        tgt = rec.cur_p().copy(); tgt[0] += pad[0] - M.tcp_pos(env, M.WORK)[0]; tgt[1] += pad[1] - M.tcp_pos(env, M.WORK)[1]
        goto(rec, env, rng, tgt, "carry")
        M.move(rec, rec.cur_p() - np.array([0.0, 0.0, U(rng, 0.03, 0.10)]), "lower", rng, vmax=1.2)
        rec.mark("place_empty")
        M.grip_to(rec, 1.0, "open"); M.hold(rec, int(rng.integers(2, 5)), "open")
        lift(rec, rng, P["clear"], "retreat")
        park(rec, env, rng, P)
    return d


def run_misplace(rec, env, rng, mode, P, fr, retry):
    d = dict(mode=mode, retry=retry)
    pad = M.pad_pos(env)[:2]
    pick(rec, env, rng, fr, P)
    lift(rec, rng, P["lift"]); M.hold(rec, 2, "hold")
    d["held"] = held(env)
    if not d["held"]:
        return d
    ang = U(rng, 0, 2 * math.pi)
    if mode == "off":
        r, rel = U(rng, 0.04, 0.10), U(rng, 0.0, 0.008)
    elif mode == "edge":                                 # around the 3 cm limit of check_success (per axis)
        r, rel = U(rng, 0.022, 0.04), U(rng, 0.0, 0.008)
    else:                                                # drop: released 2-6 cm above the pad (it may land standing, bounce or fall over)
        r, rel = U(rng, 0.0, 0.03), U(rng, 0.02, 0.06)
    tgt = pad + r * np.array([math.cos(ang), math.sin(ang)])
    tgt = np.array([np.clip(tgt[0], -0.33, -0.02) if SX > 0 else np.clip(tgt[0], 0.02, 0.33), np.clip(tgt[1], -0.27, -0.02)])
    d.update(place_off_cm=[round(float(v) * 100, 1) for v in (tgt - pad)], rel_h_cm=round(rel * 100, 1))
    put_down(rec, env, rng, fr, P, tgt, rel_h=rel, correct=False, mark="place_off")
    M.hold(rec, int(rng.integers(2, 8)), "hold")
    d["success_after_first"] = bool(env.check_success()); d["standing_after_first"] = standing(env)
    if retry and not d["success_after_first"] and d["standing_after_first"] and on_table(env):
        d["retried"] = True
        if pick_and_place(rec, env, rng, fr, P, d, tag="2"):
            park(rec, env, rng, P)
    else:
        d["retried"] = False
        park(rec, env, rng, P)
    return d


def run_openlift(rec, env, rng, P, fr):
    d = {}
    g_app = 1.0 if rng.uniform() < 0.7 else U(rng, max(G_BOTTLE + 0.08, 0.86), 1.0)
    pick(rec, env, rng, fr, P, close=False, g_app=g_app, dwell=int(rng.integers(3, 11)))
    lift(rec, rng, U(rng, 0.03, 0.09))
    M.hold(rec, int(rng.integers(2, 8)), "hold")
    d["held_open"] = held(env)
    if rng.uniform() < 0.5 and standing(env):
        d["then"] = "grasp"
        if pick_and_place(rec, env, rng, fr, P, d, tag="2"):
            park(rec, env, rng, P)
    else:
        d["then"] = "leave"
        park(rec, env, rng, P)
    return d


def run_midclose(rec, env, rng, P, fr):
    d = {}
    off = (U(rng, -0.015, 0.015), U(rng, -0.02, 0.02), 0.0)
    g6 = grasp6(env, fr, P["depth"], off)
    touch = M.Z_OVER - 0.012 - g6[2]                     # height above the grasp pose at which the fingertips reach the cap
    above = g6 + np.array([0.0, 0.0, touch + U(rng, 0.03, 0.06)])
    goto(rec, env, rng, above, "approach", g=1.0)
    stop = g6 + np.array([0.0, 0.0, touch + U(rng, -0.012, 0.012)])       # closed fingers end 1.2 cm into ... 1.2 cm above the cap
    if rng.uniform() < 0.5:
        M.grip_to(rec, 0.0, "close"); M.hold(rec, int(rng.integers(1, 4)), "close")
        M.move(rec, stop, "descend", rng, vmax=0.8)
    else:                                                # closes while coming down
        M.move(rec, stop, "descend", rng, vmax=0.8, g_to=0.0)
        M.grip_to(rec, 0.0, "close")
    rec.mark("midclose")
    M.hold(rec, int(rng.integers(2, 6)), "hold")
    if rng.uniform() < 0.4:                              # the closed fingers slide sideways over / against the cap
        M.move(rec, rec.cur_p() + np.array([U(rng, -0.04, 0.04), U(rng, -0.04, 0.04), 0.0]), "push", rng, vmax=1.0)
    lift(rec, rng, U(rng, 0.03, 0.08))
    M.hold(rec, int(rng.integers(2, 6)), "hold")
    d["standing_after"] = standing(env)
    if rng.uniform() < 0.4 and standing(env) and on_table(env):
        d["then"] = "grasp"
        M.grip_to(rec, 1.0, "open")
        if pick_and_place(rec, env, rng, fr, P, d, tag="2"):
            park(rec, env, rng, P)
    else:
        d["then"] = "leave"
        if rng.uniform() < 0.5:
            M.grip_to(rec, 1.0, "open")
        park(rec, env, rng, P)
    return d


def run_release(rec, env, rng, mode, P, fr):
    d = dict(mode=mode)
    pad = M.pad_pos(env)[:2]
    pick(rec, env, rng, fr, P)
    if mode == "lift":                                   # opens during the lift
        h = U(rng, 0.03, 0.09)
        M.move(rec, rec.cur_p() + np.array([0.0, 0.0, h * U(rng, 0.25, 0.9)]), "lift", rng, vmax=1.5)
        d["held_before"] = held(env); rec.mark("release")
        if rng.uniform() < 0.5:
            M.move(rec, rec.cur_p() + np.array([0.0, 0.0, 0.03]), "release", rng, g_to=1.0)
        M.grip_to(rec, 1.0, "release")
    else:
        lift(rec, rng, P["lift"]); M.hold(rec, 2, "hold")
        d["held_before"] = held(env)
        b = M.bottle_state(env)["p"]
        goal = rec.cur_p() + np.array([pad[0] - b[0], pad[1] - b[1], 0.0])
        f = U(rng, 0.2, 0.85) if mode == "carry" else 1.0
        M.move(rec, rec.cur_p() + f * (goal - rec.cur_p()), "carry", rng)
        if mode == "above_pad":                          # comes down part of the way, then lets go
            b = M.bottle_state(env)["p"]
            M.move(rec, rec.cur_p() - np.array([0.0, 0.0, max(0.0, float(b[2] - M.TABLE_Z) * U(rng, 0.0, 0.6))]), "lower", rng, vmax=1.2)
        rec.mark("release")
        if mode == "carry" and rng.uniform() < 0.5:      # lets go while still moving
            M.move(rec, rec.cur_p() + (goal - rec.cur_p()) * U(rng, 0.3, 1.0), "release", rng, g_to=1.0)
        M.grip_to(rec, 1.0, "release")
    d["drop_cm"] = round(float((M.bottle_state(env)["p"][2] - M.TABLE_Z) * 100), 1)
    M.hold(rec, int(rng.integers(4, 12)), "hold")
    up = max(0.0, M.Z_OVER - rec.cur_p()[2] + 0.004)
    if up > 0:
        M.move(rec, rec.cur_p() + np.array([0.0, 0.0, up]), "retreat", rng)
    d["standing_after"] = standing(env); d["success_after_drop"] = bool(env.check_success())
    if rng.uniform() < 0.4 and d["standing_after"] and on_table(env) and not d["success_after_drop"]:
        d["then"] = "grasp"
        if pick_and_place(rec, env, rng, fr, P, d, tag="2"):
            park(rec, env, rng, P)
    else:
        d["then"] = "leave"
        park(rec, env, rng, P)
    return d


def run_partial(rec, env, rng, P, fr):
    d = {}
    g = U(rng, 0.55, 0.92)
    d["g_close"] = round(g, 3); d["g_touch"] = round(G_BOTTLE, 3)
    pick(rec, env, rng, fr, P, g_close=g)
    lift(rec, rng, P["lift"]); M.hold(rec, int(rng.integers(2, 7)), "hold")
    d["held"] = held(env)
    if d["held"]:
        if rng.uniform() < 0.6:
            d["then"] = "place"
            put_down(rec, env, rng, fr, P, M.pad_pos(env)[:2])
        else:                                            # tightens in the air, then places
            d["then"] = "tighten_place"
            M.grip_to(rec, 0.0, "close"); M.hold(rec, 2, "close")
            put_down(rec, env, rng, fr, P, M.pad_pos(env)[:2])
        park(rec, env, rng, P)
    elif rng.uniform() < 0.55 and standing(env) and on_table(env):
        d["then"] = "grasp"
        if rng.uniform() < 0.5:
            M.grip_to(rec, 1.0, "open")
        if pick_and_place(rec, env, rng, fr, P, d, tag="2"):
            park(rec, env, rng, P)
    else:
        d["then"] = "leave"
        park(rec, env, rng, P)
    return d


def run_regrip(rec, env, rng, P, fr):
    d = {}
    pick(rec, env, rng, fr, P, depth=U(rng, 0.006, 0.03))
    h = U(rng, 0.015, 0.05)
    lift(rec, rng, h); M.hold(rec, int(rng.integers(1, 5)), "hold")
    d["held1"] = held(env)
    b = M.bottle_state(env)["p"]
    M.move(rec, rec.cur_p() - np.array([0.0, 0.0, max(0.0, float(b[2] - M.TABLE_Z - 0.001 - U(rng, 0.0, 0.006)))]), "lower", rng, vmax=1.2)
    M.hold(rec, int(rng.integers(1, 4)), "lower"); rec.mark("put_back")
    M.grip_to(rec, 1.0, "open"); M.hold(rec, int(rng.integers(1, 5)), "open")
    if rng.uniform() < 0.5:                              # stays around the bottle, only changes the depth
        M.move(rec, rec.cur_p() + np.array([0.0, 0.0, U(rng, -0.012, 0.03)]), "regrasp", rng, vmax=1.0)
    else:
        M.move(rec, rec.cur_p() + np.array([0.0, 0.0, max(0.0, M.Z_OVER - rec.cur_p()[2] + 0.004)]), "retreat", rng)
        M.hold(rec, int(rng.integers(1, 5)), "hold")
    if standing(env) and on_table(env):
        if rng.uniform() < 0.7:
            d["then"] = "place"
            if pick_and_place(rec, env, rng, fr, P, d, tag="2"):
                park(rec, env, rng, P)
        else:
            d["then"] = "lift_putback"
            pick(rec, env, rng, fr, P, mark="grasp2")
            lift(rec, rng, U(rng, 0.03, 0.08)); M.hold(rec, 3, "hold")
            d["held2"] = held(env)
            if d["held2"]:
                put_down(rec, env, rng, fr, P, M.bottle_state(env)["p"][:2], rel_h=U(rng, 0.0, 0.01), correct=False, mark="put_back2")
            park(rec, env, rng, P)
    return d


def run_relocate(rec, env, rng, P, fr):
    d = {}
    pad = M.pad_pos(env)[:2]
    pick(rec, env, rng, fr, P)
    lift(rec, rng, P["lift"]); M.hold(rec, 2, "hold")
    d["held"] = held(env)
    if not d["held"]:
        return d
    tgt = table_point(rng, avoid_xy=pad, min_d=0.07)
    d["target"] = [round(float(v), 3) for v in tgt]
    put_down(rec, env, rng, fr, P, tgt, rel_h=U(rng, 0.0, 0.008), mark="place_table")
    M.hold(rec, int(rng.integers(1, 6)), "hold")
    if rng.uniform() < 0.6 and standing(env) and on_table(env):
        d["then"] = "pad"
        if rng.uniform() < 0.5:
            goto(rec, env, rng, random_point(rec, env, rng, zlo=M.Z_OVER - 0.02, far=0.08), "retreat")
        if pick_and_place(rec, env, rng, fr, P, d, tag="2"):
            park(rec, env, rng, P)
    else:
        d["then"] = "leave"
        park(rec, env, rng, P)
    return d


def stroke(rec, env, rng, high, d, n):
    """One push: the fingers go beside the bottle (random side), then through it."""
    st = M.bottle_state(env)
    c = st["p"][:2] if st["up"] > 0.5 else (st["p"][:2] + st["top"][:2]) / 2
    ang = U(rng, 0, 2 * math.pi)
    u = np.array([math.cos(ang), math.sin(ang)])
    if st["up"] > 0.5:
        tip_h = U(rng, 0.09, 0.145) if high else U(rng, 0.012, 0.06)        # fingertip height above the table: near the cap / low
    else:
        tip_h = U(rng, 0.012, 0.05)
    z = M.TABLE_Z + tip_h + 0.1554
    g = 0.0 if rng.uniform() < 0.7 else U(rng, 0.3, 1.0)
    start = np.array([c[0] - u[0] * U(rng, 0.11, 0.15), c[1] - u[1] * U(rng, 0.09, 0.13) - 0.0105, z])
    end = np.array([c[0] + u[0] * U(rng, 0.01, 0.09), c[1] + u[1] * U(rng, 0.01, 0.09) - 0.0105, z])
    goto(rec, env, rng, np.array([start[0], start[1], max(start[2], M.Z_OVER)]), "approach", g_to=g)
    M.grip_to(rec, g, "approach")
    M.move(rec, start, "descend", rng, vmax=1.5)
    rec.mark("push")
    M.move(rec, end, "push", rng, vmax=float(rng.choice([1.0, 1.8, 2.5])))
    M.hold(rec, int(rng.integers(1, 6)), "hold")
    d.setdefault("strokes", []).append(dict(high=bool(high), g=round(g, 2), tip_h_cm=round(tip_h * 100, 1), dir_deg=round(math.degrees(ang))))
    if rng.uniform() < 0.6:
        lift(rec, rng, U(rng, 0.03, 0.08), "retreat")


def run_push(rec, env, rng, mode, P, fr):
    d = dict(mode=mode)
    for i in range(int(rng.integers(1, 4))):
        if rec.full() or not on_table(env):
            break
        stroke(rec, env, rng, mode == "high" and i == 0, d, i)
    d["standing_after"] = standing(env)
    if rng.uniform() < 0.5:
        M.grip_to(rec, 1.0, "open")
    park(rec, env, rng, P)
    return d


def run_toppled(rec, env, rng, P, fr):
    d = {}
    for i in range(3):                                   # knock it over (a high push; the first does not always do it)
        if not standing(env) or rec.full():
            break
        stroke(rec, env, rng, True, d, i)
    d["toppled"] = not standing(env)
    for i in range(int(rng.integers(1, 3))):
        if rec.full() or not on_table(env):
            break
        st = M.bottle_state(env)
        if st["up"] < 0.5 and rng.uniform() < 0.6:       # grasp the lying bottle from above (works when it lies across the fingers)
            c = (st["p"] + st["top"]) / 2
            g6 = M.link6_for_tcp(np.array([c[0], c[1], c[2] + U(rng, 0.0, 0.02)]), fr["d"])
            goto(rec, env, rng, np.array([g6[0], g6[1], g6[2] + U(rng, 0.05, 0.09)]), "approach", g_to=1.0, avoid=False)
            M.grip_to(rec, 1.0, "approach")
            M.move(rec, g6, "descend", rng, vmax=1.2); M.hold(rec, 2, "descend"); rec.mark("grasp_lying")
            M.grip_to(rec, 0.0, "close"); M.hold(rec, 3, "close")
            lift(rec, rng, U(rng, 0.03, 0.08)); M.hold(rec, int(rng.integers(2, 6)), "hold")
            d["lifted_lying"] = bool(M.bottle_state(env)["p"][2] > M.TABLE_Z + 0.03 and min(M.bottle_state(env)["top"][2], M.bottle_state(env)["p"][2]) > M.TABLE_Z + 0.02)
            if rng.uniform() < 0.6:
                t = table_point(rng)
                M.move(rec, rec.cur_p() + np.array([(t[0] - c[0]) * 0.6, (t[1] - c[1]) * 0.6, 0.0]), "carry", rng)
            if rng.uniform() < 0.5:
                M.move(rec, rec.cur_p() - np.array([0.0, 0.0, U(rng, 0.02, 0.07)]), "lower", rng, vmax=1.2)
            M.grip_to(rec, 1.0, "open"); M.hold(rec, int(rng.integers(3, 9)), "hold")
            lift(rec, rng, U(rng, 0.03, 0.07), "retreat")
        else:
            stroke(rec, env, rng, False, d, 10 + i)
    if rng.uniform() < 0.5:
        M.grip_to(rec, 1.0, "open")
    park(rec, env, rng, P)
    return d


def run_wander(rec, env, rng, P, fr):
    d = dict(n=int(rng.integers(3, 8)))
    for i in range(d["n"]):
        if rec.full():
            break
        r = rng.uniform()
        g_to = None if r < 0.5 else (0.0 if r < 0.7 else 1.0 if r < 0.9 else U(rng, 0.2, 0.9))
        goto(rec, env, rng, random_point(rec, env, rng, far=0.0), "wander", g_to=g_to)
        if rng.uniform() < 0.3:
            M.grip_to(rec, float(rng.choice([0.0, 1.0])), "wander", step=L.GRIP_STEP * float(rng.choice([0.5, 1.0, 2.0])))
        if rng.uniform() < 0.4:
            M.hold(rec, int(rng.integers(2, 12)), "hold")
    return d


def run_align(rec, env, rng, P, fr):
    """Small moves around the standing bottle with (mostly) open fingers: the relative geometry of fingers and bottle."""
    d = dict(n=int(rng.integers(4, 11)))
    g6 = grasp6(env, fr, P["depth"])
    zo = M.Z_OVER + 0.004
    goto(rec, env, rng, np.array([g6[0] + U(rng, -0.05, 0.05), g6[1] + U(rng, -0.05, 0.05), zo + U(rng, 0.0, 0.02)]), "approach", g=1.0)
    inside = False                                       # are the fingers down around the bottle?
    for i in range(d["n"]):
        if rec.full() or not standing(env):
            break
        g6 = grasp6(env, fr, P["depth"])
        r = rng.uniform()
        if not inside:
            if r < 0.45:                                 # a small step above the bottle
                M.move(rec, np.array([g6[0] + U(rng, -0.06, 0.06), g6[1] + U(rng, -0.06, 0.06), zo + U(rng, 0.0, 0.025)]), "align", rng, vmax=1.2)
            elif r < 0.8:                                # line up and come down around it
                M.move(rec, np.array([g6[0] + U(rng, -0.006, 0.006), g6[1] + U(rng, -0.012, 0.012), rec.cur_p()[2]]), "align", rng, vmax=1.2)
                M.move(rec, np.array([rec.cur_p()[0], rec.cur_p()[1], g6[2] + U(rng, -0.012, 0.045)]), "descend", rng, vmax=1.2)
                inside = True
            else:                                        # down beside the bottle (in front of / behind it), fingers free
                s = float(rng.choice([-1.0, 1.0]))
                M.move(rec, np.array([g6[0] + U(rng, -0.02, 0.02), g6[1] + s * U(rng, 0.07, 0.11), rec.cur_p()[2]]), "align", rng, vmax=1.5)
                M.move(rec, rec.cur_p() - np.array([0.0, 0.0, U(rng, 0.02, 0.10)]), "descend", rng, vmax=1.2)
                M.hold(rec, int(rng.integers(1, 6)), "hold")
                M.move(rec, np.array([rec.cur_p()[0], rec.cur_p()[1], zo + U(rng, 0.0, 0.02)]), "retreat", rng, vmax=1.5)
        else:
            if r < 0.35:                                 # up / down a little while around the bottle
                M.move(rec, np.array([rec.cur_p()[0], rec.cur_p()[1], g6[2] + U(rng, -0.012, 0.05)]), "align", rng, vmax=1.0)
            elif r < 0.6:                                # squeeze and let go, no lift
                gq = float(rng.choice([0.0, U(rng, 0.5, 0.75)]))
                M.grip_to(rec, gq, "close"); M.hold(rec, int(rng.integers(1, 6)), "close")
                M.grip_to(rec, 1.0, "open"); M.hold(rec, int(rng.integers(1, 4)), "open")
            elif r < 0.8:                                # nudge the bottle sideways with the open fingers (<= 1.5 cm)
                M.move(rec, rec.cur_p() + np.array([U(rng, -0.015, 0.015), U(rng, -0.02, 0.02), 0.0]), "push", rng, vmax=0.8)
            else:                                        # back up over the bottle
                M.move(rec, np.array([rec.cur_p()[0], rec.cur_p()[1], zo + U(rng, 0.0, 0.02)]), "retreat", rng, vmax=1.5)
                inside = False
        if rng.uniform() < 0.3:
            M.hold(rec, int(rng.integers(1, 8)), "hold")
    if inside:
        M.move(rec, np.array([rec.cur_p()[0], rec.cur_p()[1], zo + U(rng, 0.0, 0.02)]), "retreat", rng, vmax=1.5)
    d["standing_after"] = standing(env)
    if rng.uniform() < 0.5:
        park(rec, env, rng, P)
    return d


def label_of(kind, r):
    ok = bool(r.get("success_end"))
    s = "success" if ok else "fail"
    if kind == "expert":
        return "plain_" + s
    if kind == "perturbed":
        return "perturbed_" + s
    if kind == "miss_retry":
        return "nearmiss_retry_" + s
    if kind == "misplace_retry":
        return "misplace_retry_" + s
    return {"miss": "nearmiss", "misplace": "place_fail", "openlift": "grip_openlift", "midclose": "grip_midclose", "release": "grip_release",
            "partial": "grip_partial", "regrip": "regrasp", "relocate": "relocate", "push": "explore_push", "toppled": "explore_toppled",
            "wander": "explore_wander", "align": "explore_align", "eval": "eval"}[kind]


# ------------------------------------------------------------------------------------------------------ episode / worker
_WS = {}


def workspace():
    if "ws" not in _WS:
        _WS["ws"] = M.Workspace()
    return _WS["ws"]


def start_point(env, rng, ws, kind):
    """READY (40 %; always for eval) or a random point of the workspace from which the pre-roll and the first move are clear."""
    ready = np.array([SX * READY[0], READY[1], READY[2]])
    if kind == "eval" or rng.uniform() < 0.4:
        return ws.clip(ready), "ready"
    b = M.bottle_state(env)["p"]
    lo, hi = (ws.lo, ws.hi) if SX > 0 else (np.array([-ws.hi[0], ws.lo[1], ws.lo[2]]), np.array([-ws.lo[0], ws.hi[1], ws.hi[2]]))
    via = np.array([SX * VIA[0], VIA[1], VIA[2]])
    for _ in range(100):
        x, y = U(rng, lo[0], hi[0]), U(rng, lo[1], hi[1])
        zt = ws.zmax(x, y)
        if zt < M.Z_OVER - 0.06:
            continue
        p = ws.clip([x, y, U(rng, M.Z_OVER - 0.06, zt)])
        if (p[2] >= M.Z_OVER or math.hypot(x - b[0], y - b[1]) > 0.14) and safe_line(env, via, p):
            return p, "random"
    return ws.clip(ready), "ready"


def run_episode(env, args, job):
    t0 = time.perf_counter()
    rng = np.random.default_rng(job["rs"])
    kind = job["kind"]
    r = dict(key=job["key"], kind=kind, seed=job["seed"], pose=job["pose"], mode=job.get("mode"), arm=M.WORK)
    M.setup(env, args, job["seed"], job["pose"])
    drv = M.BiDriver(env); drv.reset()
    quat = M.WRIST_DEFAULT
    fr = M.lock_frame(quat)
    ws = workspace()
    start, how = start_point(env, rng, ws, kind)
    # the fingers start open; the three kinds that do not begin with a grasp also start closed / half open (20 %)
    g0 = 1.0 if (kind not in ("wander", "push", "toppled") or rng.uniform() < 0.8) else float(rng.choice([0.0, U(rng, 0.2, 0.9)]))
    r["start"] = dict(p=[round(float(v), 4) for v in start], how=how, g=round(g0, 3))
    r["preroll"] = M.preroll(env, drv, quat, start, via=np.array([SX * VIA[0], VIA[1], VIA[2]]), g=g0)
    r["bottle_moved_in_preroll_cm"] = round(float(np.linalg.norm(M.bottle_state(env)["p"][:2] - np.asarray(job["pose"][1:3])) * 100), 2)
    rec = M.Recorder(env, drv, quat, ws)
    P = P_of(rng); r["P"] = P
    M.hold(rec, int(rng.integers(2, 9)), "start")
    if kind in ("expert", "eval"):
        r["detail"] = run_expert(rec, env, rng, P, fr)
    elif kind == "perturbed":
        r["detail"] = run_perturbed(rec, env, rng, job["mode"], P, fr)
    elif kind in ("miss_retry", "miss"):
        r["detail"] = run_miss(rec, env, rng, job["mode"], P, fr, kind == "miss_retry")
    elif kind in ("misplace_retry", "misplace"):
        r["detail"] = run_misplace(rec, env, rng, job["mode"], P, fr, kind == "misplace_retry")
    elif kind == "openlift":
        r["detail"] = run_openlift(rec, env, rng, P, fr)
    elif kind == "midclose":
        r["detail"] = run_midclose(rec, env, rng, P, fr)
    elif kind == "release":
        r["detail"] = run_release(rec, env, rng, job["mode"], P, fr)
    elif kind == "partial":
        r["detail"] = run_partial(rec, env, rng, P, fr)
    elif kind == "regrip":
        r["detail"] = run_regrip(rec, env, rng, P, fr)
    elif kind == "relocate":
        r["detail"] = run_relocate(rec, env, rng, P, fr)
    elif kind == "push":
        r["detail"] = run_push(rec, env, rng, job["mode"], P, fr)
    elif kind == "toppled":
        r["detail"] = run_toppled(rec, env, rng, P, fr)
    elif kind == "wander":
        r["detail"] = run_wander(rec, env, rng, P, fr)
    elif kind == "align":
        r["detail"] = run_align(rec, env, rng, P, fr)
    else:
        raise ValueError(kind)
    M.hold(rec, int(rng.integers(2, 7)), "hold")
    M.episode_meta(rec, env, r)
    r["label"] = label_of(kind, r)
    r["timing"] = dict(wall_s=round(time.perf_counter() - t0, 1), ms_render_mean=r.pop("ms_render_mean", None))
    r["h5"] = rec.write_h5(OUT / "episodes" / f"{job['key']}.h5", r)
    return r


CLAIM_TTL = float(os.environ.get("MP_CLAIM_TTL", "1500"))


def claim(stage, wid):
    """hbcollect.claim (2026-10-27): a claim from another host is live until CLAIM_TTL old, one from this host while its pid is."""
    cpath = OUT / f"claims_{stage}.json"
    host = os.uname().nodename
    lk = SC._lock(cpath)
    try:
        jobs = json.load(open(OUT / f"jobs_{stage}.json"))
        done = {r["key"] for r in SC.read_jsonl(OUT / f"episodes_{stage}.jsonl")}
        claims = json.load(open(cpath)) if cpath.exists() else {}
        now = time.time()
        for j in jobs:
            if j["key"] in done:
                continue
            c = claims.get(j["key"])
            if c:
                if c.get("host", host) == host:
                    live = SC.pid_alive(c["pid"]) and c["pid"] != os.getpid()
                else:
                    live = now - float(c.get("t", 0)) < CLAIM_TTL
                if live:
                    continue
            att = (c or {}).get("attempts", 0) + 1
            if att > 3:
                SC.append_jsonl(OUT / f"episodes_{stage}.jsonl", dict(key=j["key"], stage=stage, kind=j["kind"], seed=j["seed"], error="gave up after 3 attempts"))
                continue
            claims[j["key"]] = dict(pid=os.getpid(), wid=wid, host=host, t=now, attempts=att)
            json.dump(claims, open(cpath, "w"))
            return j
        return None
    finally:
        import fcntl
        fcntl.flock(lk, fcntl.LOCK_UN); lk.close()


INFRA = ("cannot create buffer", "ErrorInitializationFailed", "ErrorOutOfDeviceMemory", "ErrorOutOfHostMemory", "out of memory", "ErrorDeviceLost")


def unclaim(stage, key):
    """Give a job back to the queue (the render device failed, not the job)."""
    cpath = OUT / f"claims_{stage}.json"
    lk = SC._lock(cpath)
    try:
        claims = json.load(open(cpath)) if cpath.exists() else {}
        if claims.pop(key, None) is not None:
            json.dump(claims, open(cpath, "w"))
    finally:
        import fcntl
        fcntl.flock(lk, fcntl.LOCK_UN); lk.close()


def cmd_worker(a):
    import faulthandler
    import torch
    torch.set_num_threads(1)
    L.rt_sim.boot()
    args = M.load_args()
    env = M.make_env()
    wd = float(os.environ.get("MP_EPISODE_TIMEOUT", "900"))
    out = OUT / f"episodes_{a.stage}.jsonl"
    n, t0, frames, infra = 0, time.time(), 0, 0
    deadline = time.time() + float(os.environ.get("MP_WORKER_SECONDS", "1e9"))
    why = "queue empty"
    while True:
        if time.time() >= deadline:
            why = "time"; break
        if (OUT / "STOP").exists():                      # the controller's stop (the global frame target is reached) or a manual stop
            why = "STOP"; break
        job = claim(a.stage, a.wid)
        if job is None:
            break
        faulthandler.dump_traceback_later(wd, exit=True)
        try:
            r = run_episode(env, args, job)
        except Exception as e:  # noqa: BLE001
            faulthandler.cancel_dump_traceback_later()
            msg = repr(e)
            try:
                L.rt_sim.close(env)
            except Exception:  # noqa: BLE001
                pass
            if any(x in msg for x in INFRA):             # the card (someone else filled it), not the job: give the job back
                infra += 1
                unclaim(a.stage, job["key"])
                print(f"[w{a.wid}] render device error {infra}/3 on {job['key']}: {msg[:160]}", flush=True)
                if infra >= 3:
                    why = "render device errors"; break
                time.sleep(20)
                env = M.make_env()
                continue
            r = dict(key=job["key"], kind=job["kind"], seed=job["seed"], error=msg[:300], tb=traceback.format_exc()[-2000:])
            env = M.make_env()
        else:
            infra = 0
        faulthandler.cancel_dump_traceback_later()
        r.update(stage=a.stage, wid=a.wid, pid=os.getpid(), host=os.uname().nodename)
        SC.append_jsonl(out, r)
        n += 1; frames += int(r.get("n_steps", 0)) + 1
        print(f"[w{a.wid}] {n} {r['key']} {r.get('label', r['kind'])} steps={r.get('n_steps')} succ={r.get('success_end')} up={r.get('bottle_up_end')} "
              f"faults={r.get('faults')} wall={r.get('timing', {}).get('wall_s')} rate={n / (time.time() - t0) * 60:.2f}/min "
              f"{frames / (time.time() - t0):.1f} fr/s {('ERROR ' + r['error']) if 'error' in r else ''}", flush=True)
    print(f"[w{a.wid}] exit: {why}; {n} episodes, {frames} frames", flush=True)
    open(OUT / f"DONE_{a.stage}_w{a.wid}_{os.uname().nodename}", "w").write(f"{n} {why}\n")
    L.rt_sim.hard_exit(0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("--stage", required=True); p.add_argument("--n", required=True)
    w = sub.add_parser("worker"); w.add_argument("--stage", required=True); w.add_argument("--wid", type=int, required=True)
    a = ap.parse_args()
    return {"plan": cmd_plan, "worker": cmd_worker}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
