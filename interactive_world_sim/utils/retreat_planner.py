"""Retreat motion type for the scripted MuJoCo collector: the grippers start IN CONTACT with the T and move away.

WHY (2026-09-08)
  The 10k play episodes (linear / rotating / random_contact / random_no_contact) all end at their push target; none of
  them contains "gripper on the T, then the gripper leaves". Measured on val: of 2,386 both-gripper contact frames not one
  is followed (within 4 WM steps) by both arms retreating >= 2 cm. This planner makes episodes whose second half is exactly the missing transition.

EPISODE (num_steps = 200 frames at 10 Hz), per arm:
  approach   spline  current -> [detour around the T if the straight line crosses its 13-cm disc] -> standoff point
                     10 cm outside the contact point along the edge's outward normal -> the contact point. Its length in
                     frames is set from the path length (3.3 mm/frame, the PID's speed limit is 4 mm/frame), 30..100.
  dwell      CLOSED LOOP (RetreatController, driven by the collector every frame). It STARTS when the fingertip has
             caught up with the contact target (< 1.5 cm behind it) or 40 frames after the planned approach at the
             latest, and lasts 30 frames (15-30 more for the later arm of a staggered pair); the actual window is
             written back into the plan meta (`dwell`) and is what the success gate checks:
               no contact yet  -> when the fingertip is < 1.5 cm from its target, advance the whole remaining path
                                  2.5 mm into the T along the normal; otherwise wait
               first contact   -> pull the target back to where the fingertip IS (no more pushing), remember `touched`
               touched, lost   -> nudge 1 mm inward again (a compliant touch-keeping servo, 2 cm total budget so a
                                  holding arm never turns into a push)
             so the dwell ends in a REAL, minimal-pressure contact -- never a shove, never a deep squeeze.
  retreat    re-planned at the dwell's last frame from the LIVE state: outward normal of the T edge nearest the arm's
             current fingertip (replaced by the centre->fingertip direction when the two disagree by > 60 deg, so the
             retreat always points away from the T), rotated by +-30 deg jitter, 6-15 cm, straight (70%) or gently
             curved (30%), clipped to the workspace box; at least 60 frames long. (A retreat direction computed at planning time would be wrong whenever the T was nudged
             during the approach.)
  Contact points must FACE the arm (outward normal . (arm - point) > 0) and lie >= 3 cm from every T corner (the
  gripper is ~5 cm wide: a finger past a corner hooks the edge and tips the T); the
  approach path gets a detour waypoint when the straight line to the standoff passes within 13 cm of the T centre, so
  arms never plough through the T.

CONTACT FAMILIES (which grippers touch where) and their draw weights:
  sandwich     0.35  both arms on OPPOSITE sides of the T (left+right sides, or top+bottom)
  diagonal     0.25  the rotating-type corner pair (TGeometryAnalyzer.get_rotation_waypoints' grip points)
  random_pair  0.20  two random edge points (random_contact-type)
  single       0.20  one arm touches a random edge point; the other never touches: it holds still if it is already
                     >= 14 cm from the T centre, otherwise it wanders to a target whose straight path stays >= 14 cm away
RETREAT PATTERNS for the two-arm families:
  both 0.60 (retreat together), one_holds 0.25 (one retreats, the other keeps holding), staggered 0.15 (second arm 15-30
  frames later)

SUCCESS (evaluate_retreat_success): T flat throughout, actions inside the arm boxes (actions_in_range), and -- from the
  per-frame MuJoCo contact flags the collector records -- every retreating/holding arm touched the T during its dwell
  (>= 3 contact frames) and every retreating arm is out of contact for the last 15 frames; a "free" arm never touched.

All randomness goes through numpy's global RNG (np.random), like the rest of the planner, so --seed reproduces a run.
"""
from __future__ import annotations

import functools
from typing import Dict, List, Optional

import numpy as np

from interactive_world_sim.utils.motion_planner import (
    CollisionChecker,
    TGeometryAnalyzer,
    WorkspaceConstraints,
    actions_in_range,
)
from interactive_world_sim.utils.trajectory_primitives import (
    CurvePrimitive,
    LinearPrimitive,
    TrajectoryConfig,
)

FAMILIES = {"sandwich": 0.35, "diagonal": 0.25, "random_pair": 0.20, "single": 0.20}
PATTERNS = {"both": 0.60, "one_holds": 0.25, "staggered": 0.15}
ARMS = ("L", "R")
T_CLEAR = 0.13      # m: the T's circumscribed radius (~11 cm) + a margin; approach paths inside this disc get a detour
FREE_CLEAR = 0.14   # m: the non-touching arm keeps its fingertip at least this far from the T centre
ADVANCE = 0.0025    # m per frame: closed-loop approach step during the dwell (only when the arm has caught up)
NUDGE = 0.001       # m per frame: re-approach step after a touch was lost
NUDGE_MAX = 0.02    # m: total re-approach budget per arm -- beyond it the arm just holds (never chases a sliding T)
CATCHUP = 0.015     # m: the fingertip must be this close to its commanded target before the target advances
STANDOFF = 0.10     # m: approach point distance outside the contact point along the normal
CORNER_CLEAR = 0.03   # m: contact points closer than this to a T corner are rejected (gripper half-width ~2.5 cm)
FRAME_MM = 0.003    # m per frame assumed when sizing the approach phase (PID vel_lim is 0.004)
DWELL = 30          # frames of closed-loop dwell, counted from the frame the arm caught up with its target
GRACE = 40          # frames after the planned approach by which the dwell starts anyway
RETREAT_MIN = 60    # frames reserved for the retreat
NUM_STEPS = 200
KYPTS_ORDER = [                      # the same edge order TGeometryAnalyzer._compute_contact_regions walks
    "top_left", "top_right", "top_bar_bottom_side_right", "stem_top_right",
    "stem_bottom_right", "stem_bottom_left", "stem_top_left", "top_bar_bottom_side_left",
]


def _weighted(d: Dict[str, float]) -> str:
    keys = list(d); p = np.array([d[k] for k in keys], float); return keys[int(np.random.choice(len(keys), p=p / p.sum()))]


def _rot(v: np.ndarray, theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta); return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _edges(t: TGeometryAnalyzer) -> List[tuple]:
    """(a, b, outward unit normal) for the 8 T edges, in world xy."""
    out = []; centre = t.t_info.center
    for i in range(len(KYPTS_ORDER)):
        a = t.key_points[KYPTS_ORDER[i - 1]]; b = t.key_points[KYPTS_ORDER[i]]
        e = b - a; n = np.array([e[1], -e[0]]); n /= (np.linalg.norm(n) + 1e-9)
        if np.dot(n, (a + b) / 2 - centre) < 0: n = -n
        out.append((a, b, n))
    return out


def outward_normal(t: TGeometryAnalyzer, p: np.ndarray) -> np.ndarray:
    """Outward normal of the T edge nearest to point p (falls back to the centre->p direction)."""
    best, bn = np.inf, None
    for a, b, n in _edges(t):
        e = b - a; s = float(np.clip(np.dot(p - a, e) / (np.dot(e, e) + 1e-12), 0.0, 1.0)); d = np.linalg.norm(p - (a + s * e))
        if d < best: best, bn = d, n
    if bn is None or best > 0.03:
        v = p - t.t_info.center; return v / (np.linalg.norm(v) + 1e-9)
    return bn


# ---------------------------------------------------------------------------------------------- contact families
def _pick(pts: np.ndarray, t: Optional[TGeometryAnalyzer] = None) -> Optional[np.ndarray]:
    """a random contact point, >= CORNER_CLEAR from every T corner when the analyzer is given"""
    if len(pts) == 0: return None
    if t is not None:
        corners = np.array([t.key_points[k] for k in KYPTS_ORDER])
        ok = np.linalg.norm(pts[:, None, :] - corners[None], axis=2).min(1) >= CORNER_CLEAR
        if ok.any(): pts = pts[ok]
    return pts[int(np.random.randint(len(pts)))].copy()


def _assign_by_x(p1: np.ndarray, p2: np.ndarray) -> Dict[str, np.ndarray]:
    return {"L": p1, "R": p2} if p1[0] <= p2[0] else {"L": p2, "R": p1}


def _faces(t: TGeometryAnalyzer, p: np.ndarray, arm_xy: np.ndarray) -> bool:
    """the contact point's outward normal points toward where the arm currently is (no going around the T)"""
    return float(np.dot(outward_normal(t, p), arm_xy - p)) > 0.0


def sample_contacts(t: TGeometryAnalyzer, checker: CollisionChecker, family: str,
                    current_pos: np.ndarray) -> Optional[Dict[str, Optional[np.ndarray]]]:
    """Contact point per arm (None = that arm never touches). None = this family is infeasible for this T pose.
    `current_pos` = (Lx, Ly, Rx, Ry) fingertip-frame arm positions; every contact must face its arm."""
    cur = {"L": np.asarray(current_pos[:2], float), "R": np.asarray(current_pos[2:], float)}
    for _ in range(20):
        if family == "sandwich":
            if np.random.rand() < 0.5:
                pl, pr = _pick(t.select_contact_point("left"), t), _pick(t.select_contact_point("right"), t)
                c = None if pl is None or pr is None else {"L": pl, "R": pr}
            else:
                pu, pd = _pick(t.select_contact_point("up"), t), _pick(t.select_contact_point("down"), t)
                c = None if pu is None or pd is None else _assign_by_x(pu, pd)
        elif family == "diagonal":
            wp = t.get_rotation_waypoints("clockwise" if np.random.rand() < 0.5 else "counterclockwise")
            c = {"L": np.asarray(wp["left"][1], float).copy(), "R": np.asarray(wp["right"][1], float).copy()}
        elif family == "random_pair":
            p1, p2 = _pick(t.contact_points, t), _pick(t.contact_points, t); c = None if p1 is None or p2 is None else _assign_by_x(p1, p2)
        elif family == "single":
            p = _pick(t.contact_points, t)
            if p is None: return None
            arm = "L" if p[0] < t.t_info.center[0] else "R"
            if abs(p[0] - t.t_info.center[0]) < 0.01: arm = "L" if np.random.rand() < 0.5 else "R"
            if not _faces(t, p, cur[arm]): continue
            return {arm: p, ("R" if arm == "L" else "L"): None}
        else:
            raise ValueError(family)
        if c is None: continue
        if checker.check_arm_collision(c["L"], c["R"]): continue           # the two grippers would overlap
        if not all(_faces(t, c[a], cur[a]) for a in ARMS): continue        # an arm would have to go around the T
        if all(checker.check_workspace_bounds(c[a]) for a in ARMS): return c
    return None


# ---------------------------------------------------------------------------------------------- per-arm trajectories
def _detour(centre: np.ndarray, a: np.ndarray, b: np.ndarray) -> Optional[np.ndarray]:
    """A waypoint that routes the segment a -> b around the T if it passes within T_CLEAR of the T centre."""
    e = b - a; s_ = float(np.clip(np.dot(centre - a, e) / (np.dot(e, e) + 1e-12), 0.0, 1.0))
    if np.linalg.norm(a + s_ * e - centre) >= T_CLEAR: return None
    ua = (a - centre) / (np.linalg.norm(a - centre) + 1e-9); ub = (b - centre) / (np.linalg.norm(b - centre) + 1e-9)
    bis = ua + ub
    if np.linalg.norm(bis) < 0.3: bis = np.array([-ua[1], ua[0]]) * (1.0 if np.random.rand() < 0.5 else -1.0)
    return centre + bis / np.linalg.norm(bis) * (T_CLEAR + 0.04)


def approach_frames(path_pts: List[np.ndarray]) -> int:
    L = float(sum(np.linalg.norm(path_pts[i + 1] - path_pts[i]) for i in range(len(path_pts) - 1)))
    return int(np.clip(round(L / FRAME_MM) + 10, 30, 100))


def arm_trajectory(current: np.ndarray, contact: np.ndarray, n_out: np.ndarray, num_steps: int, retreat: bool,
                   constraints: WorkspaceConstraints, cfg: TrajectoryConfig, x_off: float, centre: np.ndarray,
                   extra_dwell: int = 0) -> tuple:
    """(N,2) commanded EE-link points for one arm + its meta. `x_off` = the fingertip offset for this arm (-0.08 left,
    +0.08 right): every geometric point is a fingertip/contact location, the commanded EE link sits x_off from it.
    The part after the approach is a placeholder hold at the contact: RetreatController drives the dwell and the retreat."""
    off = np.array([x_off, 0.0]); cur_tip = current - off
    standoff = contact + n_out * STANDOFF
    way = [cur_tip, standoff, contact]
    det = _detour(centre, cur_tip, standoff)
    if det is not None: way = [cur_tip, det, standoff, contact]
    n1 = approach_frames(way); n1 = min(n1, num_steps - DWELL - extra_dwell - RETREAT_MIN - GRACE)
    profile = str(np.random.choice(["constant", "bell", "variable"]))         # used by the retreat; the approach is constant
    seg1 = CurvePrimitive([w + off for w in way], cfg).generate(n1 / 10.0, n1, "constant")
    seg23 = np.tile(contact + off, (num_steps - n1, 1)) + np.random.normal(0, cfg.noise_std, (num_steps - n1, 2))
    meta = dict(role="retreat" if retreat else "hold", contact=contact.round(4).tolist(), normal=n_out.round(3).tolist(),
                retreat_cm=round(float(np.random.uniform(0.06, 0.15)) * 100, 1), curved=bool(np.random.rand() < 0.3),
                jitter_deg=round(float(np.degrees(np.random.uniform(-np.pi / 6, np.pi / 6))), 1),
                dwell=None, dwell_len=DWELL + extra_dwell, approach_frames=n1, profile=profile, detour=det is not None)
    return np.concatenate([seg1, seg23], 0), meta


def _path_clear(centre: np.ndarray, a: np.ndarray, b: np.ndarray, clear: float) -> bool:
    pts = a[None] + np.linspace(0, 1, 25)[:, None] * (b - a)[None]
    return bool((np.linalg.norm(pts - centre, axis=1) >= clear).all())


def free_arm_trajectory(current: np.ndarray, t: TGeometryAnalyzer, checker: CollisionChecker, num_steps: int,
                        constraints: WorkspaceConstraints, cfg: TrajectoryConfig, x_off: float) -> tuple:
    """The non-touching arm of the `single` family: hold still if already clear of the T, else a straight wander whose
    whole path (fingertip) stays >= FREE_CLEAR from the T centre."""
    off = np.array([x_off, 0.0]); centre = t.t_info.center; cur_tip = current - off
    if np.linalg.norm(cur_tip - centre) >= FREE_CLEAR and np.random.rand() < 0.5:
        return np.tile(current, (num_steps, 1)) + np.random.normal(0, cfg.noise_std, (num_steps, 2)), dict(role="free", mode="hold")
    for _ in range(40):
        tgt = np.array([np.random.uniform(constraints.x_min, constraints.x_max), np.random.uniform(constraints.y_min, constraints.y_max)])
        if checker.check_workspace_bounds(tgt) and _path_clear(centre, cur_tip, tgt, FREE_CLEAR):
            return LinearPrimitive(current, tgt + off, cfg).generate(num_steps / 10.0, num_steps, "variable"), dict(role="free", mode="wander")
    return np.tile(current, (num_steps, 1)) + np.random.normal(0, cfg.noise_std, (num_steps, 2)), dict(role="free", mode="hold")


# ---------------------------------------------------------------------------------------------- episode
def plan_retreat_episode(t: TGeometryAnalyzer, checker: CollisionChecker, current_pos: np.ndarray, num_steps: int,
                         constraints: WorkspaceConstraints, cfg: TrajectoryConfig, fingertip_offset: float) -> tuple:
    """-> (trajectory (num_steps, 4) [Lx, Ly, Rx, Ry] commanded EE-link xy, success_fn, meta); (None, None, None) if
    no family is feasible for this T pose (the collector then resets and re-plans, as for the other types)."""
    family = _weighted(FAMILIES)
    contacts = sample_contacts(t, checker, family, current_pos)
    if contacts is None:
        family = "random_pair"; contacts = sample_contacts(t, checker, family, current_pos)
        if contacts is None: return None, None, None
    two_arm = all(contacts[a] is not None for a in ARMS)
    pattern = _weighted(PATTERNS) if two_arm else "single"
    holder = ("L" if np.random.rand() < 0.5 else "R") if pattern == "one_holds" else None
    later = ("L" if np.random.rand() < 0.5 else "R") if pattern == "staggered" else None
    traj = np.zeros((num_steps, 4)); meta = dict(family=family, pattern=pattern, arms={})
    for i, a in enumerate(ARMS):
        cur = np.asarray(current_pos[2 * i:2 * i + 2], float); x_off = -fingertip_offset if a == "L" else fingertip_offset
        if contacts[a] is None:
            seg, m = free_arm_trajectory(cur, t, checker, num_steps, constraints, cfg, x_off)
        else:
            extra = int(np.random.randint(15, 31)) if a == later else 0
            seg, m = arm_trajectory(cur, contacts[a], outward_normal(t, contacts[a]), num_steps, retreat=(a != holder), constraints=constraints, cfg=cfg, x_off=x_off, centre=t.t_info.center, extra_dwell=extra)
        traj[:, 2 * i:2 * i + 2] = seg; meta["arms"][a] = m
    traj += np.random.normal(0, 0.001, traj.shape)                      # the same tiny desync noise BimanualCoordination adds
    meta["controller"] = RetreatController(traj, meta, fingertip_offset, constraints, cfg)
    return traj, functools.partial(evaluate_retreat_success, meta=meta), meta


class RetreatController:
    """Per-frame closed loop for the retreat type; the collector calls step() every frame BEFORE reading the target.
    Mutates the planned trajectory in place: (1) during an arm's dwell, while MuJoCo reports no contact for it, shifts
    its whole remaining path 2 mm/frame into the T along the planned normal; (2) at the dwell's last frame, replaces the
    retreating arm's remaining path with a fresh retreat computed from the LIVE T pose and the LIVE fingertip."""

    def __init__(self, traj: np.ndarray, meta: dict, fingertip_offset: float, constraints: WorkspaceConstraints, cfg: TrajectoryConfig):
        self.traj, self.meta, self.cfg, self.constraints = traj, meta, cfg, constraints
        self.off = {"L": np.array([-fingertip_offset, 0.0]), "R": np.array([fingertip_offset, 0.0])}
        self.touched = {a: False for a in ARMS}; self.advanced_m = {a: 0.0 for a in ARMS}; self.replanned = {a: False for a in ARMS}
        self.nudged_m = {a: 0.0 for a in ARMS}

    def step(self, t: int, contact_now: np.ndarray, ee_now: np.ndarray, t_info_now) -> None:
        N = len(self.traj)
        for i, a in enumerate(ARMS):
            m = self.meta["arms"][a]
            if m["role"] == "free": continue
            n = np.asarray(m["normal"], float); sl = slice(2 * i, 2 * i + 2)
            ee = np.asarray(ee_now[sl], float); touching = contact_now[i] > 0
            if m["dwell"] is None:                                      # waiting for the arm to arrive at the contact target
                caught = np.linalg.norm(self.traj[t, sl] - ee) < CATCHUP
                if t >= m["approach_frames"] and (caught or t >= m["approach_frames"] + GRACE):
                    m["dwell"] = [int(t), int(min(t + m["dwell_len"], N - RETREAT_MIN))]
                else:
                    continue
            s, e = m["dwell"]
            hold_on = s <= t < e or (m["role"] == "hold" and t >= s)  # the holder keeps its touch-servo to the end
            if hold_on:
                if touching and not self.touched[a]:                    # first touch: stop where the fingertip is
                    self.touched[a] = True; self.traj[t:, sl] = ee + np.random.normal(0, self.cfg.noise_std, (N - t, 2))
                    m["first_contact_frame"] = int(t)
                elif not touching and not self.touched[a]:              # closing in, only once the arm has caught up
                    if np.linalg.norm(self.traj[t, sl] - ee) < CATCHUP:
                        self.traj[t:, sl] -= n * ADVANCE; self.advanced_m[a] += ADVANCE
                elif not touching and self.touched[a] and self.nudged_m[a] < NUDGE_MAX:   # touch lost: nudge back in
                    self.traj[t:, sl] -= n * NUDGE; self.nudged_m[a] += NUDGE
            if t == e - 1 and m["role"] == "retreat" and not self.replanned[a]:
                ta = TGeometryAnalyzer(t_info_now); tip = ee - self.off[a]; centre = np.asarray(t_info_now.center, float)
                radial = tip - centre; radial /= (np.linalg.norm(radial) + 1e-9)
                n_live = outward_normal(ta, tip)
                if float(np.dot(n_live, radial)) < 0.5: n_live = radial   # the nearest-edge normal is unreliable at corners
                r_dir = _rot(n_live, np.radians(m["jitter_deg"])); r_len = m["retreat_cm"] / 100.0
                tgt = tip + r_dir * r_len
                tgt = np.array([np.clip(tgt[0], self.constraints.x_min, self.constraints.x_max), np.clip(tgt[1], self.constraints.y_min, self.constraints.y_max)])
                n3 = N - e; start = ee.copy()                               # retreat starts from where the arm IS
                if m["curved"]:
                    mid = tip + r_dir * r_len * 0.5 + _rot(r_dir, np.pi / 2) * np.random.uniform(-0.03, 0.03)
                    seg = CurvePrimitive([start, mid + self.off[a], tgt + self.off[a]], self.cfg).generate(n3 / 10.0, n3, m["profile"])
                else:
                    seg = LinearPrimitive(start, tgt + self.off[a], self.cfg).generate(n3 / 10.0, n3, m["profile"])
                self.traj[e:, sl] = seg; self.replanned[a] = True
                m["retreat_dir_live"] = r_dir.round(3).tolist(); m["tip_at_dwell_end"] = tip.round(4).tolist()
                m["t_centre_at_dwell_end"] = centre.round(4).tolist(); m["advanced_cm"] = round(self.advanced_m[a] * 100, 2); m["nudged_cm"] = round(self.nudged_m[a] * 100, 2)
            if t == e - 1 and m["role"] == "hold": m["advanced_cm"] = round(self.advanced_m[a] * 100, 2)
            if t == N - 1 and m["role"] == "hold": m["nudged_cm"] = round(self.nudged_m[a] * 100, 2)


def _flat(pose: np.ndarray) -> bool:
    return float(np.dot(pose[:3, 2], np.array([0, 0, 1]))) > 0.95


def evaluate_retreat_success(initial_pose: np.ndarray, final_pose: np.ndarray, actions: np.ndarray,
                             meta: dict, contact: Optional[np.ndarray] = None, tail: int = 15) -> bool:
    """T flat at both ends, actions in range, and the recorded contact flags (T,2 int: left, right gripper contacts
    with the T) match the plan: touched during the dwell, retreating arms free of contact at the end, free arms never."""
    ok = _flat(initial_pose) and _flat(final_pose) and actions_in_range(actions)
    if not ok or contact is None:
        return ok
    c = np.asarray(contact); ok = True
    for i, a in enumerate(ARMS):
        m = meta["arms"][a]; col = c[:, i] > 0
        if m["role"] == "free":
            ok &= not col.any()
        elif m["dwell"] is None:                                     # the arm never reached its contact target
            ok = False
        else:
            s, e = m["dwell"]; ok &= int(col[s:e].sum()) >= 3
            if m["role"] == "retreat": ok &= not col[-tail:].any()
    return bool(ok)
