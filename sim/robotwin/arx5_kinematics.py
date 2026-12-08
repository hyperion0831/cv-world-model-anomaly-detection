# === REFERENCE === outputs/diagnostics/robotwin_sim_eval_20260917/code/arx5_kinematics.py (md5 bc22a295, identical to robo01
# bottle_yaw10_rl_20261108/simeval/eval17/arx5_kinematics.py), copied 2026-11-13 for branch simulator_rl. Every deviation from the
# source is marked CHANGED (2026-11-13); `diff` the two files to review.
"""Minimal kinematics for the aloha-agilex (ARX5) arms, straight from the URDF.

Why hand-rolled: the teleop only needs one thing -- turn a small Cartesian jog of
the end effector into a joint-target delta for a 6-DOF serial chain. That is a
forward kinematics pass plus a damped least-squares step on a square Jacobian, a
few dozen lines. The robotics ``pinocchio`` in the iws env is an unrelated package
of the same name, and the RoboTwin planner stack (mplib / curobo / sapien) is not
installed locally and is not needed for jogging from a known configuration.

Frames
------
* FK is computed in the robot's *base* (``footprint``) frame from the URDF chain.
* ``robot_pose`` in the embodiment config places that base in the world; the
  recorded ``ee_poses`` are world-frame, quaternion stored (w, x, y, z) -- both
  verified numerically against the simulator's own recordings (see
  ``verify_fk`` below, run as ``python -m collect.arx5_kinematics``).

Joint layout of the world-model action (14-d):
    [qL1..qL6, gripL, qR1..qR6, gripR]      gripper 1 = open, 0 = closed
"""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # CHANGED (2026-11-13): sim/robotwin/ -> repo root
# CHANGED (2026-11-13): the URDF of the RoboTwin install (ROBOTWIN_ROOT; md5 f977e7fd, identical to the old data/robotwin_assets copy)
URDF_DEFAULT = os.path.join(os.environ.get("ROBOTWIN_ROOT", "/mnt/slow/robotwin_local/RoboTwin"),
                            "assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf")

ARM_PREFIX = {"left": "fl", "right": "fr"}
ACTION_SLICE = {"left": slice(0, 6), "right": slice(7, 13)}
GRIP_INDEX = {"left": 6, "right": 13}

# aloha_agilex config.yml: robot_pose = [x, y, z, qw, qx, qy, qz]
ROBOT_POSE = np.array([0.0, -0.65, 0.0, 0.707, 0.0, 0.0, 0.707], np.float64)


# ----------------------------------------------------------------------------
# small SO(3)/SE(3) helpers -- numpy only
# ----------------------------------------------------------------------------
def rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: R = Rz(y) @ Ry(p) @ Rx(r)."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def axis_angle_to_mat(axis: np.ndarray, th: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def quat_wxyz_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def se3(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def pose7_to_mat(pose: np.ndarray) -> np.ndarray:
    """[x y z qw qx qy qz] -> 4x4 (the RoboTwin / SAPIEN convention)."""
    return se3(quat_wxyz_to_mat(np.asarray(pose[3:7], float)), np.asarray(pose[:3], float))


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def log_so3(R: np.ndarray) -> np.ndarray:
    """rotation vector of R (axis * angle)."""
    c = (np.trace(R) - 1) / 2
    th = math.acos(max(-1.0, min(1.0, c)))
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(th))
    return w * th


# ----------------------------------------------------------------------------
# URDF chain
# ----------------------------------------------------------------------------
@dataclass
class _Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray        # 4x4
    axis: np.ndarray | None   # 3, for revolute/prismatic


class ArmChain:
    """Serial chain from the URDF root link to ``<prefix>_link6`` (the EE link the
    embodiment config names in ``move_group``)."""

    def __init__(self, side: str, urdf_path: str = URDF_DEFAULT):
        assert side in ARM_PREFIX
        self.side = side
        prefix = ARM_PREFIX[side]
        root = ET.parse(urdf_path).getroot()
        joints: dict[str, _Joint] = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
            rpy = np.array([float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()])
            a = j.find("axis")
            axis = np.array([float(v) for v in a.get("xyz").split()]) if a is not None else None
            joints[j.get("name")] = _Joint(
                j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"),
                se3(rpy_to_mat(*rpy), xyz), axis)
        by_child = {jt.child: jt for jt in joints.values()}
        # walk up from the EE link to the root
        link, chain = f"{prefix}_link6", []
        while link in by_child:
            chain.append(by_child[link])
            link = by_child[link].parent
        self.root_link = link
        self.chain = chain[::-1]
        self.actuated = [jt for jt in self.chain if jt.type in ("revolute", "continuous", "prismatic")]
        assert len(self.actuated) == 6, [jt.name for jt in self.actuated]
        self.joint_names = [jt.name for jt in self.actuated]

    # -- forward kinematics, base frame ---------------------------------------
    def fk_base(self, q: np.ndarray) -> np.ndarray:
        T = np.eye(4)
        k = 0
        for jt in self.chain:
            T = T @ jt.origin
            if jt.type in ("revolute", "continuous"):
                T = T @ se3(axis_angle_to_mat(jt.axis, float(q[k])), np.zeros(3))
                k += 1
            elif jt.type == "prismatic":
                T = T @ se3(np.eye(3), jt.axis * float(q[k]))
                k += 1
        return T

    # -- world frame ---------------------------------------------------------
    @staticmethod
    def base_in_world() -> np.ndarray:
        return pose7_to_mat(ROBOT_POSE)

    def fk_world(self, q: np.ndarray) -> np.ndarray:
        return self.base_in_world() @ self.fk_base(q)

    def jacobian_world(self, q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        """6x6 geometric Jacobian in the world frame by central differences:
        rows = [dp (3), dtheta (3, rotation vector of R_new R_old^T)]."""
        T0 = self.fk_world(q)
        J = np.zeros((6, 6))
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = eps
            Tp, Tm = self.fk_world(q + dq), self.fk_world(q - dq)
            J[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * eps)
            J[3:, i] = log_so3(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * eps)
        return J

    # -- jog: Cartesian delta -> joint delta ---------------------------------
    def jog(self, q: np.ndarray, dpos_world: np.ndarray, drot_world: np.ndarray,
            damping: float = 0.02, iters: int = 3) -> np.ndarray:
        """Return q' such that the EE moves by ``dpos_world`` (m) and rotates by
        ``drot_world`` (rotation vector, rad, world axes). Damped least squares,
        re-linearised a few times; the deltas here are one keypress, far inside
        the linear regime."""
        q = np.array(q, float)
        T_goal = se3(axis_angle_to_mat(drot_world, np.linalg.norm(drot_world)) @ self.fk_world(q)[:3, :3]
                     if np.linalg.norm(drot_world) > 1e-9 else self.fk_world(q)[:3, :3],
                     self.fk_world(q)[:3, 3] + dpos_world)
        for _ in range(iters):
            T = self.fk_world(q)
            err = np.concatenate([T_goal[:3, 3] - T[:3, 3], log_so3(T_goal[:3, :3] @ T[:3, :3].T)])
            if np.linalg.norm(err[:3]) < 1e-5 and np.linalg.norm(err[3:]) < 1e-4:
                break
            J = self.jacobian_world(q)
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), err)
            q = q + dq
        return q


# ----------------------------------------------------------------------------
# camera
# ----------------------------------------------------------------------------
class HeadCamera:
    """Projection with the head camera's recorded intrinsics / extrinsics.

    ``extrinsics`` as stored by RoboTwin is the camera pose *in the world*
    (camera-to-world, SAPIEN ``get_model_matrix``) in the OpenGL convention:
    +x right, +y up, camera looks along its own -z. Read off the recorded matrix
    itself: the camera sits at (-0.03, -0.45, 1.35) and its third column is
    (0, -0.6, 0.8), i.e. minus the direction from the camera to the table centre.
    Verified by projecting FK end-effector positions onto real frames
    (``verify_fk``)."""

    # OpenGL camera axes (x right, y up, -z fwd) -> OpenCV (x right, y down, z fwd)
    _GL_TO_CV = np.diag([1.0, -1.0, -1.0])

    def __init__(self, K: np.ndarray, E: np.ndarray, shape_hw: tuple[int, int]):
        self.K = np.asarray(K, float)
        self.E = np.asarray(E, float)
        self.h, self.w = int(shape_hw[0]), int(shape_hw[1])
        cam2world_gl = self.E
        self.world2cv = se3(self._GL_TO_CV, np.zeros(3)) @ np.linalg.inv(cam2world_gl)

    def project(self, p_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.atleast_2d(p_world)
        pc = (self.world2cv[:3, :3] @ p.T).T + self.world2cv[:3, 3]
        uv = (self.K @ pc.T).T
        return uv[:, :2] / uv[:, 2:3], pc[:, 2]

    # screen-aligned table frame for the jog keys: right = camera x (world),
    # forward = camera viewing direction flattened onto the table, up = world z
    def screen_axes_world(self) -> np.ndarray:
        cv2world = np.linalg.inv(self.world2cv)[:3, :3]
        right = cv2world @ np.array([1.0, 0, 0])
        fwd = cv2world @ np.array([0, 0, 1.0])
        fwd[2] = 0.0
        fwd /= np.linalg.norm(fwd)
        right[2] = 0.0
        right /= np.linalg.norm(right)
        return np.stack([right, fwd, np.array([0, 0, 1.0])])   # rows: right, fwd, up


# ----------------------------------------------------------------------------
# verification against the simulator's own recordings
# ----------------------------------------------------------------------------
def verify_fk(pairs_json: str | None = None, frames_npy: str | None = None, out_png: str | None = None) -> bool:
    import json
    pairs_json = pairs_json or os.path.join(REPO, "data", "robotwin_assets", "fk_pairs.json")
    d = json.load(open(pairs_json))
    ok = True
    for side in ("left", "right"):
        arm = ArmChain(side)
        q = np.array(d[f"{side}_q"])
        ee = np.array(d[f"{side}_ee"])
        pos_err, rot_err = [], []
        for qi, ei in zip(q, ee):
            T = arm.fk_world(qi)
            pos_err.append(np.linalg.norm(T[:3, 3] - ei[:3]) * 1000)
            rot_err.append(rot_angle_deg(T[:3, :3], quat_wxyz_to_mat(ei[3:])))
        pos_err, rot_err = np.array(pos_err), np.array(rot_err)
        print(f"[{side}] FK vs recorded ee_poses over {len(q)} samples: "
              f"pos err mean {pos_err.mean():.2f} mm / max {pos_err.max():.2f} mm | "
              f"rot err mean {rot_err.mean():.2f} deg / max {rot_err.max():.2f} deg")
        # the right arm at rest agrees to 0.00 mm; the moving arm carries up to
        # ~4.5 mm of recording-side residual (commanded q vs planner target pose,
        # |state q - action q| reaches 0.04 rad), so the gate is 6 mm / 1 deg
        ok &= pos_err.max() < 6.0 and rot_err.max() < 1.0
    # jog round-trip: ask for a 15 mm step, check the FK delivers it
    arm = ArmChain("left")
    q0 = np.array(d["left_q"][10])
    for k, dp in enumerate(np.eye(3) * 0.015):
        q1 = arm.jog(q0, dp, np.zeros(3))
        got = arm.fk_world(q1)[:3, 3] - arm.fk_world(q0)[:3, 3]
        print(f"  jog +15mm axis {k}: delivered {np.round(got * 1000, 2)} mm, |dq|max {np.abs(q1 - q0).max():.3f} rad")
        ok &= np.linalg.norm(got - dp) < 1e-3
    q1 = arm.jog(q0, np.zeros(3), np.array([0, 0, math.radians(5)]))
    print(f"  jog +5deg yaw: delivered {rot_angle_deg(arm.fk_world(q0)[:3, :3], arm.fk_world(q1)[:3, :3]):.2f} deg")
    # projection sanity: draw the FK end effectors on real frames
    if frames_npy and out_png:
        import cv2
        fr = np.load(frames_npy)
        cam = HeadCamera(d["K"], d["E"], (d["shape"][0], d["shape"][1]))
        tiles = []
        for i in (0, 5, 10, 15, 20):
            img = cv2.cvtColor(fr[i].copy(), cv2.COLOR_RGB2BGR)
            for side, col in (("left", (0, 0, 255)), ("right", (255, 0, 0))):
                p = ArmChain(side).fk_world(np.array(d[f"{side}_q"][i]))[:3, 3]
                (uv,), (z,) = cam.project(p)
                if z > 0:
                    cv2.circle(img, (int(round(uv[0])), int(round(uv[1]))), 5, col, 2)
            tiles.append(img)
        cv2.imwrite(out_png, np.hstack(tiles))
        print("  wrote", out_png)
    print("FK VERIFIED" if ok else "FK MISMATCH")
    return ok


if __name__ == "__main__":
    import sys
    verify_fk(frames_npy=os.path.join(REPO, "data", "robotwin_assets", "fk_frames.npy"),
              out_png=sys.argv[1] if len(sys.argv) > 1 else "/tmp/fk_check.png")
