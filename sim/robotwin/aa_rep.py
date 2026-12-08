# === REFERENCE === the production bottle RL tree's rl/dice/aa_rep.py, copied VERBATIM 2026-11-13: the 7-d axis-angle action of the yaw10 bottle BC
# (bc10_yaw10_aa, 18/40 in physics). The ab task spec (sim/robotwin/specs/ab.json) carries that BC's action_rep block.
# Copied verbatim (2026-11-07) from outputs/diagnostics/bottle_axis_angle_20261106/code/aa_rep.py for the bottle RL on an axis-angle BC.
"""Axis-angle action representation for the adjust_bottle ee8 BC (2026-11-06; user: "我们只是改network预测的输出，其他部分都不改，
然后通过计算从axis angle转到quat输入道包括iws以及robotwin", then "先只比 BC，不上 RL").

The BC predicts ee7 = [x y z rx ry rz g] instead of ee8 = [x y z qw qx qy qz g]; everything downstream keeps receiving ee8.
Both live in the WM's normalised affine space (convert_meta.json affine_scale / affine_offset, x * scale + offset):
  x y z g    the same normalised values as in ee8 (dims 0-2 and 7)
  rx ry rz   r / HALF, r = rotation vector (radians) of q_ref^-1 * q, q = the raw (un-affined) wxyz quaternion, q_ref = the BC
             demos' chordal-mean orientation; HALF = 2 rad, so 1 normalised unit ~ 1 unit of the quaternion's vector part near q_ref,
             the sensitivity the quat dims have now (their affine scale is 1.00-1.07)
to_ee8 is exact for every r (exp map) and returns the unit quaternion on q_ref's side of the double cover (q . q_ref >= 0, the
demos' side); from_ee8 is its inverse wherever the rotation is < 180 deg from q_ref. Nothing is clipped here: the WM wrapper and the
RoboTwin driver clip and renormalise exactly as they do for a quat BC.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HALF = 2.0


def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def qconj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def qexp(r):
    """rotation vector (..., 3) -> unit quaternion (..., 4) wxyz."""
    th = np.linalg.norm(r, axis=-1, keepdims=True)
    k = np.where(th > 1e-9, np.sin(th / 2) / np.maximum(th, 1e-12), 0.5 - th ** 2 / 48)
    return np.concatenate([np.cos(th / 2), k * r], -1)


def qlog(q):
    """unit quaternion (..., 4) wxyz -> rotation vector (..., 3), using the w >= 0 representative (angle in [0, pi])."""
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    th = 2 * np.arctan2(s, q[..., :1])
    return np.where(s > 1e-9, th * v / np.maximum(s, 1e-12), 2 * v)


def chordal_mean(q):
    _, V = np.linalg.eigh(q.T @ q)
    m = V[:, -1]
    return m if m[0] >= 0 else -m


class AxisAngleRep:
    """ee7 <-> ee8 in normalised units. meta = the 'action_rep' block of the axis-angle dataset's convert_meta.json."""

    def __init__(self, meta: dict):
        assert meta["kind"] == "axis_angle", meta
        self.q_ref = np.asarray(meta["q_ref_wxyz"], np.float64)
        self.half = float(meta["half_range_rad"])
        self.scale = np.asarray(meta["ee8_affine_scale"], np.float64)
        self.offset = np.asarray(meta["ee8_affine_offset"], np.float64)

    @classmethod
    def load(cls, path) -> "AxisAngleRep":
        m = json.load(open(path))
        return cls(m["action_rep"] if "action_rep" in m else m)

    def to_ee8(self, a7):
        """(..., 7) normalised ee7 -> (..., 8) normalised ee8."""
        a7 = np.asarray(a7, np.float64)
        q = qmul(np.broadcast_to(self.q_ref, a7.shape[:-1] + (4,)), qexp(a7[..., 3:6] * self.half))
        q = np.where(np.sum(q * self.q_ref, -1, keepdims=True) < 0, -q, q)
        qn = q * self.scale[3:7] + self.offset[3:7]
        return np.concatenate([a7[..., 0:3], qn, a7[..., 6:7]], -1)

    def from_ee8(self, a8):
        """(..., 8) normalised ee8 -> (..., 7) normalised ee7 (the dataset conversion)."""
        a8 = np.asarray(a8, np.float64)
        q = (a8[..., 3:7] - self.offset[3:7]) / self.scale[3:7]
        q = q / np.linalg.norm(q, axis=-1, keepdims=True)
        r = qlog(qmul(np.broadcast_to(qconj(self.q_ref), q.shape), q))
        return np.concatenate([a8[..., 0:3], r / self.half, a8[..., 7:8]], -1)


def self_test(seed: int = 0) -> float:
    """Round trip on random rotations within 170 deg of a random q_ref; returns the max quaternion error."""
    rng = np.random.default_rng(seed)
    q_ref = rng.normal(size=4); q_ref /= np.linalg.norm(q_ref); q_ref *= np.sign(q_ref[0])
    rep = AxisAngleRep(dict(kind="axis_angle", q_ref_wxyz=q_ref.tolist(), half_range_rad=HALF,
                            ee8_affine_scale=[3.0, 4.0, 4.0, 1.0, 1.0, 1.04, 1.07, 2.0],
                            ee8_affine_offset=[0.3, 0.5, -4.4, 0.0, 0.0, -0.03, -0.04, -1.0]))
    ax = rng.normal(size=(1000, 3)); ax /= np.linalg.norm(ax, axis=1, keepdims=True)
    q = qmul(np.broadcast_to(q_ref, (1000, 4)), qexp(ax * rng.uniform(0, np.radians(170), (1000, 1))))
    a8 = np.concatenate([rng.uniform(-1, 1, (1000, 3)), q * rep.scale[3:7] + rep.offset[3:7], rng.uniform(-1, 1, (1000, 1))], 1)
    back = rep.to_ee8(rep.from_ee8(a8))
    return float(np.abs(back - a8).max())


if __name__ == "__main__":
    print(f"aa_rep self-test: max round-trip error {self_test():.2e}")
