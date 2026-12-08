"""Task assets shared by the MuJoCo and WM stacks, reduced to two json files.

The WM checkpoint is multi-GB and pulls in lightning, the denoiser and the decoder. Nothing
here rolls it. Three things were still coming from it, and all three are small:

  action normalizer   8 floats (per-dim scale + offset)
  image diagonal      one constant
  reward              ~15 lines of arithmetic

So they are extracted once (``python -m env.pusht_assets extract ...``) and loaded from
json thereafter. That is what lets MuJoCo-side consumers (rl/dice/wrapper.py) stay WM-free
rather than WM-idle.

The reward is a TRANSCRIPTION of ``env/pusht_wm_env.py:compute_reward``, not a
reimplementation — same formula, same NaN handling, same failure clamp, same
``reward_ang_weight`` hook. ``check_reward_parity`` re-derives it against that method and is
the reason the transcription is allowed to exist.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

RESOLUTION = 128
IMAGE_DIAGONAL = float(math.sqrt(RESOLUTION ** 2 + RESOLUTION ** 2))   # 181.019...


# ── action normalizer ────────────────────────────────────────────────────


@dataclass(frozen=True)
class ActionNormalizer:
    """``normalize(x) = x * scale + offset`` — the checkpoint's own affine.

    Verified against the stored input stats: ``normalize(min) = -1``, ``normalize(max) = +1``
    per dimension. The action cube ``[-1, 1]^4`` is therefore exactly the demo action
    range, which is why the delta box's units mean anything.
    """

    scale: tuple[float, ...]
    offset: tuple[float, ...]
    source_ckpt: str = ""

    def _arr(self) -> tuple[np.ndarray, np.ndarray]:
        return (np.asarray(self.scale, dtype=np.float64),
                np.asarray(self.offset, dtype=np.float64))

    def normalize(self, x: np.ndarray) -> np.ndarray:
        s, o = self._arr()
        return np.asarray(x, dtype=np.float64) * s + o

    def unnormalize(self, y: np.ndarray) -> np.ndarray:
        s, o = self._arr()
        return (np.asarray(y, dtype=np.float64) - o) / s

    @classmethod
    def from_ckpt(cls, ckpt: str | Path) -> ActionNormalizer:
        import torch
        d = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        sd = d.get("state_dict", d)
        pre = "normalizer.params_dict.action."
        try:
            scale, offset = sd[pre + "scale"], sd[pre + "offset"]
        except KeyError as e:                                  # pragma: no cover
            raise KeyError(
                f"{ckpt} has no {pre}scale/offset; the normalizer layout changed") from e
        n = cls(tuple(float(v) for v in scale.flatten()),
                tuple(float(v) for v in offset.flatten()), str(ckpt))
        # the affine must still map the recorded data range onto the action cube, or the
        # planner's [-1,1] bounds no longer correspond to reachable targets
        lo = sd.get(pre + "input_stats.min")
        hi = sd.get(pre + "input_stats.max")
        if lo is not None and hi is not None:
            e = max(np.abs(n.normalize(lo.numpy()) + 1.0).max(),
                    np.abs(n.normalize(hi.numpy()) - 1.0).max())
            if e > 1e-4:
                raise ValueError(
                    f"normalize(min/max) is {e:.2e} away from -1/+1; the affine does not "
                    "map the data range onto the action cube")
        return n

    @classmethod
    def load(cls, path: str | Path) -> ActionNormalizer:
        d = json.loads(Path(path).read_text())
        return cls(tuple(d["scale"]), tuple(d["offset"]), d.get("source_ckpt", ""))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")


# ── pose calibration ─────────────────────────────────────────────────────


@dataclass(frozen=True)
class PoseCalibration:
    """``(x_m, y_m, yaw_rad)`` of the T free joint -> ``(cx_px, cy_px, theta_deg)``.

    Model::

        [cx, cy]^T = A @ [x, y]^T  +  R(s*yaw) @ w  +  c
        theta_deg  = wrap(s * degrees(yaw) + t0)

    ``w`` is not a refinement. The CV labeler reports the ALIGNED TEMPLATE CONTOUR CENTROID,
    whose offset from the free-joint origin is fixed in the T's body frame and therefore
    rotates with the T in pixel space; it measured 8.28 px, which dwarfs the 1 px scale the
    rest of the reward cares about. A plain affine in (x, y) leaves a yaw-shaped residual
    that looks like noise.

    Fitted 2026-08-07 against the CV labeler on 300 restored demo frames. The fit is
    unbiased (holdout dx -0.079 +- 0.055 px, dy +0.069 +- 0.048 px, dtheta -0.103 +-
    0.295 deg). The per-sample spread recorded in ``cv_noise_*`` is the LABELER's error
    against ground truth, not this map's: it correlates +0.565 with the labeler's own
    icp_residual, is not periodic in yaw, and has no trend with frame index. Do not try to
    fit it away — absorbing it would inject the labeler's artefacts into a reward that is
    otherwise exact.
    """

    A: tuple[float, float, float, float]      # row-major 2x2
    w: tuple[float, float]
    c: tuple[float, float]
    yaw_sign: int
    theta_offset_deg: float
    n_samples: int = 0
    bias_px_x: float = 0.0
    bias_px_y: float = 0.0
    bias_deg: float = 0.0
    cv_noise_px_p50: float = 0.0
    cv_noise_px_p95: float = 0.0
    cv_noise_deg_p50: float = 0.0
    cv_noise_deg_p95: float = 0.0
    cv_icp_corr: float = 0.0
    preset: str = "SIM_RED"
    resolution: int = RESOLUTION

    @classmethod
    def load(cls, path: str | Path) -> PoseCalibration:
        d = json.loads(Path(path).read_text())
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: (tuple(v) if isinstance(v, list) else v)
                      for k, v in d.items() if k in known})

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")

    def to_pixels(
        self, x: np.ndarray, y: np.ndarray, yaw: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batched; theta wrapped to (-180, 180]."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        yaw = np.asarray(yaw, dtype=np.float64)
        a00, a01, a10, a11 = self.A
        w0, w1 = self.w
        c0, c1 = self.c
        phi = self.yaw_sign * yaw
        cph, sph = np.cos(phi), np.sin(phi)
        cx = a00 * x + a01 * y + (cph * w0 - sph * w1) + c0
        cy = a10 * x + a11 * y + (sph * w0 + cph * w1) + c1
        th = self.yaw_sign * np.degrees(yaw) + self.theta_offset_deg
        return cx, cy, (th + 180.0) % 360.0 - 180.0


# ── reward ───────────────────────────────────────────────────────────────


def compute_reward(
    state: Mapping[str, np.ndarray],
    goal_state: Mapping[str, Any],
    image_diagonal: float = IMAGE_DIAGONAL,
    cv_fail_penalty: float = -10.0,
    reward_ang_weight: float = 1.0,
) -> np.ndarray:
    """=== REFERENCE === env/pusht_wm_env.py:compute_reward, transcribed to numpy.

    ``R = -||pos - pos_goal||_2 / image_diagonal - (1 - cos(dtheta)) * ang_weight``,
    replaced by ``cv_fail_penalty`` wherever ``state['success']`` is False.

    The nan_to_num-to-goal step is kept: it is not cosmetic, it keeps the arithmetic finite
    on failed entries whose values are about to be overwritten by the penalty anyway.
    """
    success = np.asarray(state["success"], dtype=bool)
    cx = np.asarray(state["cx"], dtype=np.float64)
    cy = np.asarray(state["cy"], dtype=np.float64)
    sin_t = np.asarray(state["sin_theta"], dtype=np.float64)
    cos_t = np.asarray(state["cos_theta"], dtype=np.float64)

    gx, gy = float(goal_state["cx"]), float(goal_state["cy"])
    gs, gc = float(goal_state["sin_theta"]), float(goal_state["cos_theta"])

    cx = np.nan_to_num(cx, nan=gx)
    cy = np.nan_to_num(cy, nan=gy)
    sin_t = np.nan_to_num(sin_t, nan=gs)
    cos_t = np.nan_to_num(cos_t, nan=gc)

    pos_term = -np.sqrt((cx - gx) ** 2 + (cy - gy) ** 2) / image_diagonal
    cos_delta = np.clip(sin_t * gs + cos_t * gc, -1.0, 1.0)
    ang_term = -(1.0 - cos_delta) * float(reward_ang_weight)
    return np.where(success, pos_term + ang_term, cv_fail_penalty)


# CHANGED (ADDED 2026-09-14, user "以后全部使用box"): THE success criterion, defined once
# here and imported everywhere. A step succeeds when the T's centre is within BOX_POS_TOL px
# AND its orientation within BOX_ANG_TOL deg of the goal, both at the same time; an episode
# succeeds if any of its steps does. This replaces the retired MPD <= 5 px criterion, which
# summed position and angle into one scalar and therefore let position slack pay for angle
# error -- measured on the real-domain held-out set, a policy with BETTER position error
# (3.3 px vs 4.7) and 3-12x WORSE angle error (9.5-36 deg vs 3.0) scored the same under MPD.
BOX_POS_TOL = 4.0   # px
BOX_ANG_TOL = 6.0   # deg


def pose_errors(pose: Any, goal: Mapping[str, Any]) -> tuple[float, float]:
    """(position error px, |orientation error| deg) for a CV pose [cx, cy, theta_deg]."""
    gth = math.degrees(math.atan2(float(goal["sin_theta"]), float(goal["cos_theta"])))
    pe = math.hypot(float(pose[0]) - float(goal["cx"]), float(pose[1]) - float(goal["cy"]))
    ae = abs((float(pose[2]) - gth + 180.0) % 360.0 - 180.0)
    return pe, ae


def box_dist(pos_err: float, ang_err: float, pos_tol: float = BOX_POS_TOL,
             ang_tol: float = BOX_ANG_TOL) -> float:
    """Distance outside the success box in units of the box: ``<= 1.0`` IS success.

    The continuous "how close did it get" number that replaces MPD. Unlike MPD it is a max,
    not a sum, so no amount of position accuracy can buy angle error. Non-positive tolerances
    (the --no-early-stop path, which must never terminate an episode) return inf.
    """
    if pos_tol <= 0.0 or ang_tol <= 0.0:
        return float("inf")
    if not (math.isfinite(pos_err) and math.isfinite(ang_err)):
        return float("inf")
    return max(pos_err / pos_tol, ang_err / ang_tol)


def load_goal(path: str | Path) -> dict[str, float]:
    """Read a goal .pt into plain floats. Accepts both the bare dict and {'goal_state': ...}."""
    import torch
    d = torch.load(str(path), map_location="cpu", weights_only=False)
    g = d.get("goal_state", d) if isinstance(d, dict) else d
    out = {k: float(g[k]) for k in ("cx", "cy", "sin_theta", "cos_theta") if k in g}
    if "theta_deg" in g:
        out["theta_deg"] = float(g["theta_deg"])
    if "sin_theta" not in out and "theta_deg" in out:      # tolerate older goals
        r = math.radians(out["theta_deg"])
        out["sin_theta"], out["cos_theta"] = math.sin(r), math.cos(r)
    missing = {"cx", "cy", "sin_theta", "cos_theta"} - set(out)
    if missing:
        raise KeyError(f"goal {path} is missing {sorted(missing)}")
    return out


GOAL_OUTLINE_RGB = (80, 220, 80)     # the teleop display's green, symmetric in RGB/BGR


def draw_goal_outline(img: np.ndarray, goal: Mapping[str, float], tpl128: np.ndarray,
                      thickness: int = 1) -> np.ndarray:
    """Draw the goal T outline INTO an observation frame, in place.

    This is how the goal enters the policy's pixels: a policy whose observation is
    {arms' xy, rgb} is otherwise goal-blind, which turns per-episode goal noise into
    irreducible supervision ambiguity. Training frames and evaluation frames must call
    THIS function with the same thickness, or the domains fork.

    ``img`` is (H, W, 3) uint8 with H == W; ``tpl128`` is the 128-px-frame T contour
    (rl/dice/convert.t_template), scaled here to the frame's resolution.
    """
    import cv2
    th = math.atan2(goal["sin_theta"], goal["cos_theta"])
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    s = img.shape[0] / float(RESOLUTION)
    poly = ((tpl128 @ rot.T + np.array([goal["cx"], goal["cy"]])) * s)
    poly = poly.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [poly], True, GOAL_OUTLINE_RGB, thickness, cv2.LINE_AA)
    return img


def check_reward_parity(n: int = 256, seed: int = 0) -> float:
    """Max |numpy reward - PushTWMEnv.compute_reward| over random states.

    Imports the world-model module (not a checkpoint). Lives here so the transcription can
    be re-justified at any time without a separate script.
    """
    import torch
    from env.pusht_wm_env import PushTWMEnv

    rng = np.random.default_rng(seed)
    th = rng.uniform(-np.pi, np.pi, n)
    state = {"success": rng.random(n) > 0.15,
             "cx": rng.uniform(0, 128, n), "cy": rng.uniform(0, 128, n),
             "sin_theta": np.sin(th), "cos_theta": np.cos(th)}
    gr = rng.uniform(-np.pi, np.pi)
    goal = {"cx": 40.42, "cy": 66.95,
            "sin_theta": math.sin(gr), "cos_theta": math.cos(gr)}

    mine = compute_reward(state, goal)
    shim = type("_S", (), {"image_diagonal": IMAGE_DIAGONAL, "reward_ang_weight": 1.0})()
    theirs = PushTWMEnv.compute_reward(
        shim,
        {k: (torch.from_numpy(v) if k != "success" else torch.from_numpy(v))
         for k, v in state.items()},
        goal, image_diagonal=IMAGE_DIAGONAL, cv_fail_penalty=-10.0,
    ).numpy()
    return float(np.abs(mine - theirs).max())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="pull the action normalizer out of a WM checkpoint")
    e.add_argument("--wm_ckpt", required=True)
    e.add_argument("--out", default="repro_assets/action_normalizer.json")
    sub.add_parser("check", help="re-derive the reward against env/pusht_wm_env.py")
    args = ap.parse_args()

    if args.cmd == "extract":
        n = ActionNormalizer.from_ckpt(args.wm_ckpt)
        n.save(args.out)
        print(f"scale  {['%.6f' % v for v in n.scale]}")
        print(f"offset {['%.6f' % v for v in n.offset]}")
        print(f"-> {args.out}")
        return 0

    # 1 ULP, not 0: numpy's and torch's sqrt/clip are separate implementations, so bitwise
    # agreement is not attainable even with identical operation order. At reward_weight=200
    # a 1e-16 difference moves the softmax exponent by 2e-14 -- fourteen orders below the
    # float32 the weights are eventually computed in. Anything above this threshold is a
    # transcription error, not rounding.
    tol = 1e-12
    d = check_reward_parity()
    print(f"reward parity vs env/pusht_wm_env.py: max|diff| = {d:.3e}  (tol {tol:.0e})")
    ok = d < tol
    print("PASS" if ok else "FAIL (transcription drifted)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
