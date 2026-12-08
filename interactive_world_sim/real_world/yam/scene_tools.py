"""Scene-camera helpers for collection: clamp check and drawing the EE clip boxes.

Both only use the scene camera calibration (world_T_cam) and the task frame
(world_T_task), never the arm calibration, and are display / bookkeeping only.
"""

from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

from interactive_world_sim.real_world.yam.geometry import inv_T

BOX_EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def project(K: np.ndarray, cam_T_world: np.ndarray, pts_world: np.ndarray) -> np.ndarray:
    """(N, 3) world points -> (N, 2) pixels (no distortion: the D435i colour stream has none)."""
    p = (cam_T_world[:3, :3] @ np.asarray(pts_world, float).T).T + cam_T_world[:3, 3]
    uv = (K @ p.T).T
    return uv[:, :2] / uv[:, 2:3]


def box_corners(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def draw_box(img: np.ndarray, K: np.ndarray, cam_T_world: np.ndarray, world_T_task: np.ndarray,
             lo: np.ndarray, hi: np.ndarray, color: tuple, scale: float = 1.0) -> None:
    c = box_corners(lo, hi)
    uv = project(K, cam_T_world, (world_T_task[:3, :3] @ c.T).T + world_T_task[:3, 3]) * scale
    for a, b in BOX_EDGES:
        cv2.line(img, tuple(int(v) for v in uv[a]), tuple(int(v) for v in uv[b]), color, 1, cv2.LINE_AA)


def draw_point(img: np.ndarray, K: np.ndarray, cam_T_world: np.ndarray, world_T_task: np.ndarray,
               p_task: np.ndarray, color: tuple, scale: float = 1.0, r: int = 4) -> None:
    uv = project(K, cam_T_world, [world_T_task[:3, :3] @ p_task + world_T_task[:3, 3]])[0] * scale
    cv2.circle(img, (int(uv[0]), int(uv[1])), r, color, -1, cv2.LINE_AA)


class ClampChecker:
    """Locates the rope clamps in a scene frame by template matching against the reference image,
    and reports their footprint (bottom centre of the matched box, on the table plane) in the task
    frame. Compare successive checks to catch a clamp that moved."""

    def __init__(self, ref_rgb: np.ndarray, boxes: Sequence[tuple], K: np.ndarray, world_T_cam: np.ndarray,
                 world_T_task: np.ndarray, table_z_world: float, search_px: int = 80) -> None:
        self.templates = [ref_rgb[y0:y1, x0:x1].copy() for (x0, y0, x1, y1) in boxes]
        self.boxes = list(boxes)
        self.K, self.world_T_cam, self.task_T_world = K, world_T_cam, inv_T(world_T_task)
        self.table_z = table_z_world
        self.search = search_px

    def _px_to_task(self, u: float, v: float) -> np.ndarray:
        d = self.world_T_cam[:3, :3] @ np.linalg.inv(self.K) @ np.array([u, v, 1.0])
        o = self.world_T_cam[:3, 3]
        w = o + (self.table_z - o[2]) / d[2] * d
        return self.task_T_world[:3, :3] @ w + self.task_T_world[:3, 3]

    def check(self, rgb: np.ndarray) -> List[Dict[str, object]]:
        out = []
        H, W = rgb.shape[:2]
        for (x0, y0, x1, y1), tpl in zip(self.boxes, self.templates):
            sx0, sy0 = max(0, x0 - self.search), max(0, y0 - self.search)
            sx1, sy1 = min(W, x1 + self.search), min(H, y1 + self.search)
            res = cv2.matchTemplate(rgb[sy0:sy1, sx0:sx1], tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(res)
            u, v = sx0 + loc[0] + (x1 - x0) / 2.0, sy0 + loc[1] + (y1 - y0)
            out.append({"score": float(score), "px": [float(u), float(v)],
                        "pos_task": self._px_to_task(u, v).tolist()})
        return out


def clamp_drift_mm(now: List[Dict[str, object]], ref: Optional[List[Dict[str, object]]]) -> List[float]:
    if ref is None:
        return [0.0] * len(now)
    return [float(np.linalg.norm(np.array(a["pos_task"][:2]) - np.array(b["pos_task"][:2])) * 1000)
            for a, b in zip(now, ref)]
