"""SAM3 state estimator for the world-model env (2026-10-27): the sibling of rl/dice/pusht_estimator.py CVEstimator,
selected by env.specific.estimator=sam3 (rl/dice/estimators.py).

Same interface and same output dict as CVEstimator ({cx, cy, sin_theta, cos_theta, theta_deg, contour_area, icp_residual:
np.float32, NaN on failure; success: bool}), the same float -> uint8 TRUNCATION of the decoded frame (CVEstimator.to_cv_u8)
and the HSV pipeline's own contour + trimmed-ICP pose fit after the mask (env/sam3_labeler.py pose_from_mask, copied from
env/cv_labeler.py). Only the MASK comes from somewhere else: Meta SAM 3 (transformers Sam3Model) prompted with
"red T-shaped block", tile x tile frames packed into one 1008-px canvas = ONE forward per batch of up to tile*tile frames
(tile=3: a venv of 8 envs is one forward per env step), as measured in outputs/diagnostics/sam3_est_20261024.

Where the work runs: the SAM3 forward in THIS process on the env's GPU (the model lives next to the world model); the pose
fit, CPU-bound and GIL-holding like the HSV labeler's, in a spawn pool of n_workers processes (batch(frames, n_workers) --
the same pool size the HSV path uses, one worker per env); n_workers=0 fits the poses in this process.

fallback=True: a frame SAM3 does not detect (top score < score_thr, or no contour of >= 100 px^2 in its mask) is labelled by
the HSV labeler in this process instead, and counted, so that a SAM3 miss does not turn into the reward's CV-failure penalty
(rl/dice/pusht_reward.py cv_fail_penalty); fallback=False reports the miss as a failure, like an empty HSV mask.

Every log_every batches one log line "[sam3_est] ..." with the cumulative counts (frames, SAM3 misses, fallbacks that
succeeded, failures) and the mean per-batch wall times (SAM3 preprocessing + forward, pose fit, total): the speed test's
numbers.

dump_dir + dump_max > 0 (CHANGED 2026-10-27, user: "给我截取sam3漏掉的frame让我看看什么情况会漏掉"): the first dump_max frames
SAM3 misses (the uint8 frame the estimator read, SAM3's mask and top score, batch index, position in the batch, whether the
HSV fallback found the T) and the first dump_hits detected frames are written to <dump_dir>/sam3_dump.npz (rewritten every
50 records and at close()). Off by default: no behaviour change.
"""
from __future__ import annotations

import logging
import multiprocessing
import time

import numpy as np
import torch

from env.cv_labeler import T_BLOCK_SHAPE, _get_template_contour, normalize_angle_deg
from env.sam3_labeler import Sam3Labeler, pose_from_mask
from rl.dice.pusht_estimator import KEYS, CVEstimator

log = logging.getLogger(__name__)

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_TEMPLATE: dict = {}          # mask resolution -> template contour, built once per process (pool workers included)
_LABELERS: dict = {}          # CHANGED (2026-10-27): one Sam3Labeler (model on the GPU) per (weights, device, dtype, prompt, res, mask_res,
                              # thr, tile) per process -- the venv builds one wrapper (= one estimator) per env, 8 copies of the model
                              # cost ~11 GB on the first runs; the batcher only ever calls one of them.  Same outputs, less memory.


def _get_labeler(key: tuple, **kw):
    if key not in _LABELERS:
        _LABELERS[key] = Sam3Labeler(**kw)
    return _LABELERS[key]


def _fit_pose(args: tuple) -> tuple:
    """(mask uint8 (R,R) {0,255}, R) -> pose_from_mask's (center, angle_deg_raw, residual, n_contours, area).
    Module-level so it pickles into the spawn pool; the template is cached per process."""
    mask, res = args
    if res not in _TEMPLATE:
        _TEMPLATE[res] = _get_template_contour(T_BLOCK_SHAPE, res / 512.0)
    return pose_from_mask(mask, _TEMPLATE[res])


class Sam3Estimator:
    def __init__(self, weights: str, *, preset: str = "SIM_RED", resolution: int = 128, device: str = "cuda:0",
                 tile: int = 3, score_thr: float = 0.3, mask_res: int = 128, prompt: str = "red T-shaped block",
                 fallback: bool = True, dtype: str = "bf16", log_every: int = 200,
                 dump_dir: str | None = None, dump_max: int = 0, dump_hits: int = 0,            # CHANGED (2026-10-27): dump
                 mask_out: int | None = None) -> None:                                         # CHANGED (2026-12-06): see batch()
        self.mask_out = None if mask_out is None else int(mask_out)
        self.weights, self.resolution, self.mask_res = str(weights), int(resolution), int(mask_res)
        self.fallback, self.log_every = bool(fallback), int(log_every)
        # CHANGED (2026-10-27): optional dump of the frames SAM3 misses (and some it detects) for inspection
        self.dump = None
        if dump_dir and int(dump_max) > 0:
            import os
            os.makedirs(str(dump_dir), exist_ok=True)
            self.dump = {"path": os.path.join(str(dump_dir), "sam3_dump.npz"), "max": int(dump_max),
                         "hits_max": int(dump_hits), "miss": [], "hit": [], "written": 0}
            log.info(f"[sam3_est] dump: first {int(dump_max)} missed frames and {int(dump_hits)} detected frames -> {self.dump['path']}")
        key = (self.weights, str(device), str(dtype), str(prompt), self.resolution, self.mask_res, float(score_thr), int(tile))
        shared = key in _LABELERS                                 # CHANGED (2026-10-27): shared per process, see _LABELERS
        self.labeler = _get_labeler(key, weights=self.weights, device=str(device), dtype=DTYPES[str(dtype)], prompt=str(prompt),
                                    resolution=self.resolution, mask_res=self.mask_res, score_thr=float(score_thr), tile=int(tile))
        self.hsv = CVEstimator(preset=preset, resolution=resolution) if self.fallback else None   # the fallback labeler
        self._pool = None
        self._pool_n = 0
        self.n = {"batches": 0, "frames": 0, "sam3_miss": 0, "fallback_ok": 0, "fail": 0}
        self.t = {"sam3": 0.0, "pose": 0.0, "total": 0.0}
        self._last = (dict(self.n), dict(self.t))
        log.info(f"[sam3_est] ON weights={self.weights} prompt={prompt!r} tile={int(tile)} score_thr={float(score_thr)} "
                 f"mask_res={self.mask_res} dtype={dtype} fallback={self.fallback} device={device} "
                 f"(hsv preset {preset} for the fallback){' (model instance shared with an earlier estimator)' if shared else ''}")

    to_cv_u8 = staticmethod(CVEstimator.to_cv_u8)      # the same truncation as the HSV path

    def __call__(self, frame: torch.Tensor) -> dict:
        """One frame, in this process."""
        return self.batch([frame], n_workers=0)[0]

    def _get_pool(self, n_workers: int):
        if self._pool is None or self._pool_n != int(n_workers):
            self._close_pool()
            self._pool = multiprocessing.get_context("spawn").Pool(processes=int(n_workers))
            self._pool_n = int(n_workers)
        return self._pool

    def batch(self, frames: list, n_workers: int = 0) -> list:
        """n frames; n_workers > 0 = the pose fits in the spawn pool (the SAM3 forward is always in this process)."""
        t0 = time.perf_counter()
        u8 = [np.ascontiguousarray(self.to_cv_u8(f)) for f in frames]            # (H,W,3) RGB uint8
        # CHANGED (2026-12-06): mask_out=R (default None = as before): every result also carries "mask", the (R,R) uint8 0/1 mask of the
        # same forward, for the shape detector (ood/online.py)
        if self.mask_out is None:
            masks, _scores = self.labeler.masks_batch(u8)                         # (n,R,R) uint8; all-zero = no detection
            small = None
        else:
            masks, _scores, small = self.labeler.masks_batch(u8, also=self.mask_out)
        t1 = time.perf_counter()
        jobs = [(m, self.mask_res) for m in masks]
        poses = self._get_pool(n_workers).map(_fit_pose, jobs) if int(n_workers) > 0 else [_fit_pose(j) for j in jobs]
        t2 = time.perf_counter()
        s = self.mask_res / float(self.resolution)
        out = []
        for i, (center, ang_raw, residual, _n_c, area) in enumerate(poses):
            if center is not None:
                th = normalize_angle_deg(float(ang_raw))
                thr = float(np.deg2rad(th))
                vals = {"cx": float(center[0]) / s, "cy": float(center[1]) / s, "sin_theta": float(np.sin(thr)),
                        "cos_theta": float(np.cos(thr)), "theta_deg": th, "contour_area": float(area) / s / s,
                        "icp_residual": float(residual) / s}
                d = {k: np.float32(vals[k]) for k in KEYS}
                d["success"] = True
                out.append(d)
                if self.dump is not None and len(self.dump["hit"]) < self.dump["hits_max"]:     # CHANGED (2026-10-27)
                    self._dump_add("hit", u8[i], masks[i], _scores[i], i, True)
                continue
            self.n["sam3_miss"] += 1
            if self.hsv is not None:
                d = self.hsv.batch([frames[i]], n_workers=0)[0]
                self.n["fallback_ok" if d["success"] else "fail"] += 1
            else:
                d = {k: np.float32("nan") for k in KEYS}
                d["success"] = False
                self.n["fail"] += 1
            out.append(d)
            if self.dump is not None and len(self.dump["miss"]) < self.dump["max"]:             # CHANGED (2026-10-27)
                self._dump_add("miss", u8[i], masks[i], _scores[i], i, bool(d["success"]))
        if small is not None:                                                     # CHANGED (2026-12-06)
            for d, m in zip(out, small):
                d["mask"] = (m > 0).astype(np.uint8)
        self.n["batches"] += 1
        self.n["frames"] += len(frames)
        self.t["sam3"] += t1 - t0
        self.t["pose"] += t2 - t1
        self.t["total"] += time.perf_counter() - t0
        if self.log_every > 0 and self.n["batches"] % self.log_every == 0:
            self.log_stats()
        return out

    def log_stats(self) -> None:
        n, t = self.n, self.t
        ln, lt = self._last
        b = max(n["batches"], 1)
        db = n["batches"] - ln["batches"]
        win = "" if db <= 0 else (f" | last {db} batches: sam3 {1e3 * (t['sam3'] - lt['sam3']) / db:.1f} ms, "
                                  f"pose {1e3 * (t['pose'] - lt['pose']) / db:.1f} ms, "
                                  f"total {1e3 * (t['total'] - lt['total']) / db:.1f} ms")
        log.info(f"[sam3_est] batches={n['batches']} frames={n['frames']} ({n['frames'] / b:.1f}/batch) | per batch: "
                 f"sam3 {1e3 * t['sam3'] / b:.1f} ms, pose {1e3 * t['pose'] / b:.1f} ms, total {1e3 * t['total'] / b:.1f} ms"
                 f"{win} | sam3 miss {n['sam3_miss']} ({100.0 * n['sam3_miss'] / max(n['frames'], 1):.2f}%), "
                 f"fallback ok {n['fallback_ok']}, fail {n['fail']}")
        self._last = (dict(n), dict(t))

    # CHANGED (2026-10-27): dump of missed / detected frames ---------------------------------------------------------------
    def _dump_add(self, kind: str, frame_u8, mask, score, pos: int, ok: bool) -> None:
        self.dump[kind].append((np.ascontiguousarray(frame_u8).copy(), np.ascontiguousarray(mask).copy(), float(score),
                                int(self.n["batches"]), int(pos), bool(ok)))
        total = len(self.dump["miss"]) + len(self.dump["hit"])
        if total - self.dump["written"] >= 50:
            self._dump_write()

    def _dump_write(self) -> None:
        if self.dump is None:
            return
        arrays = {}
        for kind in ("miss", "hit"):
            recs = self.dump[kind]
            if not recs:
                continue
            arrays[f"{kind}_frames"] = np.stack([r[0] for r in recs])
            arrays[f"{kind}_masks"] = np.stack([r[1] for r in recs])
            arrays[f"{kind}_scores"] = np.array([r[2] for r in recs], dtype=np.float32)
            arrays[f"{kind}_batch"] = np.array([r[3] for r in recs], dtype=np.int64)
            arrays[f"{kind}_pos"] = np.array([r[4] for r in recs], dtype=np.int64)
            arrays[f"{kind}_ok"] = np.array([r[5] for r in recs], dtype=bool)   # miss: HSV fallback found the T
        if arrays:
            np.savez_compressed(self.dump["path"], **arrays)
            self.dump["written"] = len(self.dump["miss"]) + len(self.dump["hit"])
            log.info(f"[sam3_est] dump written: {len(self.dump['miss'])} missed, {len(self.dump['hit'])} detected frames")

    def _close_pool(self) -> None:
        if self._pool is not None:
            try:
                self._pool.close()
                self._pool.join()
            finally:
                self._pool = None
                self._pool_n = 0

    def close(self) -> None:
        self._dump_write()                     # CHANGED (2026-10-27)
        self._close_pool()
        if self.hsv is not None:
            self.hsv.close()


__all__ = ["Sam3Estimator"]
