"""SAM3 T-block mask -> pose labeler (2026-10-24, worktree sam3-estimator; experimental, not wired into any env).

Same output convention as env/cv_labeler.py CVLabeler: (cx, cy) = aligned template-contour centroid in 128-px pixels,
theta_deg in (-180, 180]; only the MASK source changes -- Meta SAM 3 (transformers Sam3Model, promptable concept
segmentation) with a text prompt replaces the HSV threshold. Everything after the mask (3x3 close/open, largest
contour, 200 samples, 12-start trimmed ICP) is the HSV pipeline's, copied verbatim from _estimate_current_pose so the two
labelers differ in the mask only. The mask can be taken at a higher resolution than the 128-px frame (mask_res; SAM3
sees the frame upsampled to input_size anyway) -- the pose is reported in 128-px units regardless.

Score = sigmoid(pred_logits) * sigmoid(presence_logits) as in Sam3Processor.post_process_instance_segmentation; the
top-1 query is the T (one instance expected); score < score_thr = no detection = failure (success=False), like an
empty HSV mask.

tile=k (k > 1) packs k*k frames into ONE input canvas (each frame resized to input_size/k, row-major grid) and runs one
forward per canvas: SAM3's backbone is fixed at 1008 px (its position table is 72x72 tokens, smaller inputs fail), so
this is the only way to spend less than one full forward per 128-px frame. Each tile keeps the top-scoring query whose
box centre falls inside it; its mask is cropped from the canvas-sized mask. Costs ~k*k less GPU time per frame; the frame
is upsampled 1008/(128 k) times instead of 7.9 (k=3: 2.6x).

random_init=True builds the model from Sam3Config() defaults with random weights and bypasses the (gated) processor
files: for TIMING only (the forward cost does not depend on the weight values); its poses are meaningless.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from env.cv_labeler import (T_BLOCK_SHAPE, CVLabelResult, _get_template_contour, _rgb_to_bgr_u8, _rotate_points,
                            _sample_contour, _trimmed_icp, normalize_angle_deg)


def pose_from_mask(cleaned_or_raw: np.ndarray, template_contour: np.ndarray, *, morph: bool = True
                   ) -> tuple[np.ndarray | None, float | None, float | None, int, float]:
    """cv_labeler._estimate_current_pose from the raw mask on: (center, angle_deg_raw, residual, n_contours, area)."""
    mask = cleaned_or_raw
    if morph:
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if len(template_contour) == 0:
        return None, None, None, 0, 0.0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour_count = len(contours)
    if not contours:
        return None, None, None, 0, 0.0
    largest = max(contours, key=cv2.contourArea)
    largest_area = float(cv2.contourArea(largest))
    if largest_area < 100 * (mask.shape[0] / 128.0) ** 2:      # the HSV labeler's 100 px^2 at 128 px, scaled
        return None, None, None, contour_count, largest_area
    mask_contour = _sample_contour(largest.reshape(-1, 2).astype(np.float32), 200)
    mask_centroid = mask_contour.mean(axis=0)
    mask_tree = cKDTree(mask_contour)
    best_error = float("inf"); best_final = None; best_angle = 0.0
    for init_angle in range(0, 360, 30):
        init_tmpl = _rotate_points(template_contour, init_angle) + mask_centroid
        T, error, final_contour = _trimmed_icp(init_tmpl, mask_contour, mask_tree, trim_ratio=0.5)
        if error < best_error:
            best_error = error; best_final = final_contour
            R = T[:2, :2]; best_angle = init_angle + np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    if best_final is None:
        return None, None, None, contour_count, largest_area
    return best_final.mean(axis=0), best_angle, best_error, contour_count, largest_area


@dataclass
class Sam3Timing:
    preprocess_s: float
    model_s: float
    mask_s: float
    pose_s: float


class Sam3Labeler:
    def __init__(self, weights: str | None, *, device: str = "cuda", dtype: torch.dtype = torch.bfloat16,
                 prompt: str = "red T-shaped block", input_size: int = 1008, resolution: int = 128, mask_res: int = 128,
                 score_thr: float = 0.3, random_init: bool = False, text_len: int = 32, tile: int = 1):
        from transformers import Sam3Config, Sam3Model
        self.device, self.dtype, self.prompt = device, dtype, prompt
        self.input_size, self.resolution, self.mask_res, self.score_thr = int(input_size), int(resolution), int(mask_res), float(score_thr)
        self.random_init, self.text_len, self.tile = bool(random_init), int(text_len), int(tile)
        assert self.tile >= 1 and self.input_size % self.tile == 0, (self.tile, self.input_size)
        if random_init:
            self.model = Sam3Model(Sam3Config()).to(device=device, dtype=dtype).eval()
            self.processor = None
            self.vocab = int(self.model.config.text_config.vocab_size)
        else:
            from transformers import Sam3Processor
            self.model = Sam3Model.from_pretrained(weights, dtype=dtype).to(device).eval()
            self.processor = Sam3Processor.from_pretrained(weights)
        self._template = {}
        self._text_cache = None

    # -- template at a resolution (scale = res / 512, as CVLabeler) -------------------------------------------------
    def template(self, res: int) -> np.ndarray:
        if res not in self._template:
            self._template[res] = _get_template_contour(T_BLOCK_SHAPE, res / 512.0)
        return self._template[res]

    # -- inputs -------------------------------------------------------------------------------------------------------
    def _canvases(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """tile > 1: k*k frames per input_size canvas (row-major; unused slots black)."""
        k, s = self.tile, self.input_size // self.tile
        out = []
        for i in range(0, len(images), k * k):
            cv_ = np.zeros((self.input_size, self.input_size, 3), np.uint8)
            for j, im in enumerate(images[i:i + k * k]):
                r, c = divmod(j, k)
                cv_[r * s:(r + 1) * s, c * s:(c + 1) * s] = cv2.resize(im, (s, s), interpolation=cv2.INTER_LINEAR)
            out.append(cv_)
        return out

    def _inputs(self, images: list[np.ndarray]) -> dict:
        if self.tile > 1:
            images = self._canvases(images)
        if self.processor is not None:
            kw = {} if self.input_size == 1008 else {"size": {"height": self.input_size, "width": self.input_size}}
            enc = self.processor(images=[np.ascontiguousarray(im) for im in images], text=[self.prompt] * len(images),
                                 return_tensors="pt", **kw)
            return {k: v.to(self.device) for k, v in enc.items() if isinstance(v, torch.Tensor)}
        # random-init path: bilinear resize + (x/255 - 0.5) / 0.5, random token ids -- timing only
        x = torch.from_numpy(np.stack(images)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        x = ((x - 0.5) / 0.5).to(self.dtype)
        if self._text_cache is None or self._text_cache[0].shape[0] != len(images):
            g = torch.Generator(device="cpu").manual_seed(0)
            ids = torch.randint(0, self.vocab, (len(images), self.text_len), generator=g).to(self.device)
            self._text_cache = (ids, torch.ones_like(ids))
        return {"pixel_values": x, "input_ids": self._text_cache[0], "attention_mask": self._text_cache[1]}

    # -- masks --------------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def masks_batch(self, images: list[np.ndarray], *, timing: list | None = None, also: int | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
        """(B, mask_res, mask_res) uint8 {0,255} top-1 masks and (B,) scores; score < score_thr -> all-zero mask.
        CHANGED (2026-12-06): also=R -> a third value, the same masks at R px, read from the same forward (tile > 1 only): the pose fit
        wants 256 px, the shape detector (ood/online.py) was trained on 128 px."""
        t0 = time.perf_counter()
        inputs = self._inputs(images)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=self.dtype, enabled=self.device.startswith("cuda")):
            out = self.model(**inputs)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        scores = out.pred_logits.float().sigmoid()                            # (C, Q)  C = canvases (= B when tile == 1)
        if getattr(out, "presence_logits", None) is not None:
            scores = scores * out.presence_logits.float().sigmoid().reshape(-1, 1)
        if self.tile == 1:
            best = scores.argmax(dim=1)                                       # (B,)
            bscore = scores.gather(1, best[:, None])[:, 0]
            logits = out.pred_masks[torch.arange(len(images), device=best.device), best].float()  # (B, h, w)
            logits = F.interpolate(logits[:, None], size=(self.mask_res, self.mask_res), mode="bilinear",
                                   align_corners=False)[:, 0]
            m = (logits > 0.0) & (bscore[:, None, None] >= self.score_thr)    # sigmoid > 0.5 <=> logit > 0
            masks = (m.to(torch.uint8) * 255).cpu().numpy()
            bscore = bscore.cpu().numpy()
        else:
            k, n = self.tile, len(images)
            bx = out.pred_boxes.float()                                       # (C, Q, 4) normalized xyxy
            ctr = torch.stack([(bx[..., 0] + bx[..., 2]) / 2, (bx[..., 1] + bx[..., 3]) / 2], -1).clamp(0, 1 - 1e-6)
            slot = (ctr[..., 1] * k).long() * k + (ctr[..., 0] * k).long()   # (C, Q) row-major tile of each query
            sel_c, sel_q, bscore = [], [], []
            for i in range(n):
                c, j = divmod(i, k * k)
                cand = scores[c].masked_fill(slot[c] != j, -1.0)
                q = int(cand.argmax()); sel_c.append(c); sel_q.append(q); bscore.append(float(cand[q]))
            bscore = torch.tensor(bscore, device=scores.device)
            logits = out.pred_masks[torch.tensor(sel_c, device=scores.device), torch.tensor(sel_q, device=scores.device)].float()
            def read(R):                                                      # (n, R, R): each frame's own tile of its canvas-sized mask
                big = F.interpolate(logits[:, None], size=(k * R, k * R), mode="bilinear", align_corners=False)[:, 0]
                crops = []
                for i in range(n):
                    r, cc = divmod(i % (k * k), k)
                    crops.append(big[i, r * R:(r + 1) * R, cc * R:(cc + 1) * R])
                m = (torch.stack(crops) > 0.0) & (bscore[:, None, None] >= self.score_thr)
                return (m.to(torch.uint8) * 255).cpu().numpy()
            masks = read(self.mask_res)
            masks2 = None if also is None else read(int(also))
            bscore = bscore.cpu().numpy()
        t3 = time.perf_counter()
        if timing is not None:
            timing.append(Sam3Timing(t1 - t0, t2 - t1, t3 - t2, 0.0))
        if also is not None:
            assert self.tile > 1, "also= is implemented for tile > 1"
            return masks, bscore, masks2
        return masks, bscore

    # -- labels -------------------------------------------------------------------------------------------------------
    def label_batch(self, images: list[np.ndarray], *, timing: list | None = None, return_masks: bool = False):
        images = [_rgb_to_bgr_u8(im)[:, :, ::-1] for im in images]           # -> RGB uint8 (same u8 conversion as CVLabeler)
        tl: list = []
        masks, scores = self.masks_batch(images, timing=tl)
        t0 = time.perf_counter()
        tmpl = self.template(self.mask_res); s = self.mask_res / float(self.resolution)
        results = []
        for mk, sc in zip(masks, scores):
            center, ang_raw, residual, n_c, area = pose_from_mask(mk, tmpl)
            if center is None:
                results.append(CVLabelResult(False, float("nan"), float("nan"), float("nan"), float("nan"), float("nan"),
                                             n_c, area / s / s, float("nan") if residual is None else float(residual) / s,
                                             float("nan"), float("nan"), f"sam3:{self.prompt}"))
            else:
                th = normalize_angle_deg(float(ang_raw)); thr = np.deg2rad(th)
                results.append(CVLabelResult(True, float(center[0]) / s, float(center[1]) / s, float(thr), float(np.sin(thr)),
                                             float(np.cos(thr)), n_c, area / s / s, float(residual) / s, float(ang_raw), th,
                                             f"sam3:{self.prompt}"))
        if timing is not None:
            tl[0].pose_s = time.perf_counter() - t0; timing.append(tl[0])
        if return_masks:
            return results, masks, scores
        return results


__all__ = ["Sam3Labeler", "Sam3Timing", "pose_from_mask"]
