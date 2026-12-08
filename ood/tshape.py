"""Whole-mask T-likeness and pose (2026-10-16): the CV labeler's ICP keeps only the best 50 % of contour points (trim_ratio 0.5), so an X- or Y-shaped blob
can still get a normal residual (shown on a30 20k start 17, steps 24-31). This instead compares the WHOLE pink mask with the T template: the template
(env/cv_labeler.py T_BLOCK_SHAPE, scale 128/512 shrunk to the real median mask area 429 px) is rotated about its centroid in 3-deg steps, put on the mask's centroid
and scored by IoU; iou = best IoU (1 = the mask is exactly a T), phi = that angle (deg, the template's own convention: only differences matter).
Works on a 64x64 crop around the mask centroid.   API: fit(mask) -> (iou, phi, area, cx, cy)"""
import cv2
import numpy as np

SHAPE = np.array([(0, 0), (128, 0), (128, 34), (81, 34), (81, 128), (47, 128), (47, 34), (0, 34)], np.float64)
S = 0.25 * np.sqrt(429.0 / 471.75)          # px per template unit (area-matched to the median real mask)
C = 64; SS = 8
ANG = np.arange(-180, 180, 3)


def _area_centroid(p):
    x, y = p[:, 0], p[:, 1]; x1, y1 = np.roll(x, -1), np.roll(y, -1); cr = x * y1 - x1 * y; a = cr.sum() / 2
    return np.array([((x + x1) * cr).sum() / (6 * a), ((y + y1) * cr).sum() / (6 * a)])


_c0 = _area_centroid(SHAPE)


def _tmpl(phi):
    th = np.radians(phi); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    p = ((SHAPE - _c0) @ R.T) * S + C / 2
    img = np.zeros((C * SS, C * SS), np.uint8); cv2.fillPoly(img, [np.round(p * SS).astype(np.int32)], 1)
    return cv2.resize(img.astype(np.float32), (C, C), interpolation=cv2.INTER_AREA) > 0.5


TM = np.stack([_tmpl(a) for a in ANG])                       # (120, 64, 64)
TA = TM.reshape(len(ANG), -1).sum(1).astype(np.float64)


def fit(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return np.nan, np.nan, float(len(xs)), np.nan, np.nan
    cx, cy = xs.mean(), ys.mean()
    crop = cv2.warpAffine(mask.astype(np.uint8) * 255, np.float32([[1, 0, C / 2 - cx], [0, 1, C / 2 - cy]]), (C, C), flags=cv2.INTER_LINEAR) > 127
    inter = (TM & crop[None]).reshape(len(ANG), -1).sum(1); uni = TA + crop.sum() - inter
    iou = inter / np.maximum(uni, 1); k = int(np.argmax(iou))
    return float(iou[k]), float(ANG[k]), float(len(xs)), float(cx), float(cy)
