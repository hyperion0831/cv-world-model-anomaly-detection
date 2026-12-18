"""seg.py (2026-12-16): SAM3 text-prompt masks for the rope scene, ALL instances (union and per instance), not top-1 like ood/sam3_labeler.py.
Seg(prompt, tile, thr).run(frames (N,128,128,3) RGB uint8) -> union (N,R,R) bool, inst list per frame of (score, box, mask) ; R = mask_res."""
import glob
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F, cv2
W = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--facebook--sam3/snapshots/*")))[-1]
_M = {}


def model():
    if "m" not in _M:
        from transformers import Sam3Model, Sam3Processor
        _M["m"] = Sam3Model.from_pretrained(W, dtype=torch.bfloat16).to("cuda").eval(); _M["p"] = Sam3Processor.from_pretrained(W)
    return _M["m"], _M["p"]


class Seg:
    def __init__(s, prompt, tile=3, thr=0.3, mask_res=128, keep=False):
        s.prompt, s.k, s.thr, s.R, s.keep = prompt, tile, thr, mask_res, keep

    @torch.no_grad()
    def run(s, frames, bs=8):
        m, p = model(); k, S = s.k, 1008 // s.k; U, I = [], []
        for b0 in range(0, len(frames), bs * k * k):
            fr = frames[b0:b0 + bs * k * k]; cvs = []
            for i in range(0, len(fr), k * k):
                c = np.zeros((1008, 1008, 3), np.uint8)
                for j, im in enumerate(fr[i:i + k * k]):
                    r, cc = divmod(j, k); c[r * S:(r + 1) * S, cc * S:(cc + 1) * S] = cv2.resize(im, (S, S), interpolation=cv2.INTER_LINEAR)
                cvs.append(c)
            enc = p(images=cvs, text=[s.prompt] * len(cvs), return_tensors="pt"); enc = {a: v.to("cuda") for a, v in enc.items() if isinstance(v, torch.Tensor)}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(**enc)
            sc = out.pred_logits.float().sigmoid()
            if getattr(out, "presence_logits", None) is not None:
                sc = sc * out.presence_logits.float().sigmoid().reshape(-1, 1)
            bx = out.pred_boxes.float(); ctr = torch.stack([(bx[..., 0] + bx[..., 2]) / 2, (bx[..., 1] + bx[..., 3]) / 2], -1).clamp(0, 1 - 1e-6); slot = (ctr[..., 1] * k).long() * k + (ctr[..., 0] * k).long()
            for c in range(len(cvs)):
                q = torch.where(sc[c] >= s.thr)[0]
                lg = F.interpolate(out.pred_masks[c, q].float()[:, None], size=(k * s.R, k * s.R), mode="bilinear", align_corners=False)[:, 0] if len(q) else None
                for j in range(min(k * k, len(fr) - c * k * k)):
                    r, cc = divmod(j, k); sel = (slot[c, q] == j).nonzero()[:, 0] if len(q) else []
                    u = np.zeros((s.R, s.R), bool); inst = []
                    for t in sel.tolist() if len(q) else []:
                        mk = (lg[t, r * s.R:(r + 1) * s.R, cc * s.R:(cc + 1) * s.R] > 0).cpu().numpy(); u |= mk
                        if s.keep:
                            b = (bx[c, q[t]].cpu().numpy() * [k, k, k, k] - [cc, r, cc, r]) * 128; inst.append((float(sc[c, q[t]]), b.round(1), mk))
                    U.append(u); I.append(inst)
        return np.stack(U), I
