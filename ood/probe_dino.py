"""probe_dino.py (2026-12-06): the template-free signal. DINOv2-S features of a 56-px crop centred on the SAM3 mask (the last seen centre when
the object is gone); score = mean cosine distance to the k nearest crops of a memory bank (AnomalyDINO / PatchCore idea, crop level).
Bank = even-numbered mj_val physics episodes. Run with the iws python after probe_shape.py; writes dino.npz for probe_eval.py --extra."""
import argparse, os, sys
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import cv2, numpy as np, timm, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ood.probe_shape import episodes
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=5); a = ap.parse_args()
d = np.load(Path(a.out) / "features.npz"); M = np.unpackbits(d["masks"], axis=-1); eid = d["eid"]
crops, j = [], 0
for src, name, fr in episodes():
    c = None
    for f in fr:
        ys, xs = np.nonzero(M[j]); j += 1
        if len(ys) >= 30 or c is None:
            c = (xs.mean(), ys.mean()) if len(ys) else (64.0, 64.0)
        p = cv2.getRectSubPix(cv2.copyMakeBorder(f, 40, 40, 40, 40, cv2.BORDER_REPLICATE), (56, 56), (float(c[0] + 40), float(c[1] + 40)))
        crops.append(cv2.resize(p, (224, 224), interpolation=cv2.INTER_CUBIC))
assert j == len(eid), (j, len(eid))
net = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=224, num_classes=0).cuda().eval()
mean, std = (torch.tensor(v).view(1, 3, 1, 1).cuda() for v in ((.485, .456, .406), (.229, .224, .225))); Z = []
with torch.no_grad():
    for b in range(0, len(crops), 128):
        x = (torch.from_numpy(np.stack(crops[b:b + 128])).cuda().permute(0, 3, 1, 2).float() / 255 - mean) / std
        t = net.forward_features(x); z = torch.cat([t[:, 0], t[:, 1:].mean(1)], 1); Z.append(torch.nn.functional.normalize(z, dim=1))
Z = torch.cat(Z); src, name = d["src"], d["name"]
bank_ep = [e for e in range(len(src)) if src[e] == "mj_val" and int(name[e][2:]) % 2 == 0]
B = Z[torch.from_numpy(np.isin(eid, bank_ep)).cuda()]; S = []
for b in range(0, len(Z), 512):
    S.append((1 - (Z[b:b + 512] @ B.T).topk(a.k, dim=1).values).mean(1).cpu().numpy())
np.savez(Path(a.out) / "dino.npz", **{"DINOv2 crop kNN (no template)": np.concatenate(S)}); print("bank", B.shape)
